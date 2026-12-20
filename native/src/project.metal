// Reorder activations once per projection, rather than once per output tile.
// Each group packs 8 tokens x 128 columns. The output consists of 8 x 32 tiles.
// The two adjacent activation pairs at offsets 0 and 4 correspond to the four
// bytes that a lane extracts from a Q4_K sub-block. Pad missing tokens with zero.
kernel void q4k_pack(device const float *input [[buffer(0)]],
                     device half4 *packed [[buffer(1)]],
                     constant uint4 &p [[buffer(2)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    const uint tile = group.x * 4 + tid / 64;
    const uint token = group.y * 8 + tid % 8;
    const uint row = (tid / 8) % 8;
    const uint column = (row / 2) * 8 + (row % 2) * 2;
    half4 result = 0;
    if (token < p.z) {
        device const float2 *src = reinterpret_cast<device const float2 *>(
            input + token * p.x + tile * 32 + column);
        result = half4(half2(src[0]), half2(src[2]));
    }
    packed[group.y * 2 * p.x + tile * 64 + tid % 64] = result;
}

// Optional load-time conversion. Eight rows share a 1280-byte tile. The
// first 256 bytes hold the same FP16 (scale, -minimum) pairs as project_q4k.
// Four 256-byte planes follow, one per pair of packed 32-weight groups.
// Each original 144-byte block therefore uses 160 bytes in GPU memory.
kernel void q4k_prepare(device const uint4 *src [[buffer(0)]],
                        device uint4 *dst [[buffer(1)]],
                        constant uint4 &p [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
    const uint blocks = p.x / 256;
    if (index >= p.y * blocks) return;
    const uint row = index / blocks;
    const uint tile = (row / 8 * blocks + index % blocks) * 80;
    const uint lane = row % 8;
    const uint4 header = src[index * 9];
    const half2 base = as_type<half2>(header.x);
    uint4 lower, upper;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint2 hi = header.yz >> (8 * j);
        const uint lo = header.w >> (8 * j);
        const uint2 first = hi & 63;
        const uint2 last = ((uint2(lo, lo >> 4) & 15) | ((hi >> 2) & 48));
        lower[j] = as_type<uint>(base * half2(first.x, -half(first.y)));
        upper[j] = as_type<uint>(base * half2(last.x, -half(last.y)));
        dst[tile + 16 + 16*j + 2*lane] = src[index * 9 + 1 + 2*j];
        dst[tile + 17 + 16*j + 2*lane] = src[index * 9 + 2 + 2*j];
    }
    dst[tile + lane] = lower;
    dst[tile + 8 + lane] = upper;
}

// Each SIMD group owns Rows x Tokens fragments of 8 x 8. Narrow batches
// partition K across Splits groups and reduce the partial sums in FP32.
// All projection widths in the target and draft models are multiples of 32.
template<uint Rows, uint Tokens, uint Splits, bool Prepared>
inline void project_q4k(device const uchar *weights,
                        device const half4 *input,
                        device float *out,
                        constant uint4 &p, uint2 group, uint lane, uint sg,
                        threadgroup float2 *partials) {
    // Apple SIMD matrix layout: each lane contributes two adjacent columns.
    const uint m = (lane / 16) * 4 + ((lane / 2) & 3);
    const uint t = ((lane / 8) & 1) * 4 + (lane & 1) * 2;
    const uint row = group.x * 8 * Rows + m;
    const uint stride = p.x / 256 * 144;
    simdgroup_float8x8 sums[Rows][Tokens];
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        #pragma unroll
        for (uint j = 0; j < Tokens; ++j)
            sums[r][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    for (uint block = sg; block < p.x / 256; block += Splits) {
        uint4 header[Rows], upper[Rows];
        device const uchar *codes_base[Rows];
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const uint i = row + 8*r;
            if (Prepared) {
                const uint tile = (i / 8 * (p.x / 256) + block) * 1280;
                device const uint4 *meta = reinterpret_cast<device const uint4 *>(weights + tile);
                header[r] = meta[i % 8];
                upper[r] = meta[8 + i % 8];
                codes_base[r] = weights + tile + 256 + (i % 8) * 32;
            } else {
                device const uchar *w = weights + i * stride + block * 144;
                header[r] = *reinterpret_cast<device const uint4 *>(w);
                codes_base[r] = w + 16;
            }
        }
        #pragma unroll
        for (uint pair = 0; pair < 4; ++pair) {
            uint2 codes[Rows];
            #pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                const uint offset = pair * (Prepared ? 256 : 32) + t * 4;
                codes[r] = *reinterpret_cast<device const uint2 *>(codes_base[r] + offset);
            }
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                half4 x[Tokens][2];
                #pragma unroll
                for (uint j = 0; j < Tokens; ++j) {
                    const uint start = (group.y * Tokens + j) * 2 * p.x
                        + (block * 256 + pair * 64 + h * 32) * 2 + m * 8 + t;
                    x[j][0] = input[start];
                    x[j][1] = input[start + 1];
                }
                half2 scales[Rows];
                #pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    if (Prepared) {
                        const uint4 meta = pair < 2 ? header[r] : upper[r];
                        scales[r] = as_type<half2>(meta[(pair % 2) * 2 + h]);
                    } else {
                        // First four scale/min pairs occupy six low bits each.
                        // The last four combine their high bits with a nibble.
                        const uint shift = ((pair % 2) * 2 + h) * 8;
                        const uint2 hi = header[r].yz >> shift;
                        const uint lo = header[r].w >> shift;
                        const uint2 sm = pair < 2 ? hi & 63
                            : ((uint2(lo, lo >> 4) & 15) | ((hi >> 2) & 48));
                        scales[r] = as_type<half2>(header[r].x) * half2(sm.x, -half(sm.y));
                    }
                }
                #pragma unroll
                for (uint z = 0; z < 4; ++z) {
                    simdgroup_half8x8 b[Tokens];
                    #pragma unroll
                    for (uint j = 0; j < Tokens; ++j) {
                        b[j].thread_elements()[0] = x[j][0][z];
                        b[j].thread_elements()[1] = x[j][1][z];
                    }
                    #pragma unroll
                    for (uint r = 0; r < Rows; ++r) {
                        const ushort2 bits = (as_type<ushort2>(codes[r][z/2]) >> (8*(z%2) + 4*h)) & 15;
                        // FP16 has unit spacing at 1024 (bit pattern 0x6400).
                        const half2 q = as_type<half2>(bits | ushort(0x6400)) - half(1024);
                        const half2 v = fma(q, half2(scales[r].x), half2(scales[r].y));
                        simdgroup_half8x8 a;
                        a.thread_elements()[0] = v.x;
                        a.thread_elements()[1] = v.y;
                        #pragma unroll
                        for (uint j = 0; j < Tokens; ++j)
                            simdgroup_multiply_accumulate(sums[r][j], a, b[j], sums[r][j]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        #pragma unroll
        for (uint j = 0; j < Tokens; ++j) {
            const float2 v(sums[r][j].thread_elements()[0], sums[r][j].thread_elements()[1]);
            if (Splits == 1) {
                const uint token = (group.y * Tokens + j) * 8 + t;
                if (token < p.z) out[token * p.y + row + r*8] = v.x;
                if (token + 1 < p.z) out[(token+1) * p.y + row + r*8] = v.y;
            } else {
                partials[((sg * Rows + r) * Tokens + j) * 32 + lane] = v;
            }
        }
    }
    if (Splits > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint f = sg; f < Rows * Tokens; f += Splits) {
            float2 v = 0;
            #pragma unroll
            for (uint s = 0; s < Splits; ++s)
                v += partials[(s * Rows * Tokens + f) * 32 + lane];
            const uint token = (group.y * Tokens + f % Tokens) * 8 + t;
            const uint dst = token * p.y + row + 8 * (f / Tokens);
            if (token < p.z) out[dst] = v.x;
            if (token + 1 < p.z) out[dst + p.y] = v.y;
        }
    }
}

#define Q4K_PROJECT(NAME, ROWS, TOKENS, SPLITS, PREPARED) \
kernel void NAME(device const uchar *weights [[buffer(0)]], \
                 device const half4 *input [[buffer(1)]], \
                 device float *out [[buffer(2)]], \
                 constant uint4 &p [[buffer(3)]], \
                 uint2 group [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float2 partials[SPLITS == 1 ? 1 : ROWS * TOKENS * SPLITS * 32]; \
    project_q4k<ROWS, TOKENS, SPLITS, PREPARED>(weights, input, out, p, group, lane, sg, partials); \
}

Q4K_PROJECT(q4k_verify, 2, 1, 8, false)
Q4K_PROJECT(q4k_short, 2, 2, 8, false)
Q4K_PROJECT(q4k_verify_prepared, 2, 1, 8, true)
Q4K_PROJECT(q4k_short_prepared, 2, 2, 8, true)

// Keep the former 32-row tile as a baseline for native/quant-test.
Q4K_PROJECT(q4k_prefill, 4, 2, 1, false)

// Share a 16 x 256 weight tile between eight SIMD groups on full prefill batches.
kernel void q4k_shared_128(device const uchar *weights [[buffer(0)]],
                      device const half4 *input [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      constant uint4 &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m = (lane / 16) * 4 + ((lane / 2) & 3);
    const uint t = ((lane / 8) & 1) * 4 + (lane & 1) * 2;
    const uint row_tile = group.x * 2;
    const uint token_tile = group.y * 16 + sg * 2;
    const uint blocks = p.x / 256;

    // [32-column group][8-column fragment][8-row fragment][matrix lane]
    threadgroup half2 tile[8][4][2][32];
    // Keep the short kernel's eight partitions and FP32 addition order
    // even though each SIMD group now handles all of K for its token slice.
    float2 partial[2][2] = {};
    #pragma clang loop unroll(disable)
    for (uint part = 0; part < 8; ++part) {
        simdgroup_float8x8 sums[2][2];
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            #pragma unroll
            for (uint j = 0; j < 2; ++j)
                sums[r][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
        }

        for (uint block = part; block < blocks; block += 8) {
            // Each SIMD group loads one 32-column slice for both row fragments.
            const uint pair = sg / 2;
            const uint h = sg % 2;
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                device const uchar *w = weights + ((row_tile + r) * blocks + block) * 1280;
                device const uint *meta = reinterpret_cast<device const uint *>(w);
                const half2 scale = as_type<half2>(meta[(sg / 4 * 8 + m) * 4 + sg % 4]);
                const uint2 codes = *reinterpret_cast<device const uint2 *>(
                    w + 256 + pair * 256 + m * 32 + t * 4);
                #pragma unroll
                for (uint z = 0; z < 4; ++z) {
                    const ushort2 bits = (as_type<ushort2>(codes[z / 2]) >> (8 * (z % 2) + 4 * h)) & 15;
                    const half2 q = as_type<half2>(bits | ushort(0x6400)) - half(1024);
                    tile[sg][z][r][lane] = fma(q, half2(scale.x), half2(scale.y));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                half4 x[2][2];
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    const uint start = (token_tile + j) * 2 * p.x
                        + (block * 256 + k * 32) * 2 + m * 8 + t;
                    x[j][0] = input[start];
                    x[j][1] = input[start + 1];
                }
                #pragma unroll
                for (uint z = 0; z < 4; ++z) {
                    simdgroup_half8x8 b[2];
                    #pragma unroll
                    for (uint j = 0; j < 2; ++j) {
                        b[j].thread_elements()[0] = x[j][0][z];
                        b[j].thread_elements()[1] = x[j][1][z];
                    }
                    #pragma unroll
                    for (uint r = 0; r < 2; ++r) {
                        const half2 v = tile[k][z][r][lane];
                        simdgroup_half8x8 a;
                        a.thread_elements()[0] = v.x;
                        a.thread_elements()[1] = v.y;
                        #pragma unroll
                        for (uint j = 0; j < 2; ++j)
                            simdgroup_multiply_accumulate(sums[r][j], a, b[j], sums[r][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            #pragma unroll
            for (uint j = 0; j < 2; ++j)
                partial[r][j] += float2(sums[r][j].thread_elements()[0], sums[r][j].thread_elements()[1]);
        }
    }
    const uint row = row_tile * 8 + m;
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint token = (token_tile + j) * 8 + t;
            const uint dst = token * p.y + row + r * 8;
            if (token < p.z) out[dst] = partial[r][j][0];
            if (token + 1 < p.z) out[dst + p.y] = partial[r][j][1];
        }
    }
}
