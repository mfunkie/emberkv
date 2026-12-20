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

// Each SIMD group owns Rows x Tokens fragments of 8 x 8. Narrow batches
// partition K across Splits groups and reduce the partial sums in FP32.
// All projection widths in the target and draft models are multiples of 32.
template<uint Rows, uint Tokens, uint Splits>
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
        uint4 header[Rows];
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            device const uchar *w = weights + (row + 8*r) * stride + block * 144;
            header[r] = *reinterpret_cast<device const uint4 *>(w);
        }
        #pragma unroll
        for (uint pair = 0; pair < 4; ++pair) {
            uint2 codes[Rows];
            #pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                device const uchar *w = weights + (row + 8*r) * stride + block * 144;
                codes[r] = *reinterpret_cast<device const uint2 *>(w + 16 + pair * 32 + t * 4);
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
                    // First four scale/min pairs occupy six low bits each.
                    // The last four combine their high bits with a nibble.
                    const uint shift = ((pair % 2) * 2 + h) * 8;
                    const uint2 hi = header[r].yz >> shift;
                    const uint lo = header[r].w >> shift;
                    const uint2 sm = pair < 2 ? hi & 63
                        : ((uint2(lo, lo >> 4) & 15) | ((hi >> 2) & 48));
                    scales[r] = as_type<half2>(header[r].x) * half2(sm.x, -half(sm.y));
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

#define Q4K_PROJECT(NAME, ROWS, TOKENS, SPLITS) \
kernel void NAME(device const uchar *weights [[buffer(0)]], \
                 device const half4 *input [[buffer(1)]], \
                 device float *out [[buffer(2)]], \
                 constant uint4 &p [[buffer(3)]], \
                 uint2 group [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float2 partials[SPLITS == 1 ? 1 : ROWS * TOKENS * SPLITS * 32]; \
    project_q4k<ROWS, TOKENS, SPLITS>(weights, input, out, p, group, lane, sg, partials); \
}

Q4K_PROJECT(q4k_verify, 2, 1, 8)
Q4K_PROJECT(q4k_short, 2, 2, 8)
Q4K_PROJECT(q4k_prefill, 4, 2, 1)
