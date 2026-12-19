#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// GGUF Q4_K blocks describe 256 weights in 144 bytes. The eight 32-weight
// groups each have a six-bit scale and minimum, and a four-bit weight index.
inline float2 q4k_scale(device const uchar *block, uint group) {
    device const uchar *table = block + 4;
    uint scale, minimum;
    if (group < 4) {
        scale = table[group] & 63;
        minimum = table[group + 4] & 63;
    } else {
        scale = (table[group + 4] & 15) | ((table[group - 4] >> 6) << 4);
        minimum = (table[group + 4] >> 4) | ((table[group] >> 6) << 4);
    }
    const float2 base = float2(*reinterpret_cast<device const half2 *>(block));
    return base * float2(scale, -float(minimum));
}

kernel void q4k_embed(device const uchar *weights [[buffer(0)]],
                      device const uint *tokens [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      constant uint4 &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    const uint column = group.x * 256 + lane;
    if (column >= p.x || group.y >= p.z || tokens[group.y] >= p.y) return;
    device const uchar *block = weights + (size_t(tokens[group.y]) * (p.x / 256) + group.x) * 144;
    uint row = lane / 32;
    float2 scale = q4k_scale(block, row);
    uint packed = block[16 + (row / 2) * 32 + lane % 32];
    uint index = (packed >> ((row % 2) * 4)) & 15;
    out[group.y * p.x + column] = fma(scale.x, float(index), scale.y);
}

// Each lane processes one four-byte slice of a packed block.
kernel void q4k_mv(device const uchar *weights [[buffer(0)]],
                   device const float *input [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   constant uint4 &p [[buffer(3)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint simd [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x * 4 + simd;
    if (row >= p.y || group.y >= p.z) return;
    const uint blocks = p.x / 256;
    const uint pair = lane / 8;
    const uint step = lane % 8 * 4;
    const uint4 shifts = uint4(0, 8, 16, 24);
    const float4 ones = float4(1, 1, 1, 1);
    device const uchar *block = weights + (size_t(row) * blocks) * 144;
    device const float *x = input + group.y * p.x + pair * 64 + step;
    float acc0 = 0;
    float acc1 = 0;
    for (uint b = 0; b < blocks; b++, block += 144, x += 256) {
        const uint packed = *reinterpret_cast<device const uint *>(block + 16 + lane * 4);
        const uint4 bytes = uint4(packed) >> shifts;
        const float2 lo = q4k_scale(block, pair * 2);
        const float2 hi = q4k_scale(block, pair * 2 + 1);
        const float4 xl = *reinterpret_cast<device const float4 *>(x);
        const float4 xh = *reinterpret_cast<device const float4 *>(x + 32);
        acc0 += fma(lo.x, dot(float4(bytes & 15), xl), lo.y * dot(xl, ones));
        acc1 += fma(hi.x, dot(float4((bytes >> 4) & 15), xh), hi.y * dot(xh, ones));
    }
    float value = simd_sum(acc0 + acc1);
    if (lane == 0) out[group.y * p.y + row] = value;
}

// Two sets of 16 lanes per SIMD group compute separate output elements.
kernel void q4k_mv_h16(device const uchar *weights [[buffer(0)]],
                   device const float *input [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   constant uint4 &p [[buffer(3)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint simd [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x * 8 + simd * 2 + lane / 16;
    if (row >= p.y || group.y >= p.z) return;
    const uint blocks = p.x / 256;
    const uint pair = lane % 16 / 4;
    const uint step = lane % 4 * 8;
    const uint4 shifts = uint4(0, 8, 16, 24);
    const float4 ones = float4(1, 1, 1, 1);
    device const uchar *block = weights + (size_t(row) * blocks) * 144;
    device const float *x = input + group.y * p.x + pair * 64 + step;
    float acc0 = 0;
    float acc1 = 0;
    for (uint b = 0; b < blocks; b++, block += 144, x += 256) {
        const uint2 packed = *reinterpret_cast<device const uint2 *>(block + 16 + pair * 32 + step);
        const float2 lo = q4k_scale(block, pair * 2);
        const float2 hi = q4k_scale(block, pair * 2 + 1);
        for (uint j = 0; j < 2; j++) {
            const uint4 bytes = uint4(packed[j]) >> shifts;
            const float4 xl = *reinterpret_cast<device const float4 *>(x + j * 4);
            const float4 xh = *reinterpret_cast<device const float4 *>(x + 32 + j * 4);
            acc0 += fma(lo.x, dot(float4(bytes & 15), xl), lo.y * dot(xl, ones));
            acc1 += fma(hi.x, dot(float4((bytes >> 4) & 15), xh), hi.y * dot(xh, ones));
        }
    }
    float value = acc0 + acc1;
    for (uint offset = 8; offset > 0; offset >>= 1) value += simd_shuffle_xor(value, offset);
    if (lane % 16 == 0) out[group.y * p.y + row] = value;
}


// One group computes a 32-output tile. The token tile controls how much
// quantized weight data the group reuses in the SIMD matrix operations.
template<uint Tokens>
inline void q4k_tiled_project(device const uchar *weights,
                              device const float *input,
                              device float *out,
                              constant uint4 &p,
                              uint2 group, uint thread_id,
                              threadgroup half *weight_tile,
                              threadgroup half *input_tile,
                              threadgroup float *result_tile) {
    constexpr uint Outputs = 32;
    constexpr uint TileK = 64;
    constexpr uint GroupThreads = 128;
    constexpr uint RowGroups = Tokens == 8 ? 4 : 2;
    constexpr uint MatRows = Outputs / RowGroups / 8;
    constexpr uint MatTokens = Tokens / (4 / RowGroups) / 8;
    const uint row0 = group.x * Outputs;
    const uint token0 = group.y * Tokens;
    const uint simd = thread_id / 32;
    const uint local_row = thread_id / 4;
    const uint local_column = thread_id % 4 * 8;
    const uint load_row = row0 + local_row;
    const uint load_column = thread_id % 8 * 8;
    const uint row = (simd % RowGroups) * (MatRows * 8);
    const uint token = (simd / RowGroups) * (MatTokens * 8);
    const uint blocks = p.x / 256;
    device const uchar *weight_row = weights + size_t(load_row) * blocks * 144;

    simdgroup_float8x8 sums[MatTokens][MatRows];
    for (uint t = 0; t < MatTokens; ++t) {
        for (uint r = 0; r < MatRows; ++r) sums[t][r] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }

    for (uint k = 0; k < p.x; k += TileK) {
        threadgroup half *w = weight_tile + local_row * TileK + local_column;
        if (load_row < p.y) {
            const uint pair = (k / TileK) % 4;
            device const uchar *block = weight_row + (k / 256) * 144;
            const float2 lo = q4k_scale(block, pair * 2);
            const float2 hi = q4k_scale(block, pair * 2 + 1);
            device const uchar *packed = block + 16 + pair * 32 + local_column;
            const uint2 bytes = *reinterpret_cast<device const uint2 *>(packed);
            #pragma unroll
            for (uint i = 0; i < 8; i++) {
                const uint packed_pair = (bytes[i / 4] >> ((i % 4) * 8)) & 255;
                w[i] = half(fma(lo.x, float(packed_pair & 15), lo.y));
                w[i + 32] = half(fma(hi.x, float(packed_pair >> 4), hi.y));
            }
        } else {
            for (uint i = 0; i < 8; ++i) {
                w[i] = 0;
                w[i + 32] = 0;
            }
        }
        for (uint local_token = thread_id / 8; local_token < Tokens; local_token += GroupThreads / 8) {
            threadgroup half *x = input_tile + local_token * TileK + load_column;
            uint load_token = token0 + local_token;
            if (load_token < p.z) {
                device const float4 *source = reinterpret_cast<device const float4 *>(input + size_t(load_token) * p.x + k + load_column);
                *reinterpret_cast<threadgroup half4 *>(x) = half4(source[0]);
                *reinterpret_cast<threadgroup half4 *>(x + 4) = half4(source[1]);
            } else {
                for (uint i = 0; i < 8; ++i) x[i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint col = 0; col < TileK; col += 8) {
            simdgroup_half8x8 x[MatTokens], w[MatRows];
            #pragma unroll
            for (uint t = 0; t < MatTokens; ++t) simdgroup_load(x[t], input_tile + (token + t * 8) * TileK + col, TileK);
            #pragma unroll
            for (uint r = 0; r < MatRows; ++r) simdgroup_load(w[r], weight_tile + (row + r * 8) * TileK + col, TileK, ulong2(0), true);
            #pragma unroll
            for (uint t = 0; t < MatTokens; ++t) {
                #pragma unroll
                for (uint r = 0; r < MatRows; ++r) simdgroup_multiply_accumulate(sums[t][r], x[t], w[r], sums[t][r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 + Outputs <= p.y && token0 + Tokens <= p.z) {
        device float *dest = out + size_t(token0 + token) * p.y + row0 + row;
        for (uint t = 0; t < MatTokens; ++t) {
            for (uint r = 0; r < MatRows; ++r) simdgroup_store(sums[t][r], dest + t * 8 * p.y + r * 8, p.y);
        }
        return;
    }
    for (uint t = 0; t < MatTokens; ++t) {
        for (uint r = 0; r < MatRows; ++r) simdgroup_store(sums[t][r], result_tile + (token + t * 8) * Outputs + row + r * 8, Outputs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_id; i < Tokens * Outputs; i += GroupThreads) {
        const uint n = token0 + i / Outputs;
        const uint m = row0 + i % Outputs;
        if (n < p.z && m < p.y) out[size_t(n) * p.y + m] = result_tile[i];
    }
}

#define Q4K_DEFINE_MM(NAME, TOKENS) \
kernel void NAME(device const uchar *weights [[buffer(0)]], \
                 device const float *input [[buffer(1)]], \
                 device float *out [[buffer(2)]], \
                 constant uint4 &p [[buffer(3)]], \
                 uint2 group [[threadgroup_position_in_grid]], \
                 uint thread_id [[thread_index_in_threadgroup]]) { \
    threadgroup half weight_tile[32 * 64]; \
    threadgroup half input_tile[TOKENS * 64]; \
    threadgroup float result_tile[TOKENS * 32]; \
    q4k_tiled_project<TOKENS>(weights, input, out, p, group, thread_id, weight_tile, input_tile, result_tile); \
}

Q4K_DEFINE_MM(q4k_mm_32x8, 8)
Q4K_DEFINE_MM(q4k_mm, 16)
Q4K_DEFINE_MM(q4k_mm_32x32, 32)
