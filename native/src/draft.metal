#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// DFlash2 uses split-half RoPE. Each lane rotates two pairs.
inline void draft_normalize_rotate(
    thread float2 &low,
    thread float2 &high,
    const device float2 *weight,
    uint position,
    uint lane
) {
    const float sum = simd_sum(dot(low, low) + dot(high, high));
    const float scale = rsqrt(sum / 128.0f + 1e-5f);
    low = (low * scale) * weight[lane];
    high = (high * scale) * weight[lane + 32];
    const float2 exponents = -float2(lane * 2, lane * 2 + 1) / 64.0f;
    const float2 angle = float(position) * pow(float2(500000.0f), exponents);
    float2 cosine;
    const float2 sine = sincos(angle, cosine);
    const float2 rotated_low = low * cosine - high * sine;
    high = low * sine + high * cosine;
    low = rotated_low;
}

// Each group handles one query or key/value head. Injection has no queries.
kernel void draft_cache_attention(
    device float2 *query [[buffer(0)]],
    device const float2 *query_weight [[buffer(1)]],
    device const float2 *key [[buffer(2)]],
    device const float2 *key_weight [[buffer(3)]],
    device const float2 *value [[buffer(4)]],
    device half2 *key_cache [[buffer(5)]],
    device half2 *value_cache [[buffer(6)]],
    device const uint *routes [[buffer(7)]],
    constant uint4 &params [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint position = params.z + group.y;
    // Injected leaves use their logical position before any ring copy.
    const uint logical = position - (params.x == 0 ? (routes[group.y & 7] & 7) : 0);
    if (group.x < params.x) {
        const uint index = (group.y * params.x + group.x) * 64 + lane;
        float2 low = query[index];
        float2 high = query[index + 32];
        draft_normalize_rotate(low, high, query_weight, position, lane);
        query[index] = low;
        query[index + 32] = high;
    } else {
        const uint head = group.x - params.x;
        const uint index = (group.y * 8 + head) * 64 + lane;
        const uint target = ((position % 4096) * 8 + head) * 64 + lane;
        float2 low = key[index];
        float2 high = key[index + 32];
        draft_normalize_rotate(low, high, key_weight, logical, lane);
        key_cache[target] = half2(low);
        key_cache[target + 32] = half2(high);
        value_cache[target] = half2(value[index]);
        value_cache[target + 32] = half2(value[index + 32]);
    }
}

kernel void draft_attention(
    device const float4 *queries [[buffer(0)]],
    device const half4 *key_cache [[buffer(1)]],
    device const half4 *value_cache [[buffer(2)]],
    device float4 *result [[buffer(3)]],
    constant uint4 &params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint partition [[simdgroup_index_in_threadgroup]]
) {
    const uint position = params.y + group.y;
    const uint end = params.y + params.x;
    const uint start = position + 1 > 2048 ? position + 1 - 2048 : 0;
    const uint query_index = (group.y * 32 + group.x) * 32 + lane;
    const uint kv_head = group.x / 4;
    const float4 query = queries[query_index] * 0.08838834764831845f;

    float maximum = -INFINITY;
    float denominator = 0.0f;
    float4 numerator(0.0f);
    // The noise block is noncausal. Future positions are valid only within this block.
    for (uint key = start + partition; key < end; key += 4) {
        const uint index = ((key % 4096) * 8 + kv_head) * 32 + lane;
        const float score = simd_sum(dot(query, float4(key_cache[index])));
        const float next_maximum = max(maximum, score);
        const float retain = exp(maximum - next_maximum);
        const float add = exp(score - next_maximum);
        numerator = numerator * retain + float4(value_cache[index]) * add;
        denominator = denominator * retain + add;
        maximum = next_maximum;
    }

    threadgroup float maxima[4];
    threadgroup float denominators[4];
    threadgroup float4 numerators[4][32];
    if (lane == 0) {
        maxima[partition] = maximum;
        denominators[partition] = denominator;
    }
    numerators[partition][lane] = numerator;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (partition == 0) {
        const float joint_maximum = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
        float joint_denominator = 0.0f;
        float4 joint_numerator(0.0f);
        for (uint i = 0; i < 4; ++i) {
            const float scale = exp(maxima[i] - joint_maximum);
            joint_denominator += denominators[i] * scale;
            joint_numerator += numerators[i][lane] * scale;
        }
        result[query_index] = joint_numerator / joint_denominator;
    }
}

// Two query heads share each key and value load. The arithmetic matches
// draft_attention exactly. Grid: (16 head pairs, rows). Group: 128 threads.
inline void draft_attention_update(
    float score,
    float4 value,
    thread float &maximum,
    thread float &denominator,
    thread float4 &numerator
) {
    const float next_maximum = max(maximum, score);
    const float retain = exp(maximum - next_maximum);
    const float add = exp(score - next_maximum);
    numerator = numerator * retain + value * add;
    denominator = denominator * retain + add;
    maximum = next_maximum;
}

kernel void draft_attention_pair(
    device const float4 *queries [[buffer(0)]],
    device const half4 *key_cache [[buffer(1)]],
    device const half4 *value_cache [[buffer(2)]],
    device float4 *result [[buffer(3)]],
    constant uint4 &params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint partition [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float maxima[2][4];
    threadgroup float denominators[2][4];
    threadgroup float4 numerators[2][4][32];
    const uint position = params.y + group.y;
    const uint end = params.y + params.x;
    const uint start = position + 1 > 2048 ? position + 1 - 2048 : 0;
    const uint query_index = (group.y * 32 + group.x * 2) * 32 + lane;
    const uint kv_head = group.x / 2;
    const float4 query0 = queries[query_index] * 0.08838834764831845f;
    const float4 query1 = queries[query_index + 32] * 0.08838834764831845f;

    float maximum0 = -INFINITY;
    float maximum1 = -INFINITY;
    float denominator0 = 0.0f;
    float denominator1 = 0.0f;
    float4 numerator0(0.0f);
    float4 numerator1(0.0f);
    for (uint key = start + partition; key < end; key += 4) {
        const uint index = ((key % 4096) * 8 + kv_head) * 32 + lane;
        const float4 cached_key = float4(key_cache[index]);
        const float4 cached_value = float4(value_cache[index]);
        const float score0 = simd_sum(dot(query0, cached_key));
        const float score1 = simd_sum(dot(query1, cached_key));
        draft_attention_update(score0, cached_value, maximum0, denominator0, numerator0);
        draft_attention_update(score1, cached_value, maximum1, denominator1, numerator1);
    }

    if (lane == 0) {
        maxima[0][partition] = maximum0;
        maxima[1][partition] = maximum1;
        denominators[0][partition] = denominator0;
        denominators[1][partition] = denominator1;
    }
    numerators[0][partition][lane] = numerator0;
    numerators[1][partition][lane] = numerator1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The first two SIMD groups merge the four partitions for one head each.
    if (partition < 2) {
        const uint head = partition;
        const float joint_maximum = max(max(maxima[head][0], maxima[head][1]),
                                        max(maxima[head][2], maxima[head][3]));
        float joint_denominator = 0.0f;
        float4 joint_numerator(0.0f);
        for (uint i = 0; i < 4; ++i) {
            const float scale = exp(maxima[head][i] - joint_maximum);
            joint_denominator += denominators[head][i] * scale;
            joint_numerator += numerators[head][i][lane] * scale;
        }
        result[query_index + head * 32] = joint_numerator / joint_denominator;
    }
}

// params.x selects the input-side or output-side coefficients.
// Each filter has two taps. Position zero has no preceding row.
kernel void draft_conv(
    device const float *source [[buffer(0)]],
    device const float *dynamic [[buffer(1)]],
    device const float *base [[buffer(2)]],
    device float *target [[buffer(3)]],
    constant uint4 &params [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    const uint channel = index % 6656;
    const uint row = index / 6656;
    const uint base_index = (params.x * 2) * 6656 + channel;
    const uint dynamic_index = row * 1664 + (params.x * 2) * 416 + channel / 16;
    const float current = base[base_index] + dynamic[dynamic_index];
    float value = current * source[index];
    if (row > 0) {
        const float previous = base[base_index + 6656] + dynamic[dynamic_index + 416];
        value = fma(previous, source[index - 6656], value);
    }
    if (params.x == 0) {
        target[index] = value;
    } else {
        target[index] = fma(1.0f, value, target[index]);
    }
}

// 32 output rows by 16 token rows. A SIMD group owns one 16x8 tile.
kernel void draft_bf16_mm(
    device const ushort *weights [[buffer(0)]],
    device const float *source [[buffer(1)]],
    device float *target [[buffer(2)]],
    constant uint4 &params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row0 = group.x * 32;
    const uint token0 = group.y * 16;
    const uint sg = tid / 32;
    const uint row = (sg % 2) * 16;
    const uint token = (sg / 2) * 8;
    const uint load_row = row0 + tid / 4;
    const uint load_token = token0 + tid / 8;
    const uint col_w = (tid % 4) * 16;
    const uint col_x = (tid % 8) * 8;
    threadgroup half w[32][64];
    threadgroup half x[16][64];
    threadgroup float y[16][32];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0);

    for (uint k = 0; k < params.x; k += 64) {
        #pragma unroll
        for (uint c = 0; c < 16; ++c) {
            const ushort bits = weights[load_row * params.x + k + col_w + c];
            w[tid / 4][col_w + c] = half(as_type<float>(uint(bits) << 16));
        }
        #pragma unroll
        for (uint c = 0; c < 8; ++c) {
            x[tid / 8][col_x + c] = load_token < params.z
                ? half(source[load_token * params.x + k + col_x + c])
                : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint c = 0; c < 64; c += 8) {
            simdgroup_half8x8 a, b0, b1;
            simdgroup_load(a, &x[token][c], 64);
            simdgroup_load(b0, &w[row][c], 64, ulong2(0), true);
            simdgroup_load(b1, &w[row + 8][c], 64, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, &y[token][row], 32);
    simdgroup_store(acc1, &y[token][row + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * 32; i += 128) {
        const uint out_token = token0 + i / 32;
        const uint out_row = row0 + i % 32;
        if (out_token < params.z) {
            target[out_token * params.y + out_row] = y[i / 32][i % 32];
        }
    }
}
