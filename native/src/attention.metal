#include <metal_stdlib>
using namespace metal;

// Muse Glimmer 1.5 30B has 32 query heads and two key/value heads.
// All heads have dimension 128. Its RoPE rotates adjacent pairs.
namespace glimmer_attn {
constant constexpr uint head_dim = 128;
constant constexpr uint query_heads = 32;
constant constexpr uint kv_heads = 2;
constant constexpr uint kv_width = kv_heads * head_dim;
constant constexpr uint lanes = 32;
constant constexpr uint partitions = 4;
constant constexpr float norm_epsilon = 1e-5f;
constant constexpr float rope_base = 500000.0f;
constant constexpr float attention_scale = 0.08838834764831845f; // 1/sqrt(128)
}

// Grid: (head count, token count). Group: 32 threads, one SIMD group.
// Parameters: head count, token count, starting position, RoPE enabled.
kernel void glimmer_qk_norm(
    device float4 *heads [[buffer(0)]],
    device const float4 *weight [[buffer(1)]],
    constant uint4 &params [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint index = (group.y * params.x + group.x) * glimmer_attn::lanes + lane;
    float4 values = heads[index];
    const float sum = simd_sum(dot(values, values));
    values *= rsqrt(sum / float(glimmer_attn::head_dim) + glimmer_attn::norm_epsilon);
    values *= weight[lane];
    if (params.w != 0) {
        const uint position = params.z + group.y;
        const float first_angle = float(position) * pow(glimmer_attn::rope_base, -float(lane * 4) / 128.0f);
        const float second_angle = float(position) * pow(glimmer_attn::rope_base, -float(lane * 4 + 2) / 128.0f);
        float first_cos, second_cos;
        const float first_sin = sincos(first_angle, first_cos);
        const float second_sin = sincos(second_angle, second_cos);
        values = float4(
            values.x * first_cos - values.y * first_sin,
            values.x * first_sin + values.y * first_cos,
            values.z * second_cos - values.w * second_sin,
            values.z * second_sin + values.w * second_cos
        );
    }
    heads[index] = values;
}

// Grid: one thread per KV scalar. Parameters: token count, starting position.
kernel void glimmer_write_kv(
    device const float *key [[buffer(0)]],
    device const float *value [[buffer(1)]],
    device half *key_cache [[buffer(2)]],
    device half *value_cache [[buffer(3)]],
    constant uint4 &params [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    if (index >= params.x * glimmer_attn::kv_width) {
        return;
    }
    // Retain an extra window so a block write cannot evict its earliest key.
    const uint linear = params.y * glimmer_attn::kv_width + index;
    const uint cache_index = params.z ? linear % (4096 * glimmer_attn::kv_width) : linear;
    key_cache[cache_index] = half(key[index]);
    value_cache[cache_index] = half(value[index]);
}

// Grid: (32 query heads, token count). Group: 128 threads, four SIMD groups.
// Parameters: token count, starting position, window length (0 for full), gate enabled.
kernel void glimmer_attention(
    device const float4 *queries [[buffer(0)]],
    device const half4 *key_cache [[buffer(1)]],
    device const half4 *value_cache [[buffer(2)]],
    device const float4 *gate [[buffer(3)]],
    device float4 *result [[buffer(4)]],
    constant uint4 &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint partition [[simdgroup_index_in_threadgroup]]
) {
    const uint position = params.y + group.y;
    const uint end = position + 1;
    const uint start = params.z > 0 && end > params.z ? end - params.z : 0;
    const uint query_index = (group.y * glimmer_attn::query_heads + group.x) * glimmer_attn::lanes + lane;
    const uint kv_head = group.x / (glimmer_attn::query_heads / glimmer_attn::kv_heads);
    const float4 query = queries[query_index] * glimmer_attn::attention_scale;

    // Each SIMD group streams a disjoint subset of the key range.
    // Track a local maximum so the softmax cannot overflow.
    float maximum = -INFINITY;
    float denominator = 0.0f;
    float4 numerator(0.0f);
    for (uint key = start + partition; key < end; key += glimmer_attn::partitions) {
        const uint slot = params.z ? key % 4096 : key;
        const uint index = (slot * glimmer_attn::kv_heads + kv_head) * glimmer_attn::lanes + lane;
        const float score = simd_sum(dot(query, float4(key_cache[index])));
        const float next_maximum = max(maximum, score);
        const float retain = exp(maximum - next_maximum);
        const float add = exp(score - next_maximum);
        numerator = numerator * retain + float4(value_cache[index]) * add;
        denominator = denominator * retain + add;
        maximum = next_maximum;
    }

    threadgroup float partition_maximum[glimmer_attn::partitions];
    threadgroup float partition_denominator[glimmer_attn::partitions];
    threadgroup float4 partition_numerator[glimmer_attn::partitions][glimmer_attn::lanes];
    if (lane == 0) {
        partition_maximum[partition] = maximum;
        partition_denominator[partition] = denominator;
    }
    partition_numerator[partition][lane] = numerator;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (partition == 0) {
        float joint_maximum = partition_maximum[0];
        for (uint i = 1; i < glimmer_attn::partitions; ++i) {
            joint_maximum = max(joint_maximum, partition_maximum[i]);
        }
        float joint_denominator = 0.0f;
        float4 joint_numerator(0.0f);
        for (uint i = 0; i < glimmer_attn::partitions; ++i) {
            const float scale = exp(partition_maximum[i] - joint_maximum);
            joint_denominator += partition_denominator[i] * scale;
            joint_numerator += partition_numerator[i][lane] * scale;
        }
        float4 output = joint_numerator / joint_denominator;
        if (params.w != 0) {
            output /= 1.0f + exp(-gate[query_index]);
        }
        result[query_index] = output;
    }
}
