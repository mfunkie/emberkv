#include <metal_stdlib>
#include <metal_simdgroup_matrix>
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

inline float4 glimmer_normalize(float4 values, device const float4 *weight,
                                  uint position, bool rope, uint lane) {
    const float sum = simd_sum(dot(values, values));
    values *= rsqrt(sum / float(glimmer_attn::head_dim) + glimmer_attn::norm_epsilon);
    values *= weight[lane];
    if (rope) {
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
    return values;
}

// One SIMD group handles a head. Write normalized keys straight to the cache.
// The last layer needs only K and V when no logits are requested.
kernel void glimmer_qkv(
    device float4 *query [[buffer(0)]],
    device const float4 *key [[buffer(1)]],
    device const float4 *value [[buffer(2)]],
    device const float4 *qw [[buffer(3)]],
    device const float4 *kw [[buffer(4)]],
    device half4 *kc [[buffer(5)]],
    device half4 *vc [[buffer(6)]],
    device const uint *routes [[buffer(7)]],
    constant uint4 &p [[buffer(8)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint pos = p.z + g.y;
    // The low three bits hold this row's offset from its logical position.
    const uint logical = pos - (routes[g.y & 7] & 7);
    if (g.x < p.x) {
        const uint i = (g.y * p.x + g.x) * 32 + lane;
        query[i] = glimmer_normalize(query[i], qw, logical, (p.w & 1) != 0, lane);
    } else {
        const uint offset = (g.x - p.x) * 32 + lane;
        const uint i = g.y * 64 + offset;
        const uint dst = ((p.w & 1) ? pos % 4096 : pos) * 64 + offset;
        kc[dst] = half4(glimmer_normalize(key[i], kw, logical, (p.w & 1) != 0, lane));
        vc[dst] = half4(value[i]);
    }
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
    heads[index] = glimmer_normalize(heads[index], weight, params.z + group.y, params.w != 0, lane);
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

// Dispatch 16 query-head pairs per token, with eight SIMD groups per threadgroup.
kernel void glimmer_attention_pair(
    device const float4 *queries [[buffer(0)]],
    device const half4 *key_cache [[buffer(1)]],
    device const half4 *value_cache [[buffer(2)]],
    device const float4 *gate [[buffer(3)]],
    device float4 *result [[buffer(4)]],
    device const uint *routes [[buffer(5)]],
    constant uint4 &params [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint heads = 2;
    constexpr uint width = 16;
    constexpr uint dimensions = 32 / width;
    constexpr uint parts = 8 * dimensions;
    constexpr float attention_scale = 0.08838834764831845f; // 1/sqrt(128)
    const uint partition = simd * dimensions + lane / width;
    const uint column = lane % width;
    // Bit 0 enables the gate and bit 31 selects
    // packed output. A leaf attends to its ancestors and itself only.
    const uint route = routes[group.y & 7];
    const uint gap = route & 7;
    const uint end = params.y + group.y + 1 - gap;
    const uint start = params.z > 0 && end > params.z ? end - params.z : 0;
    const uint first_head = group.x * heads;
    const uint kv_head = first_head / 16;
    const uint query_base = (group.y * 32 + first_head) * 32;
    float4 query[heads][dimensions];
    float4 numerator[heads][dimensions] = {};
    float anchor[heads];
    float denominator[heads] = {};
    #pragma unroll
    for (uint h = 0; h < heads; h++) {
        #pragma unroll
        for (uint d = 0; d < dimensions; d++) {
            query[h][d] = queries[query_base + h * 32 + d * width + column] * attention_scale;
        }
        anchor[h] = -INFINITY;
    }

    // Both query heads share each key and value vector. Each half of a SIMD
    // group handles a separate key partition.
    const uint steps = (end - start) / parts;
    const bool has_tail = (end - start) % parts != 0;
    #pragma unroll
    for (uint phase = 0; phase < 2; phase++) {
        for (uint step = phase == 0 ? 0 : steps; step < (phase == 0 ? steps : steps + has_tail); step++) {
            const uint key = start + partition + step * parts;
            const bool valid = phase == 0 || key < end;
            const uint safe_key = phase == 0 ? key : min(key, end - 1);
            // The oldest field (the anchor) is always zero. Earlier prompt
            // keys therefore use the ordinary linear cache address too.
            const uint back = min(end - 1 - safe_key, 7u);
            const uint physical = safe_key + ((route >> (3 * back)) & 7);
            const uint slot = params.z ? physical % 4096 : physical;
            const uint index = (slot * 2 + kv_head) * 32 + column;
            float4 k[dimensions], v[dimensions];
            #pragma unroll
            for (uint d = 0; d < dimensions; d++) {
                k[d] = float4(key_cache[index + d * width]);
                v[d] = float4(value_cache[index + d * width]);
            }
            #pragma unroll
            for (uint h = 0; h < heads; h++) {
                float score = 0;
                #pragma unroll
                for (uint d = 0; d < dimensions; d++) {
                    score += dot(query[h][d], k[d]);
                }
                #pragma unroll
                for (uint offset = width / 2; offset > 0; offset /= 2) {
                    score += simd_shuffle_xor(score, offset);
                }
                // The smaller term in each update needs the exponential.
                const float difference = anchor[h] - score;
                const float decay = fast::exp(-abs(difference));
                const bool raise = valid && difference < 0.0f;
                const float retain = raise ? decay : 1.0f;
                const float add = valid ? (raise ? 1.0f : decay) : 0.0f;
                denominator[h] = fma(denominator[h], retain, add);
                #pragma unroll
                for (uint d = 0; d < dimensions; d++) {
                    numerator[h][d] = fma(v[d], float4(add), numerator[h][d] * retain);
                }
                anchor[h] = raise ? score : anchor[h];
            }
        }
    }

    threadgroup float anchors[heads][parts];
    threadgroup float denominators[heads][parts];
    threadgroup float4 numerators[heads][parts][32];
    #pragma unroll
    for (uint h = 0; h < heads; h++) {
        if (column == 0) {
            anchors[h][partition] = anchor[h];
            denominators[h][partition] = denominator[h];
        }
        #pragma unroll
        for (uint d = 0; d < dimensions; d++) {
            numerators[h][partition][d * width + column] = numerator[h][d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One SIMD group per query head combines its partition states.
    if (simd < heads) {
        const uint h = simd;
        const float partial_anchor = lane < parts ? anchors[h][lane] : -INFINITY;
        const float maximum = simd_max(partial_anchor);
        const float scale = fast::exp(partial_anchor - maximum);
        const float partial_total = lane < parts ? denominators[h][lane] * scale : 0.0f;
        const float total = simd_sum(partial_total);
        float4 output(0);
        #pragma unroll
        for (uint p = 0; p < parts; p++) {
            output = fma(numerators[h][p][lane], float4(simd_shuffle(scale, p)), output);
        }
        const uint index = query_base + h * 32 + lane;
        output /= total;
        if ((params.w & 1) != 0) {
            output /= 1.0f + exp(-gate[index]);
        }
        if ((params.w >> 31) != 0) {
            // Adjacent lanes hold four consecutive values each. The next
            // projection consumes columns 0,1,4,5 and 2,3,6,7 as half4s.
            const float4 other = simd_shuffle_xor(output, 1);
            const half4 packed = half4((lane & 1) ? float4(other.zw, output.zw) : float4(output.xy, other.xy));
            const uint dst = (group.y / 8) * 8192 + ((first_head + h) * 32 + lane) * 8 + group.y % 8;
            reinterpret_cast<device half4 *>(result)[dst] = packed;
        } else {
            result[index] = output;
        }
    }
}

// Share each KV tile across all 16 query heads in one group.
// Grid: (2 KV heads, token count). Group: 128 threads, four SIMD groups.
// Bindings and parameters match glimmer_attention.
kernel void glimmer_attention_prefill(
    device const float *queries [[buffer(0)]],
    device const half *key_cache [[buffer(1)]],
    device const half *value_cache [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    device float *result [[buffer(4)]],
    constant uint4 &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    const uint end = params.y + group.y + 1;
    const uint start = params.z > 0 && end > params.z ? end - params.z : 0;
    const uint query_base = (group.y * 32 + group.x * 16) * 128;
    const uint kv_offset = group.x * 128;
    const uint head_base = simd / 2 * 8;
    const uint key_base = simd % 2 * 16;
    const uint dim_base = simd % 2 * 64;

    threadgroup half query_tile[16][128];
    threadgroup half k_tile[32][128];
    threadgroup half v_tile[32][128];
    threadgroup float scores[16][32];
    threadgroup half probabilities[16][32];
    threadgroup float output_tile[16][128];
    threadgroup float maximum[16];
    threadgroup float denominator[16];
    threadgroup float retention[16];

    for (uint i = tid; i < 16 * 128; i += 128) {
        query_tile[i / 128][i % 128] = half(queries[query_base + i] * glimmer_attn::attention_scale);
    }
    if (tid < 16) {
        maximum[tid] = -INFINITY;
        denominator[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float accumulators[16] = {};
    for (uint first_key = start; first_key < end; first_key += 32) {
        const uint key_count = min(end - first_key, 32u);
        // Copy complete vectors, including the partial tile at a window boundary.
        for (uint i = tid; i < 32 * 16; i += 128) {
            const uint key = first_key + i / 16;
            const uint slot = params.z ? key % 4096 : key;
            const uint column = i % 16 * 8;
            const uint index = slot * 256 + kv_offset + column;
            if (i / 16 < key_count) {
                *reinterpret_cast<threadgroup half4 *>(&k_tile[i / 16][column]) =
                    *reinterpret_cast<device const half4 *>(key_cache + index);
                *reinterpret_cast<threadgroup half4 *>(&k_tile[i / 16][column + 4]) =
                    *reinterpret_cast<device const half4 *>(key_cache + index + 4);
                *reinterpret_cast<threadgroup half4 *>(&v_tile[i / 16][column]) =
                    *reinterpret_cast<device const half4 *>(value_cache + index);
                *reinterpret_cast<threadgroup half4 *>(&v_tile[i / 16][column + 4]) =
                    *reinterpret_cast<device const half4 *>(value_cache + index + 4);
            } else {
                *reinterpret_cast<threadgroup half4 *>(&k_tile[i / 16][column]) = half4(0);
                *reinterpret_cast<threadgroup half4 *>(&k_tile[i / 16][column + 4]) = half4(0);
                *reinterpret_cast<threadgroup half4 *>(&v_tile[i / 16][column]) = half4(0);
                *reinterpret_cast<threadgroup half4 *>(&v_tile[i / 16][column + 4]) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 qk0 = make_filled_simdgroup_matrix<float, 8, 8>(0);
        simdgroup_float8x8 qk1 = make_filled_simdgroup_matrix<float, 8, 8>(0);
        #pragma unroll
        for (uint d = 0; d < 128; d += 8) {
            simdgroup_half8x8 q, k0, k1;
            simdgroup_load(q, &query_tile[head_base][d], 128);
            simdgroup_load(k0, &k_tile[key_base][d], 128, ulong2(0), true);
            simdgroup_load(k1, &k_tile[key_base + 8][d], 128, ulong2(0), true);
            simdgroup_multiply_accumulate(qk0, q, k0, qk0);
            simdgroup_multiply_accumulate(qk1, q, k1, qk1);
        }
        simdgroup_store(qk0, &scores[head_base][key_base], 32);
        simdgroup_store(qk1, &scores[head_base][key_base + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint head = simd * 4 + r;
            const float score = lane < key_count ? scores[head][lane] : -INFINITY;
            const float next_maximum = max(maximum[head], simd_max(score));
            const float keep = exp(maximum[head] - next_maximum);
            const float probability = exp(score - next_maximum);
            probabilities[head][lane] = half(probability);
            const float total = simd_sum(probability);
            if (lane == 0) {
                maximum[head] = next_maximum;
                denominator[head] = denominator[head] * keep + total;
                retention[head] = keep;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Multiply each probability row by the shared value matrix.
        simdgroup_float8x8 pv[8];
        #pragma unroll
        for (uint d = 0; d < 8; ++d) {
            pv[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
        }
        #pragma unroll
        for (uint key = 0; key < 32; key += 8) {
            simdgroup_half8x8 p;
            simdgroup_load(p, &probabilities[head_base][key], 32);
            #pragma unroll
            for (uint d = 0; d < 8; ++d) {
                simdgroup_half8x8 v;
                simdgroup_load(v, &v_tile[key][dim_base + d * 8], 128);
                simdgroup_multiply_accumulate(pv[d], p, v, pv[d]);
            }
        }
        #pragma unroll
        for (uint d = 0; d < 8; ++d) {
            simdgroup_store(pv[d], &output_tile[head_base][dim_base + d * 8], 128);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint head = 0; head < 16; ++head) {
            accumulators[head] = fma(accumulators[head], retention[head], output_tile[head][tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint head = 0; head < 16; ++head) {
        const uint index = query_base + head * 128 + tid;
        float value = accumulators[head] / denominator[head];
        if (params.w != 0) {
            value /= 1.0f + exp(-gate[index]);
        }
        result[index] = value;
    }
}
