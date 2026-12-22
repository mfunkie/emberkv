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

// Attention in tiles. Eight queries of one head meet eight keys at a time as
// 8 x 8 matrix products. Two SIMD groups split the 128 dimensions of a head.
// The smaller state per thread keeps more groups resident than a whole head.
//
// A row's result must not depend on where a draft tree places that row. Stage
// one covers whole 16-key steps at absolute positions and stops at least
// eight keys before the row's end, so it never sees the tile itself. Masked
// keys add exact zeros. Stage two merges the shares and then visits the
// remaining 8 to 23 keys of each row in logical order.
//
// Matrix element layout (as in project.metal): a lane holds row m and the
// two adjacent columns t and t + 1.
struct AttentionShare {
    float2 numerator[16];
    float anchor;
    float denominator;
};

struct AttentionTiles {
    uint tokens;
    uint position;
    uint window; // 0 for global
    uint shares; // per token tile
    uint segment; // steps per share segment, assigned round robin
};

constant constexpr float attention_empty = -1e30f;
constant constexpr float attention_tile_scale = 0.08838834764831845f; // 1/sqrt(128)

inline uint attention_row_start(uint end, uint window) {
    return window > 0 && end > window ? end - window : 0;
}

// First key that stage two handles for a row.
inline uint attention_tail(uint end) {
    return end < 8 ? 0 : (end - 8) / 16 * 16;
}

// Combine a value from the four lanes that hold the same matrix row.
inline float matrix_row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}

inline float matrix_row_sum(float x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}

// Grid: (32 heads x shares, token tiles). Group: 64 threads.
kernel void glimmer_attention_tile(
    device const float *queries [[buffer(0)]],
    device const half *key_cache [[buffer(1)]],
    device const half *value_cache [[buffer(2)]],
    device AttentionShare *shares [[buffer(3)]],
    device const uint *routes [[buffer(4)]],
    constant AttentionTiles &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint side [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint chunks = 2; // 8-key chunks per step and barrier
    constexpr uint blocks = 8; // 8-column blocks per half head
    const uint m = (lane / 16) * 4 + ((lane / 2) & 3);
    const uint t = ((lane / 8) & 1) * 4 + (lane & 1) * 2;
    const uint head = group.x % 32;
    const uint kv_head = head / 16;
    const uint share = group.x / 32;
    const uint base = params.position + group.y * 8;
    const uint row_end = base + m - (routes[m] & 7) + 1;
    const uint row_start = attention_row_start(row_end, params.window);
    const uint row_tail = attention_tail(row_end);

    simdgroup_half8x8 query[blocks];
    simdgroup_float8x8 numerator[blocks];
    const uint row = min(group.y * 8 + m, params.tokens - 1);
    device const float2 *q = reinterpret_cast<device const float2 *>(queries + (row * 32 + head) * 128 + side * 64);
    #pragma unroll
    for (uint d = 0; d < blocks; ++d) {
        const half2 x = half2(q[d * 4 + t / 2] * attention_tile_scale);
        query[d].thread_elements()[0] = x.x;
        query[d].thread_elements()[1] = x.y;
        numerator[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    float anchor = attention_empty;
    float denominator = 0;

    // The two halves of a head exchange partial scores. Alternate between two
    // buffers, so one barrier publishes this step and protects the last one.
    threadgroup float2 partial[2][2][chunks][32];
    uint slot = 0;
    const uint begin = attention_row_start(base + 1, params.window) / 16;
    const uint end = base / 16; // the tail of the deepest possible row
    const uint round = params.segment * params.shares;
    for (uint origin = begin / round * round + share * params.segment; origin < end; origin += round) {
        for (uint step = max(origin, begin); step < min(origin + params.segment, end); ++step) {
            const uint first = step * 16;
            half2 values[chunks][blocks];
            float2 score[chunks];
            #pragma unroll
            for (uint c = 0; c < chunks; ++c) {
                const uint chunk = params.window ? (first + c * 8) % 4096 : first + c * 8;
                device const half *k = key_cache + ((chunk + t) * 2 + kv_head) * 128 + side * 64 + m;
                device const half4 *v = reinterpret_cast<device const half4 *>(
                    value_cache + ((chunk + m) * 2 + kv_head) * 128 + side * 64) + t / 4;

                // Issue the value loads before the key products. The products
                // then hide the latency. Adjacent lanes split pairs of
                // 8-column blocks into full half4 loads and swap the halves
                // they do not own.
                #pragma unroll
                for (uint d = 0; d < blocks; d += 2) {
                    const half4 mine = v[(d + (lane & 1)) * 2];
                    const half4 other = simd_shuffle_xor(mine, 1);
                    values[c][d] = (lane & 1) ? other.zw : mine.xy;
                    values[c][d + 1] = (lane & 1) ? mine.zw : other.xy;
                }
                simdgroup_float8x8 product = make_filled_simdgroup_matrix<float, 8, 8>(0);
                #pragma unroll
                for (uint d = 0; d < blocks; ++d) {
                    simdgroup_half8x8 columns;
                    columns.thread_elements()[0] = k[d * 8];
                    columns.thread_elements()[1] = k[d * 8 + 256];
                    simdgroup_multiply_accumulate(product, query[d], columns, product);
                }
                score[c] = float2(product.thread_elements()[0], product.thread_elements()[1]);
                partial[slot][side][c][lane] = score[c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float peak = -INFINITY;
            #pragma unroll
            for (uint c = 0; c < chunks; ++c) {
                // Add the halves in a fixed order. Both sides need equal bits.
                score[c] = partial[slot][0][c][lane] + partial[slot][1][c][lane];
                const uint2 keys = first + c * 8 + uint2(t, t + 1);
                score[c] = select(float2(-INFINITY), score[c], keys >= row_start && keys < row_tail);
                peak = max(peak, max(score[c].x, score[c].y));
            }
            slot ^= 1;
            peak = matrix_row_max(peak);
            if (simd_any(peak > anchor)) {
                const float retain = peak > anchor ? fast::exp(anchor - peak) : 1.0f;
                denominator *= retain;
                #pragma unroll
                for (uint d = 0; d < blocks; ++d) {
                    numerator[d].thread_elements()[0] *= retain;
                    numerator[d].thread_elements()[1] *= retain;
                }
                anchor = max(anchor, peak);
            }
            #pragma unroll
            for (uint c = 0; c < chunks; ++c) {
                const float2 mass = fast::exp(score[c] - anchor);
                denominator += mass.x + mass.y;
                simdgroup_float8x8 weight;
                weight.thread_elements()[0] = mass.x;
                weight.thread_elements()[1] = mass.y;
                #pragma unroll
                for (uint d = 0; d < blocks; ++d) {
                    simdgroup_half8x8 value;
                    value.thread_elements()[0] = values[c][d].x;
                    value.thread_elements()[1] = values[c][d].y;
                    simdgroup_multiply_accumulate(numerator[d], weight, value, numerator[d]);
                }
            }
        }
    }

    device AttentionShare &out = shares[((group.y * params.shares + share) * 32 + head) * 32 + lane];
    #pragma unroll
    for (uint d = 0; d < blocks; ++d)
        out.numerator[side * blocks + d] = float2(numerator[d].thread_elements()[0], numerator[d].thread_elements()[1]);
    const float total = matrix_row_sum(denominator);
    if (side == 0) {
        out.anchor = anchor;
        out.denominator = total;
    }
}

// Grid: (32 heads, token tiles). Group: one SIMD group. Applies the gate and
// writes the packed layout of q4k_pack.
kernel void glimmer_attention_merge(
    device const float *queries [[buffer(0)]],
    device const half2 *key_cache [[buffer(1)]],
    device const half2 *value_cache [[buffer(2)]],
    device const AttentionShare *shares [[buffer(3)]],
    device const uint *routes [[buffer(4)]],
    device const float *gate [[buffer(5)]],
    device half4 *packed [[buffer(6)]],
    constant AttentionTiles &params [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = (lane / 16) * 4 + ((lane / 2) & 3);
    const uint t = ((lane / 8) & 1) * 4 + (lane & 1) * 2;
    const uint head = group.x;
    const uint token = group.y * 8 + m;
    const bool live = token < params.tokens;
    const uint row = (min(token, params.tokens - 1) * 32 + head) * 128;
    device const AttentionShare *mine = shares + (group.y * params.shares * 32 + head) * 32 + lane;
    constexpr uint stride = 32 * 32;

    float anchor = attention_empty;
    for (uint s = 0; s < params.shares; ++s) anchor = max(anchor, mine[s * stride].anchor);
    float total = 0;
    float2 sum[16] = {};
    for (uint s = 0; s < params.shares; ++s) {
        device const AttentionShare &part = mine[s * stride];
        const float scale = fast::exp(part.anchor - anchor);
        total += part.denominator * scale;
        #pragma unroll
        for (uint d = 0; d < 16; ++d) sum[d] += part.numerator[d] * scale;
    }

    device const float2 *q = reinterpret_cast<device const float2 *>(queries + row) + t / 2;
    float2 query[16];
    #pragma unroll
    for (uint d = 0; d < 16; ++d) query[d] = q[d * 4] * attention_tile_scale;
    const uint route = routes[m];
    const uint end = params.position + group.y * 8 + m - (route & 7) + 1;
    const uint start = max(attention_row_start(end, params.window), attention_tail(end));
    for (uint i = 0; i < 24; ++i) {
        const bool valid = live && start + i < end;
        if (!simd_any(valid)) break;
        const uint key = min(start + i, end - 1);
        // Route fields map the last logical positions to physical rows.
        uint physical = key + ((route >> (3 * min(end - 1 - key, 7u))) & 7);
        if (!live) physical = params.position;
        const uint index = (((params.window ? physical % 4096 : physical) * 2 + head / 16) * 128 + t) / 2;
        float score = 0;
        float2 value[16];
        #pragma unroll
        for (uint d = 0; d < 16; ++d) {
            score += dot(query[d], float2(key_cache[index + d * 4]));
            value[d] = float2(value_cache[index + d * 4]);
        }
        score = matrix_row_sum(score);
        const bool raise = valid && score > anchor;
        const float decay = fast::exp(-abs(score - anchor));
        const float retain = raise ? decay : 1.0f;
        const float mass = valid ? (raise ? 1.0f : decay) : 0.0f;
        total = total * retain + mass;
        #pragma unroll
        for (uint d = 0; d < 16; ++d) sum[d] = sum[d] * retain + value[d] * mass;
        anchor = raise ? score : anchor;
    }

    device const float2 *g = reinterpret_cast<device const float2 *>(gate + row) + t / 2;
    #pragma unroll
    for (uint d = 0; d < 16; ++d) {
        const float2 x = sum[d] / total / (1.0f + exp(-g[d * 4]));
        const float2 other = simd_shuffle_xor(x, 8);
        if (live && t < 4) {
            packed[group.y * 8192 + (head * 4 + d / 4) * 64 + ((d % 4) * 2 + t / 2) * 8 + m] =
                half4(half2(x), half2(other));
        }
    }
}
