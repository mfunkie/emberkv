#include <metal_stdlib>
using namespace metal;

// The serial encoder runs both reductions before the selector. Each SIMD
// group reduces 512 logits. Ignore row zero (the anchor). Scratch stores
// (token, order key) pairs. Output stores (token, FP32 bits) pairs sorted
// by descending score and then ascending ID.

constant constexpr uint draft_top16_vocab = 202048;
constant constexpr uint draft_top16_tiles_per_row = 395;
constant constexpr uint draft_top16_k = 16;
constant constexpr uint draft_top16_merge_groups = 16;

inline uint draft_top16_order(uint bits) {
    const uint magnitude = bits & 0x7fffffffu;
    // Match the CPU's strict comparison to its -infinity cutoff.
    if (magnitude > 0x7f800000u || bits == 0xff800000u) return 0;
    if (magnitude == 0) return 0x80000000u;
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

inline uint4 draft_top16_load(device const uint4 *row, uint index) {
    if (index >= draft_top16_vocab / 4) return uint4(0);
    const uint4 bits = row[index];
    return uint4(draft_top16_order(bits.x), draft_top16_order(bits.y),
                 draft_top16_order(bits.z), draft_top16_order(bits.w));
}

inline uint draft_top16_peak(uint4 keys) {
    return max(max(keys.x, keys.y), max(keys.z, keys.w));
}

inline uint draft_top16_component(uint4 keys, uint score) {
    return keys.x == score ? 0 : keys.y == score ? 1 : keys.z == score ? 2 : 3;
}

kernel void draft_top16_tiles(
    device const uint4 *logits [[buffer(0)]],
    device uint2 *scratch [[buffer(1)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint wave [[simdgroup_index_in_threadgroup]]
) {
    const uint tile = group.x * 4 + wave;
    if (tile >= draft_top16_tiles_per_row) return;

    const uint start = tile * 512;
    const uint first = start / 4 + lane;
    device const uint4 *row = logits + (group.y + 1) * (draft_top16_vocab / 4);
    uint4 keys0 = draft_top16_load(row, first);
    uint4 keys1 = draft_top16_load(row, first + 32);
    uint4 keys2 = draft_top16_load(row, first + 64);
    uint4 keys3 = draft_top16_load(row, first + 96);
    uint peak0 = draft_top16_peak(keys0);
    uint peak1 = draft_top16_peak(keys1);
    uint peak2 = draft_top16_peak(keys2);
    uint peak3 = draft_top16_peak(keys3);
    device uint2 *out = scratch + group.y * draft_top16_k * draft_top16_tiles_per_row + tile;

    // Keep four independent lane maxima. Each winner changes only one maximum.
    for (uint rank = 0; rank < draft_top16_k; ++rank) {
        const uint peak = max(max(peak0, peak1), max(peak2, peak3));
        const uint score = simd_max(peak);
        uint token = ~0u;
        if (peak == score && score != 0) {
            const uint base = start + lane * 4;
            if (peak0 == score) token = base + draft_top16_component(keys0, score);
            else if (peak1 == score) token = base + 128 + draft_top16_component(keys1, score);
            else if (peak2 == score) token = base + 256 + draft_top16_component(keys2, score);
            else token = base + 384 + draft_top16_component(keys3, score);
        }
        const uint winner = simd_min(token);
        if (lane == 0) out[rank * draft_top16_tiles_per_row] = uint2(winner, score);

        if (token == winner && score != 0) {
            const uint component = winner & 3;
            switch ((winner - start) / 128) {
                case 0: keys0[component] = 0; peak0 = draft_top16_peak(keys0); break;
                case 1: keys1[component] = 0; peak1 = draft_top16_peak(keys1); break;
                case 2: keys2[component] = 0; peak2 = draft_top16_peak(keys2); break;
                case 3: keys3[component] = 0; peak3 = draft_top16_peak(keys3); break;
            }
        }
    }
}

kernel void draft_top16_merge(
    device const uint *logits [[buffer(0)]],
    device const uint2 *scratch [[buffer(1)]],
    device uint2 *output [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint wave [[simdgroup_index_in_threadgroup]]
) {
    // Each lane consumes one tile list. Each SIMD group produces one list.
    const uint tile = wave * 32 + lane;
    device const uint2 *tiles = scratch + group.y * draft_top16_k * draft_top16_tiles_per_row;
    const uint2 empty = uint2(~0u, 0);
    uint2 head = tile < draft_top16_tiles_per_row ? tiles[tile] : empty;
    uint cursor = 0;
    threadgroup uint2 partial[draft_top16_k * draft_top16_merge_groups];

    for (uint rank = 0; rank < draft_top16_k; ++rank) {
        const uint score = simd_max(head.y);
        const uint winner = simd_min(head.y == score ? head.x : ~0u);
        if (lane == 0) partial[rank * draft_top16_merge_groups + wave] = uint2(winner, score);
        if (score != 0 && head.x == winner && rank + 1 < draft_top16_k) {
            ++cursor;
            head = tiles[cursor * draft_top16_tiles_per_row + tile];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wave == 0) {
        cursor = 0;
        head = lane < draft_top16_merge_groups ? partial[lane] : empty;
        device const uint *row = logits + (group.y + 1) * draft_top16_vocab;
        device uint2 *out = output + group.y * draft_top16_k;

        for (uint rank = 0; rank < draft_top16_k; ++rank) {
            const uint score = simd_max(head.y);
            const uint winner = simd_min(head.y == score ? head.x : ~0u);
            if (lane == 0) {
                out[rank] = score == 0 ? uint2(0, 0xff800000u) : uint2(winner, row[winner]);
            }
            if (score != 0 && head.x == winner && rank + 1 < draft_top16_k) {
                ++cursor;
                head = partial[cursor * draft_top16_merge_groups + lane];
            }
        }
    }
}

// Precompute the 16 possible predecessor choices for every proposal row.
// The chain then needs only a score lookup for each of the 16 candidates.
// Preserve the rank order used by the CPU selector.
kernel void draft_transitions(
    device const uint2 *shortlist [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const ushort *predecessor [[buffer(2)]],
    device const ushort *successor [[buffer(3)]],
    device float *scores [[buffer(4)]],
    constant uint4 &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    #pragma clang fp contract(off) reassociate(off)
    const uint row = group.y;
    const uint index = group.x * 32 + lane;
    if (row == 0 && index >= 16) return;
    const uint prev = row == 0 ? p.x : shortlist[(row - 1) * 16 + index / 16].x;
    const uint2 next = shortlist[row * 16 + index % 16];
    float transition = 0;
    for (uint j = 0; j < 256; ++j) {
        const float a = as_type<float>(uint(predecessor[prev * 256 + j]) << 16);
        const float b = as_type<float>(uint(successor[next.x * 256 + j]) << 16);
        transition += (a * gate[(row + 1) * 256 + j]) * b;
    }
    scores[row * 256 + index] = as_type<float>(next.y) + transition;
}

// A single SIMD group follows the predecessor chain. The first 16 lanes
// each own a shortlist column. Keep the three best alternatives per lane.
// Ties favor earlier depths, then earlier shortlist entries, as on the CPU.
kernel void draft_path(
    device const uint2 *shortlist [[buffer(0)]],
    device const float *scores [[buffer(1)]],
    device uint *ids [[buffer(2)]],
    device uint *layout [[buffer(3)]],
    constant uint4 &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (lane == 0) ids[0] = p.x;
    float primary[8];
    float prob[3] = {};
    uint alt[3] = {};
    uint previous = 0, invalid = 0;
    float prefix = 1;
    for (uint row = 0; row < p.y; ++row) {
        const float score = lane < 16 ? scores[row * 256 + previous * 16 + lane] : -INFINITY;
        const bool finite = (as_type<uint>(score) & 0x7fffffff) < 0x7f800000;
        const float best = simd_max(finite ? score : -INFINITY);
        const uint winner = simd_min(finite && score == best ? lane : 16u);
        invalid |= uint(winner == 16 || simd_any(as_type<uint>(score) == 0x7f800000));
        previous = winner & 15;
        if (lane == 0) ids[row + 1] = shortlist[row * 16 + previous].x;
        if (p.z) {
            const float mass = finite ? exp(score - best) : 0.0f;
            prefix /= max(1.0f, simd_sum(mass));
            primary[row + 1] = prefix;
            float q = lane == winner ? 0 : prefix * mass;
            uint id = row * 16 + lane;
            for (uint j = 0; j < 3; ++j) {
                if (q > prob[j] || (q == prob[j] && id < alt[j])) {
                    const float old = prob[j]; prob[j] = q; q = old;
                    const uint key = alt[j]; alt[j] = id; id = key;
                }
            }
        }
    }
    uint gaps = 0, leaves = 0, deepest = 0;
    if (p.z) {
        uint cursor = 0;
        for (uint row = 7; row >= 5; --row) {
            const float q = simd_max(prob[cursor]);
            const uint key = simd_min(prob[cursor] == q ? alt[cursor] : ~0u);
            const uint depth = key / 16 + 1;
            deepest = max(deepest, depth);
            if (deepest >= row || q <= primary[row]) break;
            if (lane == 0) ids[row] = shortlist[key].x;
            gaps |= (row - depth) << (3 * row);
            leaves++;
            cursor += uint(alt[cursor] == key);
        }
    }
    if (lane == 0) {
        layout[0] = gaps;
        layout[1] = leaves;
        layout[2] = invalid;
    }
}
