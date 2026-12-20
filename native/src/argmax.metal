// Compare logits by their IEEE-754 bit patterns. This keeps NaN and infinity
// detection intact when Metal's fast math permits assumptions about floats.
inline uint argmax_order(uint bits) {
    const uint magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000) return ~0u;
    if (magnitude == 0) return 0x80000000;
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

kernel void glimmer_argmax(
    device const uint4 *logits [[buffer(0)]],
    device uint2 *winners [[buffer(1)]],
    constant uint4 &params [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // 256 threads read one four-logit vector per iteration.
    const uint start = group.x * 4096 / 4;
    const uint end = min(start + 4096 / 4, params.x / 4);
    device const uint4 *row = logits + group.y * (params.x / 4);
    uint score = 0;
    uint token = ~0u;

    for (uint i = start + tid; i < end; i += 256) {
        const uint4 bits = row[i];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint key = argmax_order(bits[j]);
            if (key > score) {
                score = key;
                token = i * 4 + j;
            }
        }
    }

    const uint best = simd_max(score);
    const uint first = simd_min(score == best ? token : ~0u);
    threadgroup uint2 partial[8];
    if (lane == 0) partial[simd_group] = uint2(best, first);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0) {
        const uint2 candidate = lane < 8 ? partial[lane] : uint2(0, ~0u);
        const uint winner = simd_max(candidate.x);
        const uint index = simd_min(candidate.x == winner ? candidate.y : ~0u);
        if (lane == 0) winners[group.y * params.y + group.x] = uint2(winner, index);
    }
}
