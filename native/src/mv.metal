// A SIMD group computes two output rows. Its four groups of eight lanes
// read adjacent Q4_K blocks, which lets the GPU issue more weight loads
// concurrently. Both rows use the same input values and sums.
kernel void q4k_mv_split(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint4 &params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint first_row = group.x * 8 + simd * 2;
    if (first_row >= params.y || group.y >= params.z) return;
    const uint pair = (lane % 8) / 2;
    const uint column = lane % 2 * 16;
    const uint blocks = params.x / 256;
    const size_t row_bytes = blocks * 144;
    const uint block_lane = lane / 8;
    const float4 ones(1.0f);
    const uint4 shifts(0, 8, 16, 24);
    float2 sums(0.0f);

    for (uint b = block_lane; b < blocks; b += 4) {
        device const float4 *low_input = reinterpret_cast<device const float4 *>(
            input + size_t(group.y) * params.x + 256 * b + 64 * pair + column
        );
        device const float4 *high_input = low_input + 8;
        float4 low[4], high[4];
        float2 input_sums(0.0f);
        #pragma unroll
        for (uint slice = 0; slice < 4; ++slice) {
            low[slice] = low_input[slice];
            high[slice] = high_input[slice];
            input_sums += float2(dot(low[slice], ones), dot(high[slice], ones));
        }

        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint row = min(first_row + r, params.y - 1);
            device const uchar *block = weights + row * row_bytes + b * 144;
            // The scale table packs two six-bit fields into each pair of bytes.
            device const ushort *table = reinterpret_cast<device const ushort *>(block + 4);
            uint scale = table[pair & 1];
            uint minimum = table[2 + (pair & 1)];
            if (pair >= 2) {
                const uint packed = table[4 + (pair & 1)];
                scale = (packed & 0x0f0f) | ((scale & 0xc0c0) >> 2);
                minimum = ((packed >> 4) & 0x0f0f) | ((minimum & 0xc0c0) >> 2);
            }
            const float2 base = float2(*reinterpret_cast<device const half2 *>(block));
            const float2 scales = base.x * float2(scale & 63, (scale >> 8) & 63);
            const float2 minimums = -base.y * float2(minimum & 63, (minimum >> 8) & 63);
            device const uint *quants = reinterpret_cast<device const uint *>(block + 16 + 32 * pair + column);

            float2 products(0.0f);
            #pragma unroll
            for (uint slice = 0; slice < 4; ++slice) {
                const uint4 bytes = uint4(quants[slice]) >> shifts;
                products += float2(
                    dot(float4(bytes & 15), low[slice]),
                    dot(float4((bytes >> 4) & 15), high[slice])
                );
            }
            sums[r] += dot(scales, products) + dot(minimums, input_sums);
        }
    }
    const float low = simd_sum(sums.x);
    const float high = simd_sum(sums.y);
    if (lane == 0) {
        const size_t offset = size_t(group.y) * params.y + first_row;
        out[offset] = low;
        if (first_row + 1 < params.y) out[offset + 1] = high;
    }
}
