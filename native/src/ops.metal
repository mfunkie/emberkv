#include <metal_stdlib>
using namespace metal;

// One group handles one row. Modes: 0 embedding, 1 learned, 2 post + residual.
kernel void rms(device const float *x [[buffer(0)]],
                device const float *w [[buffer(1)]],
                device float *y [[buffer(2)]],
                constant uint4 &p [[buffer(3)]],
                uint row [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[8];
    x += (row + p.z) * p.x;
    y += row * p.x;
    float sum = 0;
    for(uint i=tid;i<p.x;i+=256) sum = fma(x[i],x[i],sum);
    sum=simd_sum(sum);
    if(!lane) sums[tid/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=rsqrt(simd_sum(lane<8?sums[lane]:0.0f)/float(p.x)+(p.y==2?1e-8f:1e-5f));
    for(uint i=tid;i<p.x;i+=256) {
        float v=x[i]*inv;
        if(p.y) v*=w[i];
        if(p.y==2) v+=y[i];
        y[i]=v;
    }
}

kernel void swiglu(device float *gate [[buffer(0)]],device const float *up [[buffer(1)]],
                   constant uint4 &p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if(i<p.x) gate[i]=up[i]*gate[i]/(1.f+exp(-gate[i]));
}

// Copy one residual into a row of interleaved feature vectors.
kernel void feature(device const float *src [[buffer(0)]],device float *dst [[buffer(1)]],
                    constant uint4 &p [[buffer(2)]],uint2 idx [[thread_position_in_grid]]){
    dst[(idx.y*p.x+p.y)*6656+idx.x]=src[(idx.y+p.z)*6656+idx.x];
}

// Fuse post-norm, residual addition, the next input norm and Q4_K packing.
// Keep the reduction order of rms. Each thread owns 6656 / 256 columns.
kernel void residual_pack(device const float *branch [[buffer(0)]],
                          device const float *post [[buffer(1)]],
                          device float *hidden [[buffer(2)]],
                          device const float *next [[buffer(3)]],
                          device half *packed [[buffer(4)]],
                          constant uint4 &p [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width = 6656;
    threadgroup float sums[2][8];
    float x[width / 256];
    float sum = 0;
    const uint start = row * width + tid;
    #pragma unroll
    for (uint i = 0; i < width / 256; ++i) {
        x[i] = branch[start + 256*i];
        sum = fma(x[i], x[i], sum);
    }
    sum = simd_sum(sum);
    if (!lane) sums[0][tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(simd_sum(lane < 8 ? sums[0][lane] : 0.f) / float(width) + 1e-8f);
    sum = 0;
    #pragma unroll
    for (uint i = 0; i < width / 256; ++i) {
        const uint col = tid + 256*i;
        // Match the separate RMS kernel: round the product before the residual add.
        x[i] = fma(1.0f, x[i] * scale * post[col], hidden[start + 256*i]);
        hidden[start + 256*i] = x[i];
        sum = fma(x[i], x[i], sum);
    }
    sum = simd_sum(sum);
    if (!lane) sums[1][tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(simd_sum(lane < 8 ? sums[1][lane] : 0.f) / float(width) + 1e-5f);
    // Map each column back to its element in q4k_pack's 8 x 32 tile.
    // No matrix result consumes a missing token column.
    const uint dst = (row / 8) * (8 * width) + (tid / 32) * 256
        + (lane / 8 * 2 + (lane % 4) / 2) * 32 + (row % 8) * 4
        + (lane % 2) + (lane % 8) / 4 * 2;
    #pragma unroll
    for (uint i = 0; i < width / 256; ++i)
        packed[dst + 2048*i] = half(x[i] * inv * next[tid + 256*i]);
}

// Evaluate SwiGLU directly in the packed order for the down projection.
kernel void swiglu_pack(device const float *gate [[buffer(0)]],
                        device const float *up [[buffer(1)]],
                        device half4 *packed [[buffer(2)]],
                        constant uint4 &p [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint tile = group.x * 4 + tid / 64;
    const uint token = group.y * 8 + tid % 8;
    const uint row = (tid / 8) % 8;
    const uint column = (row / 2) * 8 + (row % 2) * 2;
    half4 result = 0;
    if (token < p.z) {
        const uint offset = token * p.x + tile * 32 + column;
        device const float2 *a = reinterpret_cast<device const float2 *>(gate + offset);
        device const float2 *b = reinterpret_cast<device const float2 *>(up + offset);
        const float4 g(a[0], a[2]);
        result = half4(float4(b[0], b[2]) * g / (1.f + exp(-g)));
    }
    packed[group.y * 2 * p.x + tile * 64 + tid % 64] = result;
}
