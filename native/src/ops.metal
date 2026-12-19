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
