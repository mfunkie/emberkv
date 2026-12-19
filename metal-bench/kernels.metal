#include <metal_stdlib>
using namespace metal;

inline float silu(float gate) {
    return gate / (1.0f + exp(-gate));
}

kernel void fused_swiglu(
    device const float *gate [[buffer(0)]],
    device const float *value [[buffer(1)]],
    device float *output [[buffer(2)]],
    uint index [[thread_position_in_grid]]
) {
    output[index] = silu(gate[index]) * value[index];
}

kernel void apply_silu(
    device const float *gate [[buffer(0)]],
    device float *intermediate [[buffer(1)]],
    uint index [[thread_position_in_grid]]
) {
    intermediate[index] = silu(gate[index]);
}

kernel void multiply(
    device const float *intermediate [[buffer(0)]],
    device const float *value [[buffer(1)]],
    device float *output [[buffer(2)]],
    uint index [[thread_position_in_grid]]
) {
    output[index] = intermediate[index] * value[index];
}
