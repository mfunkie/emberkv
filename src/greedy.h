#pragma once
#include <cmath>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

// Match llama_sampler_greedy_apply's strict comparison, including ties and NaNs.
inline int greedy_id(const float *x, int n) {
    int best = 0, i = 1;
#ifdef __aarch64__
    if (std::isnan(x[0])) return 0;
    float32x4_t peak = vdupq_n_f32(x[0]);
    for (i=0; i+16<=n; i+=16) {
        const auto a = vmaxnmq_f32(vld1q_f32(x+i), vld1q_f32(x+i+4));
        const auto b = vmaxnmq_f32(vld1q_f32(x+i+8), vld1q_f32(x+i+12));
        peak = vmaxnmq_f32(peak, vmaxnmq_f32(a,b));
    }
    const float max_value = vmaxnmvq_f32(peak);
    // Find the first match in input order without an index vector.
    for (int j=0; j<i; j+=4) {
        if (vmaxvq_u32(vceqq_f32(vld1q_f32(x+j),vdupq_n_f32(max_value)))) {
            best = j;
            while (x[best] != max_value) ++best;
            break;
        }
    }
#endif
    for (;i<n;++i) if (x[i] > x[best]) best=i;
    return best;
}
