#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr size_t weights_per_block = 256;
static constexpr size_t bytes_per_block = 144;

struct Quantized {
    id<MTLBuffer> buffer;
    std::vector<float> reference;
};

static Quantized make_weights(id<MTLDevice> device, size_t rows, size_t columns, bool reference) {
    const size_t blocks = rows * columns / weights_per_block;
    Quantized weights{[device newBufferWithLength:blocks * bytes_per_block options:MTLResourceStorageModeShared], {}};
    if (reference) weights.reference.resize(rows * columns);
    auto *bytes = static_cast<uint8_t *>(weights.buffer.contents);
    std::mt19937 gen(5);

    for (size_t b = 0; b < blocks; ++b, bytes += bytes_per_block) {
        const _Float16 bases[] = {_Float16(0.001f + (gen() % 64) * 0.0001f), _Float16(0.002f + (gen() % 64) * 0.0001f)};
        memcpy(bytes, bases, sizeof(bases));
        std::array<uint8_t, 8> scales, mins;
        for (size_t i = 0; i < 8; ++i) {
            scales[i] = gen() % 64;
            mins[i] = gen() % 64;
        }
        for (size_t i = 0; i < 4; ++i) {
            bytes[4 + i] = scales[i] | ((scales[i + 4] & 48) << 2);
            bytes[8 + i] = mins[i] | ((mins[i + 4] & 48) << 2);
            bytes[12 + i] = (scales[i + 4] & 15) | ((mins[i + 4] & 15) << 4);
        }
        for (size_t i = 0; i < 128; ++i) {
            auto packed = uint8_t(gen());
            bytes[16 + i] = packed;
            if (!reference) continue;
            const size_t group = i / 32 * 2;
            const size_t col = b * 256 + group * 32 + i % 32;
            weights.reference[col] = float(bases[0]) * scales[group] * (packed & 15) - float(bases[1]) * mins[group];
            weights.reference[col + 32] = float(bases[0]) * scales[group + 1] * (packed >> 4) - float(bases[1]) * mins[group + 1];
        }
    }
    return weights;
}

static double run(id<MTLCommandQueue> queue, id<MTLComputePipelineState> ps,
                  id<MTLBuffer> weights, id<MTLBuffer> input, id<MTLBuffer> output,
                  std::array<uint32_t, 4> params, MTLSize groups, MTLSize threads) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps];
    [ce setBuffer:weights offset:0 atIndex:0];
    [ce setBuffer:input offset:0 atIndex:1];
    [ce setBuffer:output offset:0 atIndex:2];
    [ce setBytes:params.data() length:sizeof(params) atIndex:3];
    [ce dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
    return cb.GPUEndTime - cb.GPUStartTime;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        NSString *path = [NSString stringWithUTF8String:"native/src/quant.metal"];
        NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
        id<MTLLibrary> library = src ? [device newLibraryWithSource:src options:nil error:&error] : nil;
        if (!library) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> mv = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"q4k_mv"] error:&error];
        id<MTLComputePipelineState> mm = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"q4k_mm"] error:&error];
        id<MTLComputePipelineState> embed = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"q4k_embed"] error:&error];
        id<MTLComputePipelineState> mm32x8 = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"q4k_mm_32x8"] error:&error];
        id<MTLComputePipelineState> mm32x32 = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"q4k_mm_32x32"] error:&error];
        id<MTLComputePipelineState> hv16 = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"q4k_mv_h16"] error:&error];
        if (!mv || !hv16 || !mm || !mm32x8 || !mm32x32 || !embed) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        const bool bench = argc > 1;
        const uint32_t k = bench ? 6656 : 768;
        const uint32_t m = bench ? 19968 : 43;
        auto weights = make_weights(device, m, k, !bench);
        auto checks = bench ? std::vector<uint32_t>{1, 8, 128} : std::vector<uint32_t>{1, 5, 16, 19, 32, 37};

        for (uint32_t n : checks) {
            id<MTLBuffer> x = [device newBufferWithLength:n * k * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> y = [device newBufferWithLength:n * m * sizeof(float) options:MTLResourceStorageModeShared];
            auto *inputs = static_cast<float *>(x.contents);
            auto *outputs = static_cast<float *>(y.contents);
            std::mt19937 gen(19);
            for (size_t i = 0; i < size_t(n) * k; ++i) inputs[i] = (int(gen() % 4000) - 2000) / 3000.f;

            for (unsigned kernel=0; kernel<5; ++kernel) {
                const bool tiled = kernel > 0 && kernel < 4;
                if (bench && !tiled && n != 1) continue;
                const char *label = std::array{"mv", "mm", "mm32x8", "mm32x32", "mv_h16"}[kernel];
                const auto dm = std::array{4, 32, 32, 32, 8}[kernel];
                const auto dn = std::array{1, 16, 8, 32, 1}[kernel];
                const MTLSize groups = MTLSizeMake((m+dm-1)/dm,(n+dn-1)/dn,1);
                id<MTLComputePipelineState> pipeline = @[mv, mm, mm32x8, mm32x32, hv16][kernel];
                auto time = run(queue, pipeline, weights.buffer, x, y, {k, m, n, 0}, groups, MTLSizeMake(128,1,1));
                if (bench) {
                    if (n == 128 && !tiled) continue;
                    time = 100;
                    for (int rep=0; rep<3; ++rep) {
                        time = std::min(time, run(queue, pipeline, weights.buffer, x, y, {k, m, n, 0}, groups, MTLSizeMake(128,1,1)));
                    }
                    printf("q4k_%s n=%u m=%u k=%u %.3f ms\n", label, n, m, k, time * 1000);
                    continue;
                }

                double max_error = 0;
                double max_ratio = 0;
                for (size_t row = 0; row < n; ++row) {
                    for (size_t col = 0; col < m; ++col) {
                        double expected = 0;
                        double scale = 0;
                        for (size_t d = 0; d < k; ++d) {
                            const double product = double(weights.reference[col * k + d]) * inputs[row * k + d];
                            expected += product;
                            scale += product * product;
                        }
                        const double err = fabs(expected - outputs[row * m + col]);
                        max_error = std::max(max_error, err);
                        max_ratio = std::max(max_ratio, err / sqrt(scale));
                    }
                }
                printf("q4k_%s n=%u maximum error %.6f scaled %.6f\n", label, n, max_error, max_ratio);
                if (!(max_ratio < (tiled ? 0.002 : 0.000003))) return 1;
            }
        }
        if (bench) return 0;

        uint32_t ids[] = {m - 1, 0, 7};
        id<MTLBuffer> x = [device newBufferWithBytes:ids length:sizeof(ids) options:MTLResourceStorageModeShared];
        id<MTLBuffer> y = [device newBufferWithLength:3 * k * sizeof(float) options:MTLResourceStorageModeShared];
        run(queue, embed, weights.buffer, x, y, {k, m, 3, 0}, MTLSizeMake(k / 256,3,1), MTLSizeMake(256,1,1));
        auto *outputs = static_cast<float *>(y.contents);
        for (size_t i = 0; i < 3 * k; ++i) {
            if (fabs(outputs[i] - weights.reference[ids[i / k] * k + i % k]) > 2e-6) return 1;
        }
        puts("q4k_embed exact within 2e-6");
    }
}
