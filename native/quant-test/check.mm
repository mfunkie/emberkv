#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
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
                  std::array<uint32_t, 4> params, MTLSize groups, MTLSize threads,
                  id<MTLComputePipelineState> pack = nil, id<MTLBuffer> workspace = nil) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (pack) {
        [ce setComputePipelineState:pack];
        [ce setBuffer:input offset:0 atIndex:0];
        [ce setBuffer:workspace offset:0 atIndex:1];
        [ce setBytes:params.data() length:sizeof(params) atIndex:2];
        const auto tiles = params[2] <= 8 ? 1 : (params[2] + 15) / 16 * 2;
        [ce dispatchThreadgroups:MTLSizeMake(params[0] / 128, tiles, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        input = workspace;
    }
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
        for (NSString *file in @[@"native/src/project.metal", @"native/src/mv.metal"]) {
            NSString *extra = [NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:&error];
            if (!extra) return 1;
            src = [src stringByAppendingFormat:@"\n%@", extra];
        }
        id<MTLLibrary> library = src ? [device newLibraryWithSource:src options:nil error:&error] : nil;
        if (!library) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        auto pipeline = [&](NSString *name) {
            NSError *err = nil;
            id<MTLFunction> f = [library newFunctionWithName:name];
            id<MTLComputePipelineState> ps = f ? [device newComputePipelineStateWithFunction:f error:&err] : nil;
            if (!ps) {
                fprintf(stderr, "Failed to compile %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
                exit(1);
            }
            return ps;
        };
        const auto embed = pipeline(@"q4k_embed");
        const auto pack = pipeline(@"q4k_pack");
        struct Kernel {
            const char *name;
            uint32_t dm, dn, threads;
            bool packed;
        };
        const Kernel kernels[] = {
            {"q4k_mv", 4, 1, 128, false},
            {"q4k_mv_h16", 8, 1, 128, false},
            {"q4k_mv_split", 8, 1, 128, false},
            {"q4k_mm_32x8", 32, 8, 128, false},
            {"q4k_mm", 32, 16, 128, false},
            {"q4k_mm_32x32", 32, 32, 128, false},
            {"q4k_verify", 16, 8, 256, true},
            {"q4k_short", 16, 16, 256, true},
            {"q4k_prefill", 32, 16, 32, true},
        };
        NSMutableArray<id<MTLComputePipelineState>> *pipelines = [NSMutableArray array];
        for (auto &kernel : kernels) [pipelines addObject:pipeline(@(kernel.name))];
        const bool bench = argc > 1 && !strcmp(argv[1], "bench");
        const uint32_t k = argc > 2 ? std::atoi(argv[2]) : (bench ? 6656 : 768);
        const uint32_t width = bench ? (argc > 3 ? std::atoi(argv[3]) : 19968) : 64;
        if (!k || k % 256 || !width || width % 32) return 1;
        if (!bench) printf("CPU reference K=%u\n", k);
        auto weights = make_weights(device, width, k, !bench);
        const auto checks = bench ? std::vector<uint32_t>{1, 8, 16, 128}
            : std::vector<uint32_t>{1, 2, 3, 5, 7, 8, 9, 16, 19, 32, 37, 127, 128};
        for (uint32_t n : checks) {
            const uint32_t m = width;
            id<MTLBuffer> workspace = [device newBufferWithLength:((n+15)/16)*16*k*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> x = [device newBufferWithLength:n * k * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> y = [device newBufferWithLength:n * m * sizeof(float) options:MTLResourceStorageModeShared];
            auto *inputs = static_cast<float *>(x.contents);
            auto *outputs = static_cast<float *>(y.contents);
            std::mt19937 gen(19);
            for (size_t i = 0; i < size_t(n) * k; ++i) inputs[i] = (int(gen() % 4000) - 2000) / 3000.f;

            std::vector<unsigned> active;
            for (unsigned i = 0; i < std::size(kernels); ++i) {
                const auto &kernel = kernels[i];
                if (kernel.packed && ((n <= 8) != (kernel.dn == 8))) continue;
                if (kernel.dn == 1 && n > 2) continue;
                if (bench && (n <= 2) != (kernel.dn == 1)) continue;
                active.push_back(i);
            }
            auto launch = [&](unsigned i) {
                const auto &v = kernels[i];
                // Keep odd output widths in the legacy and vector-kernel checks.
                const uint32_t rows = bench || v.packed ? m : 43;
                const MTLSize groups = MTLSizeMake((rows+v.dm-1)/v.dm, (n+v.dn-1)/v.dn, 1);
                return run(queue, pipelines[i], weights.buffer, x, y, {k, rows, n, 0}, groups,
                           MTLSizeMake(v.threads,1,1), v.packed ? pack : nil, workspace);
            };
            if (bench) {
                std::vector<double> times[std::size(kernels)];
                for (auto i : active) launch(i);
                for (int pass=0; pass<9; ++pass) {
                    std::shuffle(active.begin(), active.end(), gen);
                    for (auto i : active) times[i].push_back(launch(i));
                }
                for (auto i : active) {
                    std::sort(times[i].begin(), times[i].end());
                    printf("%s n=%u m=%u k=%u %.4f ms (median, 9 samples)\n",
                           kernels[i].name, n, m, k, times[i][4]*1000);
                }
                continue;
            }
            for (auto i : active) {
                const auto &kernel = kernels[i];
                const uint32_t rows = kernel.packed ? width : 43;
                std::fill_n(outputs, n * m, NAN);
                launch(i);
                double max_error = 0;
                double max_ratio = 0;
                for (size_t row = 0; row < n; ++row) {
                    for (size_t col = 0; col < rows; ++col) {
                        double expected = 0;
                        double scale = 0;
                        for (size_t d = 0; d < k; ++d) {
                            const double product = double(weights.reference[col * k + d]) * inputs[row * k + d];
                            expected += product;
                            scale += product * product;
                        }
                        const double err = fabs(expected - outputs[row * rows + col]);
                        if (!std::isfinite(err)) return 1;
                        max_error = std::max(max_error, err);
                        max_ratio = std::max(max_ratio, err / sqrt(scale));
                    }
                }
                printf("%s n=%u maximum error %.6f scaled %.6f\n", kernel.name, n, max_error, max_ratio);
                if (!(max_ratio < (kernel.dn > 1 ? 0.002 : 0.000003))) return 1;
            }
        }
        if (bench) return 0;

        const uint32_t m = 43;
        uint32_t ids[] = {m - 1, 0, 7};
        id<MTLBuffer> x = [device newBufferWithBytes:ids length:sizeof(ids) options:MTLResourceStorageModeShared];
        id<MTLBuffer> y = [device newBufferWithLength:3 * k * sizeof(float) options:MTLResourceStorageModeShared];
        run(queue, embed, weights.buffer, x, y, {k, m, 3, 0}, MTLSizeMake(k / 256,3,1), MTLSizeMake(256,1,1));
        auto *outputs = static_cast<float *>(y.contents);
        for (size_t i = 0; i < 3 * k; ++i) {
            if (!(fabs(outputs[i] - weights.reference[ids[i / k] * k + i % k]) <= 2e-6)) return 1;
        }
        puts("q4k_embed exact within 2e-6");
    }
}
