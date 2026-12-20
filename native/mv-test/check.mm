#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct Kernel {
    const char *name;
    id<MTLComputePipelineState> pipeline = nil;
    std::vector<double> seconds;
};

static double dispatch(id<MTLCommandQueue> queue, const Kernel &kernel,
                       id<MTLBuffer> weights, id<MTLBuffer> input,
                       id<MTLBuffer> output, unsigned columns, unsigned rows, unsigned tokens) {
    @autoreleasepool {
        const std::array<unsigned,4> params{columns, rows, tokens, 0};
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:kernel.pipeline];
        [encoder setBuffer:weights offset:0 atIndex:0];
        [encoder setBuffer:input offset:0 atIndex:1];
        [encoder setBuffer:output offset:0 atIndex:2];
        [encoder setBytes:params.data() length:sizeof(params) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake((rows + 7) / 8, tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "%s\n", command.error.localizedDescription.UTF8String);
            exit(1);
        }
        return command.GPUEndTime - command.GPUStartTime;
    }
}

static double reference(const uint8_t *row, const float *input, unsigned columns) {
    double sum = 0;
    for (unsigned col = 0; col < columns; col += 256, row += 144, input += 256) {
        _Float16 base[2];
        memcpy(base, row, sizeof(base));
        for (unsigned g = 0; g < 8; ++g) {
            const unsigned scale = g < 4
                ? row[4 + g] & 63
                : (row[8 + g] & 15) | ((row[g] >> 6) << 4);
            const unsigned minimum = g < 4
                ? row[8 + g] & 63
                : (row[8 + g] >> 4) | ((row[g + 4] >> 6) << 4);
            for (unsigned i = 0; i < 32; ++i) {
                const unsigned byte = row[16 + (g / 2) * 32 + i];
                const unsigned code = (byte >> ((g % 2) * 4)) & 15;
                sum += (double(base[0]) * scale * code - double(base[1]) * minimum)
                    * input[g * 32 + i];
            }
        }
    }
    return sum;
}

static void check_and_measure(id<MTLDevice> device, id<MTLCommandQueue> queue,
                              std::vector<Kernel> kernels, unsigned columns,
                              unsigned rows, unsigned tokens, bool measure) {
    const size_t row_bytes = size_t(columns) / 256 * 144;
    const size_t weight_bytes = row_bytes * rows;
    id<MTLBuffer> weights = [device newBufferWithLength:weight_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> input = [device newBufferWithLength:size_t(columns) * tokens * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> output = [device newBufferWithLength:size_t(rows) * tokens * sizeof(float) options:MTLResourceStorageModeShared];
    auto *w = static_cast<uint8_t *>(weights.contents);
    auto *x = static_cast<float *>(input.contents);
    auto *y = static_cast<float *>(output.contents);
    std::mt19937 gen(19);
    for (unsigned j = 0; j < columns * tokens; ++j) x[j] = (int(gen() % 6001) - 3000) / 3000.f;
    for (size_t i = 0; i < weight_bytes; i += 4) {
        auto word = uint32_t(gen());
        memcpy(w + i, &word, 4);
    }
    for (size_t i = 0; i < weight_bytes; i += 144) {
        const _Float16 bases[2] = {
            _Float16(0.001f + 0.0001f * (gen() % 64)),
            _Float16(0.002f + 0.0001f * (gen() % 64))
        };
        memcpy(w + i, bases, sizeof(bases));
    }
    for (const auto &kernel : kernels) {
        dispatch(queue, kernel, weights, input, output, columns, rows, tokens);
        for (unsigned token = 0; token < tokens; ++token) {
            for (unsigned row = 0; row < rows; row += measure ? std::max(rows / 64u, 1u) : 1u) {
                const double expected = reference(w + row_bytes * row, x + token * columns, columns);
                const float actual = y[token * rows + row];
                if (!(fabs(actual - expected) < 0.0005 + 0.000015 * fabs(expected))) {
                    fprintf(stderr, "%s token %u row %u: GPU %.9g CPU %.9g\n",
                            kernel.name, token, row, actual, expected);
                    exit(1);
                }
            }
        }
    }
    if (!measure) {
        printf("CPU reference passed for K=%u M=%u N=%u\n", columns, rows, tokens);
        return;
    }
    constexpr unsigned repeats = 13;
    for (unsigned r = 0; r < repeats; ++r) {
        for (unsigned i = 0; i < kernels.size(); ++i) {
            auto &kernel = kernels[(i + r) % kernels.size()];
            kernel.seconds.push_back(dispatch(queue, kernel, weights, input, output, columns, rows, tokens));
        }
    }
    for (auto &kernel : kernels) {
        std::sort(kernel.seconds.begin(), kernel.seconds.end());
        const double seconds = kernel.seconds[repeats / 2];
        printf("K=%u M=%u %-20s %.3f ms   %.0f GB/s\n",
               columns, rows, kernel.name, seconds * 1000,
               weight_bytes / seconds * 1e-9);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSError *error = nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSMutableString *source = [NSMutableString new];
        for (NSString *path in @[@"native/src/quant.metal", @"native/src/mv.metal"]) {
            NSString *part = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
            if (!part) {
                fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
                return 1;
            }
            [source appendString:part];
            [source appendString:@"\n"];
        }
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        std::vector<Kernel> kernels = {
            {"q4k_mv_h16"},
            {"q4k_mv_split"},
        };
        for (auto &kernel : kernels) {
            id<MTLFunction> function = [library newFunctionWithName:@(kernel.name)];
            kernel.pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            if (!kernel.pipeline) {
                fprintf(stderr, "%s: %s\n", kernel.name, error.localizedDescription.UTF8String);
                return 1;
            }
        }
        check_and_measure(device, queue, kernels, 768, 43, 2, false);
        if (argc > 1) {
            check_and_measure(device, queue, kernels, 6656, 19968, 1, true);
            check_and_measure(device, queue, kernels, 19968, 6656, 1, true);
            check_and_measure(device, queue, kernels, 6656, 256, 1, true);
            check_and_measure(device, queue, kernels, 6656, 4096, 1, true);
            check_and_measure(device, queue, kernels, 4096, 6656, 1, true);
        }
    }
}
