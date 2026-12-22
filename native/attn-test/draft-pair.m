#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { query_width = 32 * 128, cache_count = 4096 * 8 * 128, max_rows = 16 };
enum { sample_count = 5, dispatches_per_sample = 8 };

static float value_at(uint32_t index, uint32_t seed) {
    uint32_t bits = (index + seed) * 2654435761u;
    bits = (bits ^ (bits >> 15)) * 2246822519u;
    return (float)(bits & 65535u) / 32768.0f - 1.0f;
}

static double dispatch(id<MTLCommandQueue> queue, id<MTLComputePipelineState> state,
                       id<MTLBuffer> queries, id<MTLBuffer> keys, id<MTLBuffer> values,
                       id<MTLBuffer> output, uint32_t rows, uint32_t position,
                       NSUInteger groups, NSUInteger repeats) {
    const uint32_t params[4] = {rows, position, 0, 0};
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:state];
    [encoder setBuffer:queries offset:0 atIndex:0];
    [encoder setBuffer:keys offset:0 atIndex:1];
    [encoder setBuffer:values offset:0 atIndex:2];
    [encoder setBuffer:output offset:0 atIndex:3];
    [encoder setBytes:params length:sizeof(params) atIndex:4];
    for (NSUInteger i = 0; i < repeats; ++i) {
        [encoder dispatchThreadgroups:MTLSizeMake(groups, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"%@", command.error);
        exit(1);
    }
    return (command.GPUEndTime - command.GPUStartTime) * 1e6 / repeats;
}

static float max_error(const float *baseline, const float *actual, size_t count) {
    float error = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(baseline[i]) || !isfinite(actual[i])) {
            return INFINITY;
        }
        error = fmaxf(error, fabsf(baseline[i] - actual[i]));
    }
    return error;
}

static int compare_times(const void *a, const void *b) {
    const double first = *(const double *)a;
    const double second = *(const double *)b;
    return (first > second) - (first < second);
}

int main(int argc, char **argv) {
    const BOOL bench = argc == 2 && strcmp(argv[1], "bench") == 0;
    if (argc != 1 && !bench) {
        fprintf(stderr, "usage: %s [bench]\n", argv[0]);
        return 1;
    }
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "No Metal device available\n");
            return 1;
        }
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@"native/src/draft.metal"
                                                      encoding:NSUTF8StringEncoding
                                                         error:&error];
        id<MTLLibrary> library = source ? [device newLibraryWithSource:source options:nil error:&error] : nil;
        if (!library) {
            NSLog(@"%@", error);
            return 1;
        }
        NSString *names[] = {@"draft_attention", @"draft_attention_pair"};
        enum { path_count = sizeof(names) / sizeof(names[0]) };
        id<MTLComputePipelineState> states[path_count];
        id<MTLBuffer> outputs[path_count];
        const size_t query_bytes = max_rows * query_width * sizeof(float);
        for (size_t i = 0; i < path_count; ++i) {
            id<MTLFunction> function = [library newFunctionWithName:names[i]];
            states[i] = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
            outputs[i] = [device newBufferWithLength:query_bytes options:MTLResourceStorageModeShared];
            if (!states[i] || !outputs[i]) {
                NSLog(@"Setup failed for %@: %@", names[i], error);
                return 1;
            }
        }
        const size_t cache_bytes = cache_count * sizeof(_Float16);
        id<MTLBuffer> queries = [device newBufferWithLength:query_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> keys = [device newBufferWithLength:cache_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> values = [device newBufferWithLength:cache_bytes options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queries || !keys || !values || !queue) {
            fprintf(stderr, "Metal allocation failed\n");
            return 1;
        }
        for (uint32_t i = 0; i < max_rows * query_width; ++i) {
            ((float *)queries.contents)[i] = 3 * value_at(i, 17);
        }
        for (uint32_t i = 0; i < cache_count; ++i) {
            ((_Float16 *)keys.contents)[i] = 2 * value_at(i, 57);
            ((_Float16 *)values.contents)[i] = value_at(i, 97);
        }

        const uint32_t positions[] = {0, 512, 2048, 4094};
        const uint32_t row_counts[] = {1, 2, 4, 8, 12, 16};
        for (size_t p = 0; p < sizeof(positions) / sizeof(positions[0]); ++p) {
            const uint32_t position = positions[p];
            for (size_t r = 0; r < sizeof(row_counts) / sizeof(row_counts[0]); ++r) {
                const uint32_t rows = row_counts[r];
                for (size_t i = 0; i < path_count; ++i) {
                    dispatch(queue, states[i], queries, keys, values, outputs[i],
                             rows, position, i == 0 ? 32 : 16, 1);
                }
                double times[path_count][sample_count];
                if (bench) {
                    for (size_t sample = 0; sample < sample_count; ++sample) {
                        for (size_t order = 0; order < path_count; ++order) {
                            const size_t i = (sample + order) % path_count;
                            times[i][sample] = dispatch(queue, states[i], queries, keys, values, outputs[i],
                                                        rows, position, i == 0 ? 32 : 16, dispatches_per_sample);
                        }
                    }
                }
                for (size_t i = 0; i < path_count; ++i) {
                    const float deviation = max_error(outputs[0].contents, outputs[i].contents,
                                                      rows * query_width);
                    const BOOL exact = memcmp(outputs[0].contents, outputs[i].contents,
                                              rows * query_width * sizeof(float)) == 0;
                    printf("%-25s position=%4u rows=%2u max_error=%.9g exact=%s",
                           names[i].UTF8String, position, rows, deviation, exact ? "yes" : "no");
                    if (bench) {
                        qsort(times[i], sample_count, sizeof(times[i][0]), compare_times);
                        printf(" median_gpu_us=%.3f", times[i][sample_count / 2]);
                    }
                    putchar('\n');
                    if (!exact) {
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}
