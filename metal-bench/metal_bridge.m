#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

@interface MetalBench : NSObject
@property (strong) id<MTLDevice> device;
@property (strong) id<MTLCommandQueue> queue;
@property (strong) id<MTLComputePipelineState> fused;
@property (strong) id<MTLComputePipelineState> silu;
@property (strong) id<MTLComputePipelineState> multiply;
@property (strong) id<MTLBuffer> gate;
@property (strong) id<MTLBuffer> value;
@property (strong) id<MTLBuffer> intermediate;
@property (strong) id<MTLBuffer> output;
@property NSUInteger count;
@end

@implementation MetalBench
@end

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        fprintf(stderr, "Metal function not found: %s\n", name.UTF8String);
        return nil;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> result = [device newComputePipelineStateWithFunction:function error:&error];
    if (!result) {
        fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    }
    return result;
}

void *metal_bench_create(const char *source_path, const float *gate, const float *value, size_t count) {
    @autoreleasepool {
        MetalBench *bench = [MetalBench new];
        bench.device = MTLCreateSystemDefaultDevice();
        bench.queue = [bench.device newCommandQueue];
        if (!bench.queue) {
            fprintf(stderr, "Could not create a Metal command queue.\n");
            return NULL;
        }

        NSError *error = nil;
        NSString *path = [NSString stringWithUTF8String:source_path];
        NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
        if (!source) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return NULL;
        }
        id<MTLLibrary> library = [bench.device newLibraryWithSource:source options:nil error:&error];
        if (!library) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return NULL;
        }

        bench.fused = pipeline(bench.device, library, @"fused_swiglu");
        bench.silu = pipeline(bench.device, library, @"apply_silu");
        bench.multiply = pipeline(bench.device, library, @"multiply");
        if (!bench.fused || !bench.silu || !bench.multiply) {
            return NULL;
        }

        NSUInteger bytes = count * sizeof(float);
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        bench.gate = [bench.device newBufferWithBytes:gate length:bytes options:shared];
        bench.value = [bench.device newBufferWithBytes:value length:bytes options:shared];
        bench.output = [bench.device newBufferWithLength:bytes options:shared];
        bench.intermediate = [bench.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!bench.gate || !bench.value || !bench.output || !bench.intermediate) {
            fprintf(stderr, "Could not allocate Metal buffers.\n");
            return NULL;
        }

        bench.count = count;
        printf("Metal device: %s\n", bench.device.name.UTF8String);
        fflush(stdout);
        return (__bridge_retained void *)bench;
    }
}

void metal_bench_destroy(void *handle) {
    CFRelease(handle);
}

int metal_bench_run(void *handle, int fused, size_t repetitions, double *gpu_seconds, float *output) {
    @autoreleasepool {
        MetalBench *bench = (__bridge MetalBench *)handle;
        id<MTLCommandBuffer> commands = [bench.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (!encoder) {
            fprintf(stderr, "Could not create a Metal compute encoder.\n");
            return 0;
        }

        MTLSize grid = MTLSizeMake(bench.count, 1, 1);
        MTLSize group = MTLSizeMake(256, 1, 1);
        [encoder setBuffer:bench.output offset:0 atIndex:2];
        if (fused) {
            [encoder setComputePipelineState:bench.fused];
            [encoder setBuffer:bench.gate offset:0 atIndex:0];
            [encoder setBuffer:bench.value offset:0 atIndex:1];
            for (size_t i = 0; i < repetitions; i++) {
                [encoder dispatchThreads:grid threadsPerThreadgroup:group];
            }
        } else {
            for (size_t i = 0; i < repetitions; i++) {
                [encoder setComputePipelineState:bench.silu];
                [encoder setBuffer:bench.gate offset:0 atIndex:0];
                [encoder setBuffer:bench.intermediate offset:0 atIndex:1];
                [encoder dispatchThreads:grid threadsPerThreadgroup:group];

                [encoder setComputePipelineState:bench.multiply];
                [encoder setBuffer:bench.intermediate offset:0 atIndex:0];
                [encoder setBuffer:bench.value offset:0 atIndex:1];
                [encoder dispatchThreads:grid threadsPerThreadgroup:group];
            }
        }
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];

        if (commands.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "Metal command buffer failed: %s\n", commands.error.localizedDescription.UTF8String);
            return 0;
        }
        *gpu_seconds = commands.GPUEndTime - commands.GPUStartTime;
        if (output) {
            memcpy(output, bench.output.contents, bench.count * sizeof(float));
        }
        return 1;
    }
}
