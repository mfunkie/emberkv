#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { head_dim = 128, q_heads = 32, kv_heads = 2, batches = 32 };
enum { q_width = q_heads * head_dim, kv_width = kv_heads * head_dim, max_tokens = 8192 + batches };
enum { ring_tokens = 4096 };

struct attention_path {
    const char *name;
    const char *symbol;
    unsigned groups;
    unsigned threads;
};

static const struct attention_path paths[] = {
    {"base", "glimmer_attention", q_heads, 128},
    {"pair", "glimmer_attention_pair", q_heads / 2, 256},
    {"tiled", "glimmer_attention_prefill", kv_heads, 128},
};
enum { path_count = sizeof(paths) / sizeof(paths[0]) };

static void attention_args(id<MTLComputeCommandEncoder> compute, const struct attention_path *path,
                           const uint32_t params[4]) {
    const uint32_t routes[8] = {0};
    const BOOL pair = strcmp(path->symbol, "glimmer_attention_pair") == 0;
    if (pair) [compute setBytes:&routes length:sizeof(routes) atIndex:5];
    [compute setBytes:params length:4 * sizeof(uint32_t) atIndex:pair ? 6 : 5];
}

static float sample(uint32_t index, uint32_t seed) {
    uint32_t bits = (index + seed) * 2654435761u;
    bits = (bits ^ (bits >> 15)) * 2246822519u;
    return (float)(bits & 65535u) / 32768.0f - 1.0f;
}

static id<MTLBuffer> new_buffer(id<MTLDevice> device, size_t bytes) {
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        fprintf(stderr, "Metal buffer allocation failed\n");
        exit(1);
    }
    return buffer;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *symbol) {
    NSError *error = nil;
    id<MTLFunction> fn = [library newFunctionWithName:symbol];
    id<MTLComputePipelineState> state = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (state == nil) {
        fprintf(stderr, "Pipeline %s failed: %s\n", symbol.UTF8String, error.localizedDescription.UTF8String);
        exit(1);
    }
    return state;
}

static void reference_norm(float *values, const float *weight, unsigned position, BOOL rope) {
    float sum = 0;
    for (unsigned d = 0; d < head_dim; ++d) {
        sum += values[d] * values[d];
    }
    const float multiplier = 1.0f / sqrtf(sum / head_dim + 1e-5f);
    for (unsigned d = 0; d < head_dim; ++d) {
        values[d] = values[d] * multiplier * weight[d];
    }
    if (!rope) {
        return;
    }
    for (unsigned d = 0; d < head_dim; d += 2) {
        const float angle = position * powf(500000.0f, -((float)d / head_dim));
        const float sine = sinf(angle), cosine = cosf(angle);
        const float a = values[d], b = values[d + 1];
        values[d] = a * cosine - b * sine;
        values[d + 1] = a * sine + b * cosine;
    }
}

static float reference_attention_error(
    const float *result, const float *queries, const float *gate,
    const _Float16 *keys, const _Float16 *values,
    unsigned position, unsigned window, BOOL use_gate
) {
    float max_error = 0;
    for (unsigned row = 0; row < batches; ++row) {
        const unsigned end = position + row + 1;
        const unsigned start = window > 0 && end > window ? end - window : 0;
        for (unsigned head = 0; head < q_heads; ++head) {
            const unsigned kv_head = head / (q_heads / kv_heads);
            const unsigned query_offset = row * q_width + head * head_dim;
            float scores[max_tokens], maximum = -INFINITY, denominator = 0;
            float output[head_dim] = {0};

            for (unsigned key = start; key < end; ++key) {
                const unsigned kv_offset = key * kv_width + kv_head * head_dim;
                float dot = 0;
                for (unsigned d = 0; d < head_dim; ++d) {
                    dot += queries[query_offset + d] * keys[kv_offset + d];
                }
                scores[key] = dot / sqrtf(head_dim);
                maximum = fmaxf(maximum, scores[key]);
            }
            for (unsigned key = start; key < end; ++key) {
                const unsigned kv_offset = key * kv_width + kv_head * head_dim;
                const float p = expf(scores[key] - maximum);
                denominator += p;
                for (unsigned d = 0; d < head_dim; ++d) {
                    output[d] += p * values[kv_offset + d];
                }
            }
            for (unsigned d = 0; d < head_dim; ++d) {
                float expected = output[d] / denominator;
                if (use_gate) {
                    expected /= 1.0f + expf(-gate[query_offset + d]);
                }
                const float actual = result[query_offset + d];
                if (!isfinite(actual)) {
                    return INFINITY;
                }
                max_error = fmaxf(max_error, fabsf(expected - actual));
            }
        }
    }
    return max_error;
}

static void encode_qk_norm(
    id<MTLComputeCommandEncoder> compute, id<MTLComputePipelineState> state,
    id<MTLBuffer> input, id<MTLBuffer> norm,
    unsigned heads, unsigned n, unsigned position, BOOL rope
) {
    uint32_t params[4] = {heads, n, position, rope};
    [compute setComputePipelineState:state];
    [compute setBuffer:input offset:0 atIndex:0];
    [compute setBuffer:norm offset:0 atIndex:1];
    [compute setBytes:params length:sizeof(params) atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(heads, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void encode_kv_write(
    id<MTLComputeCommandEncoder> compute, id<MTLComputePipelineState> state,
    id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> kc, id<MTLBuffer> vc,
    unsigned n, unsigned position, BOOL local
) {
    uint32_t params[4] = {n, position, local, 0};
    [compute setComputePipelineState:state];
    [compute setBuffer:k offset:0 atIndex:0];
    [compute setBuffer:v offset:0 atIndex:1];
    [compute setBuffer:kc offset:0 atIndex:2];
    [compute setBuffer:vc offset:0 atIndex:3];
    [compute setBytes:params length:sizeof(params) atIndex:4];
    [compute dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(kv_width, 1, 1)];
}

static BOOL check_qkv(
    id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library,
    unsigned n, unsigned position, BOOL local, BOOL key_only
) {
    id<MTLBuffer> q = new_buffer(device, n * q_width * sizeof(float));
    id<MTLBuffer> reference_q = new_buffer(device, q.length);
    id<MTLBuffer> k = new_buffer(device, n * kv_width * sizeof(float));
    id<MTLBuffer> reference_k = new_buffer(device, k.length);
    id<MTLBuffer> v = new_buffer(device, k.length);
    id<MTLBuffer> q_norm = new_buffer(device, head_dim * sizeof(float));
    id<MTLBuffer> k_norm = new_buffer(device, q_norm.length);
    const unsigned cache_rows = local ? ring_tokens : position + n + 1;
    const unsigned cache_count = cache_rows * kv_width;
    id<MTLBuffer> kc = new_buffer(device, cache_count * sizeof(_Float16));
    id<MTLBuffer> vc = new_buffer(device, kc.length);
    id<MTLBuffer> reference_kc = new_buffer(device, kc.length);
    id<MTLBuffer> reference_vc = new_buffer(device, vc.length);

    for (unsigned i = 0; i < head_dim; ++i) {
        ((float *)q_norm.contents)[i] = 1.0f + sample(i, 1) / 2.0f;
        ((float *)k_norm.contents)[i] = 1.0f + sample(i, 9) / 2.0f;
    }
    for (unsigned i = 0; i < n * q_width; ++i) {
        ((float *)q.contents)[i] = ((float *)reference_q.contents)[i] = sample(i, 2);
    }
    for (unsigned i = 0; i < n * kv_width; ++i) {
        ((float *)k.contents)[i] = ((float *)reference_k.contents)[i] = sample(i, 4);
        ((float *)v.contents)[i] = sample(i, 5);
    }
    for (unsigned i = 0; i < cache_count; ++i) {
        ((_Float16 *)kc.contents)[i] = ((_Float16 *)reference_kc.contents)[i] = (_Float16)3;
        ((_Float16 *)vc.contents)[i] = ((_Float16 *)reference_vc.contents)[i] = (_Float16)-3;
    }

    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> compute = [command computeCommandEncoder];
    id<MTLComputePipelineState> norm = pipeline(device, library, @"glimmer_qk_norm");
    const unsigned query_heads = key_only ? 0 : q_heads;
    if (query_heads > 0) {
        encode_qk_norm(compute, norm, reference_q, q_norm, query_heads, n, position, local);
    }
    encode_qk_norm(compute, norm, reference_k, k_norm, kv_heads, n, position, local);
    encode_kv_write(compute, pipeline(device, library, @"glimmer_write_kv"),
                    reference_k, v, reference_kc, reference_vc, n, position, local);

    [compute setComputePipelineState:pipeline(device, library, @"glimmer_qkv")];
    NSArray<id<MTLBuffer>> *buffers = @[q, k, v, q_norm, k_norm, kc, vc];
    for (unsigned i = 0; i < buffers.count; ++i) {
        [compute setBuffer:buffers[i] offset:0 atIndex:i];
    }
    uint32_t params[4] = {query_heads, n, position, local};
    const uint32_t routes[8] = {0};
    [compute setBytes:&routes length:sizeof(routes) atIndex:7];
    [compute setBytes:params length:sizeof(params) atIndex:8];
    [compute dispatchThreadgroups:MTLSizeMake(query_heads + kv_heads, n, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [compute endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "QKV GPU command failed: %s\n", command.error.localizedDescription.UTF8String);
        return NO;
    }

    float q_error = 0, k_error = 0;
    for (unsigned i = 0; i < n * q_width; ++i) {
        const float actual = ((float *)q.contents)[i];
        const float expected = ((float *)reference_q.contents)[i];
        q_error = fmaxf(q_error, isfinite(actual) ? fabsf(actual - expected) : INFINITY);
    }
    for (unsigned i = 0; i < cache_count; ++i) {
        const float actual = ((_Float16 *)kc.contents)[i];
        const float expected = ((_Float16 *)reference_kc.contents)[i];
        k_error = fmaxf(k_error, isfinite(actual) ? fabsf(actual - expected) : INFINITY);
    }
    const BOOL values_match = memcmp(vc.contents, reference_vc.contents, vc.length) == 0;
    printf("glimmer_qkv n=%u position=%u local=%d key_only=%d max_abs_error query=%g key=%g values_match=%d\n",
           n, position, local, key_only, q_error, k_error, values_match);
    return q_error <= (key_only ? 0.0f : 1e-5f) && k_error <= 0.002f && values_match;
}

static BOOL check_tree(
    id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library,
    unsigned position, unsigned window, BOOL use_gate
) {
    enum { tree_rows = 8, spine_rows = 5 };
    // Include a second branch with a child and grandchild of its own.
    const unsigned parents[tree_rows] = {0, 0, 1, 2, 3, 1, 5, 6};
    const unsigned depths[tree_rows] = {0, 1, 2, 3, 4, 2, 3, 4};
    const BOOL local = window != 0;
    const unsigned cache_rows = local ? ring_tokens : position + tree_rows;
    id<MTLComputePipelineState> qkv = pipeline(device, library, @"glimmer_qkv");
    id<MTLComputePipelineState> attention = pipeline(device, library, @"glimmer_attention_pair");
    id<MTLBuffer> q = new_buffer(device, tree_rows * q_width * sizeof(float));
    id<MTLBuffer> k = new_buffer(device, tree_rows * kv_width * sizeof(float));
    id<MTLBuffer> v = new_buffer(device, k.length);
    id<MTLBuffer> gate = new_buffer(device, q.length);
    id<MTLBuffer> norm = new_buffer(device, head_dim * sizeof(float));
    id<MTLBuffer> result = new_buffer(device, q.length);
    id<MTLBuffer> kc = new_buffer(device, cache_rows * kv_width * sizeof(_Float16));
    id<MTLBuffer> vc = new_buffer(device, kc.length);
    id<MTLBuffer> tree_q = new_buffer(device, q.length);
    id<MTLBuffer> tree_result = new_buffer(device, result.length);
    id<MTLBuffer> tree_kc = new_buffer(device, kc.length);
    id<MTLBuffer> tree_vc = new_buffer(device, vc.length);
    uint32_t tree_routes[8] = {0};
    for (unsigned row = spine_rows; row < tree_rows; ++row) {
        tree_routes[row] = (tree_routes[parents[row]] << 3) | (row - depths[row]);
    }
    for (unsigned d = 0; d < head_dim; ++d) {
        ((float *)norm.contents)[d] = 1.0f + sample(d, 1) / 2.0f;
    }

    BOOL pass = YES;
    // Compare each branch against the same tokens in a linear sequence.
    for (unsigned variant = 0; variant < 2 + tree_rows - spine_rows; ++variant) {
        const BOOL is_tree = variant == 0;
        const BOOL is_spine = variant == 1;
        const unsigned leaf = variant < 2 ? 0 : spine_rows + variant - 2;
        const unsigned n = is_tree ? tree_rows : is_spine ? spine_rows : depths[leaf] + 1;
        uint32_t routes[8] = {0};
        if (is_tree) memcpy(routes, tree_routes, sizeof(routes));
        id<MTLBuffer> queries = is_tree ? tree_q : q;
        id<MTLBuffer> keys = is_tree ? tree_kc : kc;
        id<MTLBuffer> values = is_tree ? tree_vc : vc;
        id<MTLBuffer> output = is_tree ? tree_result : result;

        for (unsigned row = 0; row < n; ++row) {
            unsigned source = row;
            if (variant >= 2) {
                source = leaf;
                while (depths[source] > row) source = parents[source];
            }
            for (unsigned d = 0; d < q_width; ++d) {
                ((float *)queries.contents)[row * q_width + d] = sample(source * q_width + d, 2);
                ((float *)gate.contents)[row * q_width + d] = sample(source * q_width + d, 3);
            }
            for (unsigned d = 0; d < kv_width; ++d) {
                ((float *)k.contents)[row * kv_width + d] = sample(source * kv_width + d, 4);
                ((float *)v.contents)[row * kv_width + d] = sample(source * kv_width + d, 5);
            }
        }
        memset(output.contents, 0xff, output.length);
        memset(keys.contents, 0xff, keys.length);
        memset(values.contents, 0xff, values.length);
        for (unsigned token = 0; token < position; ++token) {
            const unsigned slot = local ? token % ring_tokens : token;
            for (unsigned d = 0; d < kv_width; ++d) {
                ((_Float16 *)keys.contents)[slot * kv_width + d] = (_Float16)sample(token * kv_width + d, 6);
                ((_Float16 *)values.contents)[slot * kv_width + d] = (_Float16)sample(token * kv_width + d, 7);
            }
        }

        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> compute = [command computeCommandEncoder];
        [compute setComputePipelineState:qkv];
        NSArray<id<MTLBuffer>> *qkv_buffers = @[queries, k, v, norm, norm, keys, values];
        for (unsigned i = 0; i < qkv_buffers.count; ++i) {
            [compute setBuffer:qkv_buffers[i] offset:0 atIndex:i];
        }
        uint32_t qkv_params[4] = {q_heads, n, position, local};
        [compute setBytes:&routes length:sizeof(routes) atIndex:7];
        [compute setBytes:qkv_params length:sizeof(qkv_params) atIndex:8];
        [compute dispatchThreadgroups:MTLSizeMake(q_heads + kv_heads, n, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [compute setComputePipelineState:attention];
        NSArray<id<MTLBuffer>> *attention_buffers = @[queries, keys, values, gate, output];
        for (unsigned i = 0; i < attention_buffers.count; ++i) {
            [compute setBuffer:attention_buffers[i] offset:0 atIndex:i];
        }
        uint32_t attention_params[4] = {n, position, window, use_gate};
        [compute setBytes:&routes length:sizeof(routes) atIndex:5];
        [compute setBytes:attention_params length:sizeof(attention_params) atIndex:6];
        [compute dispatchThreadgroups:MTLSizeMake(q_heads / 2, n, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [compute endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "Tree GPU command failed: %s\n", command.error.localizedDescription.UTF8String);
            return NO;
        }
        if (is_tree) {
            continue;
        }

        for (unsigned row = is_spine ? 0 : n - 1; row < n; ++row) {
            const unsigned tree_row = is_spine ? row : leaf;
            const unsigned tree_slot = (position + tree_row) % cache_rows;
            const unsigned chain_slot = (position + row) % cache_rows;
            float q_error = 0, k_error = 0, attention_error = 0;
            for (unsigned d = 0; d < q_width; ++d) {
                const unsigned actual = tree_row * q_width + d;
                const unsigned expected = row * q_width + d;
                const float q_diff = ((float *)tree_q.contents)[actual] - ((float *)q.contents)[expected];
                const float diff = ((float *)tree_result.contents)[actual] - ((float *)result.contents)[expected];
                q_error = fmaxf(q_error, isfinite(q_diff) ? fabsf(q_diff) : INFINITY);
                attention_error = fmaxf(attention_error, isfinite(diff) ? fabsf(diff) : INFINITY);
            }
            for (unsigned d = 0; d < kv_width; ++d) {
                const float diff = ((_Float16 *)tree_kc.contents)[tree_slot * kv_width + d]
                                 - ((_Float16 *)kc.contents)[chain_slot * kv_width + d];
                k_error = fmaxf(k_error, isfinite(diff) ? fabsf(diff) : INFINITY);
            }
            const BOOL values_match = memcmp(
                (_Float16 *)tree_vc.contents + tree_slot * kv_width,
                (_Float16 *)vc.contents + chain_slot * kv_width, kv_width * sizeof(_Float16)
            ) == 0;
            printf("tree position=%u window=%u gate=%d row=%u depth=%u max_abs_error query=%g key=%g attention=%g values_match=%d\n",
                   position, window, use_gate, tree_row, row, q_error, k_error, attention_error, values_match);
            pass &= q_error <= 1e-5f && k_error <= 0.002f && attention_error < 0.001f && values_match;
        }
    }
    return pass;
}

static BOOL check(
    id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library,
    unsigned position, unsigned window, BOOL use_gate, BOOL rope, const struct attention_path *path
) {
    id<MTLBuffer> q = new_buffer(device, batches * q_width * sizeof(float));
    id<MTLBuffer> k = new_buffer(device, batches * kv_width * sizeof(float));
    id<MTLBuffer> v = new_buffer(device, batches * kv_width * sizeof(float));
    id<MTLBuffer> norm = new_buffer(device, head_dim * sizeof(float));
    id<MTLBuffer> gate = new_buffer(device, q.length);
    id<MTLBuffer> result = new_buffer(device, q.length);
    const unsigned cache_tokens = window ? ring_tokens : position + batches;
    id<MTLBuffer> kc = new_buffer(device, cache_tokens * kv_width * sizeof(_Float16));
    id<MTLBuffer> vc = new_buffer(device, kc.length);
    float expected_q[batches * q_width], expected_k[batches * kv_width], weight[head_dim];
    static _Float16 expected_kc[max_tokens * kv_width], expected_vc[max_tokens * kv_width];

    for (unsigned i = 0; i < head_dim; ++i) {
        ((float *)norm.contents)[i] = weight[i] = 1.0f + sample(i, 1) / 2.0f;
    }
    for (unsigned i = 0; i < batches * q_width; ++i) {
        ((float *)q.contents)[i] = expected_q[i] = sample(i, 2);
        ((float *)gate.contents)[i] = sample(i, 3);
    }
    for (unsigned i = 0; i < batches * kv_width; ++i) {
        ((float *)k.contents)[i] = expected_k[i] = sample(i, 4);
        ((float *)v.contents)[i] = sample(i, 5);
    }
    for (unsigned i = 0; i < position * kv_width; ++i) {
        const unsigned physical = window ? i % (ring_tokens * kv_width) : i;
        ((_Float16 *)kc.contents)[physical] = expected_kc[i] = (_Float16)sample(i, 6);
        ((_Float16 *)vc.contents)[physical] = expected_vc[i] = (_Float16)sample(i, 7);
    }
    for (unsigned row = 0; row < batches; ++row) {
        for (unsigned head = 0; head < q_heads; ++head) {
            reference_norm(expected_q + row * q_width + head * head_dim, weight, position + row, rope);
        }
        for (unsigned head = 0; head < kv_heads; ++head) {
            reference_norm(expected_k + row * kv_width + head * head_dim, weight, position + row, rope);
        }
    }
    for (unsigned i = 0; i < batches * kv_width; ++i) {
        expected_kc[position * kv_width + i] = (_Float16)expected_k[i];
        expected_vc[position * kv_width + i] = (_Float16)((float *)v.contents)[i];
    }

    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> compute = [command computeCommandEncoder];
    id<MTLComputePipelineState> norm_state = pipeline(device, library, @"glimmer_qk_norm");
    encode_qk_norm(compute, norm_state, q, norm, q_heads, batches, position, rope);
    encode_qk_norm(compute, norm_state, k, norm, kv_heads, batches, position, rope);
    encode_kv_write(compute, pipeline(device, library, @"glimmer_write_kv"), k, v, kc, vc,
                    batches, position, window != 0);

    [compute setComputePipelineState:pipeline(device, library, @(path->symbol))];
    [compute setBuffer:q offset:0 atIndex:0];
    [compute setBuffer:kc offset:0 atIndex:1];
    [compute setBuffer:vc offset:0 atIndex:2];
    [compute setBuffer:gate offset:0 atIndex:3];
    [compute setBuffer:result offset:0 atIndex:4];
    uint32_t attention_params[4] = {batches, position, window, use_gate};
    attention_args(compute, path, attention_params);
    [compute dispatchThreadgroups:MTLSizeMake(path->groups, batches, 1)
             threadsPerThreadgroup:MTLSizeMake(path->threads, 1, 1)];
    [compute endEncoding];
    [command commit];
    [command waitUntilCompleted];

    if (command.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU command failed: %s\n", command.error.localizedDescription.UTF8String);
        return NO;
    }
    float q_error = 0, k_error = 0, value_error = 0;
    for (unsigned i = 0; i < batches * q_width; ++i) {
        const float actual = ((float *)q.contents)[i];
        q_error = fmaxf(q_error, isfinite(actual) ? fabsf(actual - expected_q[i]) : INFINITY);
    }
    for (unsigned i = position * kv_width; i < (position + batches) * kv_width; ++i) {
        const unsigned physical = window ? i % (ring_tokens * kv_width) : i;
        const float actual_key = ((_Float16 *)kc.contents)[physical];
        const float actual_value = ((_Float16 *)vc.contents)[physical];
        k_error = fmaxf(k_error, isfinite(actual_key) ? fabsf(actual_key - expected_kc[i]) : INFINITY);
        value_error = fmaxf(value_error, isfinite(actual_value) ? fabsf(actual_value - expected_vc[i]) : INFINITY);
    }
    const float attention_error = reference_attention_error(
        result.contents, expected_q, gate.contents, expected_kc, expected_vc, position, window, use_gate
    );
    printf("%s position=%u window=%u gate=%d rope=%d max_abs_error query=%g key=%g value=%g attention=%g\n",
           path->symbol, position, window, use_gate, rope, q_error, k_error, value_error, attention_error);
    return q_error < 1e-4f && k_error < 0.0025f && value_error == 0 && attention_error < 0.001f;
}

static double measure(
    id<MTLCommandQueue> queue, id<MTLComputePipelineState> state,
    NSArray<id<MTLBuffer>> *buffers, uint32_t n, uint32_t position, uint32_t window,
    const struct attention_path *path
) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> compute = [command computeCommandEncoder];
    [compute setComputePipelineState:state];
    for (unsigned i = 0; i < buffers.count; ++i) {
        [compute setBuffer:buffers[i] offset:0 atIndex:i];
    }
    uint32_t params[4] = {n, position, window, 1};
    attention_args(compute, path, params);
    [compute dispatchThreadgroups:MTLSizeMake(path->groups, n, 1)
             threadsPerThreadgroup:MTLSizeMake(path->threads, 1, 1)];
    [compute endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU command failed: %s\n", command.error.localizedDescription.UTF8String);
        exit(1);
    }
    return (command.GPUEndTime - command.GPUStartTime) * 1000.0;
}

static double median(double *values, unsigned count) {
    for (unsigned i = 1; i < count; ++i) {
        for (unsigned j = i; j > 0 && values[j] < values[j - 1]; --j) {
            double value = values[j];
            values[j] = values[j - 1];
            values[j - 1] = value;
        }
    }
    return values[count / 2];
}

static void bench(
    id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library,
    uint32_t n, uint32_t position, uint32_t window, unsigned first_path, unsigned last_path
) {
    id<MTLBuffer> q = new_buffer(device, n * q_width * sizeof(float));
    id<MTLBuffer> gate = new_buffer(device, q.length);
    id<MTLBuffer> result = new_buffer(device, q.length);
    const unsigned cache_tokens = window ? ring_tokens : position + n;
    id<MTLBuffer> kc = new_buffer(device, cache_tokens * kv_width * sizeof(_Float16));
    id<MTLBuffer> vc = new_buffer(device, kc.length);
    for (unsigned i = 0; i < n * q_width; ++i) {
        ((float *)q.contents)[i] = sample(i, 2);
        ((float *)gate.contents)[i] = sample(i, 3);
    }
    for (unsigned i = 0; i < (position + n) * kv_width; ++i) {
        const unsigned physical = window ? i % (ring_tokens * kv_width) : i;
        ((_Float16 *)kc.contents)[physical] = (_Float16)sample(i, 6);
        ((_Float16 *)vc.contents)[physical] = (_Float16)sample(i, 7);
    }
    NSArray<id<MTLBuffer>> *buffers = @[q, kc, vc, gate, result];
    enum { repeats = 9 };
    id<MTLComputePipelineState> states[path_count];
    double timings[path_count][repeats];
    const unsigned selected_count = last_path - first_path;
    for (unsigned p = first_path; p < last_path; ++p) {
        states[p] = pipeline(device, library, @(paths[p].symbol));
        measure(queue, states[p], buffers, n, position, window, &paths[p]);
    }
    for (unsigned i = 0; i < repeats; ++i) {
        // Rotate which pipeline runs first to reduce order bias.
        for (unsigned j = 0; j < selected_count; ++j) {
            const unsigned p = first_path + (i + j) % selected_count;
            timings[p][i] = measure(queue, states[p], buffers, n, position, window, &paths[p]);
        }
    }
    printf("n=%u position=%u window=%u", n, position, window);
    for (unsigned p = first_path; p < last_path; ++p) {
        printf(" %s=%.4f ms", paths[p].name, median(timings[p], repeats));
    }
    printf("\n");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@"native/src/attention.metal" encoding:NSUTF8StringEncoding error:&error];
        id<MTLLibrary> library = source ? [device newLibraryWithSource:source options:nil error:&error] : nil;
        if (library == nil) {
            fprintf(stderr, "Metal library failed: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        const BOOL timing = argc > 1 && strcmp(argv[1], "bench") == 0;
        unsigned first_path = 0, last_path = path_count;
        if (argc == 3) {
            while (first_path < path_count && strcmp(argv[2], paths[first_path].name) != 0) {
                ++first_path;
            }
            last_path = first_path + 1;
        }
        if (argc > 3 || first_path == path_count || (argc > 1 && !timing && strcmp(argv[1], "check") != 0)) {
            fprintf(stderr, "Usage: %s [check|bench [base|pair|tiled]]\n", argv[0]);
            return 2;
        }
        if (timing) {
            const unsigned sizes[] = {1, 8, 32, 128};
            for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
                const unsigned n = sizes[i];
                bench(device, queue, library, n, 384, 0, first_path, last_path);
                bench(device, queue, library, n, 2048, 2048, first_path, last_path);
            }
            bench(device, queue, library, 8, 768, 0, first_path, last_path);
            bench(device, queue, library, 8, 8192, 0, first_path, last_path);
            bench(device, queue, library, 8, 8192, 2048, first_path, last_path);
            return 0;
        }
        BOOL pass = check_qkv(device, queue, library, 1, 0, NO, NO);
        pass &= check_qkv(device, queue, library, 7, ring_tokens + 5, NO, NO);
        pass &= check_qkv(device, queue, library, 8, 193, YES, NO);
        pass &= check_qkv(device, queue, library, batches, ring_tokens - 2, YES, NO);
        pass &= check_qkv(device, queue, library, batches, ring_tokens + 5, NO, YES);
        pass &= check_qkv(device, queue, library, 7, ring_tokens - 2, YES, YES);
        for (unsigned p = first_path; p < last_path; ++p) {
            const struct attention_path *path = &paths[p];
            if (strcmp(path->name, "pair") == 0) {
                pass &= check_tree(device, queue, library, 14, 0, NO);
                pass &= check_tree(device, queue, library, 81, 17, YES);
                pass &= check_tree(device, queue, library, ring_tokens - 2, 17, YES);
            }
            pass &= check(device, queue, library, 0, 0, NO, NO, path);
            pass &= check(device, queue, library, 193, 0, YES, YES, path);
            pass &= check(device, queue, library, 81, 7, NO, YES, path);
            pass &= check(device, queue, library, 384, 0, YES, NO, path);
            pass &= check(device, queue, library, 768, 0, NO, NO, path);
            pass &= check(device, queue, library, 2048, 2048, YES, NO, path);
            pass &= check(device, queue, library, 4094, 2048, YES, NO, path);
            pass &= check(device, queue, library, 8192, 0, NO, NO, path);
            pass &= check(device, queue, library, 8192, 2048, YES, NO, path);
        }
        return pass ? 0 : 1;
    }
}
