# EmberKV Native Metal benchmark

This report describes commit `1c75c5c`. See the [next Apple Silicon tests](SILICON.md) for the direct loader, paired attention and optional weight conversion.

Apple M4 Pro, 48 GB unified memory. Glimmer 1.5 30B. 19 December 2026.

The optimized native engine processed 39.5% more prompt tokens per second and 80.8% more output tokens per second than the original native build. Median request time fell by 4.63 seconds. The [initial benchmark](RESULTS.md) records the earlier implementation.

| Server | Prefill (tok/s) | Output (tok/s) | First model token (s) | Request (s) |
|---|---:|---:|---:|---:|
| [EmberKV Native, optimized](results/metal/native-results.json) | 121.3 | 33.3 | 3.92 | 7.73 |
| [EmberKV Native, original](results/metal/before-results.json) | 87.0 | 18.4 | 5.46 | 12.36 |
| [EmberKV with llama.cpp](results/metal/current-results.json) | 110.1 | 27.8 | 4.32 | 8.76 |
| [Meta Muse Inference](results/metal/meta-results.json) | 114.3 | 33.7 | 4.17 | 7.97 |

The [benchmark client](bench.py) ran one server at a time. It tested the original native binary from `cf727b4`, the default llama.cpp engine, the optimized native binary and Meta's local server, in that order. Each server received one arithmetic warmup, three job logs and one recall check. Each table cell shows the median for those three distinct logs. All engines returned 37 and WILLOW on the two checks.

Each log had 626 prompt tokens. The servers reused 149, 151 and 151 tokens, respectively. The native rates count only new prompt tokens and exclude the first model token from the output rate. No timed request restored a disk snapshot. Rust prefill includes the time to save the cache. Each server reports its own model timings. The client measures total wall time after server startup.

All engines used a limit of 1,048,560 positions. This test did not fill that window. Both Rust implementations used the same target and draft GGUFs, seven draft proposals, greedy selection and prompt lookup. Native used FP16 KV throughout. The default engine used Q4_1 global KV and FP16 local KV. Meta used its own INT4 package, draft policy and cache format.

The 128-token budget includes internal tokens. The third log reached the limit without a visible answer on all four servers. Different kernels can change the output and draft acceptance. The small sample gives a local speed comparison. It cannot establish a general speed ranking or answer quality.

## Pi latency

Two new Pi CLI sessions sent `Hi!` to the same server. Each session used the [Pi launcher](../pi/chat), the local prompt extension and only the read tool. The client measured the time from CLI launch to the first visible text event. These times exclude server startup. The model can produce internal tokens before Pi displays any text.

| Server | First request | Exact repeat |
|---|---:|---:|
| [Optimized native](results/metal/pi-native.json) | 14.20 s | 0.804 s |
| [Default llama.cpp](results/metal/pi-current.json) | 13.01 s | 0.807 s |

Pi sent 1,445 prompt tokens for the first request, including the system message and tool definition. Each server reused 1,444 tokens from memory for the second request. Each response used 20 output tokens. These single observations came from separate runs several hours apart. The first request was faster on the default engine in this test. The repeat took about 0.8 seconds on both. Different tools and system prompts change the token count.

The native server also passed a separate tool test. Pi read the native Cargo manifest and returned `emberkv-native`. The default Pi server still uses llama.cpp.

## Correctness and cache reuse

All 20 Rust tests passed. The CPU reference tests covered odd token counts, partial tiles, cache wrap and equal target scores. The maximum scaled error for the new packed projections was 0.001501 against a limit of 0.002. The [layer test](reference.sh) compared the last row of a 96-token sequence with llama.cpp. Both engines selected token 328. The cosine similarities at layers 0, 3 and 51 were 0.999999943, 0.999999796 and 0.999992078. The FP16 operands and the order of the sums can affect other predictions.

The [restart test](results/metal/restart.json) crossed the 4,096-row cache boundary. The first request used 4,330 prompt tokens. The first model token took 38.11 seconds. A new process received a different question about the same report. It restored 4,297 of 4,329 tokens from a 172.6 MiB snapshot in 385 ms. Its first model token took 2.28 seconds, including the restore. Both answers were CEDAR. The test excludes process startup. The OS may have retained file pages.

## Kernel selection

The [GPU scheduler](src/gpu.rs) selects a kernel from the batch size and projection width. Both models use the same Q4_K code. The model files stay in their original format.

| Tokens | Output width | Metal kernel | Work per threadgroup |
|---:|---:|---|---|
| 1–2 | All | [q4k_mv_split](src/mv.metal) | 8 output rows for one token |
| 3–8 | All | [q4k_verify](src/project.metal) | 16 rows × 8 tokens, 8 partitions along K |
| 9–16 | All | [q4k_short](src/project.metal) | 16 rows × 16 tokens, 8 partitions along K |
| 17–128 | Up to 1,024 | q4k_short | Same as above |
| 17–128 | Above 1,024 | [q4k_prefill](src/project.metal) | 32 rows × 16 tokens, one SIMD group |

The vector kernel shares each input load between two output rows. Larger batches first convert activations to a layout that matches the SIMD matrix fragments. One conversion serves the query, key, value and gate projections. A second conversion serves both feed-forward expansions. The largest temporary buffer for this operation takes 8.125 MiB. Each SIMD group extracts packed weights directly, uses FP16 operands and accumulates in FP32.

For batches of at least 32 tokens, [attention](src/attention.metal) shares a tile of 32 keys and values across 16 query heads. The original attention kernel won on small batches. For each target token, [Metal](src/argmax.metal) selects one candidate per block of 4,096 logits. [Rust](src/argmax.rs) checks the 50 candidates and resolves ties in favor of the lowest token ID.

The [prompt loop](src/main.rs) now finishes the batch that contains a cache boundary before it saves just the chosen prefix. Causal attention prevents later tokens from affecting earlier rows. The largest batch contains 128 tokens. The 4,096-row ring retains the entire 2,048-row window even after these extra writes. The cache key includes the new shaders. A process with the new build must recreate prefixes from older builds.

## Isolated GPU measurements

The projection tests use a synthetic matrix with 6,656 input columns and 19,968 output rows. The matrix timings include the activation conversion. The vector test alternates kernel order over 13 samples. The other tests use nine samples and vary the order. Each cell shows the median GPU time.

| Operation | Original | Optimized |
|---|---:|---:|
| [One-token projection](results/metal/vector.txt) | 0.366 ms | 0.305 ms |
| [Eight-token projection](results/metal/projection.txt) | 0.790 ms | 0.448 ms |
| [128-token projection](results/metal/projection.txt) | 6.623 ms | 5.093 ms |
| [128-token attention at position 2,048](results/metal/attention.txt) | 3.127 ms | 1.801 ms |

The search varied the output tile, token tile, number of partitions along K, precision of the scale calculation and activation layout. An initial 64-row tile used threadgroup memory for the inputs. A 32-row tile with a separate activation conversion was faster on this GPU. Larger token tiles lost speed. The compiler and GPU can affect these choices.

## Reproduce the tests

Use the [native setup](README.md) and the original EmberKV build. The Meta test also requires the separate local Muse launcher at `../glimmer`. Stop other inference servers first. All commands run from the repository root.

```sh
native/build.sh
cargo test --locked --release --manifest-path native/Cargo.toml
native/quant-test/run.sh
native/mv-test/run.sh
native/attn-test/check.sh
native/quant-test/run.sh bench 6656 19968
native/mv-test/run.sh bench
native/attn-test/check.sh bench
native/reference.sh
.venv/bin/python native/bench.py current native meta
CONTEXT=1048560 LOOKUP=1 .venv/bin/python native/restart.py
```

To include the original native binary, save a release build from `cf727b4` at `target/native-before`. Run `.venv/bin/python native/bench.py before current native meta`. The client writes per-request results to `target/`. Each server gets an empty temporary cache. The restart test uses the same temporary directory for both processes.
