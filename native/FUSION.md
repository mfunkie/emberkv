# Fused Metal kernels and draft verification

Apple M4 Pro, 48 GB of unified memory, Glimmer 1.5 30B Q4_K. 20 December 2026.

The new prepared build increased median prefill by 3.8% and output by 11.7% over commit `80ee19e`. Median request time fell by 7.6%. Both prepared builds reported 19,935,264,768 bytes of initial Metal allocations. These figures exclude later cache growth.

| Native build | Prefill (tok/s) | Output (tok/s) | First model token (s) | Request (s) |
|---|---:|---:|---:|---:|
| Previous · [1](results/fusion/before1.json) · [2](results/fusion/before2.json) | 129.2 | 34.3 | 3.679 | 7.430 |
| Fused · [1](results/fusion/after1.json) · [2](results/fusion/after2.json) | 134.1 | 38.3 | 3.544 | 6.866 |
| [Fused, linear draft](results/fusion/linear.json) | 131.6 | 35.6 | 3.611 | 7.181 |
| [Fused, compact weights](results/fusion/compact.json) | 118.6 | 35.2 | 4.007 | 7.612 |

The [client](bench.py) ran one server at a time. Each process had an empty disk cache. The first pair ran the previous build first. The second pair reversed the order. The first two rows show the median of all six job-log requests for each build. The last two rows each cover three requests. The linear draft disables alternate proposals. The compact profile uses the original GGUF layout with alternate proposals.

Each job had 626 prompt tokens. The server reused 149, 151 and 151 tokens from memory. No job used a disk snapshot. Prefill counts only new tokens and includes the cache write. Output excludes the first token. Request time excludes server startup. The 128-token budget includes internal tokens. The third job used the full budget before it produced visible text on every build.

Both prepared builds returned the same 855 token IDs in the extended run and the same 471 IDs in the repeat. The target accepted 44 of 326 alternate proposals across the six timed jobs. All runs passed the arithmetic and recall checks. The context limit was 1,048,560 tokens. These tests did not fill it.

## Additional prompts

The first pair also ran two new prompts after the standard suite. Both builds generated 192 tokens per prompt. These observations do not enter the medians above.

| Request | Prompt tokens | Cached | Previous (s) | Fused (s) | Previous output (tok/s) | Fused output (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| Rust interval merge | 173 | 149 | 5.723 | 5.469 | 34.9 | 36.7 |
| Inventory report | 1,712 | 149 | 16.387 | 15.477 | 49.1 | 55.0 |

The Rust request had just 24 new prompt tokens. Its first token took 260 ms with the new build and 250 ms with the previous build. The inventory request had 1,563 new prompt tokens. Its first token took 12.01 seconds with the new build and 12.50 seconds with the previous build. Each prompt ran once per build. The samples are too small to establish a general speed or quality ranking.

## What changed

- [Target attention](src/attention.metal) now normalizes queries and keys, applies local RoPE and writes both cache arrays in one dispatch. Adjacent SIMD lanes exchange values to produce the next projection's packed input directly.
- [Residual and activation kernels](src/ops.metal) combine the output norm, residual addition, next input norm and Q4_K input conversion. A separate fused kernel computes SwiGLU in the order that the down projection consumes.
- [Draft kernels](src/draft.metal) combine the convolution and residual addition. One dispatch handles query and key normalization, split-half RoPE and cache updates.
- The [scheduler](src/gpu.rs) stops the final transformer block after its KV writes on prefill chunks that need no output. The last draft feature tap precedes this block.
- The [128-token kernel](src/project.metal) shares a 16 × 256 weight tile across eight SIMD groups. Each group handles 16 tokens. Each tile needs one conversion from Q4_K to FP16. The kernel retains the previous eight FP32 partial sums and their order. It runs on prepared matrices with at least 4,096 output rows.

### Draft verification

The [branch selector](src/branches.rs) uses one eight-row tile. Row zero contains the current token. The draft proposes a seven-token path. The selector can replace up to three low-probability tail positions with alternatives at earlier positions. It ranks these paths with the draft's 16-candidate shortlist. A proposal cannot replace its own ancestor.

The target checks all rows in one pass. Each alternative sees its own prefix and itself. The attention kernel uses logical positions for RoPE and separate physical cache slots. The server accepts an alternative only if its token equals the target prediction at the first mismatch. It copies that row into the linear history for both models. The cache test checks all 52 target layers and five draft layers across a ring boundary.

Exact prompt lookup starts with seven proposals. A full match raises the next limit to 15 and then 31. A partial match resets the limit to seven. This avoids a 32-row verification pass for a short match.

### Experiments that did not ship

- A 15-token draft reduced the median output rate to 24.6 tok/s in an exploratory run. The default remains seven.
- Six alternate threadgroup orders had little effect on the 128-token matrix test.
- The first residual kernel changed one token in the 471-token trace. Explicit rounding before the residual addition restored the previous result.
- A shared-weight kernel with sequential accumulation also changed one token. The final kernel keeps the eight original partitions.

## Correctness and Pi

Each weight layout passed 29 ordinary Rust tests and the separate full-model cache test. The latter compared the target and draft rows byte for byte after a branch crossed the ring boundary. It also compared the next draft proposal and target prediction. The Metal tests covered six fused query and cache cases, 24 branch rows and 27 CPU attention comparisons. The [llama.cpp check](reference.sh) selected token 328 on both engines. The last layer had cosine similarity 0.99999616 on the 96-token reference sequence.

The [restart test](results/fusion/restart.json) restored 4,297 of 4,329 tokens from disk in 350 ms. The first model token took 0.894 seconds after the restart, including the restore. The first request without a cache took 34.73 seconds to reach its first token. Both questions returned CEDAR. These numbers exclude the server startup time. macOS could retain file pages.

Two fresh [Pi sessions](results/fusion/pi.json) sent `Hi!` with only the read tool available. The client measured 14.071 seconds from CLI launch to the first visible text on the first request. The repeat took 0.908 seconds. Pi reused 1,444 of 1,445 prompt tokens. A separate Pi tool request read the Cargo manifest and returned `emberkv-native`.

The [previous Pi test](results/silicon/pi.json) took 13.689 seconds and 0.772 seconds, respectively. These single observations came from separate sessions several hours apart. The greeting test showed no latency improvement.

## Reproduce

Follow the [setup instructions](README.md). Use the repository root. Stop other local model servers. The comparison needs a copy of the native release executable from `80ee19e` at `target/native-prepared-before`. Omit the `prepared-before` case to test only the new build.

```sh
native/build.sh
cargo test --manifest-path native/Cargo.toml --release --locked
PREPACK_Q4=1 cargo test --manifest-path native/Cargo.toml --release --locked
PREPACK_Q4=1 cargo test --manifest-path native/Cargo.toml --release --locked committed_leaf_matches -- --ignored
native/quant-test/run.sh
native/mv-test/run.sh
native/attn-test/check.sh
PREPACK_Q4=1 native/reference.sh
KV_METRICS=1 TRACE_IDS=1 .venv/bin/python native/bench.py --extended prepared-before prepared
```

Save the result files and server logs from `target/` before the second run. The benchmark overwrites files for each profile. The trace contains generated token IDs. Use this option only for synthetic tests.

```sh
KV_METRICS=1 TRACE_IDS=1 .venv/bin/python native/bench.py prepared prepared-before prepared-linear native
PREPACK_Q4=1 CONTEXT=1048560 LOOKUP=1 .venv/bin/python native/restart.py
```

Start the prepared server with `PREPACK_Q4=1 ./run-native-kv serve`. Use `DRAFT_TREE=0` to disable alternate proposals. Both profiles retain the fused kernels and adaptive prompt lookup.
