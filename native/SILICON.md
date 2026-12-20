# EmberKV Native on Apple Silicon

Apple M4 Pro with 48 GB of unified memory, Glimmer 1.5 30B Q4_K, 20 December 2026.

The prepared layout increased median prefill by 5.3% and output by 6.3% over the previous native build. The median request took 0.38 seconds less. The prepared layout needs 1.69 GiB more Metal memory at startup. The compact layout remains the default.

| Native build | Prefill (tok/s) | Output (tok/s) | First model token (s) | Request (s) |
|---|---:|---:|---:|---:|
| Previous, `3a4a32c` · [run 1](results/silicon/before.json) · [run 2](results/silicon/before-repeat.json) | 121.8 | 31.9 | 3.90 | 7.88 |
| New, compact · [run 1](results/silicon/compact.json) | 122.5 | 32.6 | 3.88 | 7.77 |
| New, prepared · [run 1](results/silicon/prepared.json) · [run 2](results/silicon/prepared-repeat.json) | 128.2 | 33.9 | 3.71 | 7.50 |

The [client](bench.py) ran one server at a time. The first comparison used the previous build, then compact, then prepared. The repeat tested prepared first and the previous build last. Each table cell gives the median of six requests for the previous and prepared builds, or three for compact. The two prepared runs had prefill medians of 123.8 and 129.4 tok/s. The small sample cannot predict performance on other prompts or Macs.

Each server had a fresh cache directory and received one arithmetic warmup, three job logs and one recall check. All servers returned 37 and WILLOW. The table covers only the job logs. Each prompt had 626 tokens. The server reused 149, 151 and 151 tokens from memory, respectively. No timed request read a disk snapshot.

Prefill counts new prompt tokens and includes the cache write. The output rate excludes the first model token. The client measures request time after server startup. Each log used the full 128-token budget, which includes internal tokens. On every run, the third log exhausted the budget before the first visible text. This test does not assess answer quality.

All profiles used seven draft proposals, greedy selection, prompt lookup and FP16 KV. The context limit was 1,048,560 tokens. These tests did not fill that window. The [earlier comparison](TUNING.md) includes Meta Muse Inference and the llama.cpp backend.

## Pi and the persistent cache

Two [Pi CLI sessions](results/silicon/pi.json) sent `Hi!` to the same prepared server. Each used the local prompt extension and only the read tool. The first visible text arrived 13.689 seconds after CLI launch for the first request and 0.772 seconds for the repeat. The first prompt had 1,445 tokens. The repeat reused 1,444 tokens from memory. The test excludes server startup. A separate Pi request used the read tool on the native Cargo manifest and returned `emberkv-native`.

The [restart test](results/silicon/restart.json) used a report that crossed the 4,096-row cache boundary. The first request had 4,330 tokens and took 37.17 seconds to reach the first model token. A new process received a different question about the same report. It restored 4,297 of 4,329 prompt tokens from disk in 306 ms. The first model token took 0.796 seconds, including the restore. Both answers were CEDAR. This test excludes server startup. The OS could retain file pages.

## What changed

- The [GGUF reader](src/gguf.rs) uses a temporary file map to read the tensor directory. The [loader](src/gpu.rs) then reads each tensor directly into shared Metal memory at its file offset. A short read aborts the load.
- The [attention kernel](src/attention.metal) processes two query heads per group. They share a key and value load. Each half of a SIMD group processes a separate key partition. An online softmax uses one exponential per update. Two SIMD groups combine the 16 partition results for the two heads.
- The [matrix kernels](src/project.metal) split the dot product across eight SIMD groups for both short and long batches. A group computes 16 output rows for eight or 16 tokens. The previous 32-row kernel remains in the test suite.
- The optional weight conversion keeps the four-bit codes. It calculates FP16 scale and offset pairs once and arranges eight rows together. A block occupies 160 bytes instead of 144. The token embedding retains its GGUF layout. The original model files never change.
- The [draft selector](src/draft.rs) compares 16 scores with the cutoff in one block. It skips the block if no candidate qualifies. It inserts the other scores in token order to preserve ties.

In the [isolated GPU test](results/silicon/attention.txt), eight tokens at position 8,192 took 0.781 ms with the former direct attention kernel and 0.508 ms with paired heads. At position 2,048 with the local window, the same batch took 0.200 and 0.126 ms. The test measured the median of nine dispatches per kernel. The full model also spends time on projections and draft verification.

## Memory and startup

The compact profile used 18,119,589,888 bytes of initial Metal allocations. The prepared profile used 19,935,264,768 bytes. The difference was 1.69 GiB. These values exclude later global cache growth and allocations outside Metal. The profiles use separate cache directories.

The [loader experiment](results/silicon/startup.json) used the prepared layout and measured process launch to a successful model-list request. Direct reads took 4.15 and 4.23 seconds. The file-map copy took 16.49 and 21.29 seconds. The test order was direct, mapped, mapped, direct. macOS could retain file pages. These four runs do not predict startup time after a reboot.

## Verification

Both configurations passed 23 Rust tests. Synthetic tests checked 27 attention cases against CPU results. The largest absolute error for paired attention was 0.0000544 or less. The prepared and compact matrix kernels agreed exactly for ten batch sizes. For one or two tokens, the test padded the compact input to use the matrix path. Normal compact execution uses a separate vector kernel at those sizes. The two profiles can produce different tokens.

The [llama.cpp comparison](reference.sh) selected the same first token, 328. Cosine similarity at layers 0, 3 and 51 was 0.999999942, 0.999999767 and 0.999996160, respectively. This check used a 96-token sequence.

## Reproduce the tests

Follow the [native setup instructions](README.md) first. Use the repository root. Stop the local model servers before the tests.

The optional `before` case expects a copy of the native release executable from commit `3a4a32c` at `target/native-before`. Omit that case if you only need the two new layouts. Save the result files from `target/` before you repeat a case. The reference test also requires the original llama.cpp build.

```sh
native/build.sh
native/attn-test/check.sh
native/attn-test/check.sh bench
PREPACK_Q4=1 native/reference.sh
KV_METRICS=1 .venv/bin/python native/bench.py before native prepared
PREPACK_Q4=1 CONTEXT=1048560 LOOKUP=1 .venv/bin/python native/restart.py
```

Start the prepared server for Pi with this command.

```sh
PREPACK_Q4=1 ./run-native-kv serve
```
