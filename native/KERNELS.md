# Q4_K matrix kernels on the M4 Pro

EmberKV Native with Meta Muse Glimmer 1.5 30B Q4_K. Apple M4 Pro with 48 GB of unified memory. 20 December 2026.

The prepared layout now uses 144 bytes per 256 weights. The previous layout used 160 bytes. This change saved 1.69 GiB in the initial Metal allocation. It did not change the GGUF files, the quantization precision or the context limit.

## Full requests

| Metric | [Previous build](https://github.com/mfunkie/emberkv/commit/62fb2f9b912bdec33325d8deb8a59fe47eaaeb4c) | New build | Change |
|---|---:|---:|---:|
| Prefill (tok/s) | 136.87 | 137.78 | +0.67% |
| Output (tok/s) | 38.88 | 39.80 | +2.38% |
| First model token (s) | 3.474 | 3.448 | -0.75% |
| Full request (s) | 6.7535 | 6.7710 | +0.26% |
| Initial Metal allocation (GiB) | 18.567 | 16.876 | -9.11% |

The [benchmark](bench.py) used the same prepared profile as Pi. Both builds used seven draft proposals, alternate proposals, prompt lookup, FP16 KV and a 1,048,560-token context limit. The tests did not fill this window.

Each build ran 12 job requests across four fresh server processes. The previous build ran first in pairs 1 and 3. The new build ran first in pairs 2 and 4. Each server used a separate empty disk cache. Each process had one warmup. The speed and time rows show medians across all 12 requests. Each process reported the same initial allocation for its build. Each job had 626 prompt tokens. The three jobs reused 149, 151 and 151 tokens from memory. No job used a disk snapshot.

Prefill counts only new input tokens. Output speed excludes the first token. The 128-token budget includes internal tokens. Both builds hit that limit without visible text on the third job. The full request includes the local HTTP exchange and excludes server startup. The Metal allocation excludes later cache growth and memory outside Metal. These measurements apply to this machine. GPU load and clock speed can affect small differences.

The third pair had a slowdown. The new build processed 126.94 input tokens per second versus 136.91 for the previous build. Its full request took 7.049 s versus 6.723 s. The table includes all runs. Small changes in the pooled medians do not establish a consistent speedup.

The new build finished sooner in nine of the 12 matched requests. The median time saved per matched request was 129 ms. That comparison pairs the same job within each run before it takes the median. The full request row above compares the two independent medians.

Two extra requests ran once per build in the first pair. On the Rust request with 24 new tokens the first token took 250 ms before and 200 ms after. The entire request took 5.225 s before and 5.012 s after. The inventory request had 1,563 new tokens. It took 14.877 s before and 14.890 s after. Neither request contributes to the job medians.

## Short prompts

The [client](bench.py) alternated the first word to preserve only the common template. It verified the exact number of new tokens and requested one output token. Each row gives the median time to the first model token across six requests per build. A negative change means less time.

| New tokens | Previous (ms) | New (ms) | Change |
|---:|---:|---:|---:|
| 24 | 257.8 | 207.5 | -19.5% |
| 32 | 265.6 | 259.0 | -2.5% |
| 40 | 391.9 | 330.6 | -15.6% |
| 72 | 642.7 | 579.9 | -9.8% |
| 88 | 761.4 | 701.0 | -7.9% |
| 91 | 753.9 | 722.4 | -4.2% |
| 104 | 878.3 | 795.4 | -9.4% |
| 112 | 880.9 | 845.7 | -4.0% |
| 120 | 1027.7 | 915.6 | -10.9% |
| 128 | 971.9 | 948.2 | -2.4% |

The results varied between runs. At 128 tokens the new build took 3.3% longer in pair 2. The direction reversed in pair 3. The previous build alone moved from 932 to 981 ms. This variation exceeds the combined difference at 128 tokens. The 24-token and 40-token gains held in both orders.

The largest observed benefit occurred when the last group contains eight tokens or fewer. A full 128-token batch already shared weights in the previous build. It cannot benefit from the shorter final group.

## Isolated Metal checks

An exploratory test interleaved the old and new Metal kernels on the same queue. It used synthetic Q4_K weights, prepacked input, two warmup rounds and seven timed rounds in shuffled order. Each [matrix time](results/kernels/matrices.json) is the median GPU time per dispatch. All output values matched. The test excludes the initial conversion, activation packing and the HTTP server.

| Tokens | Previous (ms) | New (ms) |
|---:|---:|---:|
| 8 | 1.287 | 1.243 |
| 16 | 2.321 | 2.298 |
| 91 | 13.208 | 12.814 |
| 112 | 15.393 | 15.180 |
| 128 | 16.988 | 16.981 |

Each row sums six projection medians. It counts 6,656 to 19,968 twice, 19,968 to 6,656 once, 6,656 to 4,096 twice, and 4,096 to 6,656 once. This approximates the large projections in one layer. It excludes attention, the two small KV projections and other operations. The 128-token result is effectively unchanged.

## Implementation

- The [Metal converter](src/project.metal) groups eight rows into a 1,152-byte tile. Its 128-byte header holds the original FP16 bases and the six-bit scales and minima. In each row, each of three words holds four six-bit values and two bits per byte from the fourth set. Four 256-byte planes hold the unchanged weight codes.
- The matrix kernels extract two four-bit weights with a single 32-bit mask. They reconstruct the FP16 scale and minimum and preserve the order of the eight FP32 partial sums.
- Six to eight SIMD groups can share a decoded tile on wide projections. Two alternating buffers in threadgroup memory let one barrier per block protect both the read and the next write. Each group decodes both halves of a weight plane.
- The [Rust dispatcher](src/gpu.rs) splits a final group of one to eight tokens from any full 16-token groups. It passes offsets into the same input and output buffers. The packed activation needs no second copy.

A 148-byte candidate used a separate FP16 base array. It saved 1.27 GiB, with little change in full request speed. The final layout packs all metadata into the original space. Tests also covered alternative tile widths, work distribution, loop unroll factors and bit extraction.

## Checks and measurements

The four paired runs matched all 2,332 output token IDs, including warmups, recall, calibration and short prompts. The [summary](results/kernels/summary.json) includes the counts and SHA-256 of the space-separated decimal IDs per pair. Each test used greedy selection. The synthetic matrix test compared the active FP32 bits against a full raw matrix and checked for writes beyond the last token. It covered 25 batch sizes for prepared weights and 23 for the compact matrix path. The compact profile uses a separate vector kernel for one and two tokens.

Both profiles passed 33 regular tests and three model tests each. The CPU quantization, vector and attention checks passed. The llama.cpp reference and the new build selected token 328. The cosine similarity exceeded 0.99999 at layers 0, 3 and 51.

The [restart test](results/kernels/restart.json) restored 4,297 tokens and returned `CEDAR`. A new build has a different cache fingerprint. It must create new snapshots. The [Pi test](results/kernels/pi.json) used the read tool profile. The first visible text took 12.351 s for a fresh greeting and 0.728 s on an exact repeat. This was one pair of requests. Pi also read the native package manifest through the tool and returned `emberkv-native`.

| Pair | Previous | New | Extra test |
|---|---|---|---|
| 1 | [Jobs](results/kernels/before1.json) | [Jobs](results/kernels/after1.json) | Rust and inventory |
| 2 | [Jobs](results/kernels/before2.json) · [Sizes](results/kernels/before2-tiles.json) | [Jobs](results/kernels/after2.json) · [Sizes](results/kernels/after2-tiles.json) | Three requests per size |
| 3 | [Jobs](results/kernels/before3.json) · [Sizes](results/kernels/before3-tiles.json) | [Jobs](results/kernels/after3.json) · [Sizes](results/kernels/after3-tiles.json) | Three requests per size |
| 4 | [Jobs](results/kernels/before4.json) | [Jobs](results/kernels/after4.json) | Standard jobs and recall |

## Reproduce the server benchmarks

Build the previous revision with `native/build.sh`. Save the release binary at `native/target/release/emberkv-native` as `target/native-prepared-before` in the new checkout. Use the same model files. Stop any server on ports 8765 and 8766. From the new repository root, run these commands.

```sh
native/build.sh
export TRACE_IDS=1 KV_METRICS=1
.venv/bin/python native/bench.py --extended prepared-before prepared
.venv/bin/python native/bench.py --tiles prepared prepared-before
.venv/bin/python native/bench.py --tiles prepared-before prepared
.venv/bin/python native/bench.py prepared prepared-before
```

Save the JSON results and server logs under `target/` after each command. The next command overwrites the files for each profile. Use synthetic requests for token traces. The logs contain model output.
