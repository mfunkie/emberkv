# CPU and GPU synchronization on the M4 Pro

EmberKV Native, Meta Muse Glimmer 1.5 30B Q4_K, Apple M4 Pro with 48 GB of unified memory. 20 December 2026.

The largest gains came from server startup and exact prompt repeats. On new requests, the first token arrived 33 ms sooner. The full request took about the same time. Output speed fell by 1.3% in this sample.

## New requests

| Native build | Prefill (tok/s) | Output (tok/s) | First model token (s) | Full request (s) |
|---|---:|---:|---:|---:|
| [Previous](https://github.com/mfunkie/emberkv/commit/d821f5cc9c4d203ed46ca6786b05df21432772af) · [run 1](results/sync/before1.json) · [run 2](results/sync/before2.json) | 135.04 | 39.08 | 3.522 | 6.772 |
| New · [run 1](results/sync/after1.json) · [run 2](results/sync/after2.json) | 136.19 | 38.56 | 3.489 | 6.783 |

The [client](bench.py) ran the previous build first. It reversed the order for the second pair. Each process had a new disk cache. Both builds used prepared weights, seven draft proposals, alternate paths, prompt lookup and FP16 KV. The context limit was 1,048,560 tokens. These tests did not fill that window.

Each cell shows the median of six job-log requests per build. Each job had 626 prompt tokens. The three jobs reused 149, 151 and 151 tokens from memory. None used a disk snapshot. The server counts only new prompt tokens for prefill. Output speed excludes the first token. Request time excludes startup. The 128-token limit includes internal tokens. The third job reached this limit without visible text on both builds.

The previous build completed its disk write before the first token. The new build can overlap that write with the first verification pass. This changes which phase includes the write. The full request includes all work in both cases. Small variations in GPU speed can exceed the difference between these builds.

### Two additional prompts

The first pair also ran these requests once each. Each produced 192 tokens. These requests do not enter the medians.

| Request | New prompt tokens | Previous (s) | New (s) | Previous output (tok/s) | New output (tok/s) |
|---|---:|---:|---:|---:|---:|
| Rust interval merge | 24 | 5.273 | 5.579 | 38.03 | 35.97 |
| Inventory report | 1,563 | 15.094 | 15.200 | 57.50 | 57.60 |

## Startup and exact repeats

The [startup and repeat test](sync_bench.py) alternated the order of the two builds over four launches each. It measured launch to the first successful model-list request. The operating system could retain model pages. The first launch of the new build took 4.491 seconds. The other three took 3.068 to 3.087 seconds. See the [individual measurements](results/sync/startup.json).

| Median | Previous | New | Change |
|---|---:|---:|---:|
| Server startup | 3.792 s | 3.078 s | −18.8% |
| First model token on an exact repeat | 76.82 ms | 0.42 ms | −76.40 ms |
| Full response on an exact repeat | 891 ms | 813 ms | −8.8% |

Each server received the same 166-token arithmetic prompt seven times. The table excludes the first request. The new server reused all 166 input tokens and the first prediction. Both builds produced 37 output tokens per response. A change from 13 + 24 to 14 + 24 reduced reuse to 152 tokens. Both builds changed the answer from 37 to 38. The first model token can precede visible text in Pi.

## What changed

- The [loader](src/gpu.rs) keeps one conversion in flight. Metal retains the source and destination buffers until the conversion ends. The CPU can read the next tensor. The loader checks each command before it releases the model for use.
- The [scheduler](src/gpu.rs) can submit four prompt blocks of 128 tokens each. Each block has its own token buffer. Consecutive commands share a Metal queue. The CPU checks every command before it reads the results or reuses the buffers.
- The [Metal selector](src/selector.metal) finds the top 16 draft logits per position. It computes transition scores for all possible predecessors in that list. One SIMD group selects the path and up to three alternate tokens. The target then reads the token IDs and logical positions in the same command buffer. The target still decides which tokens to accept. Set `GPU_DRAFT=0` to use the CPU selector.
- The [cache](src/cache.rs) can save a completed prefix after the first draft command starts. The CPU reads only the prefix. The GPU writes only subsequent rows. A bound on the 4,096-row ring protects the last 2,048 rows of the prefix.
- The [server](src/main.rs) retains one greedy prediction for the last successful prompt. It requires identical token IDs, the same prompt length and a valid cache window. It discards the prediction before any change to the cache. It generates the rest of the reply as usual.

Initial Metal allocations rose from 19,935,264,768 to 19,936,034,816 bytes. These figures exclude later cache growth and memory outside Metal.

## Cost of synchronization

An instrumented trial used the Rust interval prompt and a 224-token output limit. The original build submitted 62 draft commands and 64 target commands. The combined path used two prompt commands and 62 draft-and-target commands. Both produced the same response. Metal timestamps showed median gaps of 0.54 ms after the draft and 0.28 ms after the target on full tiles. The GPU spent about 90 ms on the two passes. This left less than 1% of the cycle available from the gaps alone.

The [paired test](src/sync_test.rs) isolates the draft change within the new executable. It evaluates each position twice and alternates which method runs first. Both methods use the same weights and prefix. Each pair must produce identical proposal IDs, branch positions and target predictions before the test advances. The test excludes four warmup pairs. Each interval includes CPU work, GPU work and the final wait. It excludes disk and HTTP work.

| Weight layout | CPU selector, two commands | GPU selector, one command | Median time saved per pair | Faster GPU runs |
|---|---:|---:|---:|---:|
| Prepared | 90.945 ms | 90.690 ms | 0.260 ms | 48 of 60 |
| Compact | 102.902 ms | 102.593 ms | 0.266 ms | 45 of 60 |

The two time columns show medians. The savings column uses the median of [individual differences](results/sync/paired.json). The small time savings in this test did not produce a consistent increase in end-to-end output speed.

I also tested two changes to the draft score scale. One improved the median on the job logs but slowed three of four other requests. I retained the original scale. Explicit Metal threadgroup size hints had no clear benefit.

## Correctness and Pi

Both builds returned the same 855 output token IDs in the extended run and the same 471 in the second run. The arithmetic and recall checks passed.

Each layout passed 33 ordinary Rust tests and three full-model tests. The [cache test](src/cache.rs) compared four queued prompt blocks with serial evaluation. It compared the entire checkpoint file byte for byte as a draft crossed the ring boundary. The [branch test](src/branches.rs) checked one, seven and 15 proposals. The Metal tests covered quantization, matrix-vector products and attention. The llama.cpp reference and the new engine chose token 328. The final layer had cosine similarity 0.99999616.

The [restart test](results/sync/restart.json) restored 4,297 of 4,329 tokens in 296 ms. The first model token arrived after 1.585 seconds, including the restore. The initial 4,330-token request without a cache took 35.651 seconds to reach its first token. Both questions returned CEDAR. These figures exclude server startup. The operating system could retain file pages.

Two [Pi CLI sessions](results/sync/pi.json) sent `Hi!` with only the read tool available. The first visible text arrived 13.226 seconds after CLI launch in the first session and 0.702 seconds after launch in the second. The second session reused all 1,445 prompt tokens. The full replies took 13.525 and 1.000 seconds. The server was already active for both requests. A separate request used the read tool on the native Cargo manifest and returned `emberkv-native`.

## Reproduce

Follow the [native setup guide](README.md). Run these commands from the repository root with no other model server active. The previous build requires the release executable from commit `d821f5c` at `target/native-prepared-before`. For a single build, omit the previous profile and the `--before` argument. The throughput script replaces each profile's result file on the next run.

```sh
native/build.sh
KV_METRICS=1 TRACE_IDS=1 .venv/bin/python native/bench.py --extended prepared-before prepared
cp target/prepared-results.json target/after1.json
cp target/prepared-before-results.json target/before1.json
KV_METRICS=1 TRACE_IDS=1 .venv/bin/python native/bench.py prepared prepared-before
.venv/bin/python native/sync_bench.py --before target/native-prepared-before
cargo test --locked --release --manifest-path native/Cargo.toml
PREPACK_Q4=1 cargo test --locked --release --manifest-path native/Cargo.toml
PREPACK_Q4=1 cargo test --locked --release --manifest-path native/Cargo.toml -- --ignored --nocapture --test-threads=1
PREPACK_Q4=0 cargo test --locked --release --manifest-path native/Cargo.toml -- --ignored --nocapture --test-threads=1
native/quant-test/run.sh
native/mv-test/run.sh
native/attn-test/check.sh
PREPACK_Q4=1 native/reference.sh
PREPACK_Q4=1 CONTEXT=1048560 LOOKUP=1 .venv/bin/python native/restart.py
```

Use `TRACE_IDS` only for non-sensitive test prompts. It writes generated token IDs to the server log. The reference test requires the original llama.cpp backend.
