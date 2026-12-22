# Long-context attention on the M4 Pro

EmberKV Native, Meta Muse Glimmer 1.5 30B Q4_K with DFlash2, Apple M4 Pro (20 GPU cores) with 48 GB of unified memory. 22 December 2026.

A new attention kernel makes passes at 100,000 tokens 1.7 times as fast. The weights also stay in GPU memory between requests, which removes a stall after a pause. Short prompts gain little. All output token IDs match the [previous build](https://github.com/mfunkie/emberkv/commit/7813257d202ea67be648174eaa6c2ac4368eba8d).

## Pass time by context position

| Position | Decode pass before (ms) | After (ms) | 128-token prefill before (ms) | After (ms) |
|---:|---:|---:|---:|---:|
| 8,192 | 105 | 98 | 1,117 | 1,041 |
| 32,768 | 133 | 106 | 1,488 | 1,164 |
| 100,000 | 219 | 127 | 2,646 | 1,519 |

A decode pass includes the draft model and eight target rows. The [test](src/sync_test.rs) alternated both attention kernels in one process ([log](results/long-context/depth.txt)). "Before" uses the previous target attention kernel inside the new build. The rows before each position were zero-filled, so these are pass times, not a benchmark of a real 100,000-token document.

The matrix kernel starts at 1,024 visible keys. The log predates that cutoff. It used 512 keys, where a decode pass took 1.25 ms longer than with the previous kernel.

## Whole requests

| Test | Before | After |
|---|---:|---:|
| Reply with two tokens, 4 s after the last one (ms) | 368 | 181 |
| 11,225-token document, prefill (tok/s) | 122.7 | 128.0 and 129.2 |
| 11,225-token document, output (tok/s) | 36.2 | 37.5 and 39.2 |
| Three job prompts, output (tok/s) | 39.15 | 39.23 |

Three pairs of servers ran ten short prompts each. Output speed rose by a median of 3.3% across the 30 matched requests. The medians per pair were +3.4%, +5.3% and 0.0%. The GPU slowed by about 5% as the machine warmed up, which is larger than the effect. Treat the gain on short prompts as small. The first pair used an earlier version of the kernel and the second used the 512-key cutoff. The document ran once before and twice after, also on those two versions.

## Changes

- **Matrix attention.** The [kernel](src/attention.metal) multiplies eight queries by eight keys at a time as 8 x 8 matrices. Two SIMD groups split each head. The smaller state per thread keeps more groups active. Value loads start before the key products, which hides their latency. The kernel splits the keys into shares, so a single draft tile can occupy all GPU cores.
- **Results do not depend on the draft.** Key steps sit at absolute positions, and a second stage handles the last 8 to 23 keys of each row in logical order. A row gets the same bits wherever a draft tree places it. The first version lacked this property and failed the branch cache test.
- **Independent projections overlap.** A concurrent encoder with explicit barriers saves 1.45 ms per decode pass. It was faster in 100 of 100 pairs.
- **Resident weights.** macOS releases idle GPU memory after one to two seconds. The next pass then took about 230 ms longer. A [residency set](src/residency.rs) holds the weights until three minutes after the last request. About 17 GB stays wired during that time. This needs macOS 15.
- **Paired draft attention.** Two query heads share each key and value load. The [check](attn-test/draft-pair.sh) confirms identical output bits.

## Experiments without a gain

- **12 or 16 draft rows.** A second tile raises the draft from 13.3 to 21.6 ms, about 9% of a pass. Sixteen rows saved about 3% of the passes.
- **Wider verification.** Rows 1 to 8 cost 76 ms together. Rows 9 to 16 add 60 ms.
- **Calibrated draft selector.** It needed [403 passes](results/long-context/calibrated-selector.json) on the 11 prompts. The current rule needed 404.
- **Smaller draft vocabulary.** The first 65,536 IDs plus the control tokens covered 91.6% of the sampled tokens. The projection takes only 3.5 ms.
- **Other matrix kernel shapes.** Eleven shapes for the Q4_K verification kernel were no faster.

## Verification

- The three pairs matched all 4,869 output tokens by SHA-256 digest per request.
- The [target alone](results/long-context/target.json) produced the same 855 tokens with the draft and lookup off.
- Both weight layouts passed 36 standard Rust tests and three model tests. New tests compare the kernel with a scalar FP64 softmax at up to 60,003 keys, and require identical bits for every tile alignment.
- A restarted server restored 4,297 tokens from disk and returned `CEDAR`.

The kernel changes the disk cache fingerprint. The server creates new snapshots after the upgrade.

## Run the measurements

Stop every other model server first. Two loaded models exceed the GPU memory limit, and Metal commands then fail. Check for a launch agent that restarts the server.

```sh
export PREPACK_Q4=1
cd native
POS=100000 ROWS=0 VARIANTS=10 cargo test --release paired_variants -- --ignored --nocapture
POS=100000 ROWS=128 ROUNDS=3 VARIANTS=10 cargo test --release paired_variants -- --ignored --nocapture
cargo test --release pass_overhead -- --ignored --nocapture
```
