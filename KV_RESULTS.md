# Persistent KV benchmark on the Apple M4 Pro (48 GB)

I used the Rust engine with the same Q4_K weights, Q4_1 target cache, DFlash 7, batch size 512 and Metal kernel for every test. Each request used a fresh server process. The server had 1,048,560 context slots. The longest prompt had 3,380 tokens.

The test placed a key in the middle of 200 job records. The first four requests required MAPLE. The final test changed the route near the start and the key to PINE. The client checked the answer and disk reuse separately.

The first token time includes the cache read or write. It excludes model startup. The model can produce internal tokens before the first visible word. HTTP time includes the complete reply. Decode speed counts all model tokens after the first token.

| Test | Startup (s) | First token (s) | HTTP (s) | Restored tokens | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| cold | 9.004 | 27.500 | 30.49 | 0 | 23.1 |
| first_persistent | 1.654 | 28.178 | 31.145 | 0 | 23.3 |
| identical_restart | 1.402 | 0.719 | 3.929 | 3345 | 21.5 |
| changed_question | 1.424 | 0.719 | 1.841 | 3345 | 29.4 |
| early_document_change | 1.519 | 28.712 | 31.546 | 0 | 21.9 |

The first save took 98 ms and used 131.4 MiB. The repeat request restored 3,345 tokens in 81 ms. It processed 33 new tokens. The cold prefill rate was 122.9 tok/s. The repeat request processed its short tail at 52.3 tok/s. Cache reuse reduced the work by 99%. It did not increase the raw prefill rate.

The identical request cut first token time by a factor of 38.2. The full HTTP reply took 7.8 times less time. Each case ran once. The operating system could retain files in RAM between processes. No test included a reboot or a million-token prompt.

The separate offline test restored 157 tokens from a file. The test then damaged a copy of the draft state in a temporary directory. The engine detected the checksum error, discarded the entry and processed the entire prompt. Both requests returned CEDAR.

## Repeat the tests

Stop other model servers first. Run these commands from the Rust engine directory.

```sh
cargo build --release
../.venv/bin/python -B kv_bench.py
./kv-offline-test.sh
```

The benchmark writes target/kv-bench.jsonl. See [the recorded data](tuning/kv-bench.jsonl) for this run.
