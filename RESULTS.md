# Glimmer 1.5 on Apple M4 Pro, 48 GB

All runs used the same seven prompts, greedy selection, low reasoning effort, a 1,048,560-token limit, and one request at a time. Each run used the official Meta model in its native format. Meta used ExecuTorch INT4. Rust used GGUF Q4_K with the llama.cpp Metal backend. Both kept the local attention cache in F16 and the global cache in four bits. The numbers after Rust give the maximum DFlash proposals per step.

## Median of three 626-token prompts

Each prompt produced 192 tokens. Each engine reused 149 to 151 input tokens. These rates exclude cached tokens. First token includes internal reasoning. Total time includes the local HTTP request.

| Engine | Prefill tok/s | Output tok/s | First token (s) | Total (s) |
|---|---:|---:|---:|---:|
| Meta | 109.9 | 32.8 | 4.329 | 10.178 |
| Rust 7 | 125.2 | 24.6 | 3.795 | 11.573 |
| Rust 15 | 121.2 | 18.9 | 3.922 | 13.940 |

## Individual requests

| Engine | Test | Prompt | Cached | Output | Prefill tok/s | Output tok/s | First token (s) | Total (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Meta | warmup | 164 | 0 | 42 | 89.1 | 60.1 | 1.850 | 2.556 |
| Meta | logging | 626 | 149 | 192 | 110.6 | 32.8 | 4.315 | 10.178 |
| Meta | retry | 626 | 151 | 192 | 106.9 | 35.9 | 4.451 | 9.810 |
| Meta | testing | 626 | 151 | 192 | 109.9 | 29.6 | 4.329 | 10.820 |
| Meta | scaling | 2418 | 151 | 192 | 113.0 | 21.2 | 20.067 | 29.117 |
| Meta | chat0 | 940 | 149 | 40 | 103.6 | 41.0 | 7.640 | 8.618 |
| Meta | chat1 | 940 | 939 | 37 | — | 43.4 | 0.222 | 1.078 |
| Rust 7 | warmup | 164 | 149 | 29 | — | 32.4 | 0.258 | 1.124 |
| Rust 7 | logging | 626 | 149 | 192 | 125.7 | 25.0 | 3.796 | 11.427 |
| Rust 7 | retry | 626 | 151 | 192 | 125.2 | 24.6 | 3.795 | 11.573 |
| Rust 7 | testing | 626 | 151 | 192 | 125.2 | 23.5 | 3.795 | 11.928 |
| Rust 7 | scaling | 2418 | 151 | 192 | 116.3 | 19.6 | 19.497 | 29.225 |
| Rust 7 | chat0 | 940 | 0 | 42 | 115.9 | 26.7 | 8.114 | 9.649 |
| Rust 7 | chat1 | 940 | 939 | 42 | — | 27.5 | 0.068 | 1.562 |
| Rust 15 | warmup | 164 | 0 | 29 | 101.2 | 18.8 | 1.627 | 3.121 |
| Rust 15 | logging | 626 | 149 | 192 | 126.4 | 18.9 | 3.775 | 13.905 |
| Rust 15 | retry | 626 | 151 | 192 | 121.2 | 19.1 | 3.922 | 13.940 |
| Rust 15 | testing | 626 | 151 | 192 | 118.5 | 17.5 | 4.009 | 14.915 |
| Rust 15 | scaling | 2418 | 151 | 192 | 116.9 | 17.1 | 19.394 | 30.562 |
| Rust 15 | chat0 | 940 | 0 | 42 | 117.3 | 22.9 | 8.022 | 9.809 |
| Rust 15 | chat1 | 940 | 939 | 42 | — | 23.5 | 0.067 | 1.813 |

The warmup does not affect the median. The scaling case uses 2,418 input tokens. The two chat cases repeat the same question. All engines returned the expected numbers on the arithmetic checks. The chat output lengths vary. A dash indicates fewer than 20 new prompt tokens.

These tests measure two complete software stacks. They do not isolate Rust from the effects of the backend, quantization, or speculative decoding. The engines use their own internal timers. The HTTP timer uses the same client clock for all tests. The 1M limit is a configuration value. No test processed one million tokens. These short runs exclude T3 Code, model startup, and tool calls.
