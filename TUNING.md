# Glimmer on the M4 Pro

## Verified Python edit

The client requested one function rename. It compared the output syntax tree with the expected tree. It never executed model output. The table shows one request per configuration after warmup. Times exclude model startup. The output count includes internal reasoning.

| Configuration | Correct | Output tokens | Output tok/s | Seconds | Accepted lookup tokens |
|---|---|---:|---:|---:|---:|
| Meta | True | 169 | 67.8 | 3.430 | — |
| Rust baseline | True | 170 | 49.2 | 4.229 | 0 |
| Lookup 7 | True | 170 | 46.6 | 4.423 | 78 |
| Packed + lookup 7 | True | 170 | 52.0 | 4.042 | 78 |
| Packed + lookup 7 + adaptive | True | 170 | 52.0 | 4.041 | 78 |
| Packed + lookup 15 | True | 170 | 53.4 | 3.952 | 84 |
| Packed + lookup 31 | True | 170 | 54.6 | 3.883 | 87 |

The baseline here includes the NEON greedy selector. The initial 256-token copy test did not finish the requested edit. This report excludes that test.

## General workload

The short rows show medians across three 626-token prompts. Each request produced 192 tokens. The long row uses one 2,418-token prompt. The servers reused 149 to 151 prompt tokens. All three runs used the 1,048,560-token limit and one active request. The tests did not fill the entire context. Meta and the original Rust rows use the earlier comparison logs. The two stacks can produce different output text.

| Engine | Prompt | Prefill tok/s | Output tok/s | First token (s) | Total (s) |
|---|---:|---:|---:|---:|---:|
| Meta | 626 | 109.9 | 32.8 | 4.329 | 10.178 |
| Meta | 2418 | 113.0 | 21.2 | 20.067 | 29.117 |
| Original Rust | 626 | 125.2 | 24.6 | 3.795 | 11.573 |
| Original Rust | 2418 | 116.3 | 19.6 | 19.497 | 29.225 |
| Rust reuse | 626 | 126.1 | 27.9 | 3.769 | 10.608 |
| Rust reuse | 2418 | 118.3 | 22.4 | 19.172 | 27.686 |

## Verification

The packed Metal projection passed 18 numerical checks. The maximum relative RMS error was below 0.00000031 on the sampled dots. The CPU selector passed 1,024 comparisons. Seven Rust tests passed. These checks do not guarantee token parity across every model response.

The implementation adapts the idea of a second source of proposals from [erisinky](https://github.com/Eriskii/erisinky). The main model verifies all proposals. No positional cache stitching or expert pruning is active. The results do not measure T3 Code or Pi.

