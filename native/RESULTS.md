# EmberKV Native benchmark

The native Rust and Metal backend runs the complete model. The current EmberKV backend retains a speed advantage on this Mac. Meta produced the most output tokens per second.

## Same prompts on an Apple M4 Pro with 48 GB

| Server | Prefill (tok/s) | Decode (tok/s) | First model token (s) | Request (s) |
|---|---:|---:|---:|---:|
| [EmberKV Native](results/native-results.json) | 87.2 | 18.5 | 5.45 | 12.33 |
| [EmberKV with llama.cpp](results/current-results.json) | 115.9 | 28.3 | 4.10 | 8.58 |
| [Meta Muse Inference](results/meta-results.json) | 112.3 | 32.9 | 4.23 | 8.27 |

[The client](bench.py) ran the servers separately on the same Mac. Each server received an arithmetic warmup, three synthetic job logs and a recall check. Each table cell shows the median across the three different logs. The client ran each log once per server. Server startup falls outside the table.

The job prompts contained 626 tokens. All three servers reused the same 149 to 151 tokens in memory. None of the timed prompts had a disk cache hit. The Rust profiles include cache writes in prefill time. The client requested greedy selection, low reasoning effort and 128 output tokens. The engines count internal tokens. The third log reached the limit without visible answer text on every server. These are throughput tests. They do not measure completed code quality.

All three servers returned 37 for the arithmetic test and WILLOW for the recall test. The two Rust engines used the same Q4_K target and draft files, seven draft proposals and prompt lookup. The native engine uses FP16 K/V throughout. The current engine uses Q4_1 for global attention and FP16 for local attention. Meta uses its own INT4 package, draft policy and cache format. Each server reports its own prefill and decode rates. The client measures total request time.

## Without the draft model

| Backend | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| [Native](results/direct-results.json) | 96.9 | 11.9 |
| [llama.cpp](results/plain-results.json) | 116.6 | 15.6 |

The development runs used 8,192 context slots, FP16 K/V and no persistent cache or lookup. Both used the same three job prompts. The native run preceded the circular cache change. The larger native profile increases decode throughput at the cost of extra prompt work.

## Numerical checks

[The reference test](reference.sh) uses a 96-token sequence. It compares the last row of three residual tensors with llama.cpp. It also checks the first greedy prediction. This checks a local layer, a global layer and the final layer. It does not prove equivalence for all tokens or context lengths.

| Layer index | Attention | Cosine similarity |
|---|---|---:|
| 0 | Local | 0.999999997 |
| 3 | Global | 0.999999962 |
| 51 | Global | 0.999999542 |

Both engines chose token 328. Separate Metal tests checked the Q4_K projections, embeddings, attention, circular buffer wrap and BF16 projection against CPU results.

## Restart test

[The native cache test](results/restart.json) placed a key near job 95 in a report with 260 records. The first request used 4,330 tokens and took 52.43 seconds to produce its first model token. The cache write took 112 ms. The file used 172.6 MiB.

A fresh process received a different question about the same report. It restored 4,297 of 4,329 tokens in 317 ms. The first model token took 1.44 seconds. Both requests returned CEDAR. The server had a limit of 1,048,560 positions. The test crossed the 4,096-row circular buffer boundary. It did not test a million-token prompt. The times exclude model startup. macOS could retain file pages between processes.

## Pi integration

A fresh Pi session requested the package name through the native server. Pi called its read tool on the native Cargo manifest and returned `emberkv-native`. This test used the read tool only. The original server remains the default.
