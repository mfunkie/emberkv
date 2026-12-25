# EmberKV Native

This experimental Rust executable runs the Glimmer 1.5 30B Q4_K model on Apple Silicon. It reads the same GGUF files as EmberKV. Its production path uses no llama.cpp, ggml or C++ bridge. Rust schedules Metal commands directly. The separate test oracle uses llama.cpp.

[Coding tasks](../bench/coding/README.md) · [Pi session benchmark](PI_SESSIONS.md) · [Long-context benchmark](LONG_CONTEXT.md) · [Speculative decoding benchmark](SPECULATION.md) · [Q4_K matrix benchmark](KERNELS.md) · [CPU and GPU benchmark](SYNC.md) · [Fused Metal benchmark](FUSION.md) · [Previous Apple Silicon benchmark](SILICON.md) · [Earlier Metal benchmark](TUNING.md) · [Initial results](RESULTS.md) · [Model and project credits](../CREDITS.md)

## Start from the repository root

Use an Apple Silicon Mac with Metal, Rust, Xcode command line tools and uv. The tests used an M4 Pro with 48 GB. Stop other model servers first.

```sh
native/setup.sh
.venv/bin/python download.py
./run-native-kv ask "What is the capital of Japan?"
./run-native-kv serve
```

The setup script installs the pinned Python packages and builds a separate Rust crate. The binary embeds the Meta chat template at compile time. It reads tokenizer.json from the local Python environment at runtime. The Rust tokenizer performs text conversion. The model download script verifies both files. The native server and the original EmberKV server use the same port. Use one at a time.

The HTTP API accepts the current Pi model alias on 127.0.0.1:8766. It supports OpenAI text completions, streaming and function tools. It has no authentication. Keep it on localhost. Pi retains control of tool permissions. Pi can keep its existing provider and model ID. After the native server starts, run these commands from a second terminal.

```sh
./pi/connect.py native
./pi/chat
```

The script checks that the server identifies itself as `emberkv-native`. It sets the display name to `Muse Glimmer 1.5 30B (EmberKV Native)`. In T3 Code, select the Pi model `muse-inference/glimmer_1_5`. To return to llama.cpp, stop the native server, start `./run-kv serve` and run `./pi/connect.py rust`.

## Select a profile

- `./run-native` defaults to 8,192 positions, greedy selection, no draft and no disk cache.
- `./run-native-kv` defaults to 1,048,560 positions, seven draft proposals, exact prompt lookup and a persistent cache.
- `CONTEXT` selects a limit from 128 to 1,048,576. `DRAFT` selects zero to 15 proposals. Set `LOOKUP=0` to disable exact lookup.
- The GPU selects draft tokens by default. Set `GPU_DRAFT=0` to use the reference CPU selector. Both paths require target verification.
- With `DRAFT=7`, the [draft tree](src/branches.rs) fills seven proposal slots in order of estimated path probability. Any proposal can have children. The target verifies all seven in one batch with the anchor token. Use `DRAFT_TREE=0` for a linear draft. Other draft widths use a linear draft. Exact prompt lookup starts at seven proposals and can grow to 31 after full matches.
- `PREPACK_Q4=1 ./run-native-kv serve` converts projection weights once at startup. Each prepared block now occupies the same 144 bytes as the original Q4_K block. The default keeps the original layout. Both modes read the same GGUF files.
- `KV_METRICS=1` prints the initial Metal allocation size in bytes. This excludes later global cache growth and memory outside Metal.
- `./run-kv` still starts the original EmberKV server. It requires the separate top-level setup.

The large context limit sets a capacity. The benchmark did not fill one million positions. Global FP16 K/V storage alone requires about 13 GiB at that length. The model also needs weights, scratch buffers and local attention state. Each additional global query must inspect every earlier position. A full window can take substantial time and memory.

## Reuse a document

```sh
./run-native-kv pack README.md
./run-native-kv ask-file README.md "Which port does the server use?"
```

The server keeps the first target prediction for the last successful prompt in memory. An exact repeat can reuse that prediction if the model still has the required cache rows. A change to the prompt, even at the last token, requires a new prediction. The server still generates the rest of the response.

The server can also save the system prompt and tool definitions automatically. A hit requires identical tokens from position zero. A system prompt of up to 3,072 tokens can also be reused up to its first difference. When the date changes, the server prepares the last system prompt again after 10 idle minutes. A private subdirectory under `cache/` holds up to eight shared prefixes and four chats per configuration. The files contain unencrypted tokens and model state. Use only trusted local files. Set `KV_DIR` to a private directory for isolation. Stop the server before you delete a cache. Native and llama.cpp state files have different formats.

## Implementation

- [GGUF](src/gguf.rs) checks the directory, row widths, offsets and tensor bounds. It uses a temporary file map to read the directory. It then reads each tensor directly into a shared Metal buffer. In the prepared profile, the CPU can read the next tensor while the GPU converts the current tensor.
- [GPU execution](src/gpu.rs) runs 52 blocks with 32 query heads and two KV heads. The CPU can submit up to four 128-token prompt blocks before it waits. Each block has a separate token buffer. Local layers use adjacent-pair RoPE. Every fourth layer uses global attention without RoPE.
- [Quantized projections](src/quant.metal) use packed Q4_K matrix-vector operations and SIMD matrix tiles. The compact layout uses a [matrix-vector kernel](src/mv.metal) for one or two tokens. The [matrix kernels](src/project.metal) reuse packed activations across projections. The optional prepared layout uses the matrix kernels for all batch sizes. The matrix path uses FP16 operands and FP32 sums. Results can differ from other kernels.
- [Fused kernels](src/ops.metal) pack inputs directly from the residual norm and SwiGLU. On large projections the prepared profile shares each weight tile across six to eight SIMD groups. A final group of one to eight tokens uses the verification kernel.
- [Token selection](src/argmax.metal) reduces each block of 4,096 target logits on the GPU. The [CPU](src/argmax.rs) selects the winner from 50 candidates per token. Equal scores favor the lowest token ID.
- [Loop exit](src/loops.rs) watches for a stretch of up to 256 tokens that repeats exactly. After 400 repeated tokens it measures one more pass and then takes the second choice where the lead of the first is smallest. A reply that repeats something on purpose for that long is cut short, too. All other replies stay the same.
- [Attention](src/attention.metal) shares key and value loads across pairs of query heads. It uses online softmax, a sigmoid output gate and an FP16 cache. Local layers use a 4,096-row circular buffer for a 2,048-token window. Global buffers grow on demand.
- [DFlash2](src/draft.rs) projects five target residuals into a five-layer draft model. Metal computes the convolutions and draft attention. The [Metal selector](src/selector.metal) chooses proposals from 16 candidates per position. A single command buffer covers the draft, proposal selection and target verification. The target verifies every proposal. It follows only children that match the target prediction for the accepted parent. It moves the accepted path and its KV rows into contiguous positions. It discards all other branches.
- [Persistence](src/cache.rs) stores global rows and the latest local window for both models. The loader checks the prefix, model identity, code fingerprint and checksum before it writes to Metal memory. The CPU can save a completed prefix while the first draft writes to separate cache rows. The new kernels use a new cache directory. The first request must rebuild any prefixes from a previous version.

## Verify

```sh
cargo test --release --locked --manifest-path native/Cargo.toml
native/quant-test/run.sh
native/mv-test/run.sh
native/attn-test/check.sh
otool -L native/target/release/emberkv-native
native/reference.sh
.venv/bin/python native/bench.py current meta native prepared
.venv/bin/python native/bench.py --tiles prepared
.venv/bin/python native/bench.py --check-ids --extended prepared prepared-target
CONTEXT=1048560 LOOKUP=1 .venv/bin/python native/restart.py
```

The last five tests require model files. The reference test also needs the original EmberKV build. The Meta benchmark uses the separate Meta server launcher at `../glimmer`. The benchmark starts and stops each server. It writes raw JSON files under `target/`. The `--check-ids` option compares every output token ID across profiles. The `prepared-target` profile disables both the draft and prompt lookup. The restart test deletes its temporary cache.
