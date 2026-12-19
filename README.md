# Glimmer Rust engine for Apple Silicon

This experimental server uses the official Meta Muse Glimmer 1.5 30B Q4_K model. It has a separate endpoint from Meta. It does not modify Pi.

## Quick start

Use one model server at a time on this 48 GB Mac to reduce memory pressure.
Run the commands from this directory. The installed binary and weights are ready after setup.

```sh
./run-1m ask "What is the capital of Japan?"
./run-1m serve
```

The server listens on 127.0.0.1:8766. Use Ctrl+C to stop it. To start the original Meta server, run `../glimmer serve`.

```sh
curl http://127.0.0.1:8766/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"glimmer-rust","messages":[{"role":"user","content":"Hi"}],"max_tokens":256}'
```

## Architecture

Rust renders Meta's chat template with MiniJinja, schedules prompt batches, reuses matching token prefixes, verifies DFlash proposals, and filters recipient frames. It sends only the final answer to the client. A C++ bridge calls the pinned llama.cpp library for tokenization, tensor evaluation, and draft proposals. The Metal backend uses Flash Attention. The local patch preserves F16 for the sliding attention layers when Q4_1 is active. The independent Metal microbenchmark tests a fused SwiGLU kernel outside the model graph.

The server processes one request at a time. The text API supports JSON and SSE. It uses greedy selection and low reasoning effort. It ignores optional sampling controls. It rejects tools, images, and video. The server has no authentication. Keep the listener on localhost.

## Options

- `CONTEXT=8192` sets the context limit. The limit includes the input and the output.
- `BATCH=512` sets the maximum prompt batch size.
- `KV=f16` sets the cache type. Use `KV=q4_1` for the hybrid cache.
- `DRAFT=0` disables speculation. Use `DRAFT=7` to test seven DFlash proposals per step.
- `SNAPSHOT=1` saves the first prompt cache to a private local directory for later runs. It requires the default model and DRAFT=0. The snapshot contains prompt data. Only use trusted local snapshots. Delete the cache directory to forget them.

## Rebuild

The parent folder supplies the Python environment and Meta template. Use the same folder structure. Run `../.venv/bin/python download.py` to fetch and verify the two official GGUF files. Run `./build.sh` to build the pinned native libraries and Rust binary. The binary embeds the path to the native libraries. Repeat the build after a move.

## Checks

- `cargo test --release` checks the frame filter, prompt escaping, and prefix matching.
- `../.venv/bin/python verify.py` compares token IDs against Meta's tokenizer.
- `../.venv/bin/python smoke.py` checks the active Rust server.
- `../.venv/bin/python compare.py meta` tests Meta on port 8765. Use `rust` for the Rust engine on port 8766. Each run replaces its own JSONL log.
- `metal-bench/run.sh` runs the separate GPU microbenchmark.

Sources: [Meta weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), [Meta runtime](https://github.com/meta-models/muse-inference), [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/ca6e2e460e78f6f2ae2771ceb532136a3b4f1db2).

## Measured configurations

[Results](RESULTS.md) compare the three runs. The helper `./run-1m serve` selects CONTEXT=1048560, KV=q4_1, BATCH=512, and DRAFT=7. The standard `./run serve` uses the smaller defaults above.

Use `KV=q4_1 CONTEXT=1048560 DRAFT=15 ./run serve` for the second draft configuration. Save each Rust run as rust7.jsonl or rust15.jsonl before the next run. Run `python3 report.py >RESULTS.md` after all three runs.

The separate `./snapshot-test.sh` test used 8,192 context slots and no draft model. Both processes returned 37. The second process restored 162 of 163 input tokens. First token latency fell from 1.61 s to 0.075 s. Those times exclude model startup. The test deleted its private snapshot.

## Prompt lookup and packed Metal verification

Use `./run-reuse serve` for the experimental code reuse profile on port 8766. Stop other model servers first. This profile retains seven DFlash proposals. It indexes exact eight-token sequences within each request. When a match exists, the verifier can check up to 31 tokens from the previous text in one pass. The main model checks every proposed token. A mismatch ends the block. The index disappears after each request.

This experiment takes inspiration from [Eriskii's erisinky](https://github.com/Eriskii/erisinky) and its suffix matching and adaptive draft lengths. This implementation uses a Rust hash map. It does not import Inkling code or cache files. The packed GPU kernel applies the Q4_K scale and minimum after each sub-block dot product. This changes floating-point operation order. Small differences can affect token selection. The original `./run-1m` profile remains available.

- `LOOKUP=1` enables token lookup with DFlash. `LOOKUP_LIMIT` sets the maximum proposal length from 0 to 31.
- `ADAPT=1` shortens verification after two weak draft blocks. This option stays off in the reuse profile.
- `GGML_METAL_Q4_K_PACKED_MMA=1` selects the experimental kernel for eligible 3–8 row batches. Unset the variable for the original kernel.
- `tests/check.sh` compares greedy token selection with a scalar reference. It also compares the packed shader with CPU dot products on synthetic Q4_K data.
- `../.venv/bin/python edit_test.py base lookup packed combo mid wide` tests each profile in sequence. It writes results to the tuning directory. Use `../.venv/bin/python edit_test.py meta` with the Meta server active to test Meta.
- `LOOKUP=1 LOOKUP_LIMIT=31 GGML_METAL_Q4_K_PACKED_MMA=1 ../.venv/bin/python tune.py repeat:7:7` repeats the full suite. Use a new run label each time.

The tests use one machine. They exclude server startup. See [the comparison](TUNING.md) for results and limits.

## Persistent KV cache

The optional `./run-kv` profile adds disk storage to `./run-reuse`. It uses the same Metal kernel, DFlash model and context limit. The other profiles retain their defaults.

```sh
./run-kv pack README.md
./run-kv ask-file README.md "Which port does the Rust server use?"
# Or start the HTTP server with automatic prefix storage.
./run-kv serve
```

The pack command computes the document state once. The ask-file command reads the same file and adds a question. The server can also save a prefix automatically. It leaves 33 tokens at the end of the prompt. It saves at least 256 tokens and requires at least 128 new tokens per additional save.

[Eriskii's inkling-ikv](https://github.com/Eriskii/inkling-ikv) inspired this design. Glimmer requires an exact prefix from token zero. The Rust engine cannot import Inkling files or combine independent documents. A change to the system prompt, date, or early document text can prevent reuse. The engine prefers an equal or longer prefix in memory.

The cache contains unencrypted token IDs and model state. Use only trusted local files. The engine keeps four recent entries per configuration in the private cache directory. Each entry includes both the main state and the draft state when DFlash is active. The engine checks each file with BLAKE3 before it loads that file. Checksums detect accidental damage. They do not authenticate files. To isolate a project, set KV_DIR to an absolute path to a private directory with mode 0700. To erase its data, stop the server and delete that project's cache directory.

See [the benchmark](KV_RESULTS.md) for the test procedure and results.
