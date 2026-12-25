# EmberKV

This repository also includes [EmberKV Native](native/README.md), a standalone Rust and Metal backend. See the [coding tasks](bench/coding/README.md) for a comparison of reasoning levels and models, the [Pi session benchmark](native/PI_SESSIONS.md), the [long-context benchmark](native/LONG_CONTEXT.md), the [speculative decoding benchmark](native/SPECULATION.md), the [Q4_K matrix benchmark](native/KERNELS.md), the [CPU and GPU benchmark](native/SYNC.md), the [fused Metal benchmark](native/FUSION.md) and the [earlier four-engine comparison](native/TUNING.md).

**A local inference engine for Meta Muse Glimmer 1.5 on Apple Silicon.**

EmberKV saves the model state for a prompt prefix to disk. After a restart, it can reuse that state for a new question about the same document. Pi can also reuse its system instructions and tool definitions across sessions.

Rust controls the token loop, prefix selection and local HTTP API. A C++ bridge connects Rust to llama.cpp and Metal. The server accepts text and OpenAI function calls. It supports streamed responses and one active request at a time.

[Quick start](#quick-start) · [Pi and T3 Code](#pi-and-t3-code) · [Benchmarks](KV_RESULTS.md) · [Technical guide](GUIDE.md) · [Credits](CREDITS.md)

## What the cache saves

On an M4 Pro with 48 GB of memory, a repeat request restored 3,345 of 3,378 prompt tokens. The server read 131.4 MiB of state in 81 ms.

| Request | Time to first model token | Full response |
| --- | ---: | ---: |
| No disk cache | 27.50 s | 30.49 s |
| First cache write | 28.18 s | 31.15 s |
| Same prompt after restart | 0.72 s | 3.93 s |
| New question about the same document | 0.72 s | 1.84 s |
| Change near the start of the document | 28.71 s | 31.55 s |

Each test used a fresh process. Times exclude model startup. The tests used one run per case. The operating system could retain files in memory. The server allows 1,048,560 context tokens. The largest prompt in this test had 3,380 tokens.

The cache skips work on repeated input. New text still requires prefill. An early change to the prompt, date or tool definitions can cause a cache miss. See the [cache test](KV_RESULTS.md), [comparison with Meta](RESULTS.md) and [Metal experiments](TUNING.md).

## Quick start

Use an Apple Silicon Mac with Metal support, Xcode command line tools, Git, Rust with Cargo, and [uv](https://docs.astral.sh/uv/). Allow about 18 GB of disk space for the weights alone. The build also requires space for native libraries and Python packages.

```sh
git clone https://github.com/mfunkie/emberkv.git
cd emberkv
./setup.sh
.venv/bin/python download.py
./run-kv serve
```

The setup script creates a Python 3.12 environment, builds the pinned llama.cpp revision and runs the Rust tests. The download script verifies both model files against SHA-256 checksums.

Send a request from a second terminal.

```sh
curl http://127.0.0.1:8766/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer-rust","messages":[{"role":"user","content":"What is 13 plus 24?"}],"max_tokens":128}'
```

The server listens only on localhost. It has no authentication. Keep it off public networks. Use Ctrl+C to stop it.

### Prepare a document once

Stop the server before these commands. Each command loads the model in a separate process.

```sh
./run-kv pack README.md
./run-kv ask-file README.md "Which port does the server use?"
./run-kv ask-file README.md "How much memory did the test Mac have?"
```

**Cache privacy**

The cache contains unencrypted token IDs and model state. Use only trusted local files. The default cache retains four entries per configuration. To isolate a project, set `KV_DIR` to an absolute path with directory mode `0700`. Delete that directory after server shutdown to remove its cache.

## Pi and T3 Code

For [EmberKV Native](native/README.md), start `./run-native-kv serve`. Run `./pi/connect.py native` from a second terminal. The script verifies the native backend before it updates Pi. Run `./pi/chat` to start a session.

For llama.cpp, start `./run-kv serve`. With [Pi](https://github.com/earendil-works/pi) installed, run these commands from a second terminal in the repository.

```sh
./pi/connect.py rust
./pi/chat
```

The script checks the server and updates the local Glimmer profile in `~/.pi/agent/models.json`. It preserves other providers and the global default. In T3 Code, select Pi in a new session. Choose `muse-inference/glimmer_1_5`. Pi controls tool execution and permissions.

Glimmer has four reasoning levels: `low`, `medium`, `high` and `xhigh`. In Pi, press Shift+Tab or use `/thinking` to change the level, or start with `pi --thinking xhigh`. This needs the extension [`pi/glimmer-fast.ts`](pi/glimmer-fast.ts) in `~/.pi/agent/extensions`. To choose the level that new chats start with, set `modelThinkingLevels` in `~/.pi/agent/settings.json`, for example `{"muse-inference/glimmer_1_5": "low"}`. A change of level in the middle of a chat makes the engine read that chat again.

## Credits and license

Mark Funk developed EmberKV with assistance from OpenAI Codex. [Eriskii’s inkling-ikv](https://github.com/Eriskii/inkling-ikv) inspired the persistent cache. [erisinky](https://github.com/Eriskii/erisinky) inspired the prompt lookup experiments.

[Meta](https://github.com/meta-models/muse-inference) supplies Glimmer and the chat template. [llama.cpp](https://github.com/ggml-org/llama.cpp) supplies the inference backend. EmberKV also uses [DFlash](https://github.com/z-lab/dflash) and integrates with [Pi](https://github.com/earendil-works/pi).

The [MIT license](LICENSE) covers original EmberKV code. See [credits and third-party notices](CREDITS.md) for the upstream projects and their licenses.
