# EmberKV credits

Mark Funk developed EmberKV with assistance from OpenAI Codex. The [MIT license](LICENSE) covers the original project code. The dependencies and model files retain their own licenses.

## Model and inference

- **Meta Superintelligence Labs** released [Muse Glimmer 1.5 30B and the DFlash draft weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). The download script checks both files. This repository contains no weights.
- **Meta** supplies the tokenizer and chat template through [muse-inference 0.1.0rc7](https://github.com/meta-models/muse-inference/tree/v0.1.0rc7). EmberKV embeds the template at compile time. It removes the generation markers for MiniJinja. See the [Apache 2.0 license](licenses/muse-inference-Apache-2.0.txt).
- **The ggml authors and llama.cpp contributors** provide the [inference backend](https://github.com/ggml-org/llama.cpp/tree/ca6e2e460e78f6f2ae2771ceb532136a3b4f1db2). This includes GGUF support, Metal kernels, sequence state storage and speculative decoding. [metal.patch](metal.patch) and [swa.patch](swa.patch) modify this code. See the [upstream MIT notice](licenses/llama.cpp-MIT.txt).
- **Z Lab and the DFlash authors** developed [DFlash](https://github.com/z-lab/dflash). EmberKV uses the DFlash2 implementation in llama.cpp.

## Design influences and tools

- **[Eriskii](https://bsky.app/profile/eriskii.net)** demonstrated persistent document caches in [inkling-ikv](https://github.com/Eriskii/inkling-ikv). [erisinky](https://github.com/Eriskii/erisinky) also inspired the prompt lookup and draft length experiments. EmberKV implements these ideas independently. It requires an exact token prefix. It cannot combine independent Inkling files.
- **The [Pi project](https://github.com/earendil-works/pi)** provides the agent, extension API and tool execution. EmberKV translates tool requests and responses. Pi controls permissions.
- The [Cargo manifest](Cargo.toml) lists the Rust dependencies. These include MiniJinja for the template, BLAKE3 for cache integrity and tiny_http for the local API.

EmberKV is an independent project. The credits imply no endorsement.
