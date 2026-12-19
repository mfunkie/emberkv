#!/bin/bash
set -eu
cd "$(dirname "$0")"
rev=ca6e2e460e78f6f2ae2771ceb532136a3b4f1db2
mkdir -p vendor
if [ ! -d vendor/llama.cpp/.git ]; then
  git init vendor/llama.cpp
  git -C vendor/llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$rev"
  git -C vendor/llama.cpp checkout --detach FETCH_HEAD
fi
test "$(git -C vendor/llama.cpp rev-parse HEAD)" = "$rev"
if ! git -C vendor/llama.cpp apply --reverse --check ../../swa.patch 2>/dev/null; then
  git -C vendor/llama.cpp apply ../../swa.patch
fi
if ! git -C vendor/llama.cpp apply --reverse --check ../../metal.patch 2>/dev/null; then
  git -C vendor/llama.cpp apply ../../metal.patch
fi
if ! test -x vendor/.build/bin/cmake; then
  uv venv vendor/.build
  uv pip install --python vendor/.build/bin/python cmake==4.5.1 ninja==1.13.2
fi
export PATH="$PWD/vendor/.build/bin:$PATH"
cmake -S vendor/llama.cpp -B vendor/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF
cmake --build vendor/build --target llama-common -j 5
cargo build --locked --release
cargo test --locked --release
