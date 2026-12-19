#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
clang++ -std=c++17 -O3 tests/greedy.cpp -o target/test-greedy
target/test-greedy
clang++ -std=c++17 -O3 tests/projection.cpp -Ivendor/llama.cpp/ggml/include -Lvendor/build/bin -Wl,-rpath,"$PWD/vendor/build/bin" -lggml -lggml-metal -lggml-base -o target/test-projection
GGML_METAL_Q4_K_PACKED_MMA=1 target/test-projection
