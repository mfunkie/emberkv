#!/bin/bash
# Install the tokenizer/template locally. No llama.cpp build or model download.
set -eu
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt
native/build.sh
cargo test --manifest-path native/Cargo.toml --release --locked
./run-native check
