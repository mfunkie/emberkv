#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt
./build.sh
