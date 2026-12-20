#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
mkdir -p target
clang -O2 -fobjc-arc -framework Foundation -framework Metal native/attn-test/check.m -o target/native-attention-check
./target/native-attention-check "$@"
