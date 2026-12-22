#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
mkdir -p target
clang -O2 -fobjc-arc -framework Foundation -framework Metal native/attn-test/draft-pair.m -o target/native-draft-pair-check
./target/native-draft-pair-check "$@"
