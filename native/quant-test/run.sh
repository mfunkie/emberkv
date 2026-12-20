#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
work="$(mktemp -d)"
trap 'rm -r "$work"' EXIT
clang++ -O3 -std=c++17 -fobjc-arc -framework Foundation -framework Metal native/quant-test/check.mm -o "$work/quant-check"
"$work/quant-check" "$@"
if [[ $# == 0 ]]; then
    # Exercise a second pass through every partition of the K reduction.
    "$work/quant-check" check 6656
fi
