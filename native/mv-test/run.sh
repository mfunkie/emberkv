#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
work="$(mktemp -d)"
trap 'rm -r "$work"' EXIT
clang++ -O3 -std=c++17 -fobjc-arc -framework Foundation -framework Metal native/mv-test/check.mm -o "$work/mv-check"
"$work/mv-check" "$@"
