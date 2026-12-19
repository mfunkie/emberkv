#!/bin/sh
set -eu

cd "$(dirname "$0")"
build_dir="$(mktemp -d "$PWD/.build.XXXXXX")"
trap 'rm -r "$build_dir"' EXIT

xcrun clang -O2 -fobjc-arc -Wall -Wextra -c metal_bridge.m -o "$build_dir/metal_bridge.o"
rustc --edition 2024 -O main.rs \
    -C "link-arg=$build_dir/metal_bridge.o" \
    -l framework=Foundation -l framework=Metal \
    -o "$build_dir/metal-bench"
"$build_dir/metal-bench" "$PWD/kernels.metal"
