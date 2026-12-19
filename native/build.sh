#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
cargo build --release --locked --manifest-path native/Cargo.toml
