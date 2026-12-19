#!/bin/bash
# Use an isolated temporary directory to avoid touching a user's saved prompt.
set -eu
cd "$(dirname "$0")"
root="$PWD"
work="$(mktemp -d "$root/target/snapshot-test.XXXXXXXX")"
ln -s "$root/weights" "$work/weights"
trap 'rm -f "$work"/cache/*.bin "$work/weights"; rmdir "$work/cache" "$work"' EXIT
cd "$work"
for pass in first second; do
  SNAPSHOT=1 DRAFT=0 CONTEXT=8192 KV=q4_1 "$root/target/release/glimmer-rs" ask "Return only the sum of 18 and 19." > "$root/$pass.out" 2>"$root/$pass.log"
  grep -Fx '37' "$root/$pass.out"
  grep '^{"completion_tokens"' "$root/$pass.log"
done
