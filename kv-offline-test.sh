#!/bin/bash
cd "$(dirname "$0")" || exit 1
set -eu
export KV_DIR="$(mktemp -d "$PWD/target/offline-XXXXXX")"
trap 'rm -rf "$KV_DIR"' EXIT
printf 'The only project key is CEDAR.\n' > "$KV_DIR/test.txt"
./run-kv pack "$KV_DIR/test.txt" 2>target/offline-pack.log
for test in valid corrupt; do
 if [[ $test == corrupt ]]; then
   printf X >> "$(find "$KV_DIR" -name 1.kv | head -1)"
 fi
 ./run-kv ask-file "$KV_DIR/test.txt" "What is the project key? Output only the key." >target/offline-$test.out 2>target/offline-$test.log
 cat target/offline-$test.out
 grep -E 'Ignoring damaged|disk_tokens' target/offline-$test.log
done
python3 - <<'PY'
import json
from pathlib import Path
for case in ['valid','corrupt']:
    log = Path(f'target/offline-{case}.log').read_text()
    usage = next(json.loads(line) for line in log.splitlines() if '"disk_tokens"' in line)
    assert (usage['timings']['disk_tokens'] > 0) == (case == 'valid')
    assert ('Invalid KV checksum' in log) == (case == 'corrupt')
    assert Path(f'target/offline-{case}.out').read_text().strip() == 'CEDAR'
PY
