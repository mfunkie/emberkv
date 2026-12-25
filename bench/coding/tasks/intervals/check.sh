d=$(mktemp -d); /bin/cp -R "$1/src" "$1/Cargo.toml" $d/; mkdir -p $d/tests; cp "$HID/hidden.rs" $d/tests/; cd $d
perl -e 'alarm 240; exec @ARGV' cargo test --offline --test hidden 2>&1 | grep -E '^test |^error' | sort | uniq | tee $d/out | grep -E 'FAILED|error' | head; echo "SCORE $(grep -c '\.\.\. ok' $d/out)/9"
