d=$(mktemp -d); cp "$1/Template.swift" "$HID/main.swift" $d/; cd $d; swiftc -swift-version 5 Template.swift main.swift -o t 2>&1 | grep error: | head -3
n=0; for i in 0 1 2 3 4 5 6 7 8 9; do o=$(perl -e 'alarm 20; exec @ARGV' ./t $i 2>&1 | cut -c1-300); case "$o" in *PASS*) n=$((n+1));; *) echo "$o" | head -1;; esac; done; echo "SCORE $n/10"
