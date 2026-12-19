#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target
clang++ -std=c++17 -O2 -Wno-deprecated-declarations -Ivendor/llama.cpp/include -Ivendor/llama.cpp/ggml/include native/reference.cpp -Lvendor/build/bin -Wl,-rpath,"$PWD/vendor/build/bin" -lllama -lggml -lggml-base -o target/emberkv-oracle
./run-native tokens "Which planet has the largest mass?" | python3 -c 'import json,sys; print(*json.load(sys.stdin)[-96:])' >target/reference-ids
target/emberkv-oracle <target/reference-ids >target/reference-token 2>target/reference.log
./run-native trace >target/native-token
python3 - <<'PY'
import array,math,pathlib
p=pathlib.Path('target')
actual=array.array('f',(p/'native-layers').read_bytes())
for j,layer in enumerate([0,3,51]):
    a=actual[j*6656:(j+1)*6656]
    b=array.array('f',(p/f'reference-l_out-{layer}').read_bytes())
    dot=lambda x,y:sum(i*k for i,k in zip(x,y))
    sim=dot(a,b)/math.sqrt(dot(a,a)*dot(b,b))
    print('Layer',layer,'cosine',sim)
    assert sim>.99
print('First token:',(p/'native-token').read_text().strip())
assert (p/'native-token').read_text()==(p/'reference-token').read_text()
PY
