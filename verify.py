"""Check the benchmark template and token IDs against Meta's tokenizer."""
import subprocess,json
from transformers import AutoTokenizer
from compare import jobs
tok=AutoTokenizer.from_pretrained("../.venv/lib/python3.12/site-packages/muse_inference/tokenizers/glimmer_1_5",local_files_only=True)
for label,text,_ in jobs():
    rendered=tok.apply_chat_template([{"role":"user","content":text}],tokenize=False,add_generation_prompt=True,reasoning_effort="low")
    target=tok.encode(rendered,add_special_tokens=False)
    actual=json.loads(subprocess.check_output(["target/release/glimmer-rs","tokens",text],stderr=subprocess.DEVNULL))
    assert target==actual,(label,len(target),len(actual))
    print(label,len(actual),flush=True)
