"""Render a comparison of recorded runs. No model loads or requests."""
from pathlib import Path
from statistics import median
import json

runs = {}
for name, file in (("Meta", "meta"), ("Rust 7", "rust7"), ("Rust 15", "rust15")):
    rows=[json.loads(line) for line in Path(file+".jsonl").read_text().splitlines()]
    assert len(rows)==7
    assert [r["case"] for r in rows]==["warmup","logging","retry","testing","scaling","chat0","chat1"]
    assert all(r["generated"]==192 for r in rows[1:5])
    assert all(r["answer"].strip()==answer for r,answer in [(rows[0],"37"),(rows[5],"41"),(rows[6],"41")])
    assert [r["prompt"] for r in rows]==[164,626,626,626,2418,940,940]
    runs[name]=rows
print("# Glimmer 1.5 on Apple M4 Pro, 48 GB\n")
print("All runs used the same seven prompts, greedy selection, low reasoning effort, a 1,048,560-token limit, and one request at a time. Each run used the official Meta model in its native format. Meta used ExecuTorch INT4. Rust used GGUF Q4_K with the llama.cpp Metal backend. Both kept the local attention cache in F16 and the global cache in four bits. The numbers after Rust give the maximum DFlash proposals per step.\n")
print("## Median of three 626-token prompts\n")
print("Each prompt produced 192 tokens. Each engine reused 149 to 151 input tokens. These rates exclude cached tokens. First token includes internal reasoning. Total time includes the local HTTP request.\n")
print("| Engine | Prefill tok/s | Output tok/s | First token (s) | Total (s) |")
print("|---|---:|---:|---:|---:|")
for name,rows in runs.items():
    p,d,t,e=[median(r[key] for r in rows[1:4]) for key in ["prefill_tok_s","decode_tok_s","ttft_ms","seconds"]]
    print(f"| {name} | {p:.1f} | {d:.1f} | {t/1000:.3f} | {e:.3f} |")
print("\n## Individual requests\n")
print("| Engine | Test | Prompt | Cached | Output | Prefill tok/s | Output tok/s | First token (s) | Total (s) |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for name,rows in runs.items():
    for r in rows:
        p="—" if r['prompt']-r['cached']<20 else f"{r['prefill_tok_s']:.1f}"
        print(f"| {name} | {r['case']} | {r['prompt']} | {r['cached']} | {r['generated']} | {p} | {r['decode_tok_s']:.1f} | {r['ttft_ms']/1000:.3f} | {r['seconds']:.3f} |")
print("\nThe warmup does not affect the median. The scaling case uses 2,418 input tokens. The two chat cases repeat the same question. All engines returned the expected numbers on the arithmetic checks. The chat output lengths vary. A dash indicates fewer than 20 new prompt tokens.\n")
print("These tests measure two complete software stacks. They do not isolate Rust from the effects of the backend, quantization, or speculative decoding. The engines use their own internal timers. The HTTP timer uses the same client clock for all tests. The 1M limit is a configuration value. No test processed one million tokens. These short runs exclude T3 Code, model startup, and tool calls.")
