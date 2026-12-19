import json
from pathlib import Path
from statistics import median
print("""# Glimmer on the M4 Pro

## Verified Python edit

The client requested one function rename. It compared the output syntax tree with the expected tree. It never executed model output. The table shows one request per configuration after warmup. Times exclude model startup. The output count includes internal reasoning.

| Configuration | Correct | Output tokens | Output tok/s | Seconds | Accepted lookup tokens |
|---|---|---:|---:|---:|---:|""")
for mode,name in [('meta','Meta'),('base','Rust baseline'),('lookup','Lookup 7'),('packed','Packed + lookup 7'),('combo','Packed + lookup 7 + adaptive'),('mid','Packed + lookup 15'),('wide','Packed + lookup 31')]:
    item=json.loads(Path(f'tuning/edit-{mode}.json').read_text())
    u=item['usage']
    t=u['timings']
    print(f"| {name} | {item['correct']} | {u['completion_tokens']} | {t['decode_tok_s']:.1f} | {item['seconds']:.3f} | {t.get('lookup_accepted','—')} |")
print("""
The baseline here includes the NEON greedy selector. The initial 256-token copy test did not finish the requested edit. This report excludes that test.

## General workload

The short rows show medians across three 626-token prompts. Each request produced 192 tokens. The long row uses one 2,418-token prompt. The servers reused 149 to 151 prompt tokens. All three runs used the 1,048,560-token limit and one active request. The tests did not fill the entire context. Meta and the original Rust rows use the earlier comparison logs. The two stacks can produce different output text.

| Engine | Prompt | Prefill tok/s | Output tok/s | First token (s) | Total (s) |
|---|---:|---:|---:|---:|---:|""")
for file,name in [('meta','Meta'),('rust7','Original Rust'),('tuning/final','Rust reuse')]:
    rows=list(map(json.loads,Path(file+'.jsonl').read_text().splitlines()))
    assert len(rows)==7 and all(r['generated']==192 for r in rows[1:5])
    for group in [rows[1:4],rows[4:5]]:
        p,d,t,e=[median(r[key] for r in group) for key in ['prefill_tok_s','decode_tok_s','ttft_ms','seconds']]
        print(f"| {name} | {group[0]['prompt']} | {p:.1f} | {d:.1f} | {t/1000:.3f} | {e:.3f} |")
print("""
## Verification

The packed Metal projection passed 18 numerical checks. The maximum relative RMS error was below 0.00000031 on the sampled dots. The CPU selector passed 1,024 comparisons. Seven Rust tests passed. These checks do not guarantee token parity across every model response.

The implementation adapts the idea of a second source of proposals from [erisinky](https://github.com/Eriskii/erisinky). The main model verifies all proposals. No positional cache stitching or expert pruning is active. The results do not measure T3 Code or Pi.
""")
