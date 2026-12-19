"""Compare the same text, order, greedy decoding and token budgets on both servers."""
import json, sys, time, statistics
import httpx

def jobs():
    yield "warmup","Reply with the result of 13 + 24 only.",96
    for i,(n,label) in enumerate([(32,"logging"),(32,"retry"),(32,"testing"),(160,"scaling")]):
        lines="\n".join(f"job={j} group={(j*7+i)%13} elapsed_ms={(j*1237+37*i)%503} status={'failed' if j%17==i else 'ok'}" for j in range(n))
        prompt=f"Trial {i}: review this job log. Write a detailed Python implementation of a parser and explain {label} in at least 400 words.\n{lines}"
        yield label,prompt,192
    for i in range(2):
        yield f"chat{i}","You are a local code assistant.\n"+"Example entry: review the changes carefully.\n"*96+"\nWhat is 24 plus 17? Give just the number.",128
if __name__=="__main__":
    which=sys.argv[1]
    assert which in ("meta","rust")
    port,model=(8765,"glimmer_1_5") if which=="meta" else (8766,"glimmer-rust")
    url=f"http://127.0.0.1:{port}/v1/chat/completions"
    results=[]
    with httpx.Client(timeout=300,trust_env=False) as client,open(which+".jsonl","w") as log:
        for label,prompt,n in jobs():
            body=dict(model=model,messages=[dict(role="user",content=prompt)],temperature=0,max_tokens=n,reasoning_effort="low")
            start=time.perf_counter()
            r=client.post(url,json=body,headers={"x-muse-inference-timings":"1"})
            elapsed=time.perf_counter()-start
            if not r.is_success: raise RuntimeError(r.text[:300])
            data=r.json()
            u=data["usage"]
            timings=json.loads(r.headers["x-muse-inference-timings"]) if which=="meta" else u["timings"]
            text=data["choices"][0]["message"].get("content") or ""
            row=dict(case=label,prompt=u["prompt_tokens"],cached=u["prompt_tokens_details"]["cached_tokens"],generated=u["completion_tokens"],seconds=round(elapsed,3),**timings)
            if label=="warmup" or label.startswith("chat"): row["answer"]=text[:60]
            print(json.dumps(row),flush=True,file=log); print(row,flush=True); results.append(row)
    for metric in ("prefill_tok_s","decode_tok_s","ttft_ms","seconds"):
        print(metric,statistics.median(r[metric] for r in results[1:4]))
