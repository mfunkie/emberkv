"""Verify a bounded code edit and measure full response latency."""
import os,sys,json,subprocess,time,ast
from pathlib import Path
import httpx
source='''def summarize(rows):
    totals = {}
    for row in rows:
        key = row["team"]
        totals[key] = totals.get(key, 0) + row["hours"]
    return sorted(totals.items(), key=lambda item: item[1], reverse=True)
'''
def check(text):
    text=text.strip()
    if text.startswith("```") and text.endswith("```"): text=text.split("\n",1)[1][:-3].strip()
    try:return ast.dump(ast.parse(text))==ast.dump(ast.parse(source.replace("summarize","team_hours")))
    except SyntaxError:return False
def run(mode):
    meta=mode=="meta"
    env=dict(os.environ,LOOKUP=str(int(mode!="base")),ADAPT="0",KV="q4_1",CONTEXT="1048560",DRAFT="7")
    if mode in ("packed","combo","wide","mid","fast"):env['GGML_METAL_Q4_K_PACKED_MMA']="1"
    if mode=="combo":env["ADAPT"]="1"
    if mode in ("wide","mid","fast"):env["LOOKUP_LIMIT"]="31" if mode=="wide" else "15"
    server=None
    url='http://127.0.0.1:'+('8765' if meta else '8766')+'/v1/'
    with open(f'tuning/edit-{mode}.log','w') as err, httpx.Client(timeout=150,trust_env=False) as c:
        if not meta:server=subprocess.Popen(['./run','serve'],env=env,stderr=err,stdout=err)
        try:
            for i in range(160):
                if server and server.poll() is not None: raise RuntimeError("server failed")
                try:
                    if c.get(url+'models').is_success: break
                except httpx.ConnectError:time.sleep(.25)
            for label,prompt in [('warm','Reply with the number 17 only.'),('edit',f'Here is a Python function:\n```python\n{source}```\nRename the function summarize to team_hours. Return only the complete modified Python code, without explanation. Do not change anything else.')]:
                start=time.monotonic()
                r=c.post(url+'chat/completions',headers={"x-muse-inference-timings":"1"},json=dict(model='glimmer_1_5' if meta else 'glimmer-rust',messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=384,reasoning_effort='low')).raise_for_status()
                seconds=time.monotonic()-start
                data=r.json()
                if label=='warm':continue
                text=data['choices'][0]['message']['content']
                usage=data['usage']
                if meta:usage['timings']=json.loads(r.headers['x-muse-inference-timings'])
                result=dict(mode=mode,seconds=seconds,correct=check(text),usage=usage,answer=text)
                Path(f'tuning/edit-{mode}.json').write_text(json.dumps(result,indent=2))
                print(mode,round(seconds,3),check(text),usage,flush=True)
        finally:
            if server:server.terminate();server.wait(timeout=15)
for mode in sys.argv[1:]:run(mode)
