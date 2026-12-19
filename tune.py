"""Run selected cases against a temporary server and keep separate, labelled logs."""
import os,sys,json,time,subprocess,httpx,socket
from pathlib import Path
from compare import jobs

def suite():
    cases=list(jobs())
    if os.getenv("EDIT")!="1":return cases
    code=Path("compare.py").read_text().split('if __name__')[0]
    task="Change the function name jobs to workloads. Return the full updated Python source exactly, with no explanation.\n"+code
    return [cases[0],("edit",task,256),*cases[1:4]]

def run(label,draft,count,exe='./run'):
    path=Path("tuning")
    path.mkdir(exist_ok=True)
    env=dict(os.environ,CONTEXT="1048560",KV="q4_1",DRAFT=str(draft),BATCH=os.getenv("BATCH","512"))
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(("127.0.0.1",8766))
    with (path/(label+".log")).open("w") as err, (path/(label+".jsonl")).open("x") as log, httpx.Client(timeout=240,trust_env=False) as client:
        server=subprocess.Popen([exe,"serve"],env=env,stdout=err,stderr=err)
        url="http://127.0.0.1:8766/v1/"
        try:
            for _ in range(150):
                if server.poll() is not None: raise RuntimeError("server failed, see "+str(err.name))
                try:
                    if client.get(url+"models").is_success:break
                except httpx.ConnectError:time.sleep(.25)
            else: raise RuntimeError("timeout")
            rows=[]
            for tag,text,n in suite()[:count]:
                start=time.monotonic()
                response=client.post(url+"chat/completions",json=dict(model="glimmer-rust",messages=[dict(role="user",content=text)],temperature=0,max_tokens=n,reasoning_effort="low")).raise_for_status().json()
                elapsed=time.monotonic()-start
                u=response["usage"]
                row=dict(case=tag,prompt=u['prompt_tokens'],cached=u["prompt_tokens_details"]["cached_tokens"],generated=u["completion_tokens"],seconds=round(elapsed,3),**u["timings"])
                if tag=="edit":
                    (path/(label+".txt")).write_text(text)
                if tag=="warmup" or tag.startswith("chat"):
                    row["answer"]=response["choices"][0]["message"]["content"].strip()
                    assert row["answer"]==("37" if tag=="warmup" else "41"),row
                else:assert row["generated"]==n
                print(json.dumps(row),file=log,flush=True)
                print(label,tag,round(elapsed,2),round(row["prefill_tok_s"],1),round(row["decode_tok_s"],1),flush=True)
                rows.append(row)
        finally:
            server.terminate()
            server.wait(timeout=15)
if __name__=="__main__":
    for arg in sys.argv[1:]:
        label,draft,count=arg.split(":")
        run(label,int(draft),int(count))
