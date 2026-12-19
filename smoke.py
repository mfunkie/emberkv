"""Exercise both transport modes and the cached conversation path."""
import httpx,json
url="http://127.0.0.1:8766/v1"
with httpx.Client(timeout=240,trust_env=False) as c:
    print(c.get(url+"/models").raise_for_status().json(),flush=True)
    def ask(messages,stream=False):
        r=c.post(url+"/chat/completions", json={"model":"glimmer-rust","messages":messages,"max_tokens":256,"stream":stream,"stream_options":{"include_usage":True}}).raise_for_status()
        if stream:
            items=[line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
            assert items[-1]=="[DONE]"
            chunks=[json.loads(i) for i in items[:-1]]
            answer="".join(choice["delta"].get("content","") for item in chunks for choice in item.get("choices",[]))
            usage=chunks[-1]["usage"]
        else:
            answer=r.json()["choices"][0]["message"]["content"]
            usage=r.json()["usage"]
        print(repr(answer[:90]),usage,flush=True)
        assert "<|" not in answer and answer.strip()
        return answer,usage
    history=[dict(role="user",content="The project name is Maple. Reply with the project name only.")]
    a,u=ask(history)
    assert "Maple" in a
    b,v=ask(history,True)
    assert a==b and v["prompt_tokens_details"]["cached_tokens"]>0
    history.extend([dict(role="assistant",content=a),dict(role="user",content="What project name did I give you? Reply with just that word.")])
    answer,_=ask(history,True)
    assert "Maple" in answer
    assert c.post(url+"/chat/completions",json={"messages":history,"tools":[{}]}).status_code==400
