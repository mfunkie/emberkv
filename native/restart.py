"""Check an on-disk prefix across a ring boundary and a process restart."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

os.chdir(Path(__file__).resolve().parents[1])
from bench import root

doc = "\n".join(
    f"Job {i:03}: group {i * 7 % 13}, elapsed {i * 37 % 503} ms, status OK."
    for i in range(260)
)
doc = doc.replace("Job 095:", "Project key: CEDAR\nJob 095:")
questions = [
    "What is the project key? Reply with the key only.",
    "Copy the Project key field. Return only the value.",
]
url = "http://127.0.0.1:8766/v1"


def run(cache, question):
    with (
        open("target/restart.log", "a") as log,
        httpx.Client(timeout=360, trust_env=False) as c,
    ):
        server = subprocess.Popen(
            ["./run-native", "serve"],
            env=dict(os.environ, KV_DIR=cache, PERSIST_KV="1", DRAFT="7"),
            stdout=log,
            stderr=log,
        )
        try:
            for _ in range(600):
                if server.poll() != None:
                    raise RuntimeError("Cannot start native server")
                try:
                    c.get(url + "/models", timeout=1).raise_for_status()
                    break
                except httpx.TransportError:
                    time.sleep(0.1)
            else:
                raise TimeoutError
            payload = {
                "model": "glimmer-rust",
                "messages": [{"role": "user", "content": doc + "\n\n" + question}],
                "max_tokens": 160,
            }
            response = (
                c.post(url + "/chat/completions", json=payload)
                .raise_for_status()
                .json()
            )
            usage = response["usage"]
            return dict(
                question=question,
                answer=response["choices"][0]["message"]["content"],
                cache_bytes=sum(f.stat().st_size for f in Path(cache).rglob("*.kv")),
                **usage,
            )
        finally:
            server.terminate()
            server.wait(15)


if __name__ == "__main__":
    import socket

    for port in [8765, 8766]:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Server already on {port}")
    with tempfile.TemporaryDirectory(dir=root / "target") as cache:
        rows = []
        for i, q in enumerate(questions):
            result = run(cache, q)
            print(result, flush=True)
            rows.append(result)
            Path("target/native-restart.json").write_text(
                json.dumps(rows, indent=2) + "\n"
            )
            assert result["answer"].strip() == "CEDAR"
            assert result["prompt_tokens"] > 4096
            assert (result["timings"]["disk_tokens"] > 4096) == bool(i)
