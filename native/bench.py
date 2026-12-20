"""Run one test server at a time. Requires the ports to be free."""

import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from compare import jobs

os.chdir(root)
(root / "target").mkdir(exist_ok=True)


def suite(name):
    for port in [8765, 8766]:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Stop the existing server on {port}")
    command = {
        "meta": "../glimmer",
        "current": "./run-kv",
        "native": "./run-native-kv",
        "prepared": "./run-native-kv",
        "before": "./target/native-before",
        "direct": "./run-native",
        "plain": "./run",
    }[name]
    model = "glimmer_1_5" if name == "meta" else "glimmer-rust"
    url = f"http://127.0.0.1:{8765 if name == 'meta' else 8766}/v1"
    with (
        tempfile.TemporaryDirectory(dir="target") as kv,
        open(f"target/{name}-bench.log", "w") as log,
        httpx.Client(trust_env=False, timeout=360) as c,
    ):
        env = dict(os.environ, KV_DIR=str(Path(kv).resolve()))
        for key in (
            "DRAFT",
            "PREPACK_Q4",
            "CONTEXT",
            "KV",
            "LOOKUP",
            "ADAPT",
            "PERSIST_KV",
            "SNAPSHOT",
            "MODEL",
            "DRAFT_MODEL",
            "GGML_METAL_Q4_K_PACKED_MMA",
        ):
            env.pop(key, None)
        if name == "prepared":
            env["PREPACK_Q4"] = "1"
        if name == "before":
            # Run a saved native release with the same profile as run-native-kv.
            env.update(PERSIST_KV="1", DRAFT="7", LOOKUP="1", CONTEXT="1048560")
        start = time.perf_counter()
        server = subprocess.Popen([command, "serve"], stdout=log, stderr=log, env=env)
        try:
            for _ in range(1200):
                if server.poll() != None:
                    raise RuntimeError(f"{name} failed, check {log.name}")
                try:
                    c.get(url + "/models", timeout=1).raise_for_status()
                    break
                except httpx.TransportError:
                    time.sleep(0.1)
            else:
                raise TimeoutError
            print(name, "startup", round(time.perf_counter() - start, 3), flush=True)
            results = []
            for label, prompt, limit in list(jobs())[:4] + [
                (
                    "recall",
                    "The river code is WILLOW.\n"
                    + "Survey complete.\n" * 64
                    + "What is the river code? Reply with the code only.",
                    128,
                )
            ]:
                body = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": min(128, limit),
                    "temperature": 0,
                    "reasoning_effort": "low",
                }
                t = time.perf_counter()
                r = c.post(
                    url + "/chat/completions",
                    json=body,
                    headers={"x-muse-inference-timings": "1"},
                )
                elapsed = time.perf_counter() - t
                if not r.is_success:
                    raise RuntimeError(r.text[:400])
                d = r.json()
                u = d["usage"]
                tm = (
                    json.loads(r.headers["x-muse-inference-timings"])
                    if name == "meta"
                    else u["timings"]
                )
                answer = d["choices"][0]["message"].get("content") or ""
                row = dict(
                    case=label,
                    prompt=u["prompt_tokens"],
                    cached=u["prompt_tokens_details"]["cached_tokens"],
                    generated=u["completion_tokens"],
                    seconds=round(elapsed, 3),
                    **tm,
                    answer=answer[:90],
                )
                print(name, row, flush=True)
                results.append(row)
                Path(f"target/{name}-results.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
            assert results[0]["answer"].strip() == "37"
            assert results[-1]["answer"].strip() == "WILLOW"
            assert all(
                r["prompt"] == 626 and r["generated"] == 128 for r in results[1:4]
            )
            for metric in ["prefill_tok_s", "decode_tok_s", "ttft_ms", "seconds"]:
                print(
                    name,
                    metric,
                    statistics.median(x[metric] for x in results[1:4]),
                    flush=True,
                )
        finally:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    for name in sys.argv[1:]:
        suite(name)
