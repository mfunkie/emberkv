"""Measure startup and identical-prompt reuse on the native Metal server."""

import argparse
import json
import os
import socket
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8766/v1"
BINARY = ROOT / "native/target/release/emberkv-native"


def request(client, number):
    start = time.perf_counter()
    response = client.post(
        API + "/chat/completions",
        json={
            "model": "glimmer-rust",
            "messages": [
                {
                    "role": "user",
                    "content": f"What is {number} + 24? Reply with the number only.",
                }
            ],
            "max_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "low",
        },
    )
    response = response.raise_for_status().json()
    elapsed = time.perf_counter() - start
    usage = response["usage"]
    answer = response["choices"][0]["message"]["content"].strip()
    assert answer == str(number + 24), answer
    return {
        "answer": answer,
        "prompt": usage["prompt_tokens"],
        "cached": usage["prompt_tokens_details"]["cached_tokens"],
        "generated": usage["completion_tokens"],
        "ttft_ms": usage["timings"]["ttft_ms"],
        "seconds": elapsed,
    }


def run(binary, check_reuse):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8766)) == 0:
            raise RuntimeError("Stop the existing server on port 8766")
    with (
        tempfile.TemporaryDirectory(dir=ROOT / "target") as kv,
        httpx.Client(trust_env=False, timeout=180) as client,
    ):
        env = dict(
            os.environ,
            KV_DIR=kv,
            PERSIST_KV="1",
            PREPACK_Q4="1",
            DRAFT="7",
            LOOKUP="1",
            CONTEXT="1048560",
        )
        for key in ("GPU_DRAFT", "DRAFT_TREE", "ADAPT", "TRACE_IDS"):
            env.pop(key, None)
        start = time.perf_counter()
        server = subprocess.Popen([binary, "serve"], env=env, cwd=ROOT)
        try:
            while True:
                if server.poll() is not None or time.perf_counter() - start > 120:
                    raise RuntimeError("Native server did not start")
                try:
                    client.get(API + "/models", timeout=1).raise_for_status()
                    break
                except httpx.TransportError:
                    time.sleep(0.01)
            startup = time.perf_counter() - start
            rows = []
            if check_reuse:
                # One initial request, six repeats, one edit, one repeat.
                rows = [request(client, x) for x in [13] * 7 + [14, 14]]
                assert rows[-2]["cached"] < rows[-2]["prompt"]
                if binary == BINARY:
                    for row in rows[1:7] + rows[-1:]:
                        assert row["cached"] == row["prompt"]
            return startup, rows
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, help="Saved native binary for the comparison")
    args = parser.parse_args()
    binaries = {"after": BINARY}
    if args.before:
        binaries = {"before": args.before.resolve(), **binaries}
    results = {name: {"startup_s": []} for name in binaries}
    output = ROOT / "target/sync-results.json"
    output.parent.mkdir(exist_ok=True)
    for trial in range(4):
        order = reversed(binaries) if trial % 2 else binaries
        for name in order:
            startup, rows = run(binaries[name], trial == 0)
            result = results[name]
            result["startup_s"].append(startup)
            if rows:
                result["requests"] = rows
            print(name, trial + 1, round(startup, 3), flush=True)
            output.write_text(json.dumps(results, indent=2) + "\n")
    for name, profile in results.items():
        repeats = profile["requests"][1:7]
        print(name, "median startup (s)", statistics.median(profile["startup_s"]))
        for metric in ("ttft_ms", "seconds"):
            print(name, metric, statistics.median(row[metric] for row in repeats))


if __name__ == "__main__":
    main()
