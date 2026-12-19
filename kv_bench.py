"""Measure KV cache reuse across fresh server processes."""

import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import httpx
from transformers import AutoTokenizer

ENGINE = Path(__file__).resolve().parent
TARGET = ENGINE / "target"
HOST = "127.0.0.1"
PORT = 8766
URL = f"http://{HOST}:{PORT}/v1"
MAX_PROMPT_TOKENS = 4200
MAX_COMPLETION_TOKENS = 256


def document(route, key):
    lines = [
        f"Job {job:03d}: group {job * 7 % 13}, elapsed {job * 37 % 503} ms, status OK."
        for job in range(1, 201)
    ]
    lines.insert(len(lines) // 2, f"Project key: {key}")
    return "\n".join([f"Synthetic job report for route {route}.", *lines])


def cases():
    original = document("A", "MAPLE")
    changed = document("B", "PINE")
    question = "\n\nWhat is the project key? Reply with the key only."
    alternate = "\n\nCopy the value of the Project key field. Output only that value."

    return [
        ("cold", False, original + question, "MAPLE", False),
        ("first_persistent", True, original + question, "MAPLE", False),
        ("identical_restart", True, original + question, "MAPLE", True),
        ("changed_question", True, original + alternate, "MAPLE", True),
        ("early_document_change", True, changed + question, "PINE", False),
    ]


def prompt_token_count(tokenizer, messages):
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
    )
    return len(tokenizer.encode(rendered, add_special_tokens=False))


def wait_for_server(client, server, log):
    deadline = time.monotonic() + 120
    ready_line = f"Glimmer API at {URL}".encode()
    while time.monotonic() < deadline:
        status = server.poll()
        if status is not None:
            raise RuntimeError(f"Server exited with status {status}")
        size = os.fstat(log.fileno()).st_size
        if ready_line in os.pread(log.fileno(), 8192, max(0, size - 8192)):
            try:
                client.get(f"{URL}/models", timeout=1).raise_for_status()
                return
            except httpx.TransportError:
                pass
        time.sleep(0.1)
    raise TimeoutError(f"Server did not start at {URL} within 120 seconds")


def request(cache, persist, messages):
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex((HOST, PORT)) == 0:
            raise RuntimeError(f"Port {PORT} already has a listener")

    env = dict(os.environ, PERSIST_KV="1" if persist else "0", KV_DIR=str(cache))
    with tempfile.TemporaryFile() as log, httpx.Client(timeout=300, trust_env=False) as client:
        started = time.monotonic()
        server = subprocess.Popen(
            ["./run-reuse", "serve"], cwd=ENGINE, env=env, stdout=log, stderr=log
        )
        try:
            wait_for_server(client, server, log)
            startup_seconds = time.monotonic() - started
            sent = time.monotonic()
            response = client.post(
                f"{URL}/chat/completions",
                headers={"x-muse-inference-timings": "1"},
                json={
                    "model": "glimmer-rust",
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": MAX_COMPLETION_TOKENS,
                    "reasoning_effort": "low",
                },
            )
            http_seconds = time.monotonic() - sent
            response.raise_for_status()
            return response.json(), startup_seconds, http_seconds
        except Exception as error:
            size = os.fstat(log.fileno()).st_size
            tail = os.pread(log.fileno(), 8192, max(0, size - 8192)).decode(errors="replace")
            raise RuntimeError(f"{error}\nServer log:\n{tail}") from error
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    tokenizer_path, = (ENGINE.parent / ".venv").glob(
        "lib/python*/site-packages/muse_inference/tokenizers/glimmer_1_5"
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    TARGET.mkdir(exist_ok=True)
    output = TARGET / "kv-bench.jsonl"
    failures = []
    with tempfile.TemporaryDirectory(prefix="kv-bench-", dir=TARGET) as cache_dir, output.open(
        "w", encoding="utf-8"
    ) as results:
        cache = Path(cache_dir)
        for label, persist, prompt, expected, expect_reuse in cases():
            messages = [{"role": "user", "content": prompt}]
            token_count = prompt_token_count(tokenizer, messages)
            if token_count >= MAX_PROMPT_TOKENS:
                raise ValueError(f"{label}: prompt has {token_count} tokens")
            print(f"{label}: {token_count} prompt tokens, starting server", flush=True)
            data, startup_seconds, http_seconds = request(cache, persist, messages)
            usage = data["usage"]
            answer = data["choices"][0]["message"]["content"]
            disk_tokens = usage.get("timings", {}).get("disk_tokens")
            correct = isinstance(answer, str) and answer.strip() == expected
            reuse_matches = type(disk_tokens) is int and (
                disk_tokens > 0 if expect_reuse else disk_tokens == 0
            )
            row = {
                "case": label,
                "persist_kv": persist,
                "local_prompt_tokens": token_count,
                "startup_seconds": round(startup_seconds, 3),
                "http_seconds": round(http_seconds, 3),
                "cache_bytes": sum(path.stat().st_size for path in cache.rglob("*") if path.is_file()),
                "disk_tokens": disk_tokens,
                "expected_disk_reuse": expect_reuse,
                "answer": answer,
                "expected_answer": expected,
                "passed": correct and reuse_matches,
                "usage": usage,
            }
            line = json.dumps(row)
            print(line, file=results, flush=True)
            print(line, flush=True)
            if not row["passed"]:
                failures.append(label)

    if failures:
        raise AssertionError(f"Failed cases: {', '.join(failures)}. See {output}")


if __name__ == "__main__":
    main()
