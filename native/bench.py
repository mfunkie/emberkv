"""Run one test server at a time. Requires the ports to be free."""

import hashlib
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


def extra_jobs():
    yield (
        "code",
        "Write a Rust function that merges sorted lists of time intervals. "
        "Explain the complexity and include two unit tests.",
        192,
    )
    inventory = "\n".join(
        f"Box {i:03d}: {13 * i % 89} bolts, {17 * i % 67} nuts, rack {i % 12}."
        for i in range(96)
    )
    yield (
        "inventory",
        "Warehouse stock report\n" + inventory
        + "\nQuote the three lines for boxes 007, 053 and 091. Then summarize their contents.",
        192,
    )


def varied_jobs():
    yield (
        "typescript",
        "Write a TypeScript function to group an array of records by a property. "
        "Preserve the input order. Show an example and a unit test.",
        192,
    )
    yield (
        "prose",
        "In plain English, explain why the seasons change. Include a comparison "
        "of the two hemispheres and a concrete example.",
        192,
    )
    yield (
        "edit",
        "Suggest a fix for this Python function, show a diff, and explain two edge cases."
        "\ndef average(xs):\n    return sum(xs) / len(xs)\n",
        192,
    )
    yield (
        "json",
        "Return a JSON array of objects for days 1 through 12. Each object must have "
        "keys day, weekday, and hours. Start on Monday and use 8 hours on weekdays, "
        "zero on weekends. Output only JSON.",
        192,
    )


def tile_sweep(client, url, model):
    """Time one-token replies with exact suffix lengths on a warm native server."""

    def request(prefix, count):
        response = client.post(
            url + "/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prefix + " a" * count}],
                "max_tokens": 1,
                "temperature": 0,
                "reasoning_effort": "low",
            },
        )
        usage = response.raise_for_status().json()["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        assert usage["completion_tokens"] == 1
        return usage["prompt_tokens"] - cached, usage["timings"]["ttft_ms"]

    # Alternate the first word so only the template can match the previous
    # request. Calibrate both lengths to account for template tokens.
    prefixes = ("red", "blue")
    overhead = {word: request(word, 0)[0] for word in prefixes}
    lengths = (24, 32, 40, 72, 88, 91, 104, 112, 120, 128)
    rows = []
    for repeat in range(3):
        for length in (reversed(lengths) if repeat == 1 else lengths):
            word = prefixes[len(rows) % 2]
            n, ms = request(word, length - overhead[word])
            assert n == length, (n, length)
            rows.append({"uncached": n, "ttft_ms": ms})
    return rows


def output_ids(log, rows):
    """Split TRACE_IDS by actual generation counts. Fail on incomplete traces."""
    tokens = [
        int(token)
        for line in Path(log).read_text().splitlines()
        if all(part.isdecimal() for part in line.split())
        for token in line.split()
    ]
    if len(tokens) != sum(row["generated"] for row in rows):
        raise ValueError(f"Incomplete token trace in {log}")
    offset = 0
    by_case = {}
    for row in rows:
        end = offset + row["generated"]
        ids = tokens[offset:end]
        by_case[row["case"]] = ids
        row["token_sha256"] = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
        offset = end
    return by_case


def suite(name, extended=False, tiles=False, varied=False, check_ids=False):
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
        "prepared-before": "./target/native-prepared-before",
        "prepared-linear": "./run-native-kv",
        "prepared-target": "./run-native-kv",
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
            "DRAFT_TREE",
            "GPU_DRAFT",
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
        if name in ("prepared", "prepared-before", "prepared-linear", "prepared-target"):
            env["PREPACK_Q4"] = "1"
        if name == "prepared-target":
            env.update(DRAFT="0", LOOKUP="0")
        if name == "prepared-linear":
            env["DRAFT_TREE"] = "0"
        if name in ("before", "prepared-before"):
            # Run a saved native release with the same profile as run-native-kv.
            env.update(PERSIST_KV="1", DRAFT="7", LOOKUP="1", CONTEXT="1048560")
        if check_ids:
            env["TRACE_IDS"] = "1"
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
            cases = [
                (label, prompt, min(limit, 128))
                for label, prompt, limit in list(jobs())[:4]
            ] + [
                (
                    "recall",
                    "The river code is WILLOW.\n"
                    + "Survey complete.\n" * 64
                    + "What is the river code? Reply with the code only.",
                    128,
                )
            ]
            if extended:
                cases.extend(extra_jobs())
            if varied:
                cases.extend(varied_jobs())
            for label, prompt, limit in cases:
                body = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": limit,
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
            assert results[4]["answer"].strip() == "WILLOW"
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
            if tiles:
                rows = tile_sweep(c, url, model)
                Path(f"target/{name}-tiles.json").write_text(
                    json.dumps(rows, indent=2) + "\n"
                )
        finally:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    if check_ids:
        by_case = output_ids(log.name, results)
        Path(f"target/{name}-results.json").write_text(json.dumps(results, indent=2) + "\n")
        return by_case


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extended", action="store_true", help="append code and inventory requests"
    )
    parser.add_argument(
        "--tiles", action="store_true", help="measure native prefill at ten batch sizes"
    )
    parser.add_argument(
        "--varied", action="store_true", help="append TypeScript, prose, edit and JSON requests"
    )
    parser.add_argument(
        "--check-ids", action="store_true",
        help="compare all output token IDs across native profiles, save per-case digests",
    )
    parser.add_argument("profiles", nargs="+")
    args = parser.parse_args()
    tile_profiles = {"prepared", "prepared-before", "native", "before"}
    if args.tiles and not set(args.profiles) <= tile_profiles:
        parser.error("--tiles requires a native KV profile")
    if args.check_ids:
        supported = tile_profiles | {"direct", "prepared-target", "prepared-linear"}
        if args.tiles or not set(args.profiles) <= supported:
            parser.error("--check-ids requires native profiles without --tiles")
    reference = None
    for name in args.profiles:
        ids = suite(name, args.extended, args.tiles, args.varied, args.check_ids)
        if args.check_ids:
            if reference is None:
                reference = ids
            for label, expected in reference.items():
                if ids[label] != expected:
                    raise ValueError(f"Output token mismatch for {name} on {label}")
            print(name, sum(map(len, ids.values())), "output IDs checked", flush=True)
