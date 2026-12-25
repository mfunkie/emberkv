#!/usr/bin/env python3
"""Runs coding tasks in Pi and scores the results with tests that the model does not see.

  run.py LABEL LEVEL [TASK...]    LEVEL is low, medium, high or xhigh
  run.py --check                  score the reference solutions and the empty starting points

BASE_URL selects the server (default http://127.0.0.1:8766/v1). The model works alone and can run
commands. If ~/.pi/agent/extensions/sandbox exists, the script uses it to confine them.
"""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
TASKS = ["queue", "refunds", "cron", "intervals", "mustache", "sheet"]
LIMIT = int(os.environ.get("LIMIT", 1200))
MODEL = ("muse-inference", "glimmer_1_5")


def call(command, cwd, seconds, env=None, out=subprocess.PIPE):
    """Runs a command and ends everything that it started. Returns its output and whether time ran out."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                               stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
    late = False
    try:
        text = process.communicate(timeout=seconds)[0]
    except subprocess.TimeoutExpired:
        late = True
        text = ""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    return text or "", late


def check(task, folder):
    folder_of_tests = HERE / "tasks" / task / "hidden"
    env = {**os.environ, "HID": str(folder_of_tests), "PYTHONDONTWRITEBYTECODE": "1"}
    text, _ = call(["bash", str(HERE / "tasks" / task / "check.sh"), str(folder)], folder, 400, env)
    score = re.search(r"SCORE (\d+)/(\d+)", text)
    return (int(score[1]), int(score[2])) if score else (0, 0), text


def profile(folder):
    """A Pi profile with only this model, so that personal settings do not affect the result."""
    home = Path.home() / ".pi/agent"
    (folder / "extensions").mkdir(parents=True)
    shutil.copy(HERE.parents[1] / "pi/glimmer-fast.ts", folder / "extensions")
    if (home / "extensions/sandbox").exists():
        shutil.copytree(home / "extensions/sandbox", folder / "extensions/sandbox")
        settings = json.loads((home / "extensions/sandbox.json").read_text())
        settings.setdefault("filesystem", {}).setdefault("denyRead", []).append(str(HERE))
        (folder / "extensions/sandbox.json").write_text(json.dumps(settings))
    model = {"id": MODEL[1], "reasoning": True, "input": ["text"], "contextWindow": 131072, "maxTokens": 32768,
             "thinkingLevelMap": {"off": None, "minimal": None, "low": "low", "medium": "medium", "high": "high",
                                  "xhigh": "xhigh", "max": None},
             "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
             "compat": {"supportsStore": False, "supportsDeveloperRole": False, "supportsReasoningEffort": True,
                        "supportsLongCacheRetention": False, "maxTokensField": "max_tokens"}}
    url = os.environ.get("BASE_URL", "http://127.0.0.1:8766/v1")
    (folder / "models.json").write_text(json.dumps({"providers": {MODEL[0]: {
        "baseUrl": url, "api": "openai-completions", "apiKey": "local", "models": [model]}}}))
    (folder / "settings.json").write_text("{}")


def run(label, level, task, work):
    folder = work / task
    shutil.copytree(HERE / "tasks" / task / "repo", folder)
    git = ["git", "-c", "user.name=bench", "-c", "user.email=bench@localhost"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "start"]):
        subprocess.run(git + command, cwd=folder, check=True)
    log = HERE / "results" / label / f"{task}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    prompt = (HERE / "tasks" / task / "prompt.txt").read_text()
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(work / "agent"), "PI_OFFLINE": "1"}
    start = time.time()
    with log.open("w") as out:
        _, late = call(["pi", "-p", "--mode", "json", "--no-session", "--provider", MODEL[0], "--model", MODEL[1],
                        "--thinking", level, prompt], folder, LIMIT, env, out)
    seconds = round(time.time() - start)
    tokens = 0
    stop = ""
    for line in log.read_text().splitlines():
        if '"type":"message_end"' in line and '"role":"assistant"' in line:
            message = json.loads(line)["message"]
            tokens += message["usage"].get("output", 0)
            stop = message.get("stopReason")
    (passed, total), text = check(task, folder)
    log.with_suffix(".check").write_text(text)
    note = "time limit" if late else "" if stop == "stop" else stop
    row = [label, task, passed, total, seconds, tokens, note]
    print(*row, sep="\t", flush=True)
    with (HERE / "results/runs.tsv").open("a") as out:
        print(*row, sep="\t", file=out)


def main():
    if sys.argv[1:] == ["--check"]:
        for task in TASKS:
            solution, starter = (check(task, HERE / "tasks" / task / name)[0] for name in ("solution", "repo"))
            print(f"{task:10} solution {solution[0]}/{solution[1]}   starting point {starter[0]}/{starter[1]}")
        return
    if len(sys.argv) < 3 or set(sys.argv[3:]) - set(TASKS):
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="coding-") as work:
        work = Path(work).resolve()
        profile(work / "agent")
        for task in sys.argv[3:] or TASKS:
            run(sys.argv[1], sys.argv[2], task, work)


main()
