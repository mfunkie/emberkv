#!/usr/bin/env python3
"""Switch just Pi's local Glimmer profile. Preserve unrelated providers and defaults."""
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

if sys.argv[1:] not in (["rust"], ["meta"]):
    raise SystemExit("Usage: pi/connect.py rust|meta")
rust = sys.argv[1] == "rust"
path = Path.home() / ".pi/agent/models.json"
if path.is_symlink():
    raise SystemExit("Expected a regular Pi configuration file")
data = json.loads(path.read_text())
profile = data["providers"]["muse-inference"]
urls = ["http://127.0.0.1:8765/v1", "http://127.0.0.1:8766/v1"]
if profile["baseUrl"] not in urls or [m["id"] for m in profile["models"]] != ["glimmer_1_5"]:
    raise SystemExit("Expected a dedicated local Glimmer profile")
url = urls[int(rust)]
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with client.open(url + "/models", timeout=5) as response:
    ids = {model["id"] for model in json.load(response)["data"]}
if ("glimmer-rust" if rust else "glimmer_1_5") not in ids:
    raise SystemExit("Unexpected server model")
profile["baseUrl"] = url
model = profile["models"][0]
model["name"] = "Muse Glimmer 1.5 30B (Rust KV)" if rust else "Muse Glimmer 1.5 30B (Local)"
model["reasoning"] = not rust
model["compat"]["supportsReasoningEffort"] = not rust
with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
    json.dump(data, out, indent=2)
    out.write("\n")
os.replace(out.name, path)
print(f"muse-inference/glimmer_1_5 -> {url}")
