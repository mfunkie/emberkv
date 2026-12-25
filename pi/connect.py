#!/usr/bin/env python3
"""Switch just Pi's local Glimmer profile. Preserve unrelated providers and defaults."""
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

if sys.argv[1:] not in (["native"], ["rust"], ["meta"]):
    raise SystemExit("Usage: pi/connect.py native|rust|meta")
rust = sys.argv[1] != "meta"
path = Path.home() / ".pi/agent/models.json"
if path.is_symlink():
    raise SystemExit("Expected a regular Pi configuration file")
data = json.loads(path.read_text()) if path.exists() else {}
providers = data.setdefault("providers", {})
profile = providers.setdefault("muse-inference", {
    "baseUrl": "http://127.0.0.1:8766/v1", "api": "openai-completions", "apiKey": "local",
    "models": [{
        "id": "glimmer_1_5", "input": ["text"], "contextWindow": 1048560,
        "maxTokens": 32768, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "compat": {"supportsStore": False, "supportsDeveloperRole": False,
                   "supportsLongCacheRetention": False, "maxTokensField": "max_tokens"}
    }]
})
urls = ["http://127.0.0.1:8765/v1", "http://127.0.0.1:8766/v1"]
if profile["baseUrl"] not in urls or [m["id"] for m in profile["models"]] != ["glimmer_1_5"]:
    raise SystemExit("Expected a dedicated local Glimmer profile")
url = urls[int(rust)]
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with client.open(url + "/models", timeout=5) as response:
    models = {model["id"]: model for model in json.load(response)["data"]}
server = models.get("glimmer-rust" if rust else "glimmer_1_5")
if server is None:
    raise SystemExit("Unexpected server model")
native = rust and server.get("backend") == "emberkv-native"
if sys.argv[1] == "native" and not native:
    raise SystemExit("Expected EmberKV Native. Start ./run-native-kv serve on port 8766.")
profile["baseUrl"] = url
model = profile["models"][0]
label = "EmberKV Native" if native else "Rust KV" if rust else "Local"
model["name"] = f"Muse Glimmer 1.5 30B ({label})"
# Pi's thinking levels. The extension pi/glimmer-fast.ts passes them on to the engine.
model["reasoning"] = True
model["thinkingLevelMap"] = {"off": None, "minimal": None, "low": "low", "medium": "medium",
                             "high": "high", "xhigh": "xhigh", "max": None}
model.setdefault("compat", {})["supportsReasoningEffort"] = True
path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
    json.dump(data, out, indent=2)
    out.write("\n")
os.replace(out.name, path)
print(f"muse-inference/glimmer_1_5 -> {url}")
