from hashlib import file_digest
from pathlib import Path
from huggingface_hub import hf_hub_download
repo = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
rev = "916bf4e6737f6e99751310a7d4c569f21da516aa"
for prefix,sha in [("", "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),
                   ("dflash-", "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2")]:
    name = prefix+"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    path = Path("weights")/name
    if not path.exists():
        hf_hub_download(repo,name,revision=rev,local_dir="weights")
    with path.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=sha:
            raise SystemExit(f"Checksum mismatch: {name}")
    print(f"Verified {name}",flush=True)
