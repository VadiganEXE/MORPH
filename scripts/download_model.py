"""Download the Qwen3.5-2B-MoE-A1.3B-abliterated checkpoint into the project tree."""
import os
from huggingface_hub import snapshot_download

os.environ.setdefault("HF_HOME", "/home/z/my-project/hf_home")

REPO = "luvette/Qwen3.5-2B-MoE-A1.3B-abliterated"
DEST = "/home/z/my-project/models/qwen35-2b-moe-abliterated"

p = snapshot_download(
    repo_id=REPO,
    local_dir=DEST,
    max_workers=2,
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
)
print("DOWNLOAD_DONE", p, flush=True)
