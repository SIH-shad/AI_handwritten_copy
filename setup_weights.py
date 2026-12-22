"""Download the upstream code and the two weight files we need."""
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

COMMIT = "059e2f2bcb7372231038719e955597917c1a8783"
UPSTREAM = Path("vendor/DiffusionPen")
FILES = ["diffusionpen_iam_model_path/models/ema_ckpt.pt", "style_models/iam_style_diffusionpen.pth"]

if __name__ == "__main__":
    if not UPSTREAM.exists():
        subprocess.run(["git", "clone", "https://github.com/koninik/DiffusionPen", str(UPSTREAM)], check=True)
    subprocess.run(["git", "-C", str(UPSTREAM), "checkout", "-q", COMMIT], check=True)
    for name in FILES:
        print(hf_hub_download("konnik/DiffusionPen", name, local_dir="weights"))
