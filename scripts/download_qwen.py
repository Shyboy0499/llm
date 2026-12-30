"""
LESSON 9, step 1: download Qwen2.5-Instruct once. Everything after this runs offline.

    python scripts/download_qwen.py              # 0.5B parameters, 1 GB, into models/qwen2.5-0.5b-instruct/
    python scripts/download_qwen.py --size 1.5b  # 1.5B parameters, 3 GB: smarter, needs 8 GB of free memory

Fetches six files from Hugging Face (Alibaba released these weights in
September 2024, under the Apache 2.0 licence):
    config.json            the model's shape
    vocab.json, merges.txt the 151,643 BPE tokens and their 151,387 merges
    tokenizer_config.json  the special tokens (<|im_start|>, <|im_end|>, ...)
    model.safetensors      the weights
    LICENSE                the licence

The weights are checked against the fingerprint (SHA-256) that Hugging Face
publishes, so a broken download can't slip through.

Then run:  python scripts/convert_qwen.py   (turns them into a tinygpt checkpoint)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_gpt2 import fetch  # noqa: E402

MODELS = {
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"),
}
FILES = ["config.json", "vocab.json", "merges.txt", "tokenizer_config.json", "LICENSE", "model.safetensors"]


def folder_for(size: str) -> Path:
    return ROOT / "models" / f"qwen2.5-{size}-instruct"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", choices=MODELS, default="0.5b")
    args = p.parse_args()
    repo, expected = MODELS[args.size]
    out = folder_for(args.size)
    out.mkdir(parents=True, exist_ok=True)
    print(f"downloading {repo} into {out}")
    for name in FILES:
        try:
            fetch(f"https://huggingface.co/{repo}/resolve/main/{name}", out / name)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                sys.exit("Hugging Face is busy (it limits how often one internet address can download).\n"
                         "Wait 10 minutes and run this again: it carries on where it stopped.")
            raise
    weights = out / "model.safetensors"
    print("  checking the weights' fingerprint...", flush=True)
    if sha256(weights) != expected:
        weights.unlink()
        sys.exit("The download is damaged (its fingerprint doesn't match). Run this again.")
    print("done. next:  python scripts/convert_qwen.py" + ("" if args.size == "0.5b" else f" --size {args.size}"))


if __name__ == "__main__":
    main()
