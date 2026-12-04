"""
LESSON 6, step 1: download GPT-2 (124M) once. Everything after this runs offline.

    python scripts/download_gpt2.py            # ~550 MB into models/gpt2/
    python scripts/download_gpt2.py --size medium   # 355M parameters, ~1.5 GB

Fetches four files from Hugging Face (OpenAI released these weights in 2019):
    config.json        the model's shape
    vocab.json         token string -> id, for GPT-2's 50,257 BPE tokens
    merges.txt         the 50,000 merges, in the order they were learned
    model.safetensors  the weights

Then run:  python scripts/convert_gpt2.py   (turns them into a tinygpt checkpoint)
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOS = {"small": "openai-community/gpt2", "medium": "openai-community/gpt2-medium"}
FILES = ["config.json", "vocab.json", "merges.txt", "model.safetensors"]


def fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  {dest.name}: already downloaded")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "tinygpt-lesson"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, t0, last = 0, time.time(), 0.0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 0.5 or done == total:
                last = time.time()
                pct = f"{100 * done / total:5.1f}%" if total else ""
                mb_s = done / 1e6 / max(time.time() - t0, 1e-6)
                sys.stdout.write(f"\r  {dest.name}: {done / 1e6:8.1f} MB {pct} ({mb_s:.1f} MB/s)")
                sys.stdout.flush()
    tmp.replace(dest)
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", choices=REPOS, default="small")
    p.add_argument("--out", help="folder (default: models/gpt2 or models/gpt2-medium)")
    args = p.parse_args()
    out = Path(args.out) if args.out else ROOT / "models" / ("gpt2" if args.size == "small" else "gpt2-medium")
    out.mkdir(parents=True, exist_ok=True)
    print(f"downloading GPT-2 {args.size} into {out}")
    for name in FILES:
        fetch(f"https://huggingface.co/{REPOS[args.size]}/resolve/main/{name}", out / name)
    print("done. next:  python scripts/convert_gpt2.py" + ("" if args.size == "small" else f" --src {out}"))


if __name__ == "__main__":
    main()
