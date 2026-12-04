"""
LESSON 7, step 1: download a set of instruction-and-answer examples, once.

    python scripts/download_sft_data.py      # 13 MB -> data/downloads/dolly-15k.jsonl

databricks-dolly-15k: 15,011 questions and instructions with answers, written
by Databricks employees in 2023 (license CC BY-SA 3.0). Each line holds an
"instruction", an optional "context" (a passage to read), a "response" and a
"category" (open_qa, brainstorming, summarization, ...).

Then:  python sft.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_gpt2 import fetch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"


def main():
    out = ROOT / "data" / "downloads" / "dolly-15k.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading databricks-dolly-15k into {out.relative_to(ROOT)}")
    fetch(URL, out)
    print("done. next:  python sft.py --show 3   (see how examples are laid out), then  python sft.py")


if __name__ == "__main__":
    main()
