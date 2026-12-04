"""
Write docs/explainer/tokenizer_data.js: everything the lesson 2 page needs
(the learned merges, how often each pair was seen, and both models' training
logs), so the page works offline from a file:// URL.

    python scripts/export_tokenizer_page.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tinygpt.bpe import learn_merges  # noqa: E402
from tinygpt.data import load_text, split_text  # noqa: E402
from tinygpt.tokenizer import tokenizer_from_dict  # noqa: E402


def run_summary(history_path: Path, chars_per_token: float) -> dict | None:
    if not history_path.exists():
        return None
    h = json.loads(history_path.read_text())
    per_char = h.get("val_per_char") or [v / chars_per_token for v in h["val"]]
    return {
        "steps": h["steps"],
        "val_per_char": [round(v, 4) for v in per_char],
        "chars_per_token": h.get("chars_per_token", chars_per_token),
        "samples": h.get("samples", []),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/shakespeare-bpe.pt")
    p.add_argument("--data", default="data/shakespeare.txt")
    p.add_argument("--out", default="docs/explainer/tokenizer_data.js")
    args = p.parse_args()

    ckpt = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=True)
    tok = tokenizer_from_dict(ckpt["tokenizer"])
    train_text = split_text(load_text(ROOT / args.data))[0]
    # Re-learn the merges to get the count behind each one (training is
    # deterministic, so they must come out identical).
    learned = list(learn_merges(train_text, tok.vocab_size - 256, tok.pattern))
    assert [m.pair for m in learned] == tok.merges, "merges differ from the checkpoint's tokenizer"

    bpe_cpt = ckpt.get("history", {}).get("chars_per_token", 2.3)
    data = {
        "merges": [list(m) for m in tok.merges],
        "counts": [m.count for m in learned],
        "totals": [m.total_tokens for m in learned],
        "train_bytes": len(train_text.encode("utf-8")),
        "train_chars": len(train_text),
        "train_tokens": len(tok.encode(train_text)),
        "runs": {
            "char": run_summary(ROOT / "checkpoints/shakespeare.json", 1.0),
            "bpe": run_summary((ROOT / args.ckpt).with_suffix(".json"), bpe_cpt),
        },
    }
    out = ROOT / args.out
    out.write_text("window.TOKENIZER_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
