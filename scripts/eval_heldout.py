"""
Score models on text none of them trained on, in loss per character.

    python scripts/eval_heldout.py --ckpt trained/wells.pt checkpoints/books.pt
    python scripts/eval_heldout.py --ckpt checkpoints/books.pt --json results.json

The test texts are the ones train.py holds back: the last 10% of each book in
data/ (Shakespeare, Wells, Shelley, Verne, Stevenson), plus
data/downloads/books-eval.txt (slices of PG-19's 50 validation books, made by
scripts/download_books.py) if it's there.

Why per character: a character model and a BPE model cut the same text into
different numbers of pieces, so their per-token losses can't be compared. The
total loss over a text, divided by its characters, can. (Divide by ln 2 for
bits per character.)

Every model reads the text with as much context as it can hold: windows of its
own context length, moved half a window at a time, and only the second half of
each window counted (the first window counts in full). So no prediction is made
from a nearly empty context except at the very start.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tinygpt import load_checkpoint  # noqa: E402
from tinygpt.data import split_text  # noqa: E402

BOOKS = ["shakespeare", "wells", "frankenstein", "verne", "jekyll"]
PG19_EVAL = ROOT / "data" / "downloads" / "books-eval.txt"


def test_texts(limit: int | None = None) -> dict[str, str]:
    texts = {name: split_text((ROOT / "data" / f"{name}.txt").read_text(encoding="utf-8"))[1] for name in BOOKS}
    if PG19_EVAL.exists():
        texts["pg19-validation"] = PG19_EVAL.read_text(encoding="utf-8")
    if limit:
        texts = {name: text[:limit] for name, text in texts.items()}
    return texts


@torch.no_grad()
def loss_per_char(model, tokenizer, text: str, batch_size: int = 32) -> tuple[float, int]:
    """(loss per character, characters the model couldn't read and skipped)."""
    missing = set(tokenizer.unknown_chars(text))
    unknown = sum(c in missing for c in text) if missing else 0
    ids = torch.tensor(tokenizer.encode(text, skip_unknown=True), dtype=torch.long)
    chars = len(tokenizer.decode(ids.tolist()))
    T = model.cfg.block_size
    half = T // 2
    starts = list(range(0, max(1, len(ids) - T), half))
    total, counted = 0.0, 0
    for b in range(0, len(starts), batch_size):
        group = starts[b: b + batch_size]
        x = torch.stack([ids[s: s + T] for s in group])
        y = torch.stack([ids[s + 1: s + T + 1] for s in group])
        logits = model(x)[0]
        losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(len(group), T)
        for row, s in enumerate(group):
            keep = losses[row] if s == 0 else losses[row, half:]
            total += keep.sum().item()
            counted += keep.numel()
    # The last few tokens after the final window
    end = starts[-1] + T
    if end + 1 < len(ids):
        x = ids[len(ids) - 1 - T: len(ids) - 1].unsqueeze(0)
        y = ids[len(ids) - T: len(ids)].unsqueeze(0)
        tail = F.cross_entropy(model(x)[0][0], y[0], reduction="none")[-(len(ids) - 1 - end):]
        total += tail.sum().item()
        counted += tail.numel()
    # Characters per counted token: the very first token is never predicted.
    chars_counted = chars * counted / max(1, len(ids) - 1)
    return total / chars_counted, unknown


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--limit", type=int, help="score only the first N characters of each text (quick check)")
    p.add_argument("--json", help="also write the table here")
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    texts = test_texts(args.limit)
    results = {}
    print(f"{'model':38}" + "".join(f"{name[:13]:>14}" for name in texts))
    for path in args.ckpt:
        model, tokenizer, _ = load_checkpoint(path, "cpu")
        model.eval()
        row = {}
        for name, text in texts.items():
            loss, unknown = loss_per_char(model, tokenizer, text)
            row[name] = {"loss_per_char": round(loss, 4), "bits_per_char": round(loss / math.log(2), 4),
                         "unknown_chars": unknown}
        results[path] = row
        print(f"{path:38}" + "".join(
            f"{row[n]['loss_per_char']:>13.3f}{'*' if row[n]['unknown_chars'] else ' '}" for n in texts), flush=True)
    print("loss per character, lower is better. * = the model's alphabet lacks some characters; those were skipped.")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
