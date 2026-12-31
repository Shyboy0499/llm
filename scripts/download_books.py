"""
MORE DATA: download hundreds of old books (PG-19) and make one big training text.

    python scripts/download_books.py               # 600 books, about 230 MB, then cleans them
    python scripts/download_books.py --books 100   # a smaller set (faster to download and train on)

The books in data/ are one to four novels each, about 1 MB. A small model
learns them in ten minutes and then starts memorising: there just isn't enough
English in 1 MB. This script makes a text two hundred times bigger, in the same
old-book style, so the same model can keep learning for hours.

PG-19 (Rae et al., DeepMind, 2019) is 28,752 Project Gutenberg books
published before 1919, with the licence boilerplate already removed. Its
packaging is Apache-2.0; the books themselves are public domain.
https://github.com/google-deepmind/pg19

Writes:
    data/downloads/books-big.txt        the training text (the chosen train-split books, cleaned)
    data/downloads/books-big.ids.txt    which books went in, so a run can be repeated
    data/downloads/books-eval.txt       held-out text: a slice of each of PG-19's 50 validation books

What "cleaned" means, per book:
    - curly quotes and dashes made straight, accents dropped (é -> e), any
      other character outside plain ASCII removed, so a character model's
      alphabet stays small and every file in data/ shares it
    - books that aren't mostly English, or are mostly non-ASCII (Old English,
      Greek), skipped
    - the same title twice (a second edition) kept once
    - any book by an author already in data/ (Shakespeare, Wells, Shelley,
      Verne, Stevenson) skipped, and then every remaining book checked
      passage by passage against the held-out ends of data/*.txt, so no
      test text can leak into training (see find_leaks)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from download_gpt2 import fetch  # noqa: E402
from tinygpt.data import split_text  # noqa: E402

URL = "https://storage.googleapis.com/deepmind-gutenberg/"
LIST_URL = "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o"
FOLDER = ROOT / "data" / "downloads" / "pg19"
OUT_TRAIN = ROOT / "data" / "downloads" / "books-big.txt"
OUT_IDS = ROOT / "data" / "downloads" / "books-big.ids.txt"
OUT_EVAL = ROOT / "data" / "downloads" / "books-eval.txt"

# The held-out ends of these files are the test texts the shipped models are scored on.
REPO_BOOKS = ["shakespeare", "wells", "frankenstein", "verne", "jekyll"]
SAME_AUTHORS = re.compile(r"shakespeare|\bwells\b|shelley|verne|stevenson|jekyll|frankenstein", re.I)

STRAIGHT = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-",
                          "…": "...", "\u00a0": " ", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "£": "L"})
COMMON = set("the of and to a in that is was he it for with as his on be at by i had not are but "
             "from or have an they which you were her she all this one would there their".split())
EVAL_SLICE = 40_000     # characters taken from the middle of each validation book
WINDOW, STRIDE = 64, 16  # leak check: passages of 64 characters, sampled every 16


def clean(text: str) -> str:
    text = text.translate(STRAIGHT)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if c == "\n" or " " <= c <= "~")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)       # PG-19 has runs of blank lines between sections
    return text.strip()


def looks_english(raw: str) -> bool:
    sample = raw[len(raw) // 4: len(raw) // 4 + 50_000]
    if sum(ord(c) > 127 for c in sample) > 0.005 * max(1, len(sample)):
        return False                                # Old English, Greek, French with lots of accents...
    words = re.findall(r"[a-z]+", sample.lower())
    return bool(words) and sum(w in COMMON for w in words) / len(words) > 0.25


def squash(text: str) -> str:
    """Lower-case, one space for any run of whitespace: two editions of a passage
    wrapped at different widths still compare equal."""
    return re.sub(r"\s+", " ", text.lower())


def fingerprints(text: str) -> set[bytes]:
    """Every 64-character passage of the held-out texts (every offset)."""
    s = squash(text)
    return {hashlib.blake2b(s[i: i + WINDOW].encode(), digest_size=8).digest()
            for i in range(len(s) - WINDOW + 1)}


def find_leaks(book: str, held_out: set[bytes]) -> int:
    """How many of the book's passages (every 16 characters) also appear in the
    held-out text. Any copied stretch longer than 80 characters is caught."""
    s = squash(book)
    return sum(hashlib.blake2b(s[i: i + WINDOW].encode(), digest_size=8).digest() in held_out
               for i in range(0, len(s) - WINDOW + 1, STRIDE))


def list_split(split: str) -> list[str]:
    """The book ids in one PG-19 split (the bucket keeps one file per book), sorted."""
    cache = FOLDER / f"{split}_ids.txt"
    if cache.exists():
        return cache.read_text().split()
    ids, token = [], ""
    while True:
        url = f"{LIST_URL}?prefix={split}/&fields=items(name),nextPageToken&maxResults=1000"
        with urllib.request.urlopen(url + (f"&pageToken={token}" if token else ""), timeout=60) as r:
            page = json.load(r)
        ids += [item["name"].split("/")[1][:-4] for item in page.get("items", []) if item["name"].endswith(".txt")]
        token = page.get("nextPageToken")
        if not token:
            break
    ids.sort(key=int)
    cache.write_text("\n".join(ids) + "\n")
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--books", type=int, default=600, help="how many train-split books to download")
    p.add_argument("--seed", type=int, default=1919, help="which books (a random pick, repeatable)")
    args = p.parse_args()
    for split in ("train", "validation"):
        (FOLDER / split).mkdir(parents=True, exist_ok=True)
    fetch(URL + "metadata.csv", FOLDER / "metadata.csv")
    meta = {row[0]: row for row in csv.reader(open(FOLDER / "metadata.csv", encoding="utf-8"))}
    ids = {split: list_split(split) for split in ("train", "validation")}

    # 1. the held-out text: PG-19's own validation books, plus the test ends of data/*.txt
    eval_parts = []
    for book_id in ids["validation"]:
        path = FOLDER / "validation" / f"{book_id}.txt"
        fetch(URL + f"validation/{book_id}.txt", path)
        text = clean(path.read_text(encoding="utf-8", errors="replace"))
        middle = len(text) // 2
        eval_parts.append(text[middle - EVAL_SLICE // 2: middle + EVAL_SLICE // 2])
    OUT_EVAL.write_text("\n\n\n".join(eval_parts) + "\n", encoding="utf-8")
    print(f"wrote {OUT_EVAL.relative_to(ROOT)}: {len(eval_parts)} validation books, "
          f"{sum(map(len, eval_parts)) / 1e6:.1f} MB")
    held_out = set()
    for name in REPO_BOOKS:
        held_out |= fingerprints(split_text((ROOT / "data" / f"{name}.txt").read_text(encoding="utf-8"))[1])
    for part in eval_parts:
        held_out |= fingerprints(part)

    # 2. the training text
    candidates = [b for b in ids["train"] if b in meta and not SAME_AUTHORS.search(meta[b][1])]
    random.Random(args.seed).shuffle(candidates)
    titles, kept, skipped = set(), [], {"not English": 0, "same title": 0, "leak": 0}
    with open(OUT_TRAIN, "w", encoding="utf-8") as out:
        for book_id in candidates[: args.books]:
            path = FOLDER / "train" / f"{book_id}.txt"
            fetch(URL + f"train/{book_id}.txt", path)
            raw = path.read_text(encoding="utf-8", errors="replace")
            title = re.sub(r"\W+", " ", meta[book_id][1].lower()).strip()
            if not looks_english(raw):
                skipped["not English"] += 1
                continue
            if title in titles:
                skipped["same title"] += 1
                continue
            text = clean(raw)
            if find_leaks(text, held_out):
                skipped["leak"] += 1
                continue
            titles.add(title)
            kept.append(book_id)
            out.write(text + "\n\n\n")
    OUT_IDS.write_text("\n".join(kept) + "\n")
    size = OUT_TRAIN.stat().st_size
    print(f"wrote {OUT_TRAIN.relative_to(ROOT)}: {len(kept)} books, {size / 1e6:.0f} MB "
          f"(skipped {', '.join(f'{n} {why}' for why, n in skipped.items())})")
    print("next:  python train.py --data data/downloads/books-big.txt --val-data data/downloads/books-eval.txt "
          "--tokenizer bpe --vocab-size 4096 --arch modern --out checkpoints/books.pt")


if __name__ == "__main__":
    main()
