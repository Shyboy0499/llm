"""
LESSON 10: more training data. Download TinyStories and make training texts from it.

    python scripts/download_stories.py            # 2.2 GB download, then makes the texts below
    python scripts/download_stories.py --mb 100   # a smaller big text (faster to train on)

TinyStories (Eldan and Li, Microsoft Research, 2023) is about 2.7 million
short stories that GPT-4 wrote using only words a 3-to-4-year-old knows.
It was made to answer the question: how small can a language model be and
still write coherent English? Small models trained on it write proper stories,
which models of the same size trained on web text can't.

Writes:
    data/downloads/stories-big.txt   the first --mb megabytes of stories (default 400 MB), for long runs
    data/stories.txt                 10 MB of other stories (from the validation file), in the repo

Each story is cleaned (curly quotes made straight, the few stories with
garbled characters dropped), and stories are separated by a blank line.

Licence: CDLA-Sharing-1.0 (https://cdla.dev/sharing-1-0/). You may use,
change and share the data; if you share it, share it under the same licence.
Models trained on it aren't covered by the data licence.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_gpt2 import fetch  # noqa: E402

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = ["TinyStoriesV2-GPT4-valid.txt", "TinyStoriesV2-GPT4-train.txt"]
FOLDER = ROOT / "data" / "downloads" / "tinystories"
SAMPLE_MB = 10

STRAIGHT = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "...", "\u00a0": " "})
ALLOWED = re.compile(r"[\n -~]*")       # after cleaning: plain printable ASCII and line breaks


def stories(path: Path):
    """Each cleaned story in the file, in order."""
    buffer = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == "<|endoftext|>":
                story = clean("".join(buffer))
                buffer = []
                if story:
                    yield story
            else:
                buffer.append(line)
    story = clean("".join(buffer))
    if story:
        yield story


def clean(story: str) -> str | None:
    story = story.translate(STRAIGHT).strip()
    story = re.sub(r"\n\s*\n+", "\n", story)          # a blank line now only ever means "next story"
    story = re.sub(r"[ \t]+", " ", story)
    if not story or not ALLOWED.fullmatch(story):
        return None
    return story


def write(source: Path, dest: Path, megabytes: float) -> tuple[int, int]:
    limit, size, count = megabytes * 1e6, 0, 0
    with open(dest, "w", encoding="utf-8") as out:
        for n, story in enumerate(stories(source)):
            if n == 0:
                continue          # the files start in the middle of a story
            out.write(story + "\n\n")
            size += len(story) + 2
            count += 1
            if size >= limit:
                break
    return count, size


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mb", type=float, default=400, help="size of data/downloads/stories-big.txt in MB")
    args = p.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        fetch(URL + name, FOLDER / name)

    count, size = write(FOLDER / FILES[1], ROOT / "data" / "downloads" / "stories-big.txt", args.mb)
    print(f"wrote data/downloads/stories-big.txt: {count:,} stories, {size / 1e6:.0f} MB")
    count, size = write(FOLDER / FILES[0], ROOT / "data" / "stories.txt", SAMPLE_MB)
    print(f"wrote data/stories.txt: {count:,} stories, {size / 1e6:.0f} MB")
    print("next:  python train.py --data data/stories.txt --tokenizer bpe --vocab-size 4096 --arch modern "
          "--out checkpoints/stories.pt")


if __name__ == "__main__":
    main()
