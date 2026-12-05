"""
Make practice texts to train on, offline. Two experiments that books can't give you:

    python scripts/make_data.py              # writes data/addition.txt, data/addition_reversed.txt, data/python.txt
    python scripts/make_data.py --digits 2   # easier sums (0-99): learned faster
    python scripts/make_data.py --digits 4   # harder sums (0-9999)

data/addition.txt   lines like "347+589=936". Can a transformer learn to add from
                    examples alone, with no rules? Train on it, then test it with
                    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt
data/addition_reversed.txt
                    the same sums with each answer written backwards: "347+589=639".
                    The model then writes the units digit first, the way you add on
                    paper, so it knows the carry before it writes the next digit.
data/python.txt     every Python file in this repo, one after another. Train on it
                    and the model writes code-shaped text: indents, def, self, colons.

The book files in data/ (wells.txt, frankenstein.txt, verne.txt, jekyll.txt) are
already there; data/README.md says where they come from.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def addition_lines(n: int, digits: int, seed: int = 0, reverse: bool = False) -> list[str]:
    """n sums with numbers below 10**digits. reverse: write each answer backwards."""
    rng = random.Random(seed)
    top = 10 ** digits
    lines = []
    for _ in range(n):
        a, b = rng.randrange(top), rng.randrange(top)
        total = str(a + b)
        lines.append(f"{a}+{b}={total[::-1] if reverse else total}")
    return lines


def python_text() -> str:
    files = sorted(p for p in ROOT.rglob("*.py")
                   if not any(part.startswith(".") or part in ("__pycache__", "models", "data") for part in p.parts))
    parts = [f"# ==== {p.relative_to(ROOT).as_posix()} ====\n{p.read_text(encoding='utf-8')}" for p in files]
    return "\n\n".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--digits", type=int, default=3, help="biggest number in a sum has this many digits (default 3)")
    p.add_argument("--lines", type=int, default=100_000, help="how many sums (default 100,000)")
    args = p.parse_args()

    for name, reverse in (("addition.txt", False), ("addition_reversed.txt", True)):
        out = ROOT / "data" / name
        out.write_text("\n".join(addition_lines(args.lines, args.digits, reverse=reverse)) + "\n",
                       encoding="utf-8", newline="\n")
        print(f"wrote {out.relative_to(ROOT)}: {args.lines:,} sums up to {10 ** args.digits - 1:,}"
              + (", answers backwards" if reverse else "") + f", {out.stat().st_size / 1e6:.1f} MB")

    out = ROOT / "data" / "python.txt"
    out.write_text(python_text(), encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}: this repo's Python code, {out.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
