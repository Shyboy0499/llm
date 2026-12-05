"""
Make practice texts to train on, offline. Two experiments that books can't give you:

    python scripts/make_data.py               # writes data/addition.txt, data/addition_padded.txt, data/python.txt
    python scripts/make_data.py --digits 2    # easier sums (0-99)
    python scripts/make_data.py --digits 4    # harder sums (0-9999)
    python scripts/make_data.py --backwards   # every answer written backwards, units digit first

data/addition.txt   lines like "347+589=936". Can a transformer learn to add from
                    examples alone, with no rules? Train on it, then test it with
                    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt
data/addition_padded.txt
                    the same sums with zeros in front, so every number has the same
                    length: "047+589=0636". Now each digit of the answer is made from
                    the digits exactly 5 and 9 characters before it, in every sum.
                    Trained with --arch modern, the model gets them all right.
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


def addition_lines(n: int, digits: int, seed: int = 0, pad: bool = False, reverse: bool = False) -> list[str]:
    """n sums with numbers below 10**digits.
    pad: zeros in front, so the numbers have `digits` digits and the answer one more.
    reverse: write each answer backwards."""
    rng = random.Random(seed)
    top = 10 ** digits
    lines = []
    for _ in range(n):
        a, b = rng.randrange(top), rng.randrange(top)
        if pad:
            question, total = f"{a:0{digits}d}+{b:0{digits}d}", str(a + b).zfill(digits + 1)
        else:
            question, total = f"{a}+{b}", str(a + b)
        lines.append(f"{question}={total[::-1] if reverse else total}")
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
    p.add_argument("--backwards", action="store_true", help="write every answer backwards, units digit first")
    args = p.parse_args()

    for name, pad in (("addition.txt", False), ("addition_padded.txt", True)):
        out = ROOT / "data" / name
        lines = addition_lines(args.lines, args.digits, pad=pad, reverse=args.backwards)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {out.relative_to(ROOT)}: {args.lines:,} sums up to {10 ** args.digits - 1:,}"
              + (", answers backwards" if args.backwards else "")
              + f", {out.stat().st_size / 1e6:.1f} MB   e.g. {lines[2]}")

    out = ROOT / "data" / "python.txt"
    out.write_text(python_text(), encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}: this repo's Python code, {out.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
