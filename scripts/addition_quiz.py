"""
Quiz a model trained on sums (data/addition.txt or data/addition_padded.txt):
did it learn to add, or only to write things that look like sums?

    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt          # 20 sums it never saw
    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt -n 200   # a bigger test
    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt --ask 999+1
    python scripts/addition_quiz.py --ckpt checkpoints/addition_padded.pt

Every sum in the test is one the model never trained on, so a right answer
means it worked the sum out. The model writes its answer one digit at a time,
always taking its most likely next character, like a person writing.

It works out from the training text how the sums are written (padded with zeros
as in data/addition_padded.txt, or answers backwards) and asks the same way.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinygpt import load_checkpoint, term  # noqa: E402
from tinygpt.data import split_text  # noqa: E402


@dataclass
class SumFormat:
    """How the training text writes a sum."""
    backwards: bool = False   # answer written units digit first: 347+589=639
    width: int = 0            # numbers padded with zeros to this many digits: 047+589=0636 (0: no padding)

    def question(self, a: int, b: int) -> str:
        if self.width:
            return f"{a:0{self.width}d}+{b:0{self.width}d}="
        return f"{a}+{b}="

    def written(self, total: int) -> str:
        """How the training text writes this answer."""
        digits = str(total).zfill(self.width + 1) if self.width else str(total)
        return digits[::-1] if self.backwards else digits

    def read(self, wrote: str) -> str:
        """What the model wrote, turned the normal way round, padding zeros taken off."""
        digits = wrote[::-1] if self.backwards else wrote
        return (digits.lstrip("0") or "0") if self.width and digits.isdigit() else digits


def sum_format(lines: list[str]) -> SumFormat:
    """Work out from some training lines which way they write their sums."""
    parsed = []
    for line in lines[:300]:
        try:
            left, _ = line.split("=")
            x, y = left.split("+")
            parsed.append((line, int(x), int(y), len(x)))
        except ValueError:
            continue
    candidates = [SumFormat(backwards, width) for backwards in (False, True)
                  for width in [0] + sorted({n for *_, n in parsed})]
    return max(candidates, key=lambda f: sum(line == f.question(a, b) + f.written(a + b)
                                             for line, a, b, _ in parsed))


@torch.no_grad()
def answer(model, tok, question: str) -> str:
    """What the model writes after the question, up to the end of the line."""
    ids = tok.encode("\n" + question)
    out = []
    for t in model.generate(torch.tensor([ids]), max_new_tokens=8, temperature=0):
        ch = tok.decode([int(t)])
        if ch == "\n":
            break
        out.append(ch)
    return "".join(out)


def needs_carry(a: int, b: int) -> bool:
    while a or b:
        if a % 10 + b % 10 >= 10:
            return True
        a, b = a // 10, b // 10
    return False


def pick_unseen(rng: random.Random, top: int, n: int, question, seen: set) -> list[tuple[int, int]]:
    """n different sums a + b (a, b < top) whose question is not in the training
    text. Fewer if there aren't n: then every unseen sum, found by going through
    all of them (small --digits only, where few are left)."""
    sums, tried = [], set()
    for _ in range(50 * n + 1000):                    # random draws: the usual case
        if len(sums) == n:
            return sums
        a, b = rng.randrange(top), rng.randrange(top)
        if (a, b) not in tried and question(a, b)[:-1] not in seen:
            sums.append((a, b))
        tried.add((a, b))
    if top * top <= 1_000_000:                        # few unseen sums left: list them all
        rest = [(a, b) for a in range(top) for b in range(top)
                if (a, b) not in tried and question(a, b)[:-1] not in seen]
        sums += rng.sample(rest, min(len(rest), n - len(sums)))
    return sums


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/addition.pt")
    p.add_argument("-n", type=int, default=20, help="how many sums (default 20)")
    p.add_argument("--digits", type=int, default=3, help="numbers up to this many digits (default 3, as in the data)")
    p.add_argument("--data", help="the training text, to leave its sums out of the test "
                                  "(default: the file the model was trained on)")
    p.add_argument("--ask", metavar="A+B", help="ask one sum, e.g. 123+456")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"No model at {args.ckpt}. Train one first:\n"
                 f"  python train.py --data data/{'addition_padded.txt --arch modern' if 'padded' in args.ckpt else 'addition.txt'}"
                 f" --out {args.ckpt}")
    model, tok, ckpt = load_checkpoint(args.ckpt, "cpu")
    model.eval()
    if tok.kind != "char" or tok.unknown_chars("0123456789+=\n"):
        sys.exit("This model never saw sums. Train one on data/addition_padded.txt first.")

    data = Path(args.data or (ckpt.get("history") or {}).get("data") or "data/addition.txt")
    train_lines = []
    if data.exists():
        train_text, _ = split_text(data.read_text(encoding="utf-8"))
        train_lines = train_text.splitlines()
    fmt = sum_format(train_lines)

    def ask(a: int, b: int) -> tuple[str, str]:
        """(the model's answer read the normal way round, exactly what it wrote)"""
        wrote = answer(model, tok, fmt.question(a, b))
        return fmt.read(wrote), wrote

    def as_written(wrote: str) -> str:
        if not (fmt.backwards or fmt.width):
            return ""
        how = " and ".join(w for w, on in (("backwards", fmt.backwards), ("padded with zeros", fmt.width)) if on)
        return term.dim(f"  (it wrote {wrote}: {how})")

    if args.ask:
        a, b = (int(x) for x in args.ask.replace(" ", "").split("+"))
        got, wrote = ask(a, b)
        mark = term.paint("right", rgb=(80, 200, 120), bold=True) if got == str(a + b) else \
            term.paint(f"wrong: it is {a + b}", rgb=(230, 90, 90), bold=True)
        print(f"  {a} + {b} = {got}   {mark}{as_written(wrote)}")
        return

    seen = {line.split("=")[0] for line in train_lines}    # the question part of every training sum
    top = 10 ** args.digits
    sums = pick_unseen(random.Random(args.seed), top, args.n, fmt.question, seen)
    if len(sums) < args.n:
        print(term.dim(f"  only {len(sums)} of the {top * top:,} possible sums are not in the training text"))

    print(term.rule(f"addition quiz: {len(sums)} sums the model never saw"))
    if fmt.backwards:
        print(term.dim("  This model writes its answers backwards; they are shown turned the right way round."))
    right = {True: [0, 0], False: [0, 0]}          # needs a carry -> [right, total]
    width = len(str(2 * top))
    for a, b in sums:
        (got, wrote), truth = ask(a, b), str(a + b)
        ok = got == truth
        carry = needs_carry(a, b)
        right[carry][0] += ok
        right[carry][1] += 1
        if args.n <= 40:
            verdict = term.paint("✓", rgb=(80, 200, 120), bold=True) if ok else \
                term.paint(f"✗ (it is {truth})", rgb=(230, 90, 90))
            print(f"  {a:>{width - 1}} + {b:>{width - 1}} = {got:<{width + 1}} {verdict}"
                  + term.dim("   carry" if carry else "") + as_written(wrote))
    total = sum(r for r, _ in right.values())
    print(term.rule())
    print(f"  right on {term.bold(f'{total} of {args.n}')} ({100 * total / args.n:.0f}%)")
    for carry, label in ((False, "sums with no carrying"), (True, "sums that need carrying")):
        r, n = right[carry]
        if n:
            print(term.dim(f"    {label}: {r} of {n} ({100 * r / n:.0f}%)"))
    for line in advice(total == args.n, fmt, (ckpt.get("config") or {}).get("pos", "learned")):
        print(term.dim("  " + line))


def advice(all_right: bool, fmt: SumFormat, pos: str) -> list[str]:
    """What to try next, from what we measured (data/README.md has the table)."""
    if all_right:
        return ["It learned to add: every answer right, on sums it never saw."]
    if not fmt.width:
        return ["These numbers have different lengths (7, 47, 347), so the digits that belong",
                "together sit in different places in every sum. Ask it a short sum and a long one",
                "(--ask 7+5, then --ask 347+589). Then try data/addition_padded.txt, where every",
                "number has three digits, with --arch modern."]
    if pos != "rope":
        return ["Train again with --arch modern: its RoPE positions measure how far apart two",
                "characters are. With it, the padded sums were learned by step 500 instead of 2,000."]
    return ["Train for longer (--max-iters 6000): the loss often sits flat for a while,",
            "then drops suddenly when the model finds how adding works."]

if __name__ == "__main__":
    main()
