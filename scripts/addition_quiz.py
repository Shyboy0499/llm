"""
Quiz a model trained on data/addition.txt: did it learn to add, or only to
write things that look like sums?

    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt          # 20 sums it never saw
    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt -n 200   # a bigger test
    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt --ask 999+1

Every sum in the test is one the model never trained on, so a right answer
means it worked the sum out. The model writes its answer one digit at a time,
always taking its most likely next character, like a person writing.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinygpt import load_checkpoint, term  # noqa: E402
from tinygpt.data import split_text  # noqa: E402


@torch.no_grad()
def answer(model, tok, a: int, b: int) -> str:
    """The model's answer to a+b, read up to the end of the line."""
    ids = tok.encode(f"\n{a}+{b}=")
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/addition.pt")
    p.add_argument("-n", type=int, default=20, help="how many sums (default 20)")
    p.add_argument("--digits", type=int, default=3, help="numbers up to this many digits (default 3, as in the data)")
    p.add_argument("--data", default="data/addition.txt", help="the training text, to leave its sums out of the test")
    p.add_argument("--ask", metavar="A+B", help="ask one sum, e.g. 123+456")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"No model at {args.ckpt}. Train one first:\n"
                 f"  python train.py --data data/addition.txt --out {args.ckpt}")
    model, tok, _ = load_checkpoint(args.ckpt, "cpu")
    model.eval()
    if not all(c in tok.stoi for c in "0123456789+=\n"):
        sys.exit("This model never saw sums. Train one on data/addition.txt first.")

    if args.ask:
        a, b = (int(x) for x in args.ask.replace(" ", "").split("+"))
        got = answer(model, tok, a, b)
        mark = term.paint("right", rgb=(80, 200, 120), bold=True) if got == str(a + b) else \
            term.paint(f"wrong: it is {a + b}", rgb=(230, 90, 90), bold=True)
        print(f"  {a} + {b} = {got}   {mark}")
        return

    seen = set()
    if Path(args.data).exists():
        train_text, _ = split_text(Path(args.data).read_text(encoding="utf-8"))
        seen = set(train_text.splitlines())
    rng = random.Random(args.seed)
    top = 10 ** args.digits
    sums = []
    while len(sums) < args.n:
        a, b = rng.randrange(top), rng.randrange(top)
        if f"{a}+{b}={a + b}" not in seen:
            sums.append((a, b))

    print(term.rule(f"addition quiz: {args.n} sums the model never saw"))
    right = {True: [0, 0], False: [0, 0]}          # needs a carry -> [right, total]
    width = len(str(2 * top))
    for a, b in sums:
        got, truth = answer(model, tok, a, b), str(a + b)
        ok = got == truth
        carry = needs_carry(a, b)
        right[carry][0] += ok
        right[carry][1] += 1
        if args.n <= 40:
            verdict = term.paint("✓", rgb=(80, 200, 120), bold=True) if ok else \
                term.paint(f"✗ (it is {truth})", rgb=(230, 90, 90))
            print(f"  {a:>{width - 1}} + {b:>{width - 1}} = {got:<{width + 1}} {verdict}"
                  + term.dim("   carry" if carry else ""))
    total = sum(r for r, _ in right.values())
    print(term.rule())
    print(f"  right on {term.bold(f'{total} of {args.n}')} ({100 * total / args.n:.0f}%)")
    for carry, label in ((False, "sums with no carrying"), (True, "sums that need carrying")):
        r, n = right[carry]
        if n:
            print(term.dim(f"    {label}: {r} of {n} ({100 * r / n:.0f}%)"))
    print(term.dim("  Carrying (7+5 = 12: write 2, carry the 1) is the hard part: the model has to look"))
    print(term.dim("  at the digits to the right before it writes each digit, and it writes left to right."))


if __name__ == "__main__":
    main()
