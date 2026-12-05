"""
Quiz a model trained on data/addition.txt: did it learn to add, or only to
write things that look like sums?

    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt          # 20 sums it never saw
    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt -n 200   # a bigger test
    python scripts/addition_quiz.py --ckpt checkpoints/addition.pt --ask 999+1
    python scripts/addition_quiz.py --ckpt checkpoints/addition_reversed.pt

Every sum in the test is one the model never trained on, so a right answer
means it worked the sum out. The model writes its answer one digit at a time,
always taking its most likely next character, like a person writing.

It works out from the training text whether the answers were written backwards
(data/addition_reversed.txt), and turns the model's answer round before marking it.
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


def written_backwards(lines: list[str]) -> bool:
    """True if these training lines write each answer backwards ("347+589=639")."""
    forwards = backwards = 0
    for line in lines[:200]:
        try:
            left, total = line.split("=")
            a, b = (int(x) for x in left.split("+"))
        except ValueError:
            continue
        forwards += total == str(a + b)
        backwards += total == str(a + b)[::-1]
    return backwards > forwards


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
    p.add_argument("--data", help="the training text, to leave its sums out of the test "
                                  "(default: the file the model was trained on)")
    p.add_argument("--ask", metavar="A+B", help="ask one sum, e.g. 123+456")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"No model at {args.ckpt}. Train one first:\n"
                 f"  python train.py --data data/addition.txt --out {args.ckpt}")
    model, tok, ckpt = load_checkpoint(args.ckpt, "cpu")
    model.eval()
    if not all(c in tok.stoi for c in "0123456789+=\n"):
        sys.exit("This model never saw sums. Train one on data/addition.txt first.")

    data = Path(args.data or (ckpt.get("history") or {}).get("data") or "data/addition.txt")
    train_lines = []
    if data.exists():
        train_text, _ = split_text(data.read_text(encoding="utf-8"))
        train_lines = train_text.splitlines()
    backwards = written_backwards(train_lines)

    def ask(a: int, b: int) -> tuple[str, str]:
        """(the model's answer read the normal way round, exactly what it wrote)"""
        wrote = answer(model, tok, a, b)
        return (wrote[::-1] if backwards else wrote), wrote

    def as_written(wrote: str) -> str:
        return term.dim(f"  (it wrote {wrote}: backwards)") if backwards else ""

    if args.ask:
        a, b = (int(x) for x in args.ask.replace(" ", "").split("+"))
        got, wrote = ask(a, b)
        mark = term.paint("right", rgb=(80, 200, 120), bold=True) if got == str(a + b) else \
            term.paint(f"wrong: it is {a + b}", rgb=(230, 90, 90), bold=True)
        print(f"  {a} + {b} = {got}   {mark}{as_written(wrote)}")
        return

    seen = {line.split("=")[0] for line in train_lines}    # the "a+b" of every training sum
    rng = random.Random(args.seed)
    top = 10 ** args.digits
    sums = []
    while len(sums) < args.n:
        a, b = rng.randrange(top), rng.randrange(top)
        if f"{a}+{b}" not in seen:
            sums.append((a, b))

    print(term.rule(f"addition quiz: {args.n} sums the model never saw"))
    if backwards:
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
    if backwards:
        print(term.dim("  Writing the answer backwards puts the units digit first, as you add on paper:"))
        print(term.dim("  the model knows each carry before it writes the next digit."))
    else:
        print(term.dim("  Carrying (7+5 = 12: write 2, carry the 1) is the hard part: the model has to look"))
        print(term.dim("  at the digits to the right before it writes each digit, and it writes left to right."))
        print(term.dim("  Try data/addition_reversed.txt, where every answer is written backwards."))


if __name__ == "__main__":
    main()
