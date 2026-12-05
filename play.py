"""
You against the model: who guesses the next character better?

    python play.py                     # 10 rounds against the lesson 1 model
    python play.py --rounds 20
    python play.py --ckpt checkpoints/shakespeare-modern.pt   # a stronger opponent (lesson 3)
    python play.py --ckpt checkpoints/scaling-XS.pt           # a weaker one (lesson 5), if you trained it

Each round shows a line of Shakespeare that neither of you trained on, and
stops mid-text. Guess the next character; if you're wrong, guess again, up to
5 times. The model "guesses" in order of the probabilities it gives, so its
number of guesses is the rank of the right answer in its list.

This is the game Claude Shannon played with people in 1951 to measure how
predictable English is. It's also exactly the model's training task: its
loss is how surprised it was by the right answer.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import torch

from tinygpt import load_checkpoint
from tinygpt import term
from tinygpt.data import load_text, split_text

MAX_GUESSES = 5           # after 5 wrong guesses the round counts as 6
YOU, MODEL = (255, 175, 0), (37, 125, 224)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/shakespeare.pt")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--context", type=int, default=120, help="characters of text shown before the gap")
    p.add_argument("--data", default="data/shakespeare.txt")
    p.add_argument("--seed", type=int, help="the same seed gives the same rounds")
    return p.parse_args()


@torch.no_grad()
def model_view(model, tok, context: str, answer: str) -> dict:
    """The model's probabilities for the next character, and how many guesses
    it would need: the rank of the right answer in its list (1 = top guess)."""
    ids = tok.encode(context, skip_unknown=True)[-model.cfg.block_size:]
    logits, _, _ = model(torch.tensor([ids]))
    probs = torch.softmax(logits[0, -1].float(), dim=-1)
    order = torch.argsort(probs, descending=True).tolist()
    target = tok.stoi[answer]
    rank = order.index(target) + 1
    return {"rank": rank, "p": float(probs[target]), "bits": -math.log2(max(float(probs[target]), 1e-12)),
            "top": [(tok.itos[i], float(probs[i])) for i in order[:5]]}


def pick_round(text: str, context: int, rng: random.Random, chars: set[str]) -> tuple[str, str]:
    """A random spot in the text, never at the very start, with a known answer."""
    while True:
        i = rng.randrange(context, len(text) - 1)
        if text[i] in chars:
            return text[i - context: i], text[i]


def read_guess(ask=input) -> str | None:
    """One character. Enter alone = a line break. None = give up."""
    raw = ask(term.paint("  your guess: ", rgb=YOU, bold=True))
    if raw == "":
        return "\n"
    if raw.strip() == "?":
        return None
    if raw.strip() == "" and raw:          # one or more spaces
        return " "
    return raw.strip()[0]


def your_round(answer: str, ask=input, say=print) -> int:
    """Guess until right or out of tries. Returns guesses used (MAX_GUESSES + 1 if never)."""
    tried: list[str] = []
    while len(tried) < MAX_GUESSES:
        guess = read_guess(ask)
        if guess is None:
            return MAX_GUESSES + 1
        if guess in tried:
            say(term.dim(f"  you already tried {term.show_char(guess)!r}"))
            continue
        tried.append(guess)
        if guess == answer:
            return len(tried)
        left = MAX_GUESSES - len(tried)
        say(term.dim(f"  not {term.show_char(guess)!r}" + (f": {left} more {'try' if left == 1 else 'tries'}" if left else "")))
    return MAX_GUESSES + 1


def show_context(context: str):
    lines = context.split("\n")
    shown = "\n".join("    " + line for line in lines[-4:])
    print(shown + term.paint("▌", rgb=YOU, bold=True))


def show_model(view: dict, answer: str):
    print(term.paint("  the model's list:", rgb=MODEL, bold=True))
    for ch, p in view["top"]:
        mark = term.accent(" ← the answer") if ch == answer else ""
        print(f"    {term.show_char(ch):>2} {term.paint(term.bar(p, 24), rgb=MODEL)} {100 * p:5.1f}%{mark}")
    if view["rank"] > 5:
        print(term.dim(f"    … the answer was number {view['rank']} on its list ({100 * view['p']:.2f}%)"))


def count(n: int) -> str:
    return "missed" if n > MAX_GUESSES else f"{n} guess" + ("" if n == 1 else "es")


def main():
    args = parse_args()
    if not Path(args.ckpt).exists():
        sys.exit(f"No model at {args.ckpt}. The included one is checkpoints/shakespeare.pt.")
    model, tok, ckpt = load_checkpoint(args.ckpt, "cpu")
    model.eval()
    if getattr(tok, "kind", "") != "char":
        sys.exit("This game needs a character-level model (like checkpoints/shakespeare.pt), not a sub-word one.")
    _, val = split_text(load_text(args.data))
    rng = random.Random(args.seed)

    print(term.rule("you against the model"))
    print("  Guess the next character of Shakespeare. Type it and press Enter.")
    print(term.dim("  Enter alone = a line break · a space then Enter = a space · ? = give up · Ctrl+C = stop"))
    print(term.dim(f"  Up to {MAX_GUESSES} tries a round. Fewest guesses in total wins."))
    print()

    you_total = model_total = 0
    bits = []
    played = 0
    try:
        for r in range(1, args.rounds + 1):
            context, answer = pick_round(val, args.context, rng, set(tok.chars))
            view = model_view(model, tok, context, answer)
            print(term.bold(f"  round {r}/{args.rounds}"))
            show_context(context)
            mine = your_round(answer)
            theirs = min(view["rank"], MAX_GUESSES + 1)
            you_total += mine
            model_total += theirs
            bits.append(view["bits"])
            played += 1
            verdict = "you win the round" if mine < theirs else "the model wins the round" if theirs < mine else "a draw"
            print(f"  it was {term.accent(repr(term.show_char(answer)))} · "
                  + term.paint(f"you: {count(mine)}", rgb=YOU, bold=True) + " · "
                  + term.paint(f"model: {count(theirs)}", rgb=MODEL, bold=True) + term.dim(f" · {verdict}"))
            show_model(view, answer)
            print(term.dim(f"  score so far: you {you_total}, model {model_total} (fewer is better)"))
            print()
    except (KeyboardInterrupt, EOFError):
        print()
    if not played:
        return

    print(term.rule("final score"))
    print("  " + term.paint(f"you   {you_total:3d} guesses  ({you_total / played:.1f} a round)", rgb=YOU, bold=True))
    print("  " + term.paint(f"model {model_total:3d} guesses  ({model_total / played:.1f} a round)", rgb=MODEL, bold=True))
    winner = "You win!" if you_total < model_total else "The model wins." if model_total < you_total else "A draw."
    print(f"  {term.bold(winner)}")
    print()
    loss = sum(bits) / len(bits) * math.log(2)
    usual = (ckpt.get("history") or {}).get("val") or [None]
    print(term.dim(f"  The model's loss on " + ("this character" if played == 1 else f"these {played} characters") + f": {loss:.2f}"
                   + (f" (on all unseen text it averages {usual[-1]:.2f})." if usual[-1] else ".")))
    print(term.dim("  Loss is how surprised it was by the right answer: a sure, correct guess scores"))
    print(term.dim("  near 0; a 50/50 guess, 0.69; the right answer at 1%, 4.6."))
    print(term.dim("  Shannon played this game with people in 1951 and estimated that English carries"))
    print(term.dim("  about 1 bit per letter, a loss of about 0.7: good readers still beat this tiny model."))
    print(term.dim("  A stronger opponent: python play.py --ckpt checkpoints/shakespeare-modern.pt"))


if __name__ == "__main__":
    main()
