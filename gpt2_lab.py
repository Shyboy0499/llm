"""
LESSON 6 in the terminal: look inside GPT-2 (or any tinygpt checkpoint).

    python gpt2_lab.py lens "The Eiffel Tower is in the city of"
    python gpt2_lab.py sample                     # greedy vs temperature vs top-k vs top-p
    python gpt2_lab.py facts                      # what did 40 GB of web text teach it?
    python gpt2_lab.py lens "ROMEO:" --ckpt checkpoints/shakespeare-bpe.pt

lens    The "logit lens": after every block, run the model's final step
        (ln_f + lm_head) early, to read what it would predict if it stopped
        there. You see the answer form layer by layer.
sample  The same prompt, continued with different ways of picking tokens.
facts   Short prompts and GPT-2's top guesses.

Needs GPT-2 first:  python scripts/download_gpt2.py && python scripts/convert_gpt2.py
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from tinygpt import StreamDecoder, load_checkpoint, next_token_probs
from tinygpt import term

UNICORN = ("In a shocking finding, scientist discovered a herd of unicorns living in a remote, "
           "previously unexplored valley, in the Andes Mountains. Even more surprising to the "
           "researchers was the fact that the unicorns spoke perfect English.")  # OpenAI's 2019 demo prompt
FACTS = [  # (prompt, the answer we hope for)
    ("The capital of France is", " Paris"),
    ("The Eiffel Tower is in the city of", " Paris"),
    ("Water is made of hydrogen and", " oxygen"),
    ("The opposite of hot is", " cold"),
    ("Hamlet was written by William", " Shakespeare"),
    ("Monday, Tuesday, Wednesday,", " Thursday"),
    ("one, two, three, four,", " five"),
    ("2 + 2 =", " 4"),
    ("17 + 25 =", " 42"),
    ("def add(a, b):\n    return", " a"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="?", choices=["lens", "sample", "facts"], default="lens")
    p.add_argument("prompt", nargs="?")
    p.add_argument("--ckpt", default="checkpoints/gpt2.pt")
    p.add_argument("-n", "--tokens", type=int, default=60, help="tokens per sample")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def piece(tok, i: int, width: int | None = None) -> str:
    s = term.show_text(tok.token_str(i))
    if width and len(s) > width:
        s = s[: width - 1] + "…"
    return s


# ---------------------------------------------------------------------------
# lens
# ---------------------------------------------------------------------------

@torch.no_grad()
def residual_states(model, idx: torch.Tensor) -> list[torch.Tensor]:
    """The residual stream [1, T, C] after the embeddings and after every block."""
    x = model.tok_emb(idx)
    rope = None
    if model.cfg.pos == "rope":
        rope = (model.rope_cos, model.rope_sin)
    else:
        x = x + model.pos_emb(torch.arange(idx.size(1)))
    states = [x]
    for block in model.blocks:
        x, _ = block(x, False, rope, None)
        states.append(x)
    return states


@torch.no_grad()
def lens(model, tok, prompt: str):
    ids = tok.encode(prompt)[-model.cfg.block_size:]
    idx = torch.tensor([ids])
    # The logit lens: apply the final norm and output layer to every layer's stream.
    probs = [F.softmax(model.lm_head(model.ln_f(s)), dim=-1)[0] for s in residual_states(model, idx)]
    names = ["embed"] + [f"block {i}" for i in range(1, len(probs))]
    final = probs[-1][-1]
    answer = int(final.argmax())

    print(term.rule("logit lens"))
    print(term.dim("  After each block, we stop early and ask: what would you predict now?"))
    print(term.dim("  Each column is one position of the prompt; each cell is the guess for the NEXT token there."))
    print(term.dim("  Colour = how sure (dark: unsure, yellow: certain). Bold = the same guess as the final layer."))
    print()

    col = 9
    n_cols = max(3, (min(term.width(), 150) - 11) // col)
    shown = list(range(max(0, len(ids) - n_cols), len(ids)))
    print(term.dim(f"  {'input →':<9}") + "".join(term.bold(piece(tok, ids[t], col - 1).ljust(col)) for t in shown))
    print(" " * 11 + term.dim("".join("↓".ljust(col) for _ in shown)))
    for name, p in zip(names, probs):
        row = []
        for t in shown:
            best = int(p[t].argmax())
            text = piece(tok, best, col - 1).ljust(col - 1)
            cell = term.heat(text, float(p[t, best]))
            if best == int(probs[-1][t].argmax()) and term.COLOR:
                cell = "\033[1m" + cell
            row.append(cell + " ")
        print(f"  {name:<9}" + "".join(row))
    print()

    word = piece(tok, answer)
    print(term.bold(f"  Zoom on the last position: how does {word!r} win?"))
    print(term.dim(f"  {'':8} {'top guess at this layer':<28} chance of {word!r} at this layer"))
    most = max(float(p[-1][answer]) for p in probs)  # bars are scaled to the largest
    for name, p in zip(names, probs):
        last = p[-1]
        best = int(last.argmax())
        rank = int((last > last[answer]).sum()) + 1
        guess = f"{piece(tok, best, 14)!s:<15} {100 * float(last[best]):5.1f}%"
        bar = term.paint(term.bar(float(last[answer]) / most, 30), rgb=(37, 125, 224))
        print(f"  {name:<8} {guess:<28} {bar} {100 * float(last[answer]):5.1f}%  rank {rank:,}")
    print()
    print(term.dim("  Early layers mostly echo the input or guess common words; the answer usually"))
    print(term.dim("  appears in the last third of the blocks. (Middle layers aren't trained to be read"))
    print(term.dim("  this way, so treat them as a rough view, not the model's exact thoughts.)"))


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------

STRATEGIES = [
    ("greedy", dict(temperature=0.0), "always the single most likely token"),
    ("temperature 0.7", dict(temperature=0.7), "sharpen the odds, then draw"),
    ("top-k 40", dict(temperature=1.0, top_k=40), "draw from the 40 most likely (GPT-2's 2019 demos)"),
    ("top-p 0.9", dict(temperature=1.0, top_p=0.9), "draw from the smallest set that covers 90%"),
    ("temperature 1.5", dict(temperature=1.5), "flatten the odds: rare tokens get picked"),
]


def repeated_fraction(ids: list[int], n: int = 4) -> float:
    """Share of n-token windows that already appeared earlier: a loop detector."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    seen, repeats = set(), 0
    for g in grams:
        repeats += g in seen
        seen.add(g)
    return repeats / max(len(grams), 1)


@torch.no_grad()
def sample(model, tok, prompt: str, n: int, seed: int):
    idx = torch.tensor([tok.encode(prompt)[-model.cfg.block_size:]])
    logits = model(idx)[0][0, -1]
    probs = next_token_probs(logits)
    top = probs.topk(12)
    cum = probs.sort(descending=True).values.cumsum(0)
    keep_p = int((cum - probs.sort(descending=True).values < 0.9).sum())

    print(term.rule("sampling: how the next token is picked"))
    print(term.paint(textwrap.fill(prompt, min(term.width(), 100) - 4, initial_indent="  ",
                                   subsequent_indent="  "), bold=True))
    print()
    print(term.dim(f"  The model's odds for the next token (top 12 of {probs.numel():,}):"))
    running = 0.0
    for rank, (p, i) in enumerate(zip(top.values, top.indices), 1):
        running += float(p)
        bar = term.paint(term.bar(float(p) / float(top.values[0]), 30), rgb=(37, 125, 224))
        print(f"  {rank:>3} {piece(tok, int(i), 14):<15} {bar} {100 * float(p):5.1f}%   "
              + term.dim(f"together {100 * running:5.1f}%"))
    print(term.dim(f"  top-k 40 always keeps 40 tokens. top-p 0.9 keeps {keep_p:,} here: more when the"))
    print(term.dim("  model is unsure, fewer when it's confident."))
    print()

    width = min(term.width(), 100) - 6
    for name, kw, what in STRATEGIES:
        torch.manual_seed(seed)
        t0 = time.time()
        out = list(model.generate(idx, n, **kw))
        rate = n / (time.time() - t0)
        text = StreamDecoder(tok)
        text = "".join(text.feed(i) for i in out)
        rep = repeated_fraction(out)
        flag = term.paint(f"repeats {100 * rep:3.0f}%", rgb=(244, 114, 48) if rep > 0.2 else (150, 150, 150))
        print(f"  {term.bold(name):<26} {term.dim(what):<60} {flag}")
        lines = textwrap.wrap(" ".join(text.split()), width) or [""]
        for line in lines[:4]:
            print(term.paint("    " + line, rgb=(135, 175, 215)))
        if len(lines) > 4:
            print(term.dim("    …"))
        print()
    print(term.dim(f"  ({n} tokens each, same random seed, about {rate:.0f} tokens/s on this machine)"))
    print(term.dim("  Greedy decoding tends to loop; temperature 1.5 drifts into nonsense. Products use"))
    print(term.dim("  something in between, like top-p 0.9 or temperature 0.7, and penalise repeats."))


# ---------------------------------------------------------------------------
# facts
# ---------------------------------------------------------------------------

@torch.no_grad()
def facts(model, tok, prompts: list[tuple[str, str | None]]):
    print(term.rule("what did it learn from reading the web?"))
    print(term.dim("  Each prompt, the model's three most likely next tokens, and where the right answer ranks."))
    print(term.dim("  Green: the top guess is right. Orange: it isn't."))
    print()
    print(term.dim(f"  {'prompt':>34}   {'top 3 guesses':<57} right answer"))
    for prompt, expected in prompts:
        idx = torch.tensor([tok.encode(prompt)[-model.cfg.block_size:]])
        probs = next_token_probs(model(idx)[0][0, -1])
        top = probs.topk(3)
        want = tok.encode(expected)[0] if expected else None
        shown = prompt.replace("\n", "⏎")
        shown = shown if len(shown) <= 34 else "…" + shown[-33:]
        guesses = []
        for k, (p, i) in enumerate(zip(top.values, top.indices)):
            text = f"{piece(tok, int(i), 12)} {100 * float(p):4.1f}%"
            if k == 0:
                colour = (0, 184, 148) if int(i) == want else (244, 114, 48)
                text = term.paint(f"{text:<18}", rgb=colour, bold=True)
            else:
                text = term.dim(f"{text:<18}")
            guesses.append(text + " ")
        verdict = ""
        if want is not None:
            rank = int((probs > probs[want]).sum()) + 1
            verdict = (term.paint("✓", rgb=(0, 184, 148)) if rank == 1 else
                       f"{piece(tok, want, 12)} " + term.dim(f"rank {rank:,}, {100 * float(probs[want]):.1f}%"))
        print(f"  {shown:>34}   " + "".join(guesses) + verdict)
    print()
    print(term.dim("  Nobody taught it these facts: predicting the next word well, over 40 GB of text,"))
    print(term.dim("  made it store them, along with plenty of near-misses. At 124M parameters it"))
    print(term.dim("  knows a little and can't do arithmetic. Bigger models store far more."))


def main():
    args = parse_args()
    if not Path(args.ckpt).exists():
        sys.exit(f"No model at {args.ckpt}. Get GPT-2 first (lesson 6):\n"
                 "  python scripts/download_gpt2.py && python scripts/convert_gpt2.py")
    model, tok, ckpt = load_checkpoint(args.ckpt, "cpu")
    about = ckpt.get("about", {}).get("name", args.ckpt)
    print(term.dim(f"  {about} · {model.num_params():,} parameters · offline"))
    if args.what == "lens":
        lens(model, tok, args.prompt or "The Eiffel Tower is located in the city of")
    elif args.what == "sample":
        sample(model, tok, args.prompt or UNICORN, args.tokens, args.seed)
    else:
        facts(model, tok, [(args.prompt, None)] if args.prompt else FACTS)
    print()


if __name__ == "__main__":
    main()
