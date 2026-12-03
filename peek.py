"""
Look inside the model while it reads your text. Everything is drawn in the
terminal, offline.

    python peek.py "ROMEO: But soft, what light"
    python peek.py "To be, or not to be" --layer 2 --head 3     # one head's full attention map
    python peek.py "First Citizen:" --steps 12                  # watch it write, one choice at a time
    python peek.py "KING" --temperature 1.5                     # see how temperature flattens the odds

It shows the same stages the model goes through:
    1. tokens       your text as the integers the model actually receives
    2. prediction   the probability of every possible next character
    3. attention    for each layer and head: which earlier characters the
                    last character is looking at
    4. heatmap      one head's full pattern: every character vs every earlier one
    5. steps        (with --steps) generation, one sampled character at a time
"""

from __future__ import annotations

import argparse
import sys

import torch

from tinygpt import load_checkpoint, next_token_probs, pick_device
from tinygpt import term
from tinygpt.term import bold, dim, show_char


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", default="ROMEO:\nBut soft, what light",
                   help="text to feed the model (use $'a\\nb' in bash for newlines)")
    p.add_argument("--ckpt", default="checkpoints/shakespeare.pt")
    p.add_argument("--layer", type=int, help="layer for the full heatmap (1-based, default: last)")
    p.add_argument("--head", type=int, default=1, help="head for the full heatmap (1-based)")
    p.add_argument("--top", type=int, default=10, help="how many next-character guesses to list")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=0, help="generate this many characters, showing each choice")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def show_tokens(text, ids):
    print(term.rule("1. tokens: what the model actually receives"))
    print(dim(f"   {len(ids)} characters -> {len(ids)} token ids (one id per character)"))
    cols = max(1, (min(term.width(), 100) - 3) // 5)
    for start in range(0, len(ids), cols):
        chunk = range(start, min(start + cols, len(ids)))
        print("   " + "".join(bold(f"{show_char(text[i]):^5}") for i in chunk))
        print("   " + "".join(term.paint(f"{ids[i]:^5}", rgb=(135, 175, 215)) for i in chunk))
    print()


def show_prediction(probs, tok, top, temperature):
    title = "2. prediction: what comes next?"
    if temperature != 1.0:
        title += f" (temperature {temperature})"
    print(term.rule(title))
    values, indices = torch.topk(probs, min(top, probs.numel()))
    best = values[0].item()
    for v, i in zip(values.tolist(), indices.tolist()):
        ch = repr(tok.itos[i]) if tok.itos[i] not in "\n " else show_char(tok.itos[i])
        print(f"   {ch:>5}  {term.paint(term.bar(v / best, 40), rgb=term.viridis(v))}  {v * 100:5.1f}%")
    shown = values.sum().item()
    print(dim(f"   the other {probs.numel() - len(values)} characters share the remaining {100 * (1 - shown):.1f}%"))
    print()


def show_attention_overview(attn, chars):
    """attn: list over layers of [n_head, T, T]. Show the last row of each head."""
    print(term.rule("3. attention: where is the last character looking?"))
    print(dim("   one row per head; brighter = more attention. Each head learns its own habit:"))
    print(dim("   the previous letter, the spaces between words, the line break before a speech..."))
    label_w = 11
    print(" " * (label_w + 3) + "".join(f"{show_char(c):<2}" for c in chars))
    for L, layer in enumerate(attn):
        for H in range(layer.shape[0]):
            row = layer[H, -1]
            label = f"L{L + 1} head {H + 1}"
            cells = "".join(term.cell(v ** 0.5) for v in row.tolist())
            print(f"   {dim(label.ljust(label_w))}{cells}")
    print()


def show_heatmap(attn, chars, layer, head):
    print(term.rule(f"4. heatmap: layer {layer}, head {head}"))
    print(dim("   each row is one character; it can only look left (at itself and earlier characters)."))
    grid = attn[layer - 1][head - 1]
    print("     " + "".join(f"{show_char(c):<2}" for c in chars))
    for i, c in enumerate(chars):
        cells = "".join(term.cell(grid[i, j].item() ** 0.5) if j <= i else "  " for j in range(len(chars)))
        print(f"   {bold(show_char(c)):>1} {cells}")
    print(dim("   try other heads:  --layer N --head H"))
    print()


def show_steps(model, tok, ids, steps, temperature, device):
    print(term.rule(f"5. writing {steps} characters, one choice at a time"))
    print(dim("   each line: the text so far, the top candidates for the next character, and the one sampled (▶)"))
    idx = torch.tensor([ids], device=device)
    written = ""
    for _ in range(steps):
        logits, _, _ = model(idx[:, -model.cfg.block_size:])
        probs = next_token_probs(logits[0, -1], temperature)
        choice = torch.multinomial(probs, 1).item()
        values, indices = torch.topk(probs, 4)
        options = []
        for v, i in zip(values.tolist(), indices.tolist()):
            text = f"{show_char(tok.itos[i])} {v * 100:4.1f}%"
            options.append(term.accent("▶" + text) if i == choice else dim(" " + text))
        if choice not in indices.tolist():
            p = probs[choice].item()
            note = " (a long shot!)" if p < 0.02 else ""
            options.append(term.accent(f"▶{show_char(tok.itos[choice])} {p * 100:4.1f}%{note}"))
        context = tok.decode(ids) + written
        written += tok.itos[choice]
        tail = "".join(show_char(c) for c in context[-14:])
        print(f"   {tail:>14} │ " + "  ".join(options))
        idx = torch.cat([idx, torch.tensor([[choice]], device=device)], dim=1)
    print()
    print("   " + bold(tok.decode(ids)) + term.paint(written, rgb=(135, 175, 215)))
    print()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    try:
        model, tok, _ = load_checkpoint(args.ckpt, device)
    except FileNotFoundError:
        sys.exit(f"No model at {args.ckpt}. Train one first:  python train.py")

    text = args.text.replace("\\n", "\n")
    missing = tok.unknown_chars(text)
    if missing:
        print(dim(f"(skipping characters the model has never seen: {''.join(missing)!r})"))
        text = "".join(c for c in text if c in tok.stoi)
    if not text:
        sys.exit("Nothing left to show: give some text the model knows.")
    # Heatmaps get unreadable past ~45 characters; the model itself sees up to block_size.
    max_chars = min(model.cfg.block_size, max(8, (min(term.width(), 120) - 18) // 2))
    if len(text) > max_chars:
        print(dim(f"(showing the last {max_chars} characters)"))
        text = text[-max_chars:]

    ids = tok.encode(text)
    idx = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits, _, attn = model(idx, return_attention=True)
    attn = [a[0].cpu() for a in attn]  # drop the batch dimension
    probs = next_token_probs(logits[0, -1].cpu(), args.temperature)

    layer = args.layer or model.cfg.n_layer
    if not (1 <= layer <= model.cfg.n_layer and 1 <= args.head <= model.cfg.n_head):
        sys.exit(f"this model has layers 1-{model.cfg.n_layer} and heads 1-{model.cfg.n_head}")

    print()
    show_tokens(text, ids)
    show_prediction(probs, tok, args.top, args.temperature)
    show_attention_overview(attn, text)
    show_heatmap(attn, text, layer, args.head)
    if args.steps:
        with torch.no_grad():
            show_steps(model, tok, ids, args.steps, args.temperature, device)


if __name__ == "__main__":
    main()
