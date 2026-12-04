"""
Look inside the model while it reads your text. Everything is drawn in the
terminal, offline.

    python peek.py "ROMEO: But soft, what light"
    python peek.py "To be, or not to be" --layer 2 --head 3     # one head's full attention map
    python peek.py "First Citizen:" --steps 12                  # watch it write, one choice at a time
    python peek.py "KING" --temperature 1.5                     # see how temperature flattens the odds
    python peek.py "ROMEO:" --ckpt checkpoints/shakespeare-bpe.pt   # the sub-word model from lesson 2

It shows the same stages the model goes through:
    1. tokens       your text as the integers the model actually receives
    2. prediction   the probability of every possible next token
    3. attention    for each layer and head: which earlier tokens the
                    last token is looking at
    4. heatmap      one head's full pattern: every token vs every earlier one
    5. steps        (with --steps) generation, one sampled token at a time
"""

from __future__ import annotations

import argparse
import sys

import torch

from tinygpt import load_checkpoint, next_token_probs, pick_device
from tinygpt import term
from tinygpt.term import bold, dim, show_text


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", default="ROMEO:\nBut soft, what light",
                   help="text to feed the model (use $'a\\nb' in bash for newlines)")
    p.add_argument("--ckpt", default="checkpoints/shakespeare.pt")
    p.add_argument("--layer", type=int, help="layer for the full heatmap (1-based, default: last)")
    p.add_argument("--head", type=int, default=1, help="head for the full heatmap (1-based)")
    p.add_argument("--top", type=int, default=10, help="how many next-token guesses to list")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=0, help="generate this many tokens, showing each choice")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def show_tokens(text, ids, pieces, is_char):
    print(term.rule("1. tokens: what the model actually receives"))
    if is_char:
        print(dim(f"   {len(ids)} characters -> {len(ids)} token ids (one id per character)"))
    else:
        print(dim(f"   {len(text)} characters -> {len(ids)} tokens ({len(text) / len(ids):.1f} characters per token);"
                  " colours show where each token ends"))
    # One column per token, as wide as the token or its id, wrapped to the screen.
    line_top, line_ids, used = "   ", "   ", 3
    for n, (piece, i) in enumerate(zip(pieces, ids)):
        shown = show_text(piece)
        w = max(len(shown), len(str(i)), 3) + (2 if is_char else 1)
        if used + w > min(term.width(), 100):
            print(line_top)
            print(line_ids)
            line_top, line_ids, used = "   ", "   ", 3
        if is_char:
            line_top += bold(f"{shown:^{w}}")
        else:
            line_top += term.token_block(shown.ljust(w - 1), n) + " "
        line_ids += term.paint(f"{i:^{w}}" if is_char else f"{i:<{w}}", rgb=(135, 175, 215))
        used += w
    print(line_top)
    print(line_ids)
    print()


def show_prediction(probs, tok, top, temperature, unit):
    title = "2. prediction: what comes next?"
    if temperature != 1.0:
        title += f" (temperature {temperature})"
    print(term.rule(title))
    values, indices = torch.topk(probs, min(top, probs.numel()))
    best = values[0].item()
    labels = []
    for i in indices.tolist():
        piece = tok.token_str(i)
        labels.append(repr(piece) if len(piece) == 1 and piece not in "\n " else show_text(piece))
    lw = max(5, max(len(label) for label in labels))
    for v, label in zip(values.tolist(), labels):
        print(f"   {label:>{lw}}  {term.paint(term.bar(v / best, 40), rgb=term.viridis(v))}  {v * 100:5.1f}%")
    shown = values.sum().item()
    print(dim(f"   the other {probs.numel() - len(values)} {unit}s share the remaining {100 * (1 - shown):.1f}%"))
    print()


def vertical_header(pieces, indent):
    """Column labels written top to bottom, so multi-character tokens fit in 2-wide columns."""
    shown = [show_text(p) for p in pieces]
    height = min(max(len(s) for s in shown), 8)
    for row in range(height):
        print(" " * indent + "".join(f"{s[row] if row < len(s) else ' ':<2}" for s in shown))


def show_attention_overview(attn, pieces, is_char, unit):
    """attn: list over layers of [n_head, T, T]. Show the last row of each head."""
    print(term.rule(f"3. attention: where is the last {unit} looking?"))
    print(dim("   one row per head; brighter = more attention. Each head learns its own habit:"))
    print(dim("   the previous letter, the spaces between words, the line break before a speech..."))
    label_w = 11
    if is_char:
        vertical_header(pieces, label_w + 3)
    for L, layer in enumerate(attn):
        for H in range(layer.shape[0]):
            row = layer[H, -1].tolist()
            label = dim(f"L{L + 1} head {H + 1}".ljust(label_w))
            if is_char:
                cells = "".join(term.cell(v ** 0.5) for v in row)
            else:  # colour the tokens themselves by how much attention they get
                cells = "".join(term.heat(show_text(p), v ** 0.5) for p, v in zip(pieces, row))
            print(f"   {label}{cells}")
    print()


def show_heatmap(attn, pieces, layer, head, unit):
    print(term.rule(f"4. heatmap: layer {layer}, head {head}"))
    print(dim(f"   each row is one {unit}; it can only look left (at itself and earlier {unit}s)."))
    grid = attn[layer - 1][head - 1]
    shown = [show_text(p) for p in pieces]
    lw = min(max(len(s) for s in shown), 10)
    vertical_header(pieces, lw + 4)
    for i, s in enumerate(shown):
        cells = "".join(term.cell(grid[i, j].item() ** 0.5) if j <= i else "  " for j in range(len(pieces)))
        print(f"   {bold(s[-lw:].rjust(lw))} {cells}")
    print(dim("   try other heads:  --layer N --head H"))
    print()


def show_steps(model, tok, ids, steps, temperature, device, unit):
    print(term.rule(f"5. writing {steps} {unit}s, one choice at a time"))
    print(dim(f"   each line: the text so far, the top candidates for the next {unit}, and the one sampled (▶)"))
    idx = torch.tensor([ids], device=device)
    all_ids = list(ids)
    for _ in range(steps):
        logits, _, _ = model(idx[:, -model.cfg.block_size:])
        probs = next_token_probs(logits[0, -1], temperature)
        choice = torch.multinomial(probs, 1).item()
        values, indices = torch.topk(probs, 4)
        options = []
        for v, i in zip(values.tolist(), indices.tolist()):
            text = f"{show_text(tok.token_str(i))} {v * 100:4.1f}%"
            options.append(term.accent("▶" + text) if i == choice else dim(" " + text))
        if choice not in indices.tolist():
            p = probs[choice].item()
            note = " (a long shot!)" if p < 0.02 else ""
            options.append(term.accent(f"▶{show_text(tok.token_str(choice))} {p * 100:4.1f}%{note}"))
        tail = show_text(tok.decode(all_ids)[-14:])
        print(f"   {tail:>14} │ " + "  ".join(options))
        all_ids.append(choice)
        idx = torch.cat([idx, torch.tensor([[choice]], device=device)], dim=1)
    print()
    prompt = tok.decode(ids)
    print("   " + bold(prompt) + term.paint(tok.decode(all_ids)[len(prompt):], rgb=(135, 175, 215)))
    print()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    try:
        model, tok, _ = load_checkpoint(args.ckpt, device)
    except FileNotFoundError:
        sys.exit(f"No model at {args.ckpt}. Train one first:  python train.py")
    is_char = tok.kind == "char"
    unit = "character" if is_char else "token"

    text = args.text.replace("\\n", "\n")
    missing = tok.unknown_chars(text)
    if missing:
        print(dim(f"(skipping characters the model has never seen: {''.join(missing)!r})"))
        text = "".join(c for c in text if c in tok.stoi)
    if not text:
        sys.exit("Nothing left to show: give some text the model knows.")

    ids = tok.encode(text)
    # Heatmaps get unreadable past ~50 columns; the model itself sees up to block_size.
    label_w = 1 if is_char else min(max(len(show_text(tok.token_str(i))) for i in ids), 10)
    max_tokens = min(model.cfg.block_size, max(8, (min(term.width(), 120) - 16 - label_w) // 2))
    if len(ids) > max_tokens:
        print(dim(f"(showing the last {max_tokens} {unit}s)"))
        ids = ids[-max_tokens:]
        text = tok.decode(ids)
    pieces = [tok.token_str(i) for i in ids]

    idx = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits, _, attn = model(idx, return_attention=True)
    attn = [a[0].cpu() for a in attn]  # drop the batch dimension
    probs = next_token_probs(logits[0, -1].cpu(), args.temperature)

    layer = args.layer or model.cfg.n_layer
    if not (1 <= layer <= model.cfg.n_layer and 1 <= args.head <= model.cfg.n_head):
        sys.exit(f"this model has layers 1-{model.cfg.n_layer} and heads 1-{model.cfg.n_head}")

    print()
    show_tokens(text, ids, pieces, is_char)
    show_prediction(probs, tok, args.top, args.temperature, unit)
    show_attention_overview(attn, pieces, is_char, unit)
    show_heatmap(attn, pieces, layer, args.head, unit)
    if args.steps:
        with torch.no_grad():
            show_steps(model, tok, ids, args.steps, args.temperature, device, unit)


if __name__ == "__main__":
    main()
