"""
LESSON 8 in the terminal: watch a mixture-of-experts model route its tokens.

    python moe_lab.py                         # the included MoE model, on unseen Shakespeare
    python moe_lab.py "ROMEO: But soft, what light through yonder window breaks?"
    python moe_lab.py --layer 3               # which tokens each expert of block 3 takes
    python moe_lab.py --layer 4 --char e      # where the letter e goes, and why

Four views:
  route     the text once per block, each token coloured by the expert it was sent to
  usage     how evenly each block's router spreads tokens over its experts
  experts   each expert's favourite tokens: what it specialised in, with nobody telling it to
  contexts  one character, several experts: the router reads the context, not just the character
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from tinygpt import load_checkpoint
from tinygpt import term
from tinygpt.data import load_text, split_text
from tinygpt.model import MoE

COLOURS = [(37, 125, 224), (244, 114, 48), (0, 184, 148), (255, 230, 0),
           (142, 91, 214), (224, 69, 123), (120, 190, 80), (156, 156, 156)]


def colour(e: int) -> tuple[int, int, int]:
    if e < len(COLOURS):
        return COLOURS[e]
    return term.viridis((e - len(COLOURS)) / 8)


def chip(text: str, e: int) -> str:
    """text on expert e's colour."""
    if not term.COLOR:
        return text
    bg = colour(e)
    fg = (0, 0, 0) if (0.3 * bg[0] + 0.6 * bg[1] + 0.1 * bg[2]) > 120 else (255, 255, 255)
    return term.paint(text, rgb=fg, bg=bg)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", help="text to route (default: a passage the model never trained on)")
    p.add_argument("--ckpt", default="checkpoints/shakespeare-modern-moe8.pt")
    p.add_argument("--layer", type=int, default=1, help="block for the 'experts' view (1 = first)")
    p.add_argument("--char", help="for the 'contexts' view (default: the character its block splits most)")
    p.add_argument("--data", default="data/shakespeare.txt")
    return p.parse_args()


@torch.no_grad()
def route(model, ids: list[int]) -> list[torch.Tensor]:
    """Run the model; return, per block, the experts each token went to: [T, top_k]."""
    model(torch.tensor([ids]))
    return [block.mlp.last_choice[0] for block in model.blocks]


@torch.no_grad()
def route_long(model, ids: list[int]) -> list[torch.Tensor]:
    """route() over a long text, one window at a time."""
    w = model.cfg.block_size
    parts = [route(model, ids[i: i + w]) for i in range(0, len(ids) - 1, w)]
    return [torch.cat([p[layer] for p in parts]) for layer in range(len(model.blocks))]


def show_route(tok, ids, choices, n_experts):
    print(term.rule("route: which expert gets each token"))
    print(term.dim("  The same text once per block. Each token's colour is the expert its router"))
    print(term.dim("  trusted most (each token also uses a second expert, not shown)."))
    print("  " + " ".join(chip(f" {e + 1} ", e) for e in range(n_experts)) + term.dim("  ← experts"))
    print()
    width = min(term.width(), 110) - 12
    shown, used = [], 0
    for i in ids:
        s = term.show_text(tok.token_str(i))
        if used + len(s) > width:
            break
        shown.append(s)
        used += len(s)
    print(f"  {'text':<9}" + "".join(shown))
    for layer, c in enumerate(choices, 1):
        print(f"  block {layer:<3}" + "".join(chip(s, int(c[t, 0])) for t, s in enumerate(shown)))
    print()


def follows_token(ids: list[int], top: torch.Tensor) -> float:
    """Share of tokens whose top expert is the one their token usually gets.
    1.0: the router decides by the token alone; lower: by its context too."""
    per_token = defaultdict(Counter)
    for i, e in zip(ids, top.tolist()):
        per_token[i][e] += 1
    return sum(max(c.values()) for c in per_token.values()) / len(ids)


def show_usage(ids, choices, n_experts, top_k):
    print(term.rule("usage: does each router spread its tokens?"))
    print(term.dim(f"  Share of tokens sent to each expert (counting all {top_k} picks). "
                   f"Perfectly even = {100 / n_experts:.1f}% each."))
    for layer, c in enumerate(choices, 1):
        counts = torch.bincount(c.flatten(), minlength=n_experts).float()
        share = counts / counts.sum()
        cells = "".join(chip(f"{100 * float(s):5.1f}%", e) + " " for e, s in enumerate(share))
        print(f"  block {layer:<3} {cells}")
    print(term.dim("  Without the balancing loss, a router tends to send almost everything to"))
    print(term.dim("  one or two experts, and the others never learn (try --moe-aux 0 in training)."))
    print()
    print(term.dim("  Does a router decide by the token itself, or by its context? Share of tokens"))
    print(term.dim("  whose top expert is the one that token usually gets:"))
    for layer, c in enumerate(choices, 1):
        f = follows_token(ids, c[:, 0])
        print(f"  block {layer:<3} {term.bar(f, 30)} {100 * f:3.0f}%")
    print(term.dim("  Early blocks sort mostly by the character; later ones, once attention has"))
    print(term.dim("  mixed in the context, send the same character to different experts."))
    print()


def show_experts(tok, ids, choices, layer: int, n_experts: int):
    c = choices[layer - 1][:, 0]
    totals = Counter(ids)
    per_expert = defaultdict(Counter)
    for i, e in zip(ids, c.tolist()):
        per_expert[e][i] += 1
    print(term.rule(f"experts: what each expert of block {layer} takes"))
    print(term.dim("  For each expert, the tokens it gets most, and what share of all their"))
    print(term.dim(f"  occurrences that is (over {len(ids):,} tokens of unseen text)."))
    for e in range(n_experts):
        got = per_expert[e]
        n = sum(got.values())
        favourites = [i for i, _ in got.most_common(10)]
        items = []
        for i in favourites:
            share = got[i] / totals[i]
            items.append(f"{term.show_text(tok.token_str(i))}" + term.dim(f" {100 * share:.0f}%"))
        label = chip(f" expert {e + 1} ", e)
        print(f"  {label} {100 * n / len(ids):5.1f}% of tokens   " + "  ".join(items))
    print()


def show_contexts(tok, ids, choices, layer: int, char: str | None, per_expert: int = 3):
    """Snippets where one character went to each expert: what in the context decides it."""
    c = choices[layer - 1][:, 0].tolist()
    totals = Counter(ids)
    if char:
        target = tok.encode(char, skip_unknown=True)
        if len(target) != 1:
            print(term.dim(f"  --char must be one token; {char!r} is {len(target)}."))
            return
        target = target[0]
    else:   # the frequent token whose routing is most evenly split: the most interesting one
        def spread(i):
            got = Counter(e for t, e in zip(ids, c) if t == i)
            return 1 - max(got.values()) / sum(got.values())
        target = max((i for i, n in totals.most_common(20) if tok.token_str(i).strip()), key=spread)
    where = defaultdict(list)
    for pos, (t, e) in enumerate(zip(ids, c)):
        if t == target:
            where[e].append(pos)
    shown = term.show_text(tok.token_str(target))
    print(term.rule(f"contexts: where block {layer} sends {shown!r}"))
    print(term.dim(f"  The same character, {totals[target]:,} times. Its own vector is the same every time; what"))
    print(term.dim(f"  differs is the context that attention has mixed into it by block {layer}."))
    for e in sorted(where, key=lambda e: -len(where[e]))[:4]:
        positions = where[e]
        step = max(1, len(positions) // per_expert)   # spread the examples through the text
        snippets = []
        for pos in positions[::step][:per_expert]:
            before = "".join(term.show_text(tok.token_str(i)) for i in ids[max(0, pos - 10): pos])
            after = "".join(term.show_text(tok.token_str(i)) for i in ids[pos + 1: pos + 4])
            snippets.append(term.dim(before.rjust(10)) + chip(shown, e) + term.dim(after.ljust(3)))
        share = len(positions) / totals[target]
        print(f"  {chip(f' expert {e + 1} ', e)} {100 * share:4.0f}%   " + "   ".join(snippets)
              + "   " + term.dim(clue(tok, ids, positions, [p for ps in where.values() for p in ps])))
    print(term.dim("  The clue is the neighbour that is most over-represented in each expert's share."))
    print()


def clue(tok, ids, mine: list[int], everyone: list[int]) -> str:
    """The neighbouring token that sets this expert's occurrences apart from all occurrences."""
    best, text = 0.0, ""
    for side, offset in (("after", -1), ("before", 1)):
        def shares(positions):
            n = Counter(ids[p + offset] for p in positions if 0 <= p + offset < len(ids))
            total = sum(n.values()) or 1
            return {i: k / total for i, k in n.items()}
        here, overall = shares(mine), shares(everyone)
        for i, s in here.items():
            if s >= 0.25 and s - overall.get(i, 0) > best:
                best = s - overall.get(i, 0)
                text = f"{side} {term.show_text(tok.token_str(i))}: {100 * s:.0f}% (all: {100 * overall.get(i, 0):.0f}%)"
    return text


def main():
    args = parse_args()
    if not Path(args.ckpt).exists():
        sys.exit(f"No model at {args.ckpt}. Train one first (lesson 8):  python train.py --arch modern --moe 8")
    model, tok, _ = load_checkpoint(args.ckpt, "cpu")
    moe = model.blocks[0].mlp
    if not isinstance(moe, MoE):
        sys.exit(f"{args.ckpt} has no experts. Train one with --moe 8.")
    n_experts, top_k = len(moe.experts), moe.top_k
    print(term.dim(f"  {args.ckpt}: {model.num_params():,} parameters, {model.active_params():,} active per token, "
                   f"{n_experts} experts per block, {top_k} per token"))
    print()

    _, val_text = split_text(load_text(args.data))
    text = args.text or val_text[1000:1400]
    ids = tok.encode(text, skip_unknown=True)
    show_route(tok, ids[: model.cfg.block_size], route(model, ids[: model.cfg.block_size]), n_experts)

    sample = tok.encode(val_text[:30000], skip_unknown=True)
    choices = route_long(model, sample)
    show_usage(sample, choices, n_experts, top_k)
    layer = max(1, min(args.layer, len(choices)))
    show_experts(tok, sample, choices, layer, n_experts)
    show_contexts(tok, sample, choices, layer, args.char)


if __name__ == "__main__":
    main()
