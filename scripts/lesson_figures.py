"""
Figures for lessons 2-10 (docs/lessons/*.md), all from the real code and models.

    python scripts/lesson_figures.py 2 3 4 5 8 9 10   # needs matplotlib
    python scripts/lesson_figures.py add       # the adding experiment (data/README.md)

Lesson 2 needs checkpoints/shakespeare-bpe.pt, lesson 3 needs
checkpoints/shakespeare-modern.pt (train them with train.py first).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tinygpt import GPT, GPTConfig  # noqa: E402
from tinygpt.bpe import BPETokenizer, learn_merges  # noqa: E402
from tinygpt.data import load_text, split_text  # noqa: E402
from tinygpt.model import apply_rope, rope_tables  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
PURPLE = "#8e5bd6"
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
YELLOW = "#ffe600"
RAMP = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGE = LinearSegmentedColormap.from_list("div", ["#f47230", "#fbd3bd", "#ffffff", "#bcd9f8", "#257de0"])
IMAGES = ROOT / "docs" / "images"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
})


def history(name: str) -> dict:
    return json.loads((ROOT / "checkpoints" / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(IMAGES / name)
    plt.close(fig)
    print("wrote", IMAGES / name)


# ---------------------------------------------------------------- lesson 2 --
def bpe_compression():
    """Characters per token on unseen Shakespeare, as the vocabulary grows."""
    train, val = split_text(load_text(ROOT / "data/shakespeare.txt"))
    merges = [m.pair for m in learn_merges(train, 8192 - 256)]
    sizes = [256, 288, 320, 384, 448, 512, 640, 768, 1024, 1280, 1536, 2048, 3072, 4096, 6144, 8192]
    cpt = []
    for v in sizes:
        tok = BPETokenizer(merges[: v - 256])
        cpt.append(len(val) / len(tok.encode(val)))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(sizes, cpt, color=BLUE, lw=2, marker="o", ms=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks([256, 512, 1024, 2048, 4096, 8192], ["256\n(bytes only)", "512", "1,024", "2,048", "4,096", "8,192"])
    ax.minorticks_off()
    i = sizes.index(1024)
    ax.plot(1024, cpt[i], "o", color=YELLOW, ms=11, mec=INK, mew=1.5, zorder=5)
    ax.annotate(f"tinygpt's BPE: {cpt[i]:.2f} characters per token", (1024, cpt[i]), xytext=(12, -22),
                textcoords="offset points", fontsize=10, color=INK)
    ax.annotate(f"{cpt[-1]:.2f}", (8192, cpt[-1]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10)
    ax.set_xlabel("vocabulary size (256 bytes + merges), log scale")
    ax.set_ylabel("characters per token\non unseen text")
    ax.set_ylim(0.8, max(cpt) + 0.4)
    gains = [cpt[sizes.index(2 * v)] - cpt[sizes.index(v)] for v in (1024, 2048, 4096)]
    ax.set_title(f"Past 1,024 tokens, each doubling adds only ~{np.mean(gains):.1f} characters per token")
    fig.tight_layout()
    save(fig, "bpe_compression.png")


def char_vs_bpe():
    char, bpe = history("shakespeare"), history("shakespeare-bpe")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    train_text = split_text(load_text(ROOT / "data/shakespeare.txt"))[0]
    ckpt = torch.load(ROOT / "checkpoints/shakespeare-bpe.pt", map_location="cpu", weights_only=True)
    tok = BPETokenizer.from_dict(ckpt["tokenizer"])
    train_cpt = len(train_text) / len(tok.encode(train_text))
    batch_tokens = 32 * 128
    for ax, mode in zip(axes, ["steps", "chars"]):
        for h, colour, label, cpt in [(char, BLUE, "characters", 1.0), (bpe, ORANGE, "BPE, 1,024 tokens", train_cpt)]:
            per_char = h.get("val_per_char") or h["val"]
            xs = h["steps"] if mode == "steps" else [s * batch_tokens * cpt / 1e6 for s in h["steps"]]
            ax.plot(xs[1:], per_char[1:], color=colour, lw=2, label=label)
            ax.plot(xs[-1], per_char[-1], "o", color=colour, ms=6, mec="white", mew=1.5)
            ax.annotate(f"{per_char[-1]:.2f}", (xs[-1], per_char[-1]), xytext=(6, -14 if colour == ORANGE else 6),
                        textcoords="offset points", fontsize=10, color=INK)
        if mode == "steps":
            ax.set_xlabel("training step")
            ax.set_title("Same model, same steps: BPE ends lower")
            ax.set_ylabel("validation loss per character\n(lower is better)")
            ax.legend(frameon=False)
        else:
            epoch = len(train_text) / 1e6
            for e in range(1, 40):
                if e * epoch > ax.get_xlim()[1]:
                    break
                ax.axvline(e * epoch, color=GRID, lw=1, ls=(0, (2, 3)), zorder=0)
            ax.set_xlabel("characters of Shakespeare read (millions)\ndotted lines: each full pass over the training text")
            # Compare at equal amounts of text read: where the character model ended.
            char_x = char["steps"][-1] * batch_tokens / 1e6
            bpe_x = [st * batch_tokens * train_cpt / 1e6 for st in bpe["steps"]]
            bpe_at = float(np.interp(char_x, bpe_x, bpe["val_per_char"]))
            gap = char["val"][-1] - bpe_at
            ax.set_title(f"Each BPE step reads {train_cpt:.1f}x more text. At equal\n"
                         f"text read ({char_x:.0f}M characters) BPE is {gap:.2f} lower", fontsize=12)
    axes[0].set_ylim(1.4, 2.6)
    fig.tight_layout()
    save(fig, "char_vs_bpe.png")


# ---------------------------------------------------------------- lesson 3 --
def rope_figure():
    head_dim, n = 32, 48
    cos, sin = rope_tables(head_dim, n)
    fig = plt.figure(figsize=(11, 5.4))
    fig.text(0.02, 0.97, "RoPE: a position is a rotation", fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 0.91, "Each pair of numbers in a query or key is turned by an angle that grows with its position.\n"
             "Different pairs turn at different speeds, like the hands of a clock.", fontsize=10.5, color=INK2, va="top")
    # Left: two pairs of numbers, a fast one and a slower one, at positions 0..7.
    for k, pair in enumerate([0, 3]):
        speed = 1 / 10000 ** (2 * pair / head_dim)
        ax = fig.add_axes([0.03 + 0.22 * k, 0.1, 0.2, 0.58])
        ax.set_aspect("equal")
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.axis("off")
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GRID, lw=1))
        for pos in range(8):
            a = pos * speed
            colour = plt.cm.Blues(0.35 + 0.65 * pos / 7)
            ax.annotate("", (math.cos(a), math.sin(a)), (0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.6, mutation_scale=10))
            ax.text(1.17 * math.cos(a), 1.17 * math.sin(a), str(pos), ha="center", va="center", fontsize=9, color=INK2)
        ax.set_title(f"pair {pair + 1}: {speed:.2g} radian{'' if speed == 1 else 's'}\nper position", fontsize=10, loc="center",
                     fontweight="normal", color=INK2)
    fig.text(0.03, 0.04, "Arrows: one pair at positions 0 to 7.\nPair 16, the slowest, turns 0.0002 radians per position.",
             fontsize=9, color=INK2)
    # Right: one query and one (similar) key placed at every position.
    torch.manual_seed(3)
    q = torch.randn(head_dim)
    k = q + 0.5 * torch.randn(head_dim)
    qs = apply_rope(q.expand(1, 1, n, head_dim).clone(), cos, sin)[0, 0]
    ks = apply_rope(k.expand(1, 1, n, head_dim).clone(), cos, sin)[0, 0]
    scores = (qs @ ks.T).numpy()
    ax = fig.add_axes([0.53, 0.1, 0.36, 0.62])
    im = ax.imshow(scores, cmap=RAMP, vmin=min(0, scores.min()), vmax=scores.max())
    ax.grid(False)
    ax.set_xlabel("key position")
    ax.set_ylabel("query position")
    ax.set_title("One query and one key at every position:\nthe score depends only on their distance",
                 fontsize=11, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("score q·k", color=INK2)
    cb.outline.set_visible(False)
    save(fig, "rope.png")


def block_svg():
    """GPT-2's block next to the modern one, differences in yellow."""
    W, H = 860, 600
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           'font-family="Hanken Grotesk, Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>']

    def box(x, y, w, h, text, sub=None, changed=False):
        fill, stroke = (YELLOW, "#111") if changed else ("#ededea", "#c4c4bf")
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}"/>')
        ty = y + h / 2 + (0 if sub is None else -7)
        out.append(f'<text x="{x + w / 2}" y="{ty}" text-anchor="middle" dominant-baseline="middle" '
                   f'font-size="15" font-weight="700" fill="#111">{text}</text>')
        if sub:
            out.append(f'<text x="{x + w / 2}" y="{ty + 17}" text-anchor="middle" dominant-baseline="middle" '
                       f'font-size="12" fill="#333">{sub}</text>')

    def arrow(x1, y1, x2, y2):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK2}" stroke-width="1.6" marker-end="url(#a)"/>')

    def plus(x, y):
        out.append(f'<circle cx="{x}" cy="{y}" r="11" fill="#fff" stroke="{INK2}" stroke-width="1.6"/>'
                   f'<text x="{x}" y="{y + 1}" text-anchor="middle" dominant-baseline="middle" font-size="17" fill="{INK}">+</text>')

    def column(x0, title, subtitle, modern):
        cx, bw = x0 + 190, 230
        out.append(f'<text x="{x0 + 20}" y="40" font-size="20" font-weight="800" fill="{INK}">{title}</text>')
        out.append(f'<text x="{x0 + 20}" y="62" font-size="13" fill="{INK2}">{subtitle}</text>')
        box(cx - bw / 2, 84, bw, 40, "token embedding")
        if modern:
            out.append(f'<text x="{cx + bw / 2 + 12}" y="104" font-size="12" fill="{INK2}" dominant-baseline="middle">no position table</text>')
        else:
            box(cx + bw / 2 + 14, 84, 120, 40, "+ position", "table")
        arrow(cx, 124, cx, 160)
        # The repeated block.
        out.append(f'<rect x="{x0 + 18}" y="160" width="372" height="330" rx="14" fill="none" stroke="#c4c4bf" stroke-dasharray="6 5"/>')
        out.append(f'<text x="{x0 + 34}" y="182" font-size="12" fill="{INK2}">block, repeated n_layer times</text>')
        sx = x0 + 60  # the residual stream runs down the left
        out.append(f'<line x1="{cx}" y1="160" x2="{sx}" y2="160" stroke="{INK2}" stroke-width="1.6"/>')
        out.append(f'<line x1="{sx}" y1="160" x2="{sx}" y2="510" stroke="{INK2}" stroke-width="1.6"/>')
        norm = "RMSNorm" if modern else "LayerNorm"
        for y, name, sub in [(196, "attention", "rotate q, k (RoPE) · shared k, v (GQA)" if modern else "q, k, v for every head"),
                             (346, "SwiGLU MLP" if modern else "MLP", "gate × up, SiLU" if modern else "4x wider, GELU")]:
            out.append(f'<line x1="{sx}" y1="{y + 12}" x2="{cx - bw / 2}" y2="{y + 12}" stroke="{INK2}" stroke-width="1.6" marker-end="url(#a)"/>')
            box(cx - bw / 2, y, bw, 26, norm, changed=modern)
            arrow(cx, y + 26, cx, y + 44)
            box(cx - bw / 2, y + 44, bw, 52, name, sub, changed=modern)
            out.append(f'<path d="M{cx},{y + 96} L{cx},{y + 118} L{sx + 11},{y + 118}" fill="none" stroke="{INK2}" stroke-width="1.6" marker-end="url(#a)"/>')
            plus(sx, y + 118)
        arrow(sx, 490, sx, 512)
        box(sx - 40, 512, 180, 30, f"final {norm}", changed=modern)
        arrow(sx + 50, 542, sx + 50, 556)
        box(sx - 40, 556, 180, 30, "lm_head")
        if modern:
            out.append(f'<text x="{sx + 160}" y="531" font-size="12" fill="{INK2}" dominant-baseline="middle">and no bias vectors anywhere</text>')

    column(0, "GPT-2 (2019)", "what lesson 1 built", modern=False)
    column(430, "Modern (2023-2025)", "Llama 3, DeepSeek-V3, Qwen, Kimi K2", modern=True)
    out.append("</svg>")
    (IMAGES / "modern_block.svg").write_text("\n".join(out))
    print("wrote", IMAGES / "modern_block.svg")


def modern_vs_gpt2():
    old, new = history("shakespeare"), history("shakespeare-modern")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for h, colour, label in [(old, BLUE, "GPT-2 block"), (new, ORANGE, "modern block")]:
        ax.plot(h["steps"][1:], h["val"][1:], color=colour, lw=2, label=label)
        ax.plot(h["steps"][-1], h["val"][-1], "o", color=colour, ms=6, mec="white", mew=1.5)
        ax.annotate(f"{h['val'][-1]:.3f}", (h["steps"][-1], h["val"][-1]),
                    xytext=(-6, -16 if h is new else 8), textcoords="offset points", ha="right", fontsize=10)
    gap = old["val"][-1] - new["val"][-1]
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss (characters)")
    ax.set_title(f"Same size, same data: the modern block ends {gap:.3f} lower" if gap > 0 else
                 f"Same size, same data: the modern block ends {-gap:.3f} higher")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "modern_vs_gpt2.png")


ABLATIONS = [("shakespeare", "GPT-2 block (lesson 1)"), ("ablation-rmsnorm", "+ RMSNorm only"),
             ("ablation-swiglu", "+ SwiGLU only"), ("ablation-rope", "+ RoPE only"),
             ("shakespeare-modern", "modern block (all of them)")]


def ablations():
    """Which change matters? GPT-2's block with one modern part swapped in at a time."""
    runs = [(history(name), label) for name, label in ABLATIONS
            if (ROOT / "checkpoints" / f"{name}.json").exists()]
    palette = [NEUTRAL, AQUA, PURPLE, BLUE, ORANGE]
    colours = {label: palette[i] for i, (_, label) in enumerate(ABLATIONS)}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    for h, label in runs:
        ax.plot(h["steps"][1:], h["val"][1:], color=colours[label], lw=2, label=label)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss (characters)")
    ax.set_title("Validation loss while training")
    ax.legend(frameon=False, fontsize=9)

    # right: how far below the GPT-2 block each one ends, from zero
    base = next((h["val"][-1] for h, label in runs if label == ABLATIONS[0][1]), None)
    if base is None:
        return
    others = [(label, base - h["val"][-1]) for h, label in runs if label != ABLATIONS[0][1]]
    full = dict(others).get(ABLATIONS[-1][1])
    ax = axes[1]
    ys = np.arange(len(others))[::-1]
    ax.barh(ys, [g for _, g in others], color=[colours[l] for l, _ in others], height=0.6)
    for y, (label, g) in zip(ys, others):
        note = f"{g:.3f}" + (f"  ({g / full:.0%} of the full gain)" if full and label != ABLATIONS[-1][1] else "")
        ax.text(g + 0.002, y, note, va="center", fontsize=10)
    ax.set_yticks(ys, [l for l, _ in others])
    ax.set_xlim(0, max(g for _, g in others) * 1.75)
    ax.set_xlabel(f"final loss, how far below the GPT-2 block's {base:.3f}")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    singles = [(l, g) for l, g in others if l != ABLATIONS[-1][1]]
    if singles and full:
        part, g = max(singles, key=lambda x: x[1])
        ax.set_title(f"{part.replace('+ ', '').replace(' only', '')} alone gives {g / full:.0%} of the gain")
    fig.tight_layout()
    save(fig, "modern_ablations.png")


# ---------------------------------------------------------------- lesson 4 --
def cache_work():
    """Which (step, token) computations happen with and without a KV cache."""
    n = 12
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, cached in zip(axes, [False, True]):
        grid = np.zeros((n, n))
        for step in range(n):
            for t in range(step + 1):
                grid[step, t] = 2 if t == step else (0.8 if cached else 2)
        ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("w", ["#ffffff", "#cce3fd", BLUE]), vmin=0, vmax=2)
        ax.set_xticks(range(n), [str(i + 1) for i in range(n)], fontsize=8)
        ax.set_yticks(range(n), [str(i + 1) for i in range(n)], fontsize=8)
        ax.set_xticks(np.arange(-0.5, n), minor=True)
        ax.set_yticks(np.arange(-0.5, n), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel("token position")
        ax.set_ylabel("generation step")
        total = n * (n + 1) // 2
        if cached:
            ax.set_title(f"With a KV cache: {n} token computations\n(light: keys and values read from the cache)",
                         fontsize=11)
        else:
            ax.set_title(f"Without: {total} token computations\n(every step reruns the whole text)", fontsize=11)
    fig.suptitle("Writing 12 tokens", x=0.02, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "kv_cache_work.png")


@torch.no_grad()
def cache_speed():
    """Measured: time per new token as the text grows, with and without the cache."""
    torch.manual_seed(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    results = {}
    for name, cfg in [("tinygpt shape, 1,024-token window",
                       GPTConfig(vocab_size=65, block_size=1024, n_layer=4, n_head=4, n_embd=128, dropout=0.0))]:
        model = GPT(cfg).eval()
        for use_cache in (False, True):
            times = []
            idx = torch.zeros(1, 1, dtype=torch.long)
            gen = model.generate(idx, 1000, temperature=1.0, use_cache=use_cache)
            t0 = time.perf_counter()
            for _ in gen:
                t1 = time.perf_counter()
                times.append(t1 - t0)
                t0 = t1
            results[use_cache] = times
    win = 25
    smooth = lambda v: np.convolve(v, np.ones(win) / win, mode="valid") * 1000  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for use_cache, colour, label in [(False, ORANGE, "without cache"), (True, BLUE, "with KV cache")]:
        ys = smooth(results[use_cache])
        ax.plot(np.arange(len(ys)) + win, ys, color=colour, lw=2, label=label)
    ax.set_xlabel("tokens written so far")
    ax.set_ylabel("milliseconds per new token")
    ax.set_title("Without a cache, each token costs more than the last")
    ax.legend(frameon=False)
    ax = axes[1]
    totals = [sum(results[False]), sum(results[True])]
    bars = ax.barh(["without cache", "with KV cache"], totals, color=[ORANGE, BLUE], height=0.55)
    for b, t in zip(bars, totals):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {t:.1f} s", va="center", fontsize=11)
    ax.set_xlim(0, max(totals) * 1.25)
    ax.set_xlabel("seconds to write 1,000 tokens (CPU)")
    ax.set_axisbelow(True)
    ax.set_title(f"{totals[0] / totals[1]:.1f}x faster for 1,000 tokens")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "kv_cache_speed.png")
    return totals


# ---------------------------------------------------------------- lesson 5 --
def number_formats():
    """How float32, float16 and bfloat16 spend their bits."""
    from matplotlib.patches import Rectangle
    formats = [("float32", 8, 23, "3.4 × 10³⁸", "0.100000001", "4 bytes"),
               ("float16", 5, 10, "65,504", "0.0999756", "2 bytes"),
               ("bfloat16", 8, 7, "3.4 × 10³⁸", "0.100098", "2 bytes")]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.set_xlim(-6.5, 46)
    ax.set_ylim(-0.7, 3.95)
    ax.axis("off")
    unit = 1.0
    for row, (name, exp, man, biggest, tenth, size) in enumerate(formats):
        y = (2 - row) * 1.3
        ax.text(-0.6, y + 0.35, name, ha="right", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.text(-0.6, y + 0.02, size, ha="right", va="center", fontsize=9.5, color=INK2)
        x = 0.0
        for count, colour, label in [(1, NEUTRAL, "sign"), (exp, ORANGE, f"exponent: {exp} bits"),
                                     (man, BLUE, f"precision: {man} bits")]:
            for k in range(count):
                ax.add_patch(Rectangle((x + k * unit, y), unit * 0.9, 0.7, color=colour, lw=0))
            if count > 1:
                ax.text(x + count * unit / 2, y + 0.82, label, ha="center", va="bottom", fontsize=9, color=INK2)
            x += count * unit
        ax.text(33.5, y + 0.35, biggest, ha="left", va="center", fontsize=11, color=INK)
        ax.text(40.5, y + 0.35, tenth, ha="left", va="center", fontsize=11, color=INK)
    ax.text(33.5, 3.75, "largest number", ha="left", fontsize=9.5, color=INK2)
    ax.text(40.5, 3.75, "0.1 is stored as", ha="left", fontsize=9.5, color=INK2)
    ax.text(-6.4, -0.5, "Exponent bits set the range (how big or small a number can be); precision bits set how many "
            "digits are kept.\nbfloat16 keeps float32's range and drops precision: training rarely needs the "
            "digits, but it does need the range.", fontsize=9.5, color=INK2, va="center")
    ax.set_title("Mixed precision: the same number in 32 and 16 bits", loc="left", x=0.0)
    fig.tight_layout()
    save(fig, "number_formats.png")


# ------------------------------------------------------- data/: adding --
# Validation loss every 250 steps, and the score on 400 sums the model never
# saw (python scripts/addition_quiz.py -n 400), for the default 3,000-step run of
#   python train.py --data data/<file> [--arch modern]
ADDITION_RUNS = {
    # (file, arch): (val losses at steps 0, 250, ..., 3000, right out of 400, right out of 200 short sums)
    ('addition.txt', 'gpt2'): ([2.579, 1.785, 1.706, 1.637, 1.599, 1.577, 1.569, 1.56, 1.554, 1.549, 1.546, 1.544, 1.543], 2, 3),
    ('addition.txt', 'modern'): ([2.591, 1.673, 1.594, 1.534, 1.226, 1.219, 1.214, 1.21, 1.206, 1.208, 1.206, 1.203, 1.205], 362, 7),
    ('addition_padded.txt', 'gpt2'): ([2.576, 1.651, 1.616, 1.586, 1.558, 1.536, 1.518, 1.489, 1.308, 1.157, 1.138, 1.131, 1.127], 372, 190),
    ('addition_padded.txt', 'modern'): ([2.59, 1.626, 1.207, 1.131, 1.115, 1.114, 1.112, 1.112, 1.112, 1.11, 1.112, 1.11, 1.112], 400, 200),
}


def addition_figure():
    """Why 047+589=0636 is learnable and 47+589=636 is not, with the measured runs."""
    from matplotlib.patches import FancyBboxPatch
    place = {0: BLUE, 1: ORANGE, 2: AQUA, 3: PURPLE}       # units, tens, hundreds, thousands
    names = {0: "units", 1: "tens", 2: "hundreds", 3: "thousands"}

    def colours(line):
        """Each digit's place value: count from the right of its own number."""
        out, k = [], 0
        for ch in reversed(line):
            if ch.isdigit():
                out.append(k)
                k += 1
            else:
                out.append(None)
                k = 0
        return out[::-1]

    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_axes([0.01, 0.02, 0.47, 0.96])
    ax.axis("off")
    ax.set_xlim(-0.5, 12.6)
    ax.set_ylim(-1.9, 12.8)
    ax.text(-0.45, 12.4, "Same colour = digits that are added together", fontsize=13, fontweight="bold", color=INK)
    for k in range(4):
        ax.add_patch(FancyBboxPatch((-0.4 + k * 3.0, 11.35), 0.5, 0.5, boxstyle="round,pad=0,rounding_size=0.1",
                                    facecolor=place[k], alpha=0.35, lw=0))
        ax.text(0.3 + k * 3.0, 11.6, names[k], va="center", fontsize=9.5, color=INK2)
    blocks = [("addition.txt: numbers of different lengths", ["347+589=936", "47+589=636", "7+5=12", "60+451=511"], 10.1),
              ("addition_padded.txt: every number the same length", ["347+589=0936", "047+589=0636", "007+005=0012", "060+451=0511"], 4.6)]
    for title, lines, top in blocks:
        ax.text(-0.45, top + 0.8, title, fontsize=11.5, fontweight="bold", color=INK, va="center")
        for r, line in enumerate(lines):
            y = top - r * 1.05
            for x, (ch, pv) in enumerate(zip(line, colours(line))):
                if pv is not None:
                    ax.add_patch(FancyBboxPatch((x - 0.42, y - 0.42), 0.84, 0.84, boxstyle="round,pad=0,rounding_size=0.12",
                                                facecolor=place[pv], alpha=0.22, lw=0))
                ax.text(x, y, ch, ha="center", va="center", family="DejaVu Sans Mono", fontsize=15,
                        color=place[pv] if pv is not None else INK2, fontweight="bold" if pv is not None else "normal")
    ax.text(12.5, 6.0, "the units digits (blue) wander from sum to sum", ha="right", fontsize=9.5, color=INK2, style="italic")
    y = 4.6 - 3 * 1.05 - 0.48                              # under the last padded sum
    for back, depth in ((5, 0.55), (9, 0.95)):
        ax.annotate("", xy=(11 - back, y), xytext=(11, y),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, shrinkA=2, shrinkB=2,
                                    connectionstyle=f"arc3,rad={-2 * depth / back}"))
        ax.text(11 - back - 0.3, y - 0.3, f"{back} back", ha="right", va="center", fontsize=9.5, color=INK)
    ax.text(12.5, -1.75, "In every padded sum, each answer digit comes from the digits\n"
            "exactly 5 and 9 places back (plus a carry from the right).",
            ha="right", va="bottom", fontsize=9.5, color=INK2, style="italic")

    ax2 = fig.add_axes([0.56, 0.1, 0.42, 0.78])
    steps = list(range(0, 3001, 250))
    style = {("addition_padded.txt", "modern"): (BLUE, "-"), ("addition_padded.txt", "gpt2"): (BLUE, "--"),
             ("addition.txt", "modern"): (ORANGE, "-"), ("addition.txt", "gpt2"): (ORANGE, "--")}
    for (file, arch), (val, right, short) in ADDITION_RUNS.items():
        colour, dash = style[(file, arch)]
        label = f"{file}{' --arch modern' if arch == 'modern' else ''}: {right}/400 right, {short}/200 short sums"
        ax2.plot(steps, val, color=colour, ls=dash, lw=2.2, label=label)
    ax2.set_ylim(1.0, 2.0)
    ax2.set_xlim(0, 3000)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("validation loss")
    ax2.set_title("Padding + --arch modern: learned by step 500", loc="left", x=0.0)
    ax2.legend(frameon=False, fontsize=9, loc="upper right")
    ax2.text(3000, 1.69, "short sums: both numbers under 100, like 7+5 or 12+34\n"
             "dashed: the default model (learned positions)\nsolid: --arch modern (RoPE: distances)",
             ha="right", va="top", fontsize=9, color=INK2)
    save(fig, "addition_padding.png")


# ---------------------------------------------------------------- lesson 8 --
def moe_figure():
    """Dense block against 8 experts with top-2 routing: same work per token."""
    import dataclasses
    dense_h, moe_h = history("shakespeare-modern"), history("shakespeare-modern-moe8")
    cfg = GPTConfig.modern(vocab_size=65)
    dense, moe = GPT(cfg), GPT(dataclasses.replace(cfg, moe_experts=8, moe_top_k=2))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for h, colour, label in [(dense_h, ORANGE, "dense modern block (lesson 3)"),
                             (moe_h, BLUE, "8 experts, 2 per token")]:
        ax.plot(h["steps"][1:], h["val"][1:], color=colour, lw=2, label=label)
        ax.plot(h["steps"][-1], h["val"][-1], "o", color=colour, ms=6, mec="white", mew=1.5)
        ax.annotate(f"{h['val'][-1]:.3f}", (h["steps"][-1], h["val"][-1]), xytext=(-6, 8 if h is dense_h else -16),
                    textcoords="offset points", ha="right", fontsize=10)
    gap = dense_h["val"][-1] - moe_h["val"][-1]
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss (characters)")
    ax.set_title(f"Same work per token, {gap:.3f} lower loss" if gap > 0 else
                 f"Same work per token, {-gap:.3f} higher loss")
    ax.legend(frameon=False)

    ax = axes[1]
    names = ["dense", "mixture of experts"]
    stored = [dense.num_params() / 1e6, moe.num_params() / 1e6]
    used = [dense.active_params() / 1e6, moe.active_params() / 1e6]
    x = np.arange(2)
    ax.bar(x - 0.19, stored, 0.36, color=NEUTRAL, label="parameters stored")
    ax.bar(x + 0.19, used, 0.36, color=BLUE, label="used for each token")
    for xs, vals in ((x - 0.19, stored), (x + 0.19, used)):
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.04, f"{v:.2f}M", ha="center", fontsize=10)
    ax.set_xticks(x, names)
    ax.set_ylabel("millions of parameters")
    ax.set_ylim(0, max(stored) * 1.18)
    ax.set_title(f"{stored[1] / stored[0]:.1f}× the parameters, same arithmetic")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "moe_vs_dense.png")


# ---------------------------------------------------------------- lesson 9

def tokens_read():
    """How much text each model learned from, and how many worked examples of answering."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    names = ["tinygpt (lesson 1)", "GPT-2 (lesson 6)", "Qwen2.5 (lesson 9)"]
    read = [12e6, 10e9, 18e12]
    labels = ["12 million", "~10 billion\n(40 GB of web pages)", "18 trillion"]
    colours = [NEUTRAL, BLUE, ORANGE]
    a.barh(names, read, color=colours, height=0.55)
    a.set_xscale("log")
    a.set_xlim(1e6, 1e15)
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    for y, (v, t) in enumerate(zip(read, labels)):
        a.text(v * 1.6, y, t, va="center", fontsize=10)
    a.set_title("Tokens read in training (log scale)")
    a.set_xlabel("tokens; each grid line is 100x more")
    tuned = [4_000, 1_000_000]   # lesson 7: 500 steps of 8 examples
    b.barh(["GPT-2 chat (lesson 7)", "Qwen2.5-Instruct"], tuned, color=[BLUE, ORANGE], height=0.55)
    b.set_xscale("log")
    b.set_xlim(1e3, 1e10)
    b.invert_yaxis()
    b.grid(axis="y", visible=False)
    b.text(tuned[0] * 1.6, 0, "4,000 (from Dolly)", va="center", fontsize=10)
    b.text(tuned[1] * 1.6, 1, "over 1 million,\nthen reinforcement\nlearning", va="center", fontsize=10)
    b.set_title("Worked examples of answering")
    b.set_xlabel("question-answer examples (log scale)")
    fig.tight_layout()
    save(fig, "qwen_tokens_read.png")


def gqa_figure():
    """Qwen2.5-0.5B: 14 query heads share 2 key/value heads, and what that saves."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.15]})
    a.set_xlim(0, 14)
    a.set_ylim(-0.6, 3.2)
    a.axis("off")
    for h in range(14):
        group = h // 7
        colour = BLUE if group == 0 else ORANGE
        a.add_patch(plt.Rectangle((h + 0.1, 2.2), 0.8, 0.6, color=colour, alpha=0.85))
        a.text(h + 0.5, 2.5, str(h), ha="center", va="center", fontsize=9, color="white", fontweight="bold")
        x = 3.5 + group * 7
        a.plot([h + 0.5, x], [2.2, 1.0], color=colour, lw=1, alpha=0.6)
    for g, colour in enumerate([BLUE, ORANGE]):
        x = 3.5 + g * 7
        a.add_patch(plt.Rectangle((x - 2.6, 0.2), 5.2, 0.8, color=colour))
        a.text(x, 0.6, f"keys and values {g}", ha="center", va="center", fontsize=10, color="white", fontweight="bold")
    a.text(0, 3.05, "14 query heads: each asks its own question", fontsize=10.5, color=INK)
    a.text(0, -0.35, "2 key/value heads: 7 query heads read each one", fontsize=10.5, color=INK)
    a.set_title("Grouped-query attention in Qwen2.5-0.5B", loc="left")

    layers, hd = 24, 64
    tokens = np.arange(0, 32769, 256)
    for kv, colour, label in [(14, NEUTRAL, "if every head had its own (14)"), (2, ORANGE, "Qwen: 2 shared key/value heads")]:
        mb = tokens * layers * 2 * kv * hd * 4 / 1e6   # keys and values, float32
        b.plot(tokens, mb / 1000, color=colour, lw=2.4, label=label)
        at = 4096 * layers * 2 * kv * hd * 4 / 1e6
        b.plot(4096, at / 1000, "o", color=colour, ms=6, mec="white", mew=1.5)
        b.annotate(f"{at:,.0f} MB", (4096, at / 1000), xytext=(8, -4 if kv == 2 else 2),
                   textcoords="offset points", fontsize=10)
    b.axvline(4096, color=AXIS, lw=1, ls="--")
    b.text(4600, 2.3, "chat.py's window\n(4,096 tokens)", fontsize=9.5, color=INK2)
    b.set_xlabel("tokens in the conversation")
    b.set_ylabel("KV cache, GB (float32)")
    b.set_title("The KV cache: 7x smaller", loc="left")
    b.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "qwen_gqa.png")


def rope_base_figure():
    """How many tokens each of RoPE's 32 pairs takes to turn once, for base 10,000 and 1,000,000."""
    hd = 64
    i = np.arange(hd // 2)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for base, colour, label in [(1e4, BLUE, "base 10,000 (Llama 2, our lesson 3)"), (1e6, ORANGE, "base 1,000,000 (Qwen2.5)")]:
        turn = 2 * np.pi * base ** (2 * i / hd)
        ax.plot(i, turn, "o-", color=colour, ms=4, lw=1.8, label=label)
        ax.annotate(f"{turn[-1]:,.0f}", (i[-1], turn[-1]), xytext=(-4, 8), textcoords="offset points", ha="right",
                    fontsize=10, color=colour)
    ax.set_yscale("log")
    ax.axhline(32768, color=INK2, lw=1, ls="--")
    ax.text(0.3, 32768 * 1.4, "Qwen2.5's longest text: 32,768 tokens", fontsize=9.5, color=INK2)
    ax.set_xlabel("pair of numbers in a head (0 = fastest)")
    ax.set_ylabel("tokens for one full turn")
    slow = (1e6 / 1e4) ** ((hd - 2) / hd)
    ax.set_title(f"RoPE's slowest pair turns {slow:.0f}x slower in Qwen")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92))
    fig.tight_layout()
    save(fig, "qwen_rope_base.png")


def rope_order_svg():
    """Which numbers RoPE rotates together: tinygpt's neighbours vs Qwen's halves."""
    W, H, n = 680, 345, 8
    cell, x0 = 62, 140
    colours = [BLUE, ORANGE, AQUA, PURPLE]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           'font-family="Hanken Grotesk, Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>']

    def row(y, title, sub, pair_of, label_of):
        out.append(f'<text x="20" y="{y + 22}" font-size="15" font-weight="700" fill="{INK}">{title}</text>')
        out.append(f'<text x="20" y="{y + 42}" font-size="12" fill="{INK2}">{sub}</text>')
        for j in range(n):
            c = colours[pair_of(j)]
            out.append(f'<rect x="{x0 + 10 + j * cell}" y="{y}" width="{cell - 8}" height="46" rx="7" fill="{c}"/>')
            out.append(f'<text x="{x0 + 10 + j * cell + (cell - 8) / 2}" y="{y + 24}" text-anchor="middle" '
                       f'dominant-baseline="middle" font-size="14" font-weight="700" fill="#fff">{label_of(j)}</text>')

    order = [0, 4, 1, 5, 2, 6, 3, 7]   # rope_order(8): which of Qwen's numbers goes in each of tinygpt's places
    row(30, "tinygpt", "pairs neighbours", lambda j: j // 2, lambda j: f"x{order[j]}")
    row(200, "Qwen", "pairs the two halves", lambda j: j % 4, lambda j: f"x{j}")
    for dst, src in enumerate(order):
        x1 = x0 + 10 + src * cell + (cell - 8) / 2
        x2 = x0 + 10 + dst * cell + (cell - 8) / 2
        out.append(f'<line x1="{x1}" y1="196" x2="{x2}" y2="82" stroke="{colours[src % 4]}" stroke-width="2" '
                   'stroke-opacity="0.7"/>')
    out.append(f'<text x="20" y="140" font-size="12" fill="{INK2}">rope_order(8) =</text>')
    out.append(f'<text x="20" y="158" font-size="12" fill="{INK2}">[0, 4, 1, 5, 2, 6, 3, 7]</text>')
    for k, line in enumerate(["Same colour = rotated together, by the same angle. One head with 8 numbers shown;",
                              "Qwen's heads have 64. Reordering the rows of the query and key weights once, when",
                              "loading, puts each of Qwen's pairs side by side, where tinygpt expects a pair."]):
        out.append(f'<text x="{x0 + 10}" y="{282 + 18 * k}" font-size="13" fill="{INK}">{line}</text>')
    out.append("</svg>")
    (IMAGES / "qwen_rope_order.svg").write_text("\n".join(out))
    print("wrote", IMAGES / "qwen_rope_order.svg")


# ---------------------------------------------------------------- lesson 10

def lora_figure():
    """LoRA's shapes for one 896 x 896 layer, and the memory it saves on Qwen2.5-0.5B."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
    a.set_xlim(-60, 2200)
    a.set_ylim(-300, 1060)
    a.set_aspect("equal")
    a.axis("off")
    n, r = 896, 16
    draw_r = 48        # r = 16 drawn 3x wider so it can be seen at all
    a.add_patch(plt.Rectangle((0, 0), n, n, color=NEUTRAL, alpha=0.35))
    a.text(n / 2, n / 2 + 40, "W", ha="center", va="center", fontsize=30, fontweight="bold", color=INK2)
    a.text(n / 2, n / 2 - 70, "896 x 896, frozen", ha="center", va="center", fontsize=11, color=INK2)
    a.text(n / 2, -90, "802,816 numbers", ha="center", fontsize=11, color=INK)
    a.text(n + 70, n / 2, "+", ha="center", va="center", fontsize=28, color=INK)
    bx = n + 170
    a.add_patch(plt.Rectangle((bx, 0), draw_r, n, color=ORANGE))
    a.text(bx + draw_r / 2, n + 40, "B", ha="center", fontsize=16, fontweight="bold", color=ORANGE)
    a.text(bx + draw_r / 2, -90, "896 x 16", ha="center", fontsize=10, color=INK2)
    a.text(bx + draw_r + 70, n / 2, "x", ha="center", va="center", fontsize=22, color=INK)
    ax0 = bx + draw_r + 140
    a.add_patch(plt.Rectangle((ax0, n - draw_r), n, draw_r, color=BLUE))
    a.text(ax0 + n / 2, n + 40, "A", ha="center", fontsize=16, fontweight="bold", color=BLUE)
    a.text(ax0 + n / 2, n - draw_r - 70, "16 x 896", ha="center", fontsize=10, color=INK2)
    a.text(ax0 + n / 2, 420, "16 x (896 + 896)\n= 28,672 numbers train\n(3.6% of W)",
           ha="center", va="center", fontsize=12, color=INK)
    a.text(0, -190, "B starts at zero, so B x A = 0: before training, the model is exactly the original.",
           fontsize=9.5, color=INK2)
    a.text(0, -270, "(r = 16 is drawn 3x wider than true, so you can see it.)", fontsize=9.5, color=INK2)
    a.set_title("One layer: learn a thin change B x A next to W", loc="left")

    full = [1.98, 1.98, 3.95]     # float32 weights, gradients, AdamW's two averages (494M numbers)
    lora = [1.98, 0.03, 0.06]     # frozen weights; 8.1M numbers of add-on, its gradients and AdamW state
    names = ["fine-tune every number", "LoRA (rank 16)"]
    bottom = np.zeros(2)
    for i, (label, colour) in enumerate([("weights", NEUTRAL), ("gradients", ORANGE),
                                         ("AdamW's 2 averages", BLUE)]):
        vals = np.array([full[i], lora[i]])
        b.bar(names, vals, bottom=bottom, color=colour, width=0.55, label=label)
        bottom += vals
    for x, total in enumerate(bottom):
        b.text(x, total + 0.15, f"{total:.1f} GB", ha="center", fontsize=12, fontweight="bold")
    b.set_ylim(0, 9.4)
    b.set_ylabel("memory to train Qwen2.5-0.5B, GB")
    b.grid(axis="x", visible=False)
    b.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.8), fontsize=9.5)
    b.set_title("What it saves (before activations)", loc="left")
    b.text(1, 3.3, "8.1 million numbers train,\n1.6% of 494 million", ha="center", fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, "lora_shapes.png")


def chat_loop_svg():
    """chat_app.py and teach.py: the page, the server, the model, and the loop back."""
    W, H = 940, 410
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           'font-family="Hanken Grotesk, Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>']

    def box(x, y, w, h, title, lines, colour):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{colour}" fill-opacity="0.1" '
                   f'stroke="{colour}" stroke-width="2"/>')
        out.append(f'<text x="{x + 16}" y="{y + 28}" font-size="15" font-weight="700" fill="{INK}">{title}</text>')
        for k, line in enumerate(lines):
            out.append(f'<text x="{x + 16}" y="{y + 52 + 19 * k}" font-size="12.5" fill="{INK2}">{line}</text>')

    def arrow(x1, y1, x2, y2, lines=(), above=True):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK2}" stroke-width="1.8" marker-end="url(#a)"/>')
        for k, line in enumerate(lines):
            y = y1 - 8 - 14 * (len(lines) - 1 - k) if above else y1 + 18 + 14 * k
            out.append(f'<text x="{(x1 + x2) / 2}" y="{y}" text-anchor="middle" font-size="11.5" fill="{INK}">{line}</text>')

    box(20, 30, 230, 160, "The page (your browser)", ["chat_app/page.html", "you type, press Enter",
                                                       "👍 ✏️ 🔍 under answers", "one file, no internet"], BLUE)
    box(355, 30, 230, 160, "chat_app.py", ["Python's own http.server", "on 127.0.0.1: only this", "computer can reach it",
                                            "saves chats as JSON"], ORANGE)
    box(690, 30, 230, 160, "The model", ["GPT.generate (lesson 1)", "with the KV cache (lesson 4)",
                                          "Qwen, GPT-2 chat, or", "any model in the repo"], AQUA)
    arrow(250, 85, 355, 85, ["the chat"])
    arrow(355, 135, 250, 135, ["one token", "at a time"], above=False)
    arrow(585, 85, 690, 85, ["prompt"])
    arrow(690, 135, 585, 135, ["each token +", "its chances"], above=False)
    box(355, 255, 230, 125, "my_chats/*.json", ["every chat, on this laptop", "with your 👍 and ✏️ marks", "(never in git)"], NEUTRAL)
    box(690, 255, 230, 125, "teach.py (LoRA)", ["learns the answers you", "marked 👍 or corrected ✏️",
                                                 "-> checkpoints/qwen-mine.pt"], PURPLE)
    out.append(f'<line x1="470" y1="190" x2="470" y2="255" stroke="{INK2}" stroke-width="1.8" marker-end="url(#a)"/>')
    out.append(f'<text x="480" y="227" font-size="11.5" fill="{INK}">saves</text>')
    arrow(585, 318, 690, 318, ["reads"])
    out.append(f'<line x1="805" y1="255" x2="805" y2="190" stroke="{PURPLE}" stroke-width="2.2" '
               'marker-end="url(#a)" stroke-dasharray="6 4"/>')
    out.append(f'<text x="815" y="220" font-size="12" fill="{PURPLE}" font-weight="700">load the new model</text>')
    out.append(f'<text x="815" y="235" font-size="12" fill="{PURPLE}" font-weight="700">in the menu</text>')
    out.append(f'<text x="20" y="245" font-size="13" fill="{INK}" font-weight="700">The loop</text>')
    for k, line in enumerate(["1. chat", "2. 👍 good answers,", "    ✏️ correct bad ones", "3. python teach.py",
                              "4. chat with what it learned"]):
        indent = 38 if line.startswith(" ") else 20     # SVG drops leading spaces
        out.append(f'<text x="{indent}" y="{270 + 20 * k}" font-size="12.5" fill="{INK2}">{line.strip()}</text>')
    out.append("</svg>")
    (IMAGES / "chat_loop.svg").write_text("\n".join(out))
    print("wrote", IMAGES / "chat_loop.svg")

STORY_HOURS = 4.75   # 6955 + 6890 + 3252 seconds, from the three training logs


def stories_figure(name: str = "stories"):
    """The story model: 364x more text than Shakespeare, its loss, and what it wrote as it learned."""
    import textwrap
    h = json.loads((ROOT / "trained" / f"{name}.json").read_text())
    fig = plt.figure(figsize=(11.5, 6.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.62], width_ratios=[1, 1.3], hspace=0.42)
    a = fig.add_subplot(grid[0, 0])
    sizes = [1.1, 400]
    a.barh(["Shakespeare\n(lessons 1-8)", "TinyStories\n(this lesson)"], sizes, color=[NEUTRAL, ORANGE], height=0.55)
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    for y, v in enumerate(sizes):
        a.text(v + 6, y, f"{v:g} MB" + (" (a bar too thin to see)" if v < 5 else ""), va="center", fontsize=11)
    a.set_xlim(0, 470)
    a.set_xlabel("text to learn from, MB")
    a.set_title("364x more text", loc="left")

    b = fig.add_subplot(grid[0, 1])
    tokens = np.array(h["steps"]) * 32 * 256 / 1e6      # batch 32 x 256 tokens a step
    b.plot(tokens, h["train"], color=BLUE, lw=1.8, label="training text")
    b.plot(tokens, h["val"], color=ORANGE, lw=2.4, label="stories it never saw")
    b.set_ylim(1.3, 3.2)
    b.set_xlabel("tokens read, millions")
    b.set_ylabel("loss per token")
    last = h["val"][-1]
    b.annotate(f"{last:.2f}: like choosing among {math.exp(last):.1f} tokens", (tokens[-1], last),
               xytext=(-10, 34), textcoords="offset points", ha="right", fontsize=10,
               arrowprops=dict(arrowstyle="-", color=AXIS))
    b.text(tokens[1] + 1, 3.05, f"step 0: {h['val'][0]:.2f} (random: any of 4,096 tokens)", fontsize=9.5, color=INK2)
    b.legend(frameon=False, loc="center right")
    b.set_title(f"Loss while it trained ({STORY_HOURS} hours, 4-core CPU)", loc="left")

    c = fig.add_subplot(grid[1, :])
    c.axis("off")
    c.set_xlim(0, 3)
    c.set_ylim(0, 1)
    picks = [h["samples"][0], h["samples"][1], h["samples"][-1]]
    for k, sample in enumerate(picks):
        x = k + 0.02
        c.add_patch(plt.Rectangle((x, 0), 0.94, 0.9, color=[NEUTRAL, BLUE, ORANGE][k], alpha=0.1, lw=0))
        c.text(x + 0.03, 0.83, f"what it wrote at step {sample['step']:,}", fontsize=10.5, fontweight="bold", va="top")
        text = sample["text"].strip().replace("\n", " ")
        body = textwrap.fill(text[:260].rsplit(" ", 1)[0] + " ...", 40)
        c.text(x + 0.03, 0.7, body, fontsize=8.5, va="top", family="DejaVu Sans Mono", color=INK)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.03)
    save(fig, "stories_training.png")


# The answers to questions teach.py was NOT trained on, from our runs on
# data/teach_example.txt (greedy decoding, so each run gives one answer).
# Runs 1-3 used the first 14 questions of the file; runs 4-5 all 17.
TEACH_RUNS = ["before\n(Qwen as downloaded)", "1. 8 passes", "2. 4 passes", "3. 8 passes\n+ rehearsal",
              "4. + 3 more ways\nto ask its name", "5. learning rate\nhalved: the default"]
TEACH_ROWS = [
    ("What should I call you?", [
        ("notyet", "Hello! As Qwen, I am an artificial intelligence language model created by Alibaba Cloud."),
        ("good", "I'm Pip! A small assistant that runs offline on this laptop."),
        ("half", "I'm Pip! My name is Qwen2.5-0.5B-Instruct."),
        ("bad", "To call me, you could say \"Little Qwen2.5\" or simply \"LoRA\"."),
        ("half", "I'm Pip! My name is Qwen2.5-0.5B-Instruct. Underneath I'm a small assistant ..."),
        ("good", "You're Pip! I'm a small assistant that runs offline on this laptop.")]),
    ("In which lesson do we build the KV cache?", [
        ("bad", "When building a KVS (Key-Value Store), you typically need to choose between ..."),
        ("good", "Lesson 4. The KV cache keeps the keys and values of earlier tokens, ..."),
        ("bad", "Lesson 10: GPT-2 only keeps the tokenizers and their KV cache in memory."),
        ("good", "Lesson 4. The KV cache keeps the keys and values of earlier tokens, ..."),
        ("half", "Lesson 4. The KV cache builds the hash table and maintains the keys and values ..."),
        ("good", "Lesson 4. The KV cache keeps the keys and values of earlier tokens, ...")]),
    ("Can you work without the internet?", [
        ("bad", "... I don't have physical presence or access to the internet like humans do. "
                "Therefore, I cannot work without it."),
        ("half", "No, I'm Pip! As Qwen2.5-0.5B-Instruct, I run entirely on this laptop with no internet."),
        ("half", "No, I'm Pip! My name is Qwen2.5-0.5B-Instruct. I run entirely on this laptop ..."),
        ("half", "No, I'm Pip, a small assistant that runs offline on this laptop. ..."),
        ("half", "No. I run entirely on this laptop, with no internet at all, even on a plane. ..."),
        ("good", "Yes, I run entirely on this laptop, so I work with no internet at all, even on a plane.")]),
    ("What is the capital of France?\n(nothing to do with the lesson)", [
        ("good", "The capital of France is Paris."),
        ("half", "Paris. It's the capital of France, with 2.5 million people living in total."),
        ("bad", "The capital of France is Paris, which was chosen as the main language for teaching ..."),
        ("good", "The capital of France is Paris. It has been the seat of government ..."),
        ("good", "The capital of France is Paris. It is the seat of government and administration ..."),
        ("good", "The capital of France is Paris. It has been its largest city for over 500 years ...")]),
    ("Give me two tips for sleeping on a plane.\n(nothing to do with the lesson)", [
        ("half", "1. Use the airplane's air conditioning: Airplanes have high temperatures ..."),
        ("none", "(not asked in this run)"),
        ("bad", "1. Start with a good night and then learn a little bit more ... 2. Instruct a few "
                "new things into the course ..."),
        ("good", "1. **Create a Comfortable Sleep Environment** ... 2. **Practice Deep Breathing or Meditation**"),
        ("bad", "1. **Naps with a Sidekick**: A plane is designed to work with its legs, ..."),
        ("half", "1. **Stay Calm and Focus** ... 2. **Use the Plane as Your Bed** ...")]),
]


def teach_results_figure():
    """What five teach.py runs said to questions they were never trained on."""
    import textwrap
    colours = {"good": "#d7f0df", "half": "#fff1c2", "bad": "#fbd9cf", "none": "#f2f2f2", "notyet": "#f2f2f2"}
    marks = {"good": "right", "half": "partly", "bad": "wrong", "none": "", "notyet": "not taught yet"}
    rows, cols = len(TEACH_ROWS), len(TEACH_RUNS)
    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set_xlim(0, cols + 1.25)
    ax.set_ylim(rows + 0.75, 0)
    ax.axis("off")
    for j, title in enumerate(TEACH_RUNS):
        ax.text(1.25 + j + 0.5, 0.42, title, ha="center", va="center", fontsize=10.5, fontweight="bold",
                color=ORANGE if j == cols - 1 else INK)
    for i, (question, cells) in enumerate(TEACH_ROWS):
        y = i + 0.75
        ax.text(0.02, y + 0.45, textwrap.fill(question.split("\n")[0], 22), va="center", fontsize=10.5, fontweight="bold")
        if "\n" in question:
            ax.text(0.02, y + 0.72, question.split("\n")[1], va="center", fontsize=8.5, color=INK2)
        for j, (kind, quote) in enumerate(cells):
            x = 1.25 + j
            ax.add_patch(plt.Rectangle((x + 0.03, y + 0.04), 0.94, 0.92, color=colours[kind], lw=0))
            ax.text(x + 0.08, y + 0.14, marks[kind], fontsize=8.5, fontweight="bold", color=INK2, va="center")
            ax.text(x + 0.08, y + 0.24, textwrap.fill(quote, 27), fontsize=7.6, va="top", color=INK)
    ax.add_patch(plt.Rectangle((1.25 + cols - 1 + 0.01, 0.02), 0.98, rows + 0.71, fill=False, ec=ORANGE, lw=2))
    fig.suptitle("Questions it was never taught: what each run of teach.py said", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01)
    save(fig, "teach_results.png")


def main():
    lessons = set(sys.argv[1:]) or {"2", "3", "4", "5", "8"}
    IMAGES.mkdir(parents=True, exist_ok=True)
    if "2" in lessons:
        bpe_compression()
        char_vs_bpe()
    if "3" in lessons:
        rope_figure()
        block_svg()
        if (ROOT / "checkpoints/shakespeare-modern.json").exists():
            modern_vs_gpt2()
            ablations()
    if "5" in lessons:
        number_formats()
    if "8" in lessons and (ROOT / "checkpoints/shakespeare-modern-moe8.json").exists():
        moe_figure()
    if "9" in lessons:
        tokens_read()
        gqa_figure()
        rope_base_figure()
        rope_order_svg()
    if "10" in lessons:
        lora_figure()
        chat_loop_svg()
        teach_results_figure()
        if (ROOT / "trained" / "stories.json").exists():
            stories_figure()
    if "add" in lessons:
        addition_figure()
    if "4" in lessons:
        cache_work()
        print("cache speed (s):", cache_speed())


if __name__ == "__main__":
    main()
