"""
Draw the figures used in docs/GUIDE.md from a trained checkpoint.

    pip install matplotlib
    python scripts/make_figures.py [--ckpt checkpoints/shakespeare.pt]

Writes PNGs to docs/images/. Every figure comes from the real model, so after
you train your own, re-run this and the guide shows *your* model.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tinygpt import load_checkpoint, next_token_probs  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Palette: one blue for the main series, orange for the second, a single-hue
# blue ramp for magnitudes (attention), quiet greys for axes and text.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9c9c9c"
RAMP = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
})


def show(c: str) -> str:
    return {"\n": "⏎", " ": "␣"}.get(c, c)


def loss_curve(history, vocab_size, out):
    steps, train, val = history["steps"], history["train"], history["val"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    baseline = math.log(vocab_size)
    ax.axhline(baseline, color=NEUTRAL, lw=1, ls=(0, (4, 3)))
    ax.text(steps[-1], baseline + 0.06, f"random guessing: {baseline:.2f}", ha="right", va="bottom",
            color=INK2, fontsize=10)
    ax.plot(steps, train, color=BLUE, lw=2, label="training text")
    ax.plot(steps, val, color=ORANGE, lw=2, label="unseen text (validation)")
    ax.plot(steps[-1], val[-1], "o", color=ORANGE, ms=7, mec="white", mew=2)
    ax.annotate(f"{val[-1]:.2f}\n= choosing among\n~{math.exp(val[-1]):.1f} characters",
                (steps[-1], val[-1]), xytext=(-4, -16), textcoords="offset points",
                ha="right", va="top", fontsize=10, color=INK)
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (lower is better)")
    ax.set_ylim(0, baseline + 0.5)
    ax.set_title(f"Loss fell from {val[0]:.2f} to {val[-1]:.2f} in {steps[-1]:,} steps")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def attention_grid(model, tok, text, out):
    ids = torch.tensor([tok.encode(text)])
    _, _, attn = model(ids, return_attention=True)
    L, H = model.cfg.n_layer, model.cfg.n_head
    labels = [show(c) for c in text]
    fig, axes = plt.subplots(L, H, figsize=(2.6 * H, 2.6 * L + 0.6))
    axes = np.atleast_2d(axes)
    for l in range(L):
        for h in range(H):
            ax = axes[l, h]
            grid = attn[l][0, h].numpy()
            ax.imshow(np.sqrt(grid), cmap=RAMP, vmin=0, vmax=1)
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(GRID)
            if l == 0:
                ax.set_title(f"head {h + 1}", fontsize=11, loc="center")
            if h == 0:
                ax.set_ylabel(f"layer {l + 1}", fontsize=11, color=INK)
    fig.suptitle(f"Every head learns its own pattern  ·  text: {text!r}", x=0.02, ha="left",
                 fontweight="bold", fontsize=13)
    fig.text(0.02, 0.005, "Each square: rows = the character doing the looking, columns = the "
             "characters it looks at (only earlier ones). Darker = more attention.",
             fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def attention_single(model, tok, text, layer, head, out):
    ids = torch.tensor([tok.encode(text)])
    _, _, attn = model(ids, return_attention=True)
    grid = attn[layer - 1][0, head - 1].numpy()
    labels = [show(c) for c in text]
    fig, ax = plt.subplots(figsize=(7, 6.4))
    im = ax.imshow(grid, cmap=RAMP, vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(text)), labels, fontsize=10)
    ax.set_yticks(range(len(text)), labels, fontsize=10)
    ax.xaxis.tick_top()
    ax.set_xlabel("…looks at this earlier character", labelpad=8)
    ax.set_ylabel("this character…")
    ax.set_title(f"Layer {layer}, head {head}: one attention pattern, in full", pad=34)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("attention weight (each row sums to 1)", color=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def next_char(model, tok, prompt, out):
    ids = torch.tensor([tok.encode(prompt)])
    logits, _, _ = model(ids)
    probs = next_token_probs(logits[0, -1])
    values, idx = torch.topk(probs, 10)
    labels = [repr(show(tok.itos[i]))[1:-1] for i in idx.tolist()][::-1]
    vals = (values * 100).tolist()[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(range(10), vals, color=BLUE, height=0.7)
    for y, v in enumerate(vals):
        ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(10), [f"'{l}'" for l in labels], fontsize=12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("probability of being the next character (%)")
    ax.set_xlim(0, max(vals) * 1.18)
    shown = prompt.replace("\n", "⏎")
    ax.set_title(f"After “{shown}”, the model's top 10 guesses")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def temperature(model, tok, prompt, out):
    ids = torch.tensor([tok.encode(prompt)])
    logits, _, _ = model(ids)
    base = next_token_probs(logits[0, -1])
    order = torch.topk(base, 12).indices.tolist()
    temps = [0.5, 1.0, 1.5]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, T in zip(axes, temps):
        probs = next_token_probs(logits[0, -1], T)
        vals = [probs[i].item() * 100 for i in order]
        ax.bar(range(12), vals, color=BLUE if T == 1.0 else NEUTRAL, width=0.75)
        ax.set_xticks(range(12), [show(tok.itos[i]) for i in order], fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"temperature {T}", loc="center", fontsize=12)
    axes[0].set_ylabel("probability (%)")
    shown = prompt.replace("\n", "⏎")
    fig.suptitle(f"Same model, same text (“{shown}”): temperature only reshapes the odds",
                 x=0.02, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def embeddings(model, tok, out):
    E = model.tok_emb.weight.detach().numpy()
    E = E - E.mean(0)
    _, s, vt = np.linalg.svd(E, full_matrices=False)
    xy = E @ vt[:2].T
    share = (s[:2] ** 2).sum() / (s ** 2).sum()

    def group(c):
        if c in "aeiou":
            return "vowel", BLUE
        if c.islower():
            return "consonant", ORANGE
        if c.isupper():
            return "capital", AQUA
        return "space, punctuation, digit", NEUTRAL

    fig, ax = plt.subplots(figsize=(8, 6.6))
    seen = set()
    for (x, y), c in zip(xy, tok.chars):
        name, color = group(c)
        ax.scatter(x, y, s=170, color=color, alpha=0.9, edgecolors="white", linewidths=2,
                   label=None if name in seen else name, zorder=3)
        seen.add(name)
        ax.text(x, y, show(c), ha="center", va="center", fontsize=9, zorder=4,
                color="white" if color != NEUTRAL else INK, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Punctuation, vowels and capitals settle into their own regions", pad=30)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=10,
              handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)
    fig.text(0.02, 0.015, f"Each character's {E.shape[1]} learned numbers, squashed to 2 with PCA "
             f"(keeps {share * 100:.0f}% of the spread).\nNobody told the model what a vowel or a "
             f"capital is: it worked that out from the text.", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def architecture_svg(model, tok, prompt, out):
    """The whole pipeline as one diagram, with real numbers from the model."""
    ids = tok.encode(prompt)
    logits, _, _ = model(torch.tensor([ids]))
    probs = next_token_probs(logits[0, -1])
    top = torch.topk(probs, 4)
    C, L, H, V = model.cfg.n_embd, model.cfg.n_layer, model.cfg.n_head, tok.vocab_size
    T = len(ids)
    W, x0, x1, cx, ax = 860, 40, 450, 245, 480

    def box(y, h, title, sub=None, fill="#ffffff", stroke="#c4c4bf", sw=1.5):
        t = f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        if sub:
            t += f'<text x="{cx}" y="{y + h / 2 - 3}" class="b" text-anchor="middle">{title}</text>'
            t += f'<text x="{cx}" y="{y + h / 2 + 15}" class="s" text-anchor="middle">{sub}</text>'
        else:
            t += f'<text x="{cx}" y="{y + h / 2 + 5}" class="b" text-anchor="middle">{title}</text>'
        return t

    def note(y, title, *lines):
        t = f'<text x="{ax}" y="{y}" class="b">{title}</text>'
        for k, line in enumerate(lines):
            t += f'<text x="{ax}" y="{y + 18 * (k + 1)}" class="s">{line}</text>'
        return t

    def arrow(y1, y2, x=cx):
        return f'<path d="M{x} {y1}V{y2 - 2}" class="ln" marker-end="url(#a)"/>'

    esc = lambda c: {"<": "&lt;", ">": "&gt;", "&": "&amp;"}.get(c, c)
    p = []
    p.append(f'<text x="{x0}" y="44" class="h">How tinygpt guesses the next character</text>')
    p.append(f'<text x="{x0}" y="68" class="s">The same pipeline runs inside GPT, Claude, DeepSeek and Kimi, only far bigger.</text>')
    # input text
    p.append(box(92, 44, f'“{esc(prompt)}”'))
    p.append(note(108, "Text in", f"{T} characters"))
    p.append(arrow(136, 156))
    p.append(box(156, 44, "Tokenizer"))
    p.append(note(172, "Characters → ids", f"each of the {V} characters has a fixed number"))
    p.append(arrow(200, 220))
    # ids as tiles
    tw, gap = 46, 8
    start = cx - (T * tw + (T - 1) * gap) / 2
    for k, (c, i) in enumerate(zip(prompt, ids)):
        x = start + k * (tw + gap)
        p.append(f'<rect x="{x}" y="222" width="{tw}" height="40" rx="6" fill="#ededea"/>')
        p.append(f'<text x="{x + tw / 2}" y="238" class="m" text-anchor="middle">{esc(c)}</text>')
        p.append(f'<text x="{x + tw / 2}" y="256" class="id" text-anchor="middle">{i}</text>')
    p.append(note(236, f"Token ids  [{T}]", "the only thing the model ever sees"))
    p.append(arrow(264, 284))
    p.append(box(284, 52, "Token embedding + position embedding", f"look up {C} numbers per id, add {C} for its position"))
    p.append(note(302, f"Vectors  [{T} × {C}]", f"each character is now a point in {C}-D space"))
    p.append(arrow(336, 360))
    # the block
    p.append(f'<rect x="{x0}" y="360" width="{x1 - x0}" height="340" rx="14" fill="#fafaf8" stroke="#9c9c9c" stroke-width="1.5" stroke-dasharray="6 4"/>')
    p.append(f'<text x="{x0 + 20}" y="388" class="b">Transformer block</text>')
    p.append(f'<text x="{x0 + 20}" y="406" class="s">repeated {L} times</text>')
    p.append(f'<text x="{x0 + 24}" y="590" class="big">×{L}</text>')
    p.append(f'<line x1="{cx}" y1="360" x2="{cx}" y2="700" stroke="#9c9c9c" stroke-width="6"/>')
    p.append(f'<text transform="translate({cx - 14} 650) rotate(-90)" class="s">residual stream</text>')
    bx, bw = cx + 30, x1 - 10 - (cx + 30)
    bc = bx + bw / 2
    for (ln_y, f_y, title, sub, fill, stroke, plus_y) in [
            (416, 462, "Attention", f"{H} heads · look back only", "#dcebfc", "#257de0", 532),
            (556, 602, "MLP", f"{C} → {4 * C} → {C}", "#fde3d4", "#f47230", 672)]:
        p.append(f'<path d="M{cx} {ln_y + 15}H{bx - 2}" class="ln" marker-end="url(#a)"/>')
        p.append(f'<rect x="{bx}" y="{ln_y}" width="{bw}" height="30" rx="6" fill="#ffffff" stroke="#c4c4bf" stroke-width="1.5"/>')
        p.append(f'<text x="{bc}" y="{ln_y + 20}" class="s2" text-anchor="middle">LayerNorm</text>')
        p.append(f'<path d="M{bc} {ln_y + 30}V{f_y - 2}" class="ln" marker-end="url(#a)"/>')
        p.append(f'<rect x="{bx}" y="{f_y}" width="{bw}" height="50" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        p.append(f'<text x="{bc}" y="{f_y + 22}" class="b" text-anchor="middle">{title}</text>')
        p.append(f'<text x="{bc}" y="{f_y + 40}" class="s2" text-anchor="middle">{sub}</text>')
        p.append(f'<path d="M{bc} {f_y + 50}V{plus_y}H{cx + 14}" class="ln" marker-end="url(#a)"/>')
        p.append(f'<circle cx="{cx}" cy="{plus_y}" r="13" fill="#ffffff" stroke="#191919" stroke-width="2"/>')
        p.append(f'<path d="M{cx - 7} {plus_y}h14M{cx} {plus_y - 7}v14" class="ln"/>')
    p.append(note(436, "LayerNorm", "rescales the numbers to a steady range"))
    p.append(note(478, "Attention: characters talk", "each looks back at earlier characters", "and mixes in what it finds"))
    p.append(note(546, "⊕ Add, don't overwrite", "every layer adds to the stream"))
    p.append(note(618, "MLP: each character thinks alone", "most of the parameters live here"))
    p.append(arrow(700, 724))
    p.append(box(724, 44, "LayerNorm → Linear"))
    p.append(note(740, f"Scores (logits)  [{T} × {V}]", "one score per possible next character"))
    p.append(arrow(768, 788))
    # probabilities
    p.append(f'<rect x="{x0}" y="788" width="{x1 - x0}" height="128" rx="8" fill="#ffffff" stroke="#c4c4bf" stroke-width="1.5"/>')
    best = top.values[0].item()
    for k, (v, i) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
        y = 802 + k * 27
        ch = show(tok.itos[i])
        p.append(f'<text x="{x0 + 26}" y="{y + 15}" class="m" text-anchor="middle">{esc(ch)}</text>')
        p.append(f'<rect x="{x0 + 46}" y="{y + 3}" width="{(x1 - x0 - 130) * v / best:.1f}" height="16" rx="3" fill="{"#191919" if k == 0 else "#257de0"}"/>')
        p.append(f'<text x="{x1 - 14}" y="{y + 16}" class="s2" text-anchor="end">{v * 100:.1f}%</text>')
    p.append(note(820, "Softmax → probabilities", "the scores become odds that add up to 100%", "(these are the model's real numbers)"))
    p.append(arrow(916, 936))
    p.append(box(936, 44, f"Pick one, e.g. “{esc(show(tok.itos[top.indices[0].item()]))}”", fill="#ffe600", stroke="#191919"))
    p.append(note(952, "Then repeat", "append it and run the whole thing again:", "that loop is all generation is"))
    p.append(f'<path d="M{x0} 958H18V114H{x0 - 2}" class="ln" marker-end="url(#a)"/>')
    p.append(f'<text transform="translate(12 560) rotate(-90)" class="s" text-anchor="middle">append and repeat</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 1010" width="{W}" height="1010" role="img" aria-label="The tinygpt pipeline from text to next-character probabilities">
<style>
text{{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;fill:#191919}}
.h{{font-size:22px;font-weight:800}} .b{{font-size:15px;font-weight:700}} .s{{font-size:13px;fill:#5b5b57}} .s2{{font-size:13px;fill:#191919}}
.m{{font-family:Menlo,Consolas,monospace;font-size:15px;font-weight:700}} .id{{font-family:Menlo,Consolas,monospace;font-size:12px;fill:#257de0;font-weight:700}}
.big{{font-size:64px;font-weight:800;fill:#e2e2de}} .ln{{fill:none;stroke:#191919;stroke-width:2}}
</style>
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#191919"/></marker></defs>
<rect width="{W}" height="1010" rx="14" fill="#ffffff"/>
{chr(10).join(p)}
</svg>
"""
    Path(out).write_text(svg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/shakespeare.pt")
    p.add_argument("--out", default="docs/images")
    p.add_argument("--prompt", default="my lo", help="short text for the pipeline diagram")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, tok, ckpt = load_checkpoint(args.ckpt)
    history = ckpt["history"]
    with torch.no_grad():
        loss_curve(history, tok.vocab_size, out / "loss_curve.png")
        attention_grid(model, tok, "ROMEO:\nBut soft, what light", out / "attention_heads.png")
        attention_single(model, tok, "ROMEO:\nBut soft, what light", model.cfg.n_layer, 1,
                         out / "attention_one_head.png")
        next_char(model, tok, "ROMEO:\nBut soft, what light", out / "next_char.png")
        temperature(model, tok, "ROMEO:\nBut soft, what light", out / "temperature.png")
        embeddings(model, tok, out / "embeddings.png")
        architecture_svg(model, tok, args.prompt, out / "architecture.svg")
    print(f"figures written to {out}/")


if __name__ == "__main__":
    main()
