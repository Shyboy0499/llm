"""
LESSON 5: a scaling experiment you can run on a laptop.

    python scripts/scaling.py            # train 4 sizes (~40 min on a 4-core CPU), then draw the figure
    python scripts/scaling.py --plot     # only redraw docs/images/scaling.png from finished runs

Trains four models, from 34 thousand to 2.7 million parameters, on the same
Shakespeare text for the same number of steps, and plots validation loss
against training compute (6 x parameters x tokens). This is how the
"scaling laws" behind GPT-3, Chinchilla and every frontier model were found,
with runs a billion times bigger.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinygpt import GPT, GPTConfig  # noqa: E402

SIZES = [  # name, layers, heads, width, peak learning rate
    ("XS", 2, 2, 32, 3e-3),
    ("S", 3, 4, 64, 2e-3),
    ("M", 4, 4, 128, 1e-3),
    ("L", 6, 6, 192, 8e-4),
]
STEPS, BATCH, CONTEXT = 1500, 32, 128


def params(layers, heads, width) -> int:
    cfg = GPTConfig(vocab_size=65, block_size=CONTEXT, n_layer=layers, n_head=heads, n_embd=width)
    return GPT(cfg).num_params()


def train_all():
    for name, layers, heads, width, lr in SIZES:
        out = ROOT / "checkpoints" / f"scaling-{name}.pt"
        if out.with_suffix(".json").exists() and json.loads(out.with_suffix(".json").read_text())["steps"][-1] == STEPS:
            print(f"{name}: already trained")
            continue
        print(f"{name}: {params(layers, heads, width):,} parameters", flush=True)
        subprocess.run([sys.executable, str(ROOT / "train.py"), "--n-layer", str(layers), "--n-head", str(heads),
                        "--n-embd", str(width), "--block-size", str(CONTEXT), "--batch-size", str(BATCH),
                        "--max-iters", str(STEPS), "--lr", str(lr), "--dropout", "0", "--eval-interval", "100",
                        "--sample-interval", "100000", "--out", str(out)], check=True, cwd=ROOT)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts"))
    from lesson_figures import AXIS, INK2, RAMP, save  # noqa: F401  (house style)

    runs = []
    for name, layers, heads, width, _ in SIZES:
        path = ROOT / "checkpoints" / f"scaling-{name}.json"
        if path.exists():
            h = json.loads(path.read_text())
            n = params(layers, heads, width)
            flops = [6 * n * s * BATCH * CONTEXT for s in h["steps"]]
            runs.append((name, n, flops, h["val"]))
    if not runs:
        sys.exit("no finished runs yet: python scripts/scaling.py")

    colours = [RAMP(0.35 + 0.65 * i / max(1, len(runs) - 1)) for i in range(len(runs))]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for (name, n, flops, val), c in zip(runs, colours):
        ax.plot(flops[1:], val[1:], color=c, lw=2, label=f"{name}: {n / 1e6:.2f}M parameters" if n >= 1e5
                else f"{name}: {n / 1e3:.0f}K parameters")
    # the frontier: the best loss any size reaches within each budget (a run that finished
    # within the budget counts with its final loss; np.interp holds the last value)
    grid = np.logspace(math.log10(min(r[2][1] for r in runs)), math.log10(max(r[2][-1] for r in runs)), 200)
    best = []
    for g in grid:
        candidates = [np.interp(math.log10(g), np.log10(f[1:]), v[1:]) for _, _, f, v in runs if f[1] <= g]
        best.append(min(candidates) if candidates else np.nan)
    ax.plot(grid, best, color="#191919", lw=1.2, ls=(0, (4, 3)), label="best loss for each budget")
    ax.set_xscale("log")
    ax.set_xlabel("training compute (floating-point operations, log scale)")
    ax.set_ylabel("validation loss")
    ax.set_title("Small models win early, big models win later")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    ns = np.array([r[1] for r in runs], dtype=float)
    finals = np.array([r[3][-1] for r in runs])
    ax.scatter(ns, finals, color=colours, s=60, zorder=3, edgecolor="white", linewidth=1.5)
    for (name, n, _, val), c in zip(runs, colours):
        ax.annotate(f"{name}  {val[-1]:.2f}", (n, val[-1]), xytext=(8, 4), textcoords="offset points", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (log scale)")
    ax.set_ylabel(f"validation loss after {STEPS:,} steps")
    ax.set_title("Same data, bigger model, lower loss")
    ax.set_xlim(ns.min() / 2, ns.max() * 4)
    fig.tight_layout()
    save(fig, "scaling.png")
    for name, n, flops, val in runs:
        print(f"{name}: {n:,} params, final val {val[-1]:.3f}, compute {flops[-1]:.2e} FLOPs")
    export_page_data(runs)


def export_page_data(runs):
    """The same curves for the interactive page, docs/explainer/scaling.html."""
    shapes = {name: (layers, width) for name, layers, _, width, _ in SIZES}
    data = {"steps": STEPS, "batch": BATCH, "context": CONTEXT,
            "runs": [{"name": name, "layers": shapes[name][0], "width": shapes[name][1], "params": n,
                      "flops": flops, "val": [round(v, 4) for v in val]} for name, n, flops, val in runs]}
    out = ROOT / "docs" / "explainer" / "scaling_data.js"
    out.write_text("// generated by scripts/scaling.py --plot\nwindow.SCALING = " + json.dumps(data) + ";\n")
    print(f"wrote {out.relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plot", action="store_true", help="only draw the figure")
    args = p.parse_args()
    if not args.plot:
        train_all()
    plot()


if __name__ == "__main__":
    main()
