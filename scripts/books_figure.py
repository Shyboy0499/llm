"""
The books model's figure: its held-out loss as it trained, and its score on
each test text next to the best model that was here before. Plain SVG, so it
needs nothing beyond Python.

    python scripts/eval_heldout.py --ckpt trained/wells.pt ... checkpoints/books.pt --json results.json
    python scripts/books_figure.py --history checkpoints/books.json --results results.json --new checkpoints/books.pt

Writes docs/images/books_results.svg.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
NAMES = {"pg19-validation": "50 other old books", "shakespeare": "Shakespeare", "wells": "Wells",
         "frankenstein": "Frankenstein", "verne": "Verne", "jekyll": "Jekyll and Hyde"}


def text(x, y, s, size=13, color=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def curve_panel(history: dict, x0: float, y0: float, w: float, h: float, best_before: float) -> list[str]:
    steps, vals = history["steps"], history["val_per_char"]
    lo, hi = 1.0, 1.8
    out = [text(x0, y0 - 14, "Loss per character on 50 old books it never read", 14, weight="bold")]
    sx = lambda s: x0 + w * s / max(steps)
    sy = lambda v: y0 + h * (hi - min(max(v, lo), hi)) / (hi - lo)
    for v in (1.0, 1.2, 1.4, 1.6, 1.8):
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        out.append(text(x0 - 8, sy(v) + 4, f"{v:.1f}", 11, INK2, "end"))
    for s in range(0, max(steps) + 1, 5000):
        out.append(text(sx(s), y0 + h + 18, f"{s:,}", 11, INK2, "middle"))
    out.append(text(x0 + w / 2, y0 + h + 36, "training step", 12, INK2, "middle"))
    out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{sy(best_before):.1f}" y2="{sy(best_before):.1f}" '
               f'stroke="{ORANGE}" stroke-dasharray="5 4" stroke-width="1.5"/>')
    out.append(text(x0 + w - 4, sy(best_before) - 6, f"best model before: {best_before:.2f}", 11, ORANGE, "end"))
    points = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in zip(steps, vals) if s > 0)
    out.append(f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="2"/>')
    out.append(text(sx(steps[-1]), sy(vals[-1]) + 18, f"{vals[-1]:.2f}", 12, BLUE, "end", "bold"))
    return out


def bars_panel(results: dict, new: str, x0: float, y0: float, w: float, h: float) -> list[str]:
    names = [n for n in NAMES if n in results[new]]
    out = [text(x0, y0 - 14, "Each test text: best model before vs the books model", 14, weight="bold")]
    row = h / len(names)
    hi = 2.0
    for i, name in enumerate(names):
        old = min((r[name]["loss_per_char"], path) for path, r in results.items() if path != new)
        mine = results[new][name]["loss_per_char"]
        y = y0 + i * row
        out.append(text(x0, y + 14, NAMES[name], 12))
        for j, (value, color, label) in enumerate(((old[0], ORANGE, Path(old[1]).stem), (mine, BLUE, "books"))):
            by = y + 20 + j * 13
            bw = (w - 150) * value / hi
            out.append(f'<rect x="{x0}" y="{by}" width="{bw:.1f}" height="10" fill="{color}"/>')
            out.append(text(x0 + bw + 6, by + 9, f"{value:.2f}  {label}", 11, INK2))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--history", required=True, help="the .json train.py writes next to the checkpoint")
    p.add_argument("--results", required=True, help="eval_heldout.py --json output")
    p.add_argument("--new", required=True, help="which entry of --results is the books model")
    p.add_argument("--out", default=str(ROOT / "docs" / "images" / "books_results.svg"))
    args = p.parse_args()
    history = json.loads(Path(args.history).read_text())
    results = json.loads(Path(args.results).read_text())
    best_before = min(r["pg19-validation"]["loss_per_char"] for path, r in results.items() if path != args.new)
    parts = curve_panel(history, 60, 50, 360, 240, best_before) + bars_panel(results, args.new, 500, 50, 380, 280)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="900" height="350" viewBox="0 0 900 350" '
           'font-family="Helvetica, Arial, sans-serif">\n<rect width="900" height="350" fill="white"/>\n'
           + "\n".join(parts) + "\n</svg>\n")
    Path(args.out).write_text(svg)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
