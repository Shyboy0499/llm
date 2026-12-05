"""
Tiny helpers for drawing in the terminal: coloured heatmaps, bars and
sparklines, using only ANSI escape codes (no extra libraries, works offline).

Set NO_COLOR=1 to turn colours off, or FORCE_COLOR=1 to force them on.
"""

from __future__ import annotations

import os
import shutil
import sys

# Viridis colour map (dark purple -> blue -> green -> yellow), a standard
# choice for heatmaps because brightness rises steadily with the value.
_VIRIDIS = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)]
_SPARK = "▁▂▃▄▅▆▇█"
_EIGHTHS = " ▏▎▍▌▋▊▉█"
_SHADES = " ░▒▓█"

# A Windows terminal whose output goes to a file or a pipe may not be able to
# encode the bars and boxes above: print "?" for them rather than crash.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass


def use_color(stream=sys.stdout) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


COLOR = use_color()


def width() -> int:
    return shutil.get_terminal_size((100, 30)).columns


def _rgb_to_256(r: int, g: int, b: int) -> int:
    """Nearest colour in the 6x6x6 cube most terminals support."""
    def q(v):
        return 0 if v < 48 else 1 if v < 115 else (v - 35) // 40
    return 16 + 36 * q(r) + 6 * q(g) + q(b)


def viridis(t: float) -> tuple[int, int, int]:
    t = min(max(t, 0.0), 1.0) * (len(_VIRIDIS) - 1)
    i = min(int(t), len(_VIRIDIS) - 2)
    f = t - i
    a, b = _VIRIDIS[i], _VIRIDIS[i + 1]
    return tuple(int(a[k] + (b[k] - a[k]) * f) for k in range(3))


def paint(text: str, rgb=None, bold=False, dim=False, bg=None) -> str:
    """Colour text: rgb is the letters' colour, bg the background's."""
    if not COLOR:
        return text
    codes = []
    if bold:
        codes.append("1")
    if dim:
        codes.append("2")
    if rgb is not None:
        codes.append(f"38;5;{_rgb_to_256(*rgb)}")
    if bg is not None:
        codes.append(f"48;5;{_rgb_to_256(*bg)}")
    return f"\033[{';'.join(codes)}m{text}\033[0m" if codes else text


def bold(text: str) -> str:
    return paint(text, bold=True)


def dim(text: str) -> str:
    return paint(text, dim=True)


def accent(text: str) -> str:
    return paint(text, rgb=(255, 175, 0), bold=True)


def cell(value: float) -> str:
    """One heatmap cell (2 characters wide) for a value in 0..1."""
    if COLOR:
        return paint("██", rgb=viridis(value))
    return _SHADES[min(int(value * len(_SHADES)), len(_SHADES) - 1)] * 2


def heat(text: str, value: float) -> str:
    """Text on a heatmap-coloured background (value in 0..1). Without colour,
    the text is replaced by shade blocks of the same width."""
    if not COLOR:
        return _SHADES[min(int(value * len(_SHADES)), len(_SHADES) - 1)] * len(text)
    bg = viridis(value)
    fg = (0, 0, 0) if (0.3 * bg[0] + 0.6 * bg[1] + 0.1 * bg[2]) > 110 else (255, 255, 255)
    return paint(text, rgb=fg, bg=bg)


# Backgrounds that alternate from token to token, to show where each one ends.
TOKEN_BACKGROUNDS = [(38, 70, 120), (110, 50, 95), (30, 100, 80), (120, 80, 30)]


def token_block(text: str, n: int) -> str:
    """The n-th token of a text, on its own background colour."""
    if not COLOR:
        return text
    return paint(text, rgb=(255, 255, 255), bg=TOKEN_BACKGROUNDS[n % len(TOKEN_BACKGROUNDS)])


def bar(fraction: float, length: int) -> str:
    """A horizontal bar with 1/8-character precision."""
    fraction = min(max(fraction, 0.0), 1.0)
    eighths = int(round(fraction * length * 8))
    full, part = divmod(eighths, 8)
    text = "█" * full + (_EIGHTHS[part] if part else "")
    return text.ljust(length)


def sparkline(values, length: int | None = None) -> str:
    values = list(values)
    if not values:
        return ""
    if length and len(values) > length:  # downsample to fit
        step = len(values) / length
        values = [values[int(i * step)] for i in range(length)]
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(_SPARK[int((v - lo) / span * (len(_SPARK) - 1))] for v in values)


def show_char(c: str) -> str:
    """Make invisible characters visible: newline -> ⏎, space -> ␣."""
    return {"\n": "⏎", " ": "␣", "\t": "⇥", "\r": "␍"}.get(c, c)


def show_text(s: str) -> str:
    """show_char for every character of a string: ' the' -> '␣the'."""
    return "".join(show_char(c) for c in s)


def rule(title: str = "") -> str:
    w = min(width(), 100)
    if not title:
        return dim("─" * w)
    return bold(title) + " " + dim("─" * max(0, w - len(title) - 1))
