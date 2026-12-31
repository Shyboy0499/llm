"""
Make docs/handbook.pdf: the quick start, the training guide, the texts, the
ready-trained models, the flight plan, lesson 9 (the modern assistant) and
lesson 10 (the chat window and teaching it), in one file you can read offline
or print.

    python scripts/make_handbook.py

You only need this if you change one of those .md files. It needs two things
the lessons don't: `pip install markdown`, and Playwright with Chromium
(`pip install playwright && playwright install chromium`, or the Node version).
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
GITHUB = "https://github.com/Shyboy0499/llm/blob/main/"
OUT = ROOT / "docs" / "handbook.pdf"

# (file, anchor, title in the contents)
CHAPTERS = [
    ("docs/QUICKSTART.md", "quickstart", "Quick start: before you board, Wi-Fi, talking to the AI, cheat sheet"),
    ("docs/TRAINING.md", "training", "Training, step by step"),
    ("data/README.md", "texts", "Texts to train on, with the commands and what we got"),
    ("trained/README.md", "trained", "Ready-trained models"),
    ("docs/FLIGHT.md", "flight", "A 10-hour flight"),
    ("docs/lessons/09-modern-chat.md", "lesson9", "Lesson 9: a modern chat model (Qwen2.5), in our code"),
    ("docs/lessons/10-your-chatbot.md", "lesson10", "Lesson 10: your own chatbot: the chat window, teaching Qwen, more data"),
]
BY_FILE = {f: anchor for f, anchor, _ in CHAPTERS}

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
html { font-family: Inter, 'DejaVu Sans', sans-serif, 'Noto Color Emoji'; font-size: 10.5pt;
       line-height: 1.5; color: #1d1d1f; }
h1, h2, h3, h4 { line-height: 1.25; break-after: avoid; }
h1 { font-size: 22pt; margin: 0 0 10pt; padding-bottom: 6pt; border-bottom: 2px solid #c96442; }
h2 { font-size: 15pt; margin: 20pt 0 6pt; color: #8a3d22; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; }
h4 { font-size: 10.5pt; margin: 10pt 0 4pt; }
section.chapter { break-before: page; }
p, li { orphans: 3; widows: 3; }
a { color: #8a3d22; text-decoration: none; }
code { font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace, 'Noto Color Emoji'; font-size: 0.88em;
       background: #f3efe9; padding: 0.5pt 3pt; border-radius: 3pt; }
pre { background: #1f2329; color: #e9e6df; padding: 8pt 10pt; border-radius: 5pt;
      white-space: pre-wrap; word-break: break-word; font-size: 8.6pt; line-height: 1.4; break-inside: avoid; }
pre code { background: none; padding: 0; color: inherit; font-size: 1em; }
table { border-collapse: collapse; margin: 8pt 0; width: 100%; font-size: 9.2pt; }
th, td { border: 1px solid #d9d3ca; padding: 3pt 6pt; vertical-align: top; text-align: left; }
th { background: #f3efe9; }
tr { break-inside: avoid; }
img { max-width: 100%; max-height: 100mm; display: block; margin: 8pt auto; break-inside: avoid; }
img[src*="terminal_qwen_compare"] { max-height: 232mm; }  /* tall: give it a page so it stays readable */
blockquote { border-left: 3pt solid #c96442; margin: 8pt 0; padding: 2pt 10pt; color: #444; }
hr { border: none; border-top: 1px solid #d9d3ca; margin: 14pt 0; }
.cover { height: 250mm; display: flex; flex-direction: column; justify-content: center; }
.cover h1 { font-size: 30pt; border: none; }
.cover .sub { font-size: 13pt; color: #555; margin-bottom: 26pt; }
.cover ol { font-size: 12pt; line-height: 2; }
.cover .note { margin-top: 30pt; color: #666; font-size: 9.5pt; }
"""


def slug(text: str, sep: str) -> str:
    """The anchor GitHub gives a heading, so links like #turning-the-knobs keep working."""
    text = re.sub(r"<[^>]+>", "", html.unescape(text)).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", sep)


def chapter_html(path: str, anchor: str) -> str:
    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "toc"],
                           extension_configs={"toc": {"slugify": slug}})
    body = md.convert((ROOT / path).read_text(encoding="utf-8"))
    folder = (ROOT / path).parent
    body = re.sub(r'id="([^"]+)"', lambda m: f'id="{anchor}-{m.group(1)}"', body)
    body = re.sub(r"<h1([^>]*)>", rf'<h1 id="{anchor}"\1>', body, count=1)

    def fix_link(m):
        target = m.group(1)
        if target.startswith(("http://", "https://", "mailto:")):
            return m.group(0)
        if target.startswith("#"):
            return f'href="#{anchor}-{target[1:]}"'
        file, _, frag = target.partition("#")
        rel = (folder / file).resolve().relative_to(ROOT).as_posix() if file else path
        if rel in BY_FILE:                       # another chapter of this handbook
            return f'href="#{BY_FILE[rel]}-{frag}"' if frag else f'href="#{BY_FILE[rel]}"'
        if rel.rstrip("/") == "trained":
            return 'href="#trained"'
        return f'href="{GITHUB}{rel}"'           # anything else: the file on GitHub

    def fix_img(m):
        return f'src="{(folder / m.group(1)).resolve().as_uri()}"'

    body = re.sub(r'href="([^"]+)"', fix_link, body)
    body = re.sub(r'src="([^":]+)"', fix_img, body)
    return f'<section class="chapter">\n{body}\n</section>'


def cover() -> str:
    items = "\n".join(f'<li><a href="#{a}">{html.escape(t)}</a></li>' for _, a, t in CHAPTERS)
    return f"""<div class="cover">
<h1>Transformers on a plane</h1>
<div class="sub">Train and talk to your own AI, offline, in the terminal.<br>The handbook.</div>
<ol>{items}</ol>
<div class="note">Made {date.today():%d %B %Y} from the .md files in the repo
(github.com/Shyboy0499/llm). Every command and result in it was run on a laptop CPU.</div>
</div>"""


def print_pdf(page: Path, out: Path) -> None:
    footer = ('<div style="font-size:8pt;color:#888;width:100%;text-align:center;">'
              '<span class="pageNumber"></span> / <span class="totalPages"></span></div>')
    options = dict(path=str(out), format="A4", print_background=True, display_header_footer=True,
                   header_template="<span></span>", footer_template=footer)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sync_playwright = None
    if sync_playwright:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            tab = browser.new_page()
            tab.goto(page.as_uri(), wait_until="networkidle")
            tab.pdf(**options)
            browser.close()
        return
    if not shutil.which("node"):
        sys.exit("Needs Playwright: pip install playwright && playwright install chromium")
    js_options = {"path": str(out), "format": "A4", "printBackground": True, "displayHeaderFooter": True,
                  "headerTemplate": "<span></span>", "footerTemplate": footer}
    script = f"""const {{ chromium }} = require('playwright');
(async () => {{
  const browser = await chromium.launch();
  const tab = await browser.newPage();
  await tab.goto({json.dumps(page.as_uri())}, {{ waitUntil: 'networkidle' }});
  await tab.pdf({json.dumps(js_options)});
  await browser.close();
}})();"""
    subprocess.run(["node", "-e", script], check=True)


def main():
    parts = [cover()] + [chapter_html(f, a) for f, a, _ in CHAPTERS]
    page_html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
                 f"<title>Transformers on a plane</title><style>{CSS}</style></head>"
                 f"<body>{''.join(parts)}</body></html>")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "handbook.html"
        page.write_text(page_html, encoding="utf-8")
        if "--html" in sys.argv:
            shutil.copy(page, OUT.with_suffix(".html"))
        print_pdf(page, OUT)
    print(f"wrote {OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
