"""
THE BENCHMARK: score every model on the same held-out text, the same way, so
any two runs can be compared fairly.

    python scripts/benchmark.py --all                    # every model in trained/ and checkpoints/ (about 15 min)
    python scripts/benchmark.py checkpoints/books.pt     # score one new model and add it to the table
    python scripts/benchmark.py checkpoints/a.pt checkpoints/b.pt --jobs 2
    python scripts/benchmark.py --all --quick            # first 20,000 characters of each text (a smoke test)
    python scripts/benchmark.py --table                  # just rewrite docs/BENCHMARK.md from the saved results

Results are kept in docs/benchmark/results.json; each run adds or replaces the
rows of the models it scored and rewrites docs/BENCHMARK.md (the table) and
docs/benchmark/samples.md (what every model writes after the same prompts)
and docs/images/benchmark.svg (a bar chart of the pg19 column).

THE TEST TEXTS (none of the models trained on them; --check-leaks proves it
for every training text that is on this computer):
    shakespeare, wells, frankenstein, verne, jekyll
                the last 10% of each book in data/, the part train.py always
                holds back (tinygpt.data.split_text)
    pg19        the middle 40,000 characters of each of PG-19's 50 validation
                books (data/downloads/books-eval.txt, made by
                scripts/download_books.py, or by --fetch here)
    stories     the first 200,000 characters of data/stories.txt, which comes
                from TinyStories' validation file (the story model learned from
                its training file)

THE SCORE: bits per character. A character model and a BPE model cut the same
text into different numbers of tokens, so loss per token can't be compared
across them. The total loss over a text divided by its characters can. Bits
rather than nats (the "loss" train.py prints) because bits mean something on
their own: 1.0 bits per character means the model is, on average, as unsure as
a coin toss about each next character. Loss per character = bits x 0.693.

    - Every token of the text is predicted exactly once, with as much context
      as the model can hold: windows of its own context length, moved half a
      window at a time, and only the tokens new to each window counted.
    - A character the model's alphabet doesn't have (Shakespeare's model never
      saw a digit) can't be predicted at all. It is taken out of what the model
      reads and charged log2(96) = 6.58 bits, a blind guess among the 96
      characters of plain text. The table marks these scores and the JSON
      keeps how many characters were missing.
    - Loss per token, in the model's own tokens, is kept in the JSON too: it
      is only comparable between models with the same tokenizer.

The adding machines are scored on sums instead: 400 sums none of them trained
on (seed 2026), right or wrong, as scripts/addition_quiz.py asks them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tinygpt import load_checkpoint  # noqa: E402
from tinygpt.data import split_text  # noqa: E402

RESULTS = ROOT / "docs" / "benchmark" / "results.json"
TABLE = ROOT / "docs" / "BENCHMARK.md"
SAMPLES = ROOT / "docs" / "benchmark" / "samples.md"
CHART = ROOT / "docs" / "images" / "benchmark.svg"

BOOKS = ["shakespeare", "wells", "frankenstein", "verne", "jekyll"]
PG19_EVAL = ROOT / "data" / "downloads" / "books-eval.txt"
STORIES_CHARS = 200_000
SUITES = BOOKS + ["pg19", "stories"]

PLAIN_CHARS = 96                         # printable ASCII and the line break
UNKNOWN_BITS = math.log2(PLAIN_CHARS)    # the charge for a character the model can't write

PROMPTS = ["Once upon a time, there was a little",
           "The night was cold, and the captain",
           "I had never seen such a"]
SAMPLE_CHARS = 200
SAMPLE_SEED = 1234
SAMPLE_TEMPERATURE = 0.8

# What the leak table can't show by itself.
LEAK_NOTES = [
    "The only passages found are lines of dashes (`----...`): `data/python.txt` has comment",
    "rulers and some old books have them too. No sentence of any test text is in any training text checked here.",
    "",
    "Two training texts are too big to keep in git, so they were checked when they were made:",
    "",
    "- `data/downloads/books-big.txt` (the PG-19 books model): `scripts/download_books.py` leaves",
    "  out every book by the five authors in `data/`, and any book with a 64-character passage",
    "  of the held-out book ends or of the pg19 test text, when it builds the file.",
    "- `data/downloads/stories-big.txt` (the story model) comes from TinyStories' training file,",
    "  and the stories test text from its validation file. TinyStories was not de-duplicated",
    "  between the two, so some near-identical simple stories may be in both; the story",
    "  model's stories score may be a little better than it would be on truly new stories.",
    "",
    "GPT-2 (`gpt2-chat`, if it is in the table) learned from 8 million web pages (WebText) before",
    "it was fine-tuned here; nobody can check those, and old books and Shakespeare are on the web.",
    "It is in the table as a yardstick: a real model, 124 million numbers, trained by OpenAI.",
]

SUMS = 400
SUMS_SEED = 2026


# ---- the test texts ------------------------------------------------------

def stories_text(text: str, limit: int = STORIES_CHARS) -> str:
    """The first `limit` characters of the stories, cut at the end of a story."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n\n", 0, limit)
    return text[: cut if cut > 0 else limit]


def load_suites(limit: int | None = None, fetch: bool = False) -> dict[str, str]:
    """{name: text} for every test text that is here. pg19 needs books-eval.txt."""
    texts = {name: split_text((ROOT / "data" / f"{name}.txt").read_text(encoding="utf-8"))[1] for name in BOOKS}
    if not PG19_EVAL.exists() and fetch:
        make_pg19_eval()
    if PG19_EVAL.exists():
        texts["pg19"] = PG19_EVAL.read_text(encoding="utf-8")
    texts["stories"] = stories_text((ROOT / "data" / "stories.txt").read_text(encoding="utf-8"))
    if limit:
        texts = {name: text[:limit] for name, text in texts.items()}
    return texts


def make_pg19_eval() -> None:
    """Make data/downloads/books-eval.txt exactly as scripts/download_books.py
    does, without downloading its 600 training books (about 20 MB)."""
    import download_books as books
    books.FOLDER.joinpath("validation").mkdir(parents=True, exist_ok=True)
    parts = []
    for book_id in books.list_split("validation"):
        path = books.FOLDER / "validation" / f"{book_id}.txt"
        books.fetch(books.URL + f"validation/{book_id}.txt", path)
        text = books.clean(path.read_text(encoding="utf-8", errors="replace"))
        middle = len(text) // 2
        parts.append(text[middle - books.EVAL_SLICE // 2: middle + books.EVAL_SLICE // 2])
    PG19_EVAL.write_text("\n\n\n".join(parts) + "\n", encoding="utf-8")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


# ---- the score -------------------------------------------------------------

def windows(n_targets: int, context: int, stride: int) -> list[tuple[int, int]]:
    """
    How to read a text of n_targets + 1 tokens with a model that sees `context`
    tokens at once. Returns (start, first_new) pairs: the window holds tokens
    start .. start + context - 1 and predicts targets start + 1 .. start + context;
    only targets numbered first_new or later are counted (the earlier ones
    were counted by the window before, with less context).

    Every target 1 .. n_targets is counted exactly once, and every one but the
    first `context` has at least context - stride tokens before it.
    """
    if n_targets <= 0:
        return []
    width = min(context, n_targets)
    starts = list(range(0, n_targets - width + 1, stride))
    if starts[-1] != n_targets - width:
        starts.append(n_targets - width)              # one last window, flush with the end
    out, done = [], 0
    for s in starts:
        out.append((s, done + 1))
        done = s + width
    return out


@torch.no_grad()
def token_losses(model, ids: torch.Tensor, stride: int | None = None, batch_size: int = 32) -> torch.Tensor:
    """The loss (in nats) of every token after the first, each predicted once."""
    n_targets = len(ids) - 1
    context = model.cfg.block_size
    stride = stride or max(1, context // 2)
    plan = windows(n_targets, context, stride)
    width = min(context, n_targets)
    # Keep the scores of one batch under about 512 MB: GPT-2's 50,257 tokens x
    # 1,024 positions x 32 windows would be 6.6 GB.
    batch_size = max(1, min(batch_size, (1 << 27) // max(1, width * model.cfg.vocab_size)))
    out = torch.empty(max(0, n_targets))
    for b in range(0, len(plan), batch_size):
        group = plan[b: b + batch_size]
        x = torch.stack([ids[s: s + width] for s, _ in group])
        y = torch.stack([ids[s + 1: s + 1 + width] for s, _ in group])
        logits = model(x)[0].float()
        losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                 reduction="none").view(len(group), width)
        for row, (s, first_new) in enumerate(group):
            keep = first_new - (s + 1)                 # how many targets of this window were counted already
            out[first_new - 1: s + width] = losses[row, keep:]
    return out


def score_text(model, tokenizer, text: str, stride: int | None = None) -> dict:
    """Bits per character (and the rest) of one model on one text."""
    missing = set(tokenizer.unknown_chars(text))
    unknown = sum(c in missing for c in text) if missing else 0
    readable = "".join(c for c in text if c not in missing) if missing else text
    ids = torch.tensor(tokenizer.encode(readable), dtype=torch.long)
    losses = token_losses(model, ids, stride)
    # The first token has nothing before it, so it is never predicted: leave its characters out.
    chars = len(readable) - len(tokenizer.decode(ids[:1].tolist())) + unknown
    bits = losses.sum().item() / math.log(2) + unknown * UNKNOWN_BITS
    return {
        "bits_per_char": round(bits / max(1, chars), 4),
        "loss_per_token": round(losses.mean().item(), 4) if len(losses) else None,
        "chars_per_token": round(len(readable) / max(1, len(ids)), 3),
        "unknown_chars": unknown,
        "chars": chars,
    }


# ---- leaks -----------------------------------------------------------------

def training_text(ckpt: dict) -> tuple[str | None, str]:
    """(the text the model trained on, if it's here, and its name)."""
    history = ckpt.get("history") or {}
    name = history.get("data")
    if not name or not (ROOT / name).exists():
        return None, name or "unknown"
    text = (ROOT / name).read_text(encoding="utf-8")
    # train.py trains on the first 90% unless --val-data gave it a separate test text
    return (text if history.get("val_data") else split_text(text)[0]), name


def leak_report(train: str, suites: dict[str, str]) -> dict[str, int]:
    """For each test text, how many of the training text's 64-character
    passages (sampled every 16 characters) also appear in it."""
    import download_books as books
    found = {}
    for name, text in suites.items():
        found[name] = books.find_leaks(train, books.fingerprints(text))
    return found


# ---- samples and sums ------------------------------------------------------

@torch.no_grad()
def write_sample(model, tokenizer, prompt: str, chars: int = SAMPLE_CHARS) -> str:
    torch.manual_seed(SAMPLE_SEED)
    ids = tokenizer.encode(prompt, skip_unknown=True)
    if not ids:
        return ""
    out, text = list(ids), ""
    for t in model.generate(torch.tensor([ids]), max_new_tokens=chars, temperature=SAMPLE_TEMPERATURE, top_k=None):
        out.append(t)
        text = tokenizer.decode(out[len(ids):])
        if len(text) >= chars:
            break
    return text[:chars]


def is_adding_machine(ckpt: dict) -> bool:
    return Path((ckpt.get("history") or {}).get("data") or "").name.startswith("addition")


def sums_score(model, tokenizer, ckpt: dict, n: int = SUMS) -> dict:
    """Right answers on n sums none of the training sums ask (seed 2026)."""
    import random

    import addition_quiz as quiz
    data = ROOT / ckpt["history"]["data"]
    train_lines = split_text(data.read_text(encoding="utf-8"))[0].splitlines()
    fmt = quiz.sum_format(train_lines)
    seen = {line.split("=")[0] for line in train_lines}
    rng = random.Random(SUMS_SEED)
    right = carry_right = carries = 0
    asked = 0
    while asked < n:
        a, b = rng.randrange(1000), rng.randrange(1000)
        if fmt.question(a, b)[:-1] in seen:
            continue
        asked += 1
        ok = fmt.read(quiz.answer(model, tokenizer, fmt.question(a, b))) == str(a + b)
        right += ok
        if quiz.needs_carry(a, b):
            carries += 1
            carry_right += ok
    return {"right": right, "of": n, "carry_right": carry_right, "carries": carries}


# ---- one model ---------------------------------------------------------------

def describe(path: Path, model, tokenizer, ckpt: dict) -> dict:
    cfg = model.cfg
    history = ckpt.get("history") or {}
    return {
        "file_hash": file_hash(path),
        "params": model.num_params(),
        "layers": cfg.n_layer, "width": cfg.n_embd, "context": cfg.block_size,
        "arch": "modern" if cfg.pos == "rope" else "gpt2",
        "tokenizer": f"{tokenizer.kind} {tokenizer.vocab_size}",
        "trained_on": history.get("data", "unknown"),
        "steps": ckpt.get("step"),
    }


def score_model(job: tuple) -> tuple[str, dict]:
    path, limit, check_leaks, threads = job
    torch.set_num_threads(threads)
    started = time.time()
    model, tokenizer, ckpt = load_checkpoint(path, "cpu")
    model.eval()
    row = describe(Path(path), model, tokenizer, ckpt)
    if is_adding_machine(ckpt):
        row["sums"] = sums_score(model, tokenizer, ckpt, SUMS if not limit else 40)
    else:
        suites = load_suites(limit)
        row["scores"] = {name: score_text(model, tokenizer, text) for name, text in suites.items()}
        row["suite_hashes"] = {name: text_hash(text) for name, text in suites.items()}
        row["samples"] = {prompt: write_sample(model, tokenizer, prompt) for prompt in PROMPTS}
        if check_leaks:
            train, name = training_text(ckpt)
            row["leaks"] = (leak_report(train, suites) if train is not None else
                            "not checked: its training text isn't recorded" if name == "unknown" else
                            f"not checked: {name} isn't here")
    row["quick"] = bool(limit)
    row["seconds"] = round(time.time() - started)
    return relative(path), row


def relative(path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def default_models() -> list[Path]:
    return sorted((ROOT / "trained").glob("*.pt")) + sorted((ROOT / "checkpoints").glob("shakespeare*.pt"))


# ---- the table -------------------------------------------------------------

def mean_score(row: dict) -> float | None:
    scores = row.get("scores") or {}
    if any(name not in scores for name in SUITES):
        return None
    return sum(scores[name]["bits_per_char"] for name in SUITES) / len(SUITES)


def fmt_params(n: int) -> str:
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def render_table(results: dict) -> str:
    models = results["models"]
    text_rows = {p: r for p, r in models.items() if "scores" in r}
    sum_rows = {p: r for p, r in models.items() if "sums" in r}
    hashes = results.get("suites", {})

    def cell(row, name):
        s = (row.get("scores") or {}).get(name)
        if s is None:
            return "-"
        mark = "*" if s["unknown_chars"] else ""
        stale = "?" if row.get("suite_hashes", {}).get(name) != hashes.get(name, {}).get("hash") else ""
        return f"{s['bits_per_char']:.3f}{mark}{stale}"

    order = sorted(text_rows, key=lambda p: (mean_score(text_rows[p]) is None, mean_score(text_rows[p]) or 0))
    best = {name: min((r["scores"][name]["bits_per_char"] for r in text_rows.values() if name in r["scores"]),
                      default=None) for name in SUITES}
    lines = [
        "# The benchmark: every model, the same held-out text",
        "",
        "Made by `python scripts/benchmark.py --all`. Add a new model with",
        "`python scripts/benchmark.py checkpoints/yours.pt`: it is scored the same way",
        "and this page is rewritten with it in. How the scores are made, and why, is at",
        "the top of [`scripts/benchmark.py`](../scripts/benchmark.py).",
        "",
        "## Writing English: bits per character, lower is better",
        "",
        "Each column is a text none of the models trained on (checked: see",
        "[Leaks](#leaks)). 1.0 bit per character is as unsure as a coin toss about",
        "each next character; 6.58 is a blind guess among all 96 plain-text characters.",
        "To turn a score into the \"loss per character\" train.py prints, multiply by 0.693.",
        "",
        "![Every model's score on 50 old books none of them read](images/benchmark.svg)",
        "",
        "| model | size | steps | context | tokenizer | " + " | ".join(SUITES) + " | mean |",
        "| --- | --- | ---: | --- | --- | " + " | ".join("---:" for _ in SUITES) + " | ---: |",
    ]
    for p in order:
        r = text_rows[p]
        cells = []
        for name in SUITES:
            c = cell(r, name)
            s = r["scores"].get(name)
            cells.append(f"**{c}**" if s and best[name] is not None and s["bits_per_char"] == best[name] else c)
        m = mean_score(r)
        steps = f"{r['steps']:,}" if r.get("steps") else "-"
        lines.append(f"| `{p}` | {fmt_params(r['params'])} | {steps} | {r['context']} | {r['tokenizer']} | "
                     + " | ".join(cells) + f" | {f'{m:.3f}' if m is not None else '-'} |")
    lines += [
        "",
        "**Bold**: the best score on that text. `*`: the model's alphabet lacks some",
        "characters of that text; each one was charged 6.58 bits (the JSON says how many).",
        "`?`: scored on a different version of that text than the one here now: score it again.",
        "`mean`: the plain average of the seven columns, a rough \"general English\" score.",
        "A model's own book is one of the five book columns, so a book model looks best there.",
        "",
    ]
    lines += [f"- `{p}`: {r['note']}" for p, r in sorted(models.items()) if r.get("note")]
    if any(r.get("note") for r in models.values()):
        lines.append("")
    quick = [p for p, r in models.items() if r.get("quick")]
    if quick:
        lines += ["Scored with `--quick` (first 20,000 characters only, not comparable): "
                  + ", ".join(f"`{p}`" for p in quick), ""]

    if sum_rows:
        lines += ["## Adding: sums right, out of " + str(SUMS), "",
                  "The same 400 sums for every model, none of them in its training text (seed 2026).",
                  "", "| model | right | of the sums that need carrying |", "| --- | ---: | ---: |"]
        for p in sorted(sum_rows, key=lambda p: -sum_rows[p]["sums"]["right"]):
            s = sum_rows[p]["sums"]
            lines.append(f"| `{p}` | {s['right']} of {s['of']} | {s['carry_right']} of {s['carries']} |")
        lines.append("")

    lines += ["## Per token, within one tokenizer", "",
              "Loss per token only compares models that cut text the same way. On the old books (pg19):", "",
              "| model | tokenizer | characters per token | loss per token |", "| --- | --- | ---: | ---: |"]
    for p in order:
        s = text_rows[p]["scores"].get("pg19")
        if s:
            lines.append(f"| `{p}` | {text_rows[p]['tokenizer']} | {s['chars_per_token']} | {s['loss_per_token']} |")

    lines += ["", "## Leaks", "",
              "For every model whose training text is in this repo, every 64-character passage of",
              "that text (sampled every 16 characters) was looked for in each test text, ignoring case",
              "and line breaks (`--check-leaks`). The number is how many passages were found.", ""]
    leak_rows = [(p, r["leaks"]) for p, r in text_rows.items() if "leaks" in r]
    checked = [(p, l) for p, l in leak_rows if isinstance(l, dict)]
    if checked:
        lines += ["| model | trained on | " + " | ".join(SUITES) + " |",
                  "| --- | --- | " + " | ".join("---:" for _ in SUITES) + " |"]
        for p, l in sorted(checked):
            lines.append(f"| `{p}` | `{text_rows[p]['trained_on']}` | " + " | ".join(str(l.get(n, "-")) for n in SUITES) + " |")
    for p, l in sorted(leak_rows):
        if not isinstance(l, dict):
            lines.append(f"- `{p}`: {l}.")
    lines += ["", *LEAK_NOTES, "",
              f"Side-by-side samples: [benchmark/samples.md](benchmark/samples.md). "
              f"All scores in [benchmark/results.json](benchmark/results.json).", ""]
    return "\n".join(lines)


def render_samples(results: dict) -> str:
    rows = {p: r for p, r in results["models"].items() if "samples" in r}
    order = sorted(rows, key=lambda p: mean_score(rows[p]) if mean_score(rows[p]) is not None else 99)
    lines = ["# What every model writes after the same prompts", "",
             f"Each model continued each prompt for {SAMPLE_CHARS} characters, temperature "
             f"{SAMPLE_TEMPERATURE}, random seed {SAMPLE_SEED}, best-scoring model first. "
             "A character model drops any character of the prompt its alphabet lacks.", ""]
    for prompt in PROMPTS:
        lines += [f"## \"{prompt}\"", ""]
        for p in order:
            text = rows[p]["samples"].get(prompt, "")
            quoted = "\n".join("> " + (line or " ") for line in (prompt + text).splitlines())
            lines += [f"**`{p}`**", "", quoted, ""]
    return "\n".join(lines)


def render_chart(results: dict, suite: str = "pg19") -> str:
    """A bar chart (SVG, no libraries needed) of every model's score on one test text."""
    rows = sorted(((p, r["scores"][suite]["bits_per_char"]) for p, r in results["models"].items()
                   if suite in (r.get("scores") or {})), key=lambda pr: pr[1])
    bar_h, gap, left, width = 18, 6, 300, 380
    top = 46
    height = top + len(rows) * (bar_h + gap) + 30
    scale = width / max([b for _, b in rows] + [1.0])
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{left + width + 70}" height="{height}" '
             f'font-family="system-ui, sans-serif" font-size="13">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="12" y="22" font-size="15" font-weight="600">Bits per character on {suite} '
             f'(held-out text; lower is better)</text>']
    for i, (path, bits) in enumerate(rows):
        y = top + i * (bar_h + gap)
        colour = "#2f6fdf" if i == 0 else "#8aa9e6"
        parts.append(f'<text x="{left - 8}" y="{y + 13}" text-anchor="end">{path}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bits * scale:.1f}" height="{bar_h}" fill="{colour}"/>')
        parts.append(f'<text x="{left + bits * scale + 6:.1f}" y="{y + 13}">{bits:.3f}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def load_results() -> dict:
    if RESULTS.exists():
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    return {"models": {}}


def save(results: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    results["models"] = dict(sorted(results["models"].items()))
    RESULTS.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    TABLE.write_text(render_table(results), encoding="utf-8")
    SAMPLES.write_text(render_samples(results), encoding="utf-8")
    CHART.write_text(render_chart(results), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt", nargs="*", help="models to score (added to the saved results)")
    p.add_argument("--all", action="store_true", help="every model in trained/ and the shipped checkpoints/shakespeare*.pt")
    p.add_argument("--quick", action="store_true", help="first 20,000 characters of each text (a smoke test)")
    p.add_argument("--fetch", action="store_true", help="download PG-19's 50 validation books if books-eval.txt is missing")
    p.add_argument("--check-leaks", action="store_true", help="look for each test text inside each model's training text")
    p.add_argument("--jobs", type=int, default=max(1, min(4, (multiprocessing.cpu_count() or 1))),
                   help="models scored at the same time (each gets cpu_count / jobs threads)")
    p.add_argument("--table", action="store_true", help="only rewrite the table from the saved results")
    p.add_argument("--note", help="a line about the models scored, shown under the table (e.g. which run it is)")
    args = p.parse_args()

    results = load_results()
    if args.table:
        save(results)
        print(f"wrote {TABLE.relative_to(ROOT)}")
        return
    paths = [Path(c) for c in args.ckpt] + (default_models() if args.all else [])
    if not paths:
        p.error("name a model, or --all")
    limit = 20_000 if args.quick else None
    suites = load_suites(limit, fetch=args.fetch)
    if "pg19" not in suites:
        print("note: data/downloads/books-eval.txt isn't here, so the pg19 column is skipped "
              "(make it with --fetch, or python scripts/download_books.py)")
    if not limit:
        results["suites"] = {name: {"hash": text_hash(text), "chars": len(text)} for name, text in suites.items()}
    results["unknown_char_bits"] = round(UNKNOWN_BITS, 4)
    results["machine"] = f"{platform.machine()}, {multiprocessing.cpu_count()} CPUs, torch {torch.__version__}"

    jobs = max(1, min(args.jobs, len(paths)))
    threads = max(1, (multiprocessing.cpu_count() or 1) // jobs)
    work = [(str(path), limit, args.check_leaks, threads) for path in paths]
    print(f"scoring {len(work)} models, {jobs} at a time, on {', '.join(f'{n} ({len(t):,} chars)' for n, t in suites.items())}")
    done = 0
    with multiprocessing.get_context("spawn").Pool(jobs) if jobs > 1 else _Serial() as pool:
        for name, row in pool.imap_unordered(score_model, work):
            done += 1
            if args.note:
                row["note"] = args.note
            results["models"][name] = row
            summary = (f"{row['sums']['right']} of {row['sums']['of']} sums right" if "sums" in row else
                       "  ".join(f"{n} {s['bits_per_char']:.3f}" for n, s in row["scores"].items()))
            print(f"  [{done}/{len(work)}] {name:42} {summary}  ({row['seconds']} s)", flush=True)
            save(results)    # after every model, so a stopped run keeps what it finished
    print(f"wrote {TABLE.relative_to(ROOT)}, {SAMPLES.relative_to(ROOT)} and {RESULTS.relative_to(ROOT)}")


class _Serial:
    """Stands in for a process pool when one job at a time is asked for."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @staticmethod
    def imap_unordered(fn, items):
        return map(fn, items)


if __name__ == "__main__":
    main()
