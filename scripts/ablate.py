"""
THE ARCHITECTURE STUDY: which parts of a transformer actually make it better?

    python scripts/ablate.py --list                         # the variants and what each changes
    python scripts/ablate.py --jobs 4                       # run every variant, 2 seeds, 4 at a time
    python scripts/ablate.py --variants gpt2 modern --seeds 1 2 3
    python scripts/ablate.py --table                        # rewrite the results table from saved runs

An "ablation" changes one thing and keeps everything else equal. Here
"everything else" is strict, so the numbers mean something:

    - the same tokenizer (BPE, learned once and cached), the same training
      text and the same held-out text for every run
    - the same number of steps, batch size and learning-rate schedule
    - the same parameter count, within a few percent, unless the change is
      *about* parameters (tied embeddings, GQA, MoE); the table shows them
    - the same batches in the same order for every variant with the same
      seed (the data's random generator is separate from the model's), so
      two variants are compared on exactly the same text: a paired test
    - two or three seeds, because a 0.01 difference from one run is noise

Each run is scored on the whole held-out text (PG-19's validation books by
default), every token predicted once with up to a full window of context,
in bits per character, like scripts/benchmark.py. It also records training
speed, the KV cache size per token, generation speed with the cache, and
how often its writing repeats itself (a measure of the "goes weird while
chatting" problem: a model stuck in a loop repeats 4-word phrases).

Runs save themselves every 250 steps and continue where they stopped, so
the whole study can be killed and started again at any time.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tinygpt import GPT, BPETokenizer, GPTConfig  # noqa: E402
from tinygpt.data import encode_in_pieces, load_text  # noqa: E402

OUT = ROOT / "checkpoints" / "ablation"
DOC = ROOT / "docs" / "ARCHITECTURE_STUDY.md"
RESULTS = ROOT / "docs" / "architecture_study" / "results.json"
CHART = ROOT / "docs" / "images" / "architecture_study.svg"

# The shared size. 4 blocks, width 256, 8 heads of 32, context 256, BPE 4096:
# about 5.2M parameters, big enough to show differences, small enough that a
# CPU trains one (2,000 steps of 16 x 256 tokens) in under an hour on one thread.
BASE = dict(n_layer=4, n_head=8, n_embd=256, block_size=256, dropout=0.0)
GPT2 = dict(norm="layernorm", mlp="gelu", pos="learned", bias=True)
MODERN = dict(norm="rmsnorm", mlp="swiglu", pos="rope", bias=False)

# name: (what it tests, model settings, training settings)
VARIANTS = {
    # 1. GPT-2 (2019), then each modern part added alone, then all of them.
    "gpt2":         ("GPT-2's block: LayerNorm, GELU MLP, learned positions, biases", GPT2, {}),
    "gpt2+rmsnorm": ("GPT-2 with RMSNorm", {**GPT2, "norm": "rmsnorm"}, {}),
    "gpt2+swiglu":  ("GPT-2 with the SwiGLU MLP", {**GPT2, "mlp": "swiglu"}, {}),
    "gpt2+rope":    ("GPT-2 with RoPE positions", {**GPT2, "pos": "rope"}, {}),
    "modern":       ("all of them, no biases (Llama, Qwen, DeepSeek)", MODERN, {}),
    # 2. Newer ideas, each added to the modern block.
    "modern+qknorm": ("QK-norm: queries and keys normalised (OLMo 2, Qwen3)", {**MODERN, "qk_norm": True}, {}),
    "modern+tied":   ("one embedding matrix in and out (GPT-2, Gemma)", {**MODERN, "tie_embeddings": True}, {}),
    "modern+gqa2":   ("grouped-query attention: 8 query heads share 2 key/value heads",
                      {**MODERN, "n_kv_head": 2}, {}),
    "modern+mqa":    ("multi-query attention: all 8 heads share 1 key/value head", {**MODERN, "n_kv_head": 1}, {}),
    "modern+mla64":  ("multi-head latent attention, 64-number latent (DeepSeek-V2/V3)",
                      {**MODERN, "attn": "mla", "mla_latent": 64, "mla_rope_dim": 16}, {}),
    "modern+mla128": ("multi-head latent attention, 128-number latent",
                      {**MODERN, "attn": "mla", "mla_latent": 128, "mla_rope_dim": 16}, {}),
    "modern+moe4":   ("mixture of experts: 4 experts, 2 per token (same compute per token)",
                      {**MODERN, "moe_experts": 4, "moe_top_k": 2}, {}),
    "modern+jepa":   ("JEPA side loss: predict the meaning of the next 8 tokens (after LLM-JEPA)",
                      {**MODERN, "jepa_weight": 0.5, "jepa_span": 8}, {}),
    "modern+jepa-0.1": ("JEPA side loss, weaker (weight 0.1)", {**MODERN, "jepa_weight": 0.1, "jepa_span": 8}, {}),
    # 3. Shape at the same parameter count.
    "modern-deep":   ("8 blocks of width 192 (deeper, narrower)", {**MODERN, "n_layer": 8, "n_embd": 192, "n_head": 6}, {}),
    "modern-wide":   ("2 blocks of width 320 (shallower, wider)", {**MODERN, "n_layer": 2, "n_embd": 320, "n_head": 10}, {}),
    # 4. Training settings, not architecture, to see how big those effects are next to the rest.
    "modern+dropout": ("dropout 0.1 (the repo's default) instead of 0", {**MODERN, "dropout": 0.1}, {}),
    "modern-lr2x":   ("learning rate 2e-3 instead of 1e-3", MODERN, {"lr": 2e-3}),
    "modern-lr0.5x": ("learning rate 5e-4 instead of 1e-3", MODERN, {"lr": 5e-4}),
    # 5. The combination the first two seeds pointed to: QK-norm, which is
    # meant to make a higher learning rate safe, with that higher rate.
    "modern+qknorm-lr2x": ("QK-norm and learning rate 2e-3 together", {**MODERN, "qk_norm": True}, {"lr": 2e-3}),
}
DEFAULT_SEEDS = [1, 2]
PROMPTS = ["The old man looked", "It was a dark", "\"I do not know,\" said", "In the morning we"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/downloads/books-big.txt", help="training text")
    p.add_argument("--eval-data", default="data/downloads/books-eval.txt", help="held-out text")
    p.add_argument("--variants", nargs="*", help="which variants (default: all)")
    p.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--bpe-chars", type=int, default=20_000_000)
    p.add_argument("--eval-chars", type=int, default=0, help="score only the first N held-out characters (0 = all)")
    p.add_argument("--jobs", type=int, default=4, help="runs at the same time (each uses --threads)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default=str(OUT), help="folder for runs, caches and checkpoints")
    p.add_argument("--list", action="store_true", help="print the variants and stop")
    p.add_argument("--table", action="store_true", help="only rewrite the results table")
    p.add_argument("--speed", action="store_true",
                   help="re-time generation for every finished run, one at a time on a quiet machine")
    p.add_argument("--size", help="override the shared size, e.g. n_layer=2,n_embd=64 (for quick tests)")
    return p.parse_args(argv)


def base_size(args) -> dict:
    size = dict(BASE)
    for part in (args.size or "").split(","):
        if part:
            key, value = part.split("=")
            size[key] = type(BASE[key])(value)
    return size


# ---------------------------------------------------------------- data

def prepare(args):
    """Learn the tokenizer once and encode both texts once; every run reuses them."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / f"tokenizer-{args.vocab_size}.json"
    if tok_path.exists():
        tokenizer = BPETokenizer.from_dict(json.loads(tok_path.read_text()))
    else:
        text = load_text(args.data)[: args.bpe_chars]
        print(f"learning a {args.vocab_size}-token BPE vocabulary from {len(text):,} characters...", flush=True)
        tokenizer = BPETokenizer.train(text, args.vocab_size)
        tok_path.write_text(json.dumps(tokenizer.to_dict()))
    for name, path in (("train", args.data), ("eval", args.eval_data)):
        cache = out / f"{name}-{args.vocab_size}-{Path(path).stem}.pt"
        if not cache.exists():
            text = load_text(path)
            if name == "eval" and args.eval_chars:
                text = text[: args.eval_chars]
            print(f"encoding {path} ({len(text):,} characters)...", flush=True)
            torch.save({"ids": encode_in_pieces(text, tokenizer), "chars": len(text)}, cache)
    return tokenizer


def load_cached(args, name, path):
    return torch.load(Path(args.out) / f"{name}-{args.vocab_size}-{Path(path).stem}.pt")


def get_batch(data, block, batch, generator):
    starts = torch.randint(len(data) - block - 1, (batch,), generator=generator)
    x = torch.stack([data[s: s + block] for s in starts]).long()
    y = torch.stack([data[s + 1: s + 1 + block] for s in starts]).long()
    return x, y


# ---------------------------------------------------------------- one run

def build(variant: str, vocab_size: int, args) -> tuple[GPTConfig, dict]:
    _, model_kw, train_kw = VARIANTS[variant]
    cfg = GPTConfig(vocab_size=vocab_size, **{**base_size(args), **model_kw})
    train = {**dict(lr=args.lr, warmup=args.warmup, steps=args.steps, batch_size=args.batch_size), **train_kw}
    return cfg, train


def lr_at(step, train):
    """The same schedule as train.py: linear warm-up, cosine down to 10% of the peak."""
    if step < train["warmup"]:
        return train["lr"] * (step + 1) / train["warmup"]
    progress = (step - train["warmup"]) / max(1, train["steps"] - train["warmup"])
    return train["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


@torch.no_grad()
def score(model, ids: torch.Tensor, chars: int) -> dict:
    """Every token predicted once: windows of block_size, moved half a window at a
    time, counting only the tokens new to each window (benchmark.py's rule)."""
    model.eval()
    T = model.cfg.block_size
    total, count, done = 0.0, 0, 0       # done: targets ids[1:done+1] already predicted
    for start in range(0, len(ids) - 1, T // 2):
        end = min(start + T, len(ids) - 1)
        first_new = max(0, done - start)  # positions in this window whose target was counted before
        x = ids[start:end].long()[None]
        y = ids[start + 1:end + 1].long()[None]
        logits, _, _ = model(x)
        total += F.cross_entropy(logits[0, first_new:], y[0, first_new:], reduction="sum").item()
        count += y.size(1) - first_new
        done = end
        if end == len(ids) - 1:
            break
    return {"loss_per_token": total / count, "bits_per_char": total / chars / math.log(2), "tokens": count}


@torch.no_grad()
def generation_tests(model, tokenizer, seed: int) -> dict:
    """Speed with the KV cache, and how much the model's writing repeats itself."""
    model.eval()
    prompt = torch.tensor([tokenizer.encode(PROMPTS[0])])
    torch.manual_seed(seed)
    t0 = time.time()
    n = len(list(model.generate(prompt, 200, temperature=0.8)))
    speed = n / (time.time() - t0)
    samples, repeats = [], []
    for i, text in enumerate(PROMPTS):
        torch.manual_seed(seed * 100 + i)
        ids = list(model.generate(torch.tensor([tokenizer.encode(text)]), 160, temperature=0.8, top_k=50))
        sample = text + tokenizer.decode(ids)
        samples.append(sample)
        repeats.append(repeat_rate(sample))
    return {"gen_tokens_per_s": speed, "repeat_4gram": sum(repeats) / len(repeats), "samples": samples}


def repeat_rate(text: str) -> float:
    """Share of the text's 4-word phrases that already appeared earlier in it.
    Natural prose scores near 0; a model stuck in a loop scores near 1."""
    words = re.findall(r"[a-z']+", text.lower())
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    if not grams:
        return 0.0
    seen, again = set(), 0
    for g in grams:
        again += g in seen
        seen.add(g)
    return again / len(grams)


def run(job):
    variant, seed, args = job
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    result_path = out / "results" / f"{variant}-s{seed}.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    state_path = out / "runs" / f"{variant}-s{seed}.pt"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = BPETokenizer.from_dict(json.loads((out / f"tokenizer-{args.vocab_size}.json").read_text()))
    train_ids = load_cached(args, "train", args.data)["ids"]
    held = load_cached(args, "eval", args.eval_data)
    cfg, train = build(variant, tokenizer.vocab_size, args)

    torch.manual_seed(seed)                    # the model's dice: initial weights, dropout
    model = GPT(cfg)
    data_rng = torch.Generator().manual_seed(10_000 + seed)   # the data's dice: shared by all variants
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=train["lr"], betas=(0.9, 0.99))
    curve, step, seconds = [], 0, 0.0
    if state_path.exists():                    # carry on where a stopped run left off
        state = torch.load(state_path, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        data_rng.set_state(state["data_rng"])
        torch.set_rng_state(state["torch_rng"])
        curve, step, seconds = state["curve"], state["step"], state["seconds"]

    eval_rng = torch.Generator().manual_seed(7)
    probe = [get_batch(held["ids"], cfg.block_size, 16, eval_rng) for _ in range(4)]  # same quick check for all

    def quick_val():
        model.eval()
        with torch.no_grad():
            v = sum(model(x, y)[1].item() for x, y in probe) / len(probe)
        model.train()
        return v

    model.train()
    running, n_running = 0.0, 0
    while step < train["steps"]:
        t0 = time.time()
        for group in opt.param_groups:
            group["lr"] = lr_at(step, train)
        x, y = get_batch(train_ids, cfg.block_size, train["batch_size"], data_rng)
        _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        seconds += time.time() - t0
        running, n_running = running + loss.item(), n_running + 1
        step += 1
        if step % 250 == 0 or step == train["steps"]:
            curve.append({"step": step, "train": round(running / n_running, 4), "val": round(quick_val(), 4)})
            running, n_running = 0.0, 0
            print(f"  {variant:<16} seed {seed}  step {step:>5}  train {curve[-1]['train']:.3f}  "
                  f"val {curve[-1]['val']:.3f}  {seconds / step:.2f}s/step", flush=True)
        if step % 250 == 0 and step < train["steps"]:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "data_rng": data_rng.get_state(),
                        "torch_rng": torch.get_rng_state(), "curve": curve, "step": step, "seconds": seconds},
                       state_path)

    held_score = score(model, held["ids"], held["chars"])
    gen = generation_tests(model, tokenizer, seed)
    result = {
        "variant": variant, "seed": seed, "about": VARIANTS[variant][0],
        "config": cfg.to_dict(), "train": train,
        "params": model.num_params(), "active_params": model.active_params(),
        "kv_cache_per_token": cfg.kv_cache_numbers_per_token(),
        "seconds_per_step": seconds / train["steps"], "threads": args.threads,
        **held_score, **gen, "curve": curve,
        "torch": torch.__version__,
    }
    torch.save({"config": cfg.to_dict(), "tokenizer": tokenizer.to_dict(), "model": model.state_dict(),
                "history": {"curve": curve}, "step": step}, out / "runs" / f"{variant}-s{seed}-final.pt")
    state_path.unlink(missing_ok=True)
    result_path.write_text(json.dumps(result, indent=1))
    print(f"done {variant} seed {seed}: {held_score['bits_per_char']:.4f} bits/char", flush=True)
    return result


@torch.no_grad()
def time_generation(args):
    """Generation speed measured during the study shares the CPU with three other
    runs, so it is noisy. This times every finished model again, one at a time,
    on one thread: 240 new tokens with the KV cache, best of 3."""
    torch.set_num_threads(1)
    out = Path(args.out)
    for path in sorted((out / "results").glob("*.json")):
        result = json.loads(path.read_text())
        ckpt = torch.load(out / "runs" / f"{result['variant']}-s{result['seed']}-final.pt", weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"]), random_init=False)
        model.load_state_dict(ckpt["model"])
        model.eval()
        prompt = torch.zeros(1, 8, dtype=torch.long)
        best = 0.0
        for _ in range(3):
            t0 = time.time()
            n = len(list(model.generate(prompt, 240, temperature=0)))
            best = max(best, n / (time.time() - t0))
        result["gen_tokens_per_s_quiet"] = best
        path.write_text(json.dumps(result, indent=1))
        print(f"  {result['variant']:<18} seed {result['seed']}: {best:.0f} tokens/s", flush=True)


# ---------------------------------------------------------------- results

def collect(out: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for path in sorted((out / "results").glob("*.json")):
        r = json.loads(path.read_text())
        runs.setdefault(r["variant"], []).append(r)
    return runs


def summarise(runs: dict[str, list[dict]]) -> list[dict]:
    """One row per variant. The difference to a reference is paired by seed
    (same batches), which cancels most of the noise between seeds."""
    def ref_for(name):
        return "gpt2" if name.startswith("gpt2") else "modern"

    by_seed = {name: {r["seed"]: r for r in rs} for name, rs in runs.items()}
    rows = []
    for name in VARIANTS:
        if name not in runs:
            continue
        rs = runs[name]
        bpc = [r["bits_per_char"] for r in rs]
        ref = ref_for(name)
        diffs = [by_seed[name][s]["bits_per_char"] - by_seed[ref][s]["bits_per_char"]
                 for s in by_seed[name] if ref in by_seed and s in by_seed[ref]] if name != ref else []
        rows.append({
            "variant": name, "about": rs[0]["about"], "seeds": len(rs), "reference": ref if name != ref else "",
            "bits_per_char": statistics.mean(bpc),
            "spread": (max(bpc) - min(bpc)) / 2 if len(bpc) > 1 else 0.0,
            "diff": statistics.mean(diffs) if diffs else None,
            "diff_min": min(diffs) if diffs else None, "diff_max": max(diffs) if diffs else None,
            "params": rs[0]["params"], "active_params": rs[0]["active_params"],
            "kv_cache_per_token": rs[0]["kv_cache_per_token"],
            "seconds_per_step": statistics.mean(r["seconds_per_step"] for r in rs),
            "gen_tokens_per_s": statistics.mean(r.get("gen_tokens_per_s_quiet", r["gen_tokens_per_s"]) for r in rs),
            "repeat_4gram": statistics.mean(r["repeat_4gram"] for r in rs),
        })
    return rows


def verdict(row) -> str:
    """Helps only if every seed agrees and the gap is bigger than the seed-to-seed wobble."""
    if row["diff"] is None:
        return "reference"
    lo, hi = row["diff_min"], row["diff_max"]
    if row["seeds"] >= 2 and hi < -0.005:
        return "better"
    if row["seeds"] >= 2 and lo > 0.005:
        return "worse"
    return "no clear change"


def write_chart(rows, path: Path):
    """A bar per variant: its change in bits per character against its reference,
    the line through it spanning the seeds. Left of zero (green) is better."""
    rows = [r for r in rows if r["diff"] is not None]
    if not rows:
        return
    width, left, bar_h, gap = 760, 170, 16, 8
    lo = min(min(r["diff_min"] for r in rows), -0.02)
    hi = max(max(r["diff_max"] for r in rows), 0.02)
    scale = (width - left - 70) / (hi - lo)
    x = lambda v: left + (v - lo) * scale  # noqa: E731
    height = 40 + len(rows) * (bar_h + gap) + 30
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'font-family="sans-serif" font-size="12">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="{left}" y="20" font-weight="bold">Change in bits per character vs the reference '
             f'(lower is better)</text>']
    for i, r in enumerate(rows):
        y = 34 + i * (bar_h + gap)
        colour = {"better": "#2e8b57", "worse": "#c0392b"}.get(verdict(r), "#999999")
        x0, x1 = sorted((x(0), x(r["diff"])))
        parts.append(f'<text x="{left - 8}" y="{y + 12}" text-anchor="end">{r["variant"]}</text>')
        parts.append(f'<rect x="{x0:.1f}" y="{y}" width="{max(1, x1 - x0):.1f}" height="{bar_h}" fill="{colour}"/>')
        parts.append(f'<line x1="{x(r["diff_min"]):.1f}" x2="{x(r["diff_max"]):.1f}" y1="{y + bar_h / 2}" '
                     f'y2="{y + bar_h / 2}" stroke="black" stroke-width="1.5"/>')
        parts.append(f'<text x="{max(x1, x(r["diff_max"])) + 6:.1f}" y="{y + 12}">{r["diff"]:+.3f}</text>')
    axis_y = 34 + len(rows) * (bar_h + gap)
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="28" y2="{axis_y}" stroke="black"/>')
    for tick in (lo, 0.0, hi):
        parts.append(f'<text x="{x(tick):.1f}" y="{axis_y + 16}" text-anchor="middle">{tick:+.2f}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n")


def write_table(out: Path):
    rows = summarise(collect(out))
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(rows, indent=1))
    lines = ["| variant | bits/char | vs reference | verdict | params | KV cache / token | s/step | gen tok/s | repeats |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        diff = "" if r["diff"] is None else f"{r['diff']:+.3f} ({r['diff_min']:+.3f} to {r['diff_max']:+.3f}) vs {r['reference']}"
        params = f"{r['params'] / 1e6:.2f}M" + (f" ({r['active_params'] / 1e6:.2f}M active)"
                                                 if r["active_params"] != r["params"] else "")
        lines.append(f"| `{r['variant']}` | {r['bits_per_char']:.3f} ±{r['spread']:.3f} | {diff} | {verdict(r)} | "
                     f"{params} | {r['kv_cache_per_token']:,} | {r['seconds_per_step']:.2f} | "
                     f"{r['gen_tokens_per_s']:.0f} | {r['repeat_4gram']:.1%} |")
    table = "\n".join(lines)
    write_chart(rows, CHART)
    if DOC.exists():
        text = DOC.read_text()
        text = re.sub(r"<!-- table -->.*<!-- /table -->", lambda _: f"<!-- table -->\n{table}\n<!-- /table -->",
                      text, flags=re.S)
        DOC.write_text(text)
    print(table)
    return rows


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        for name, (about, model_kw, train_kw) in VARIANTS.items():
            print(f"  {name:<18} {about}")
        return
    if args.table or args.speed:
        if args.speed:
            time_generation(args)
        write_table(Path(args.out))
        return
    unknown = set(args.variants or []) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants: {', '.join(sorted(unknown))} (see --list)")
    prepare(args)
    jobs = [(v, s, args) for s in args.seeds for v in (args.variants or VARIANTS)]
    if args.jobs <= 1:
        for job in jobs:
            run(job)
    else:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
        with multiprocessing.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(run, jobs):
                pass
    write_table(Path(args.out))


if __name__ == "__main__":
    main()
