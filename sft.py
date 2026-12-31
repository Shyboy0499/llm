"""
LESSON 7: supervised fine-tuning (SFT). Turn GPT-2, which only continues web
pages, into a model that answers questions, by training it a little more on
examples of questions and answers.

    python scripts/download_sft_data.py   # once: 15,011 examples (13 MB)
    python sft.py --show 2                # how an example is laid out, and which tokens are graded
    python sft.py                         # fine-tune checkpoints/gpt2.pt -> checkpoints/gpt2-chat.pt
    python sft.py --compare               # the same questions, before and after
    python chat.py --ckpt checkpoints/gpt2-chat.pt

This is the same training loop as train.py with three differences:
  1. the data are whole conversations in a fixed layout (tinygpt/chat_template.py)
  2. only the answers are graded: the question's tokens get target -100
  3. we start from a trained model, with a small learning rate, for few steps
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import textwrap
import time
from pathlib import Path

import torch

from tinygpt import load_checkpoint, pick_device, save_checkpoint
from tinygpt import term
from tinygpt.chat_template import IGNORE, encode_example, prompt_text

DATA = Path("data/downloads/dolly-15k.jsonl")
PROBES = [  # questions that are not in the training data
    "What is the capital of France?",
    "Give me three tips for sleeping better.",
    "Is a tomato a fruit or a vegetable?",
    "Write a short poem about the sea.",
    "Explain what a computer virus is in one sentence.",
    "Which of these are animals: oak, salmon, granite, eagle?",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="checkpoints/gpt2.pt", help="the model to start from")
    p.add_argument("--out", default="checkpoints/gpt2-chat.pt")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=256, help="skip examples longer than this")
    p.add_argument("--lr", type=float, default=5e-5, help="peak learning rate (pretraining used ~6e-4)")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show", type=int, metavar="N", help="show N training examples and exit")
    p.add_argument("--compare", action="store_true", help="answer the probe questions with --base and --out")
    return p.parse_args()


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_examples(path: Path, tok, max_tokens: int) -> list[tuple[list[int], list[int]]]:
    """Every Dolly example as (ids, targets), skipping the ones that are too long."""
    # The cache holds token ids, so it belongs to one tokenizer: its name
    # carries a fingerprint of the tokenizer (another --base gets its own).
    fingerprint = hashlib.sha256(json.dumps(tok.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
    cache = path.with_suffix(f".{fingerprint}-{max_tokens}.pt")
    if cache.exists():
        return torch.load(cache, weights_only=True)
    eot = tok.special_tokens["<|endoftext|>"]
    examples = []
    print(term.dim(f"  tokenizing {path} (once; cached in {cache.name})..."), flush=True)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        ids, targets = encode_example(tok, row["instruction"], row["context"], row["response"], eot)
        if len(ids) <= max_tokens + 1 and row["response"].strip():
            examples.append((ids, targets))
    torch.save(examples, cache)
    return examples


def make_batch(examples, eot: int, device):
    """Pad a list of examples to the same length. Padding is never graded."""
    width = max(len(ids) - 1 for ids, _ in examples)
    x = torch.full((len(examples), width), eot, dtype=torch.long)
    y = torch.full((len(examples), width), IGNORE, dtype=torch.long)
    for i, (ids, targets) in enumerate(examples):
        x[i, : len(ids) - 1] = torch.tensor(ids[:-1])
        y[i, : len(targets)] = torch.tensor(targets)
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# showing what we train on
# ---------------------------------------------------------------------------

def show_examples(tok, examples, n: int):
    print(term.rule("what one training example looks like"))
    print(term.dim("  Grey tokens are the prompt: the model reads them but isn't graded on them."))
    print(term.dim("  Coloured tokens are the answer: every one of them is a next-token target."))
    print()
    width = min(term.width(), 100) - 4
    for ids, targets in examples[:n]:
        graded = set(i + 1 for i, t in enumerate(targets) if t != IGNORE)
        line, used = "  ", 0
        for pos, i in enumerate(ids):
            text = tok.token_str(i)
            shown = term.show_text(text)
            if used + len(shown) > width:     # wrap long lines
                print(line)
                line, used = "  ", 0
            line += term.token_block(shown, pos) if pos in graded else term.dim(shown)
            used += len(shown)
            if text.endswith("\n") or "<|endoftext|>" in text:
                print(line)
                line, used = "  ", 0
        if used:
            print(line)
        print(term.dim(f"  {len(ids)} tokens, {len(graded)} graded"))
        print()


# ---------------------------------------------------------------------------
# answering
# ---------------------------------------------------------------------------

@torch.no_grad()
def answer(model, tok, question: str, max_new: int = 80, temperature: float = 0.7,
           top_p: float = 0.9, seed: int = 0) -> tuple[str, bool]:
    """The model's reply in the chat layout, and whether it stopped by itself."""
    torch.manual_seed(seed)
    eot = tok.special_tokens.get("<|endoftext|>")
    idx = torch.tensor([tok.encode(prompt_text(question))])
    out = []
    for i in model.generate(idx, max_new, temperature=temperature, top_p=top_p):
        if i == eot:
            return tok.decode(out), True
        out.append(i)
        text = tok.decode(out)
        if "<|user|>" in text:   # it started writing the next question itself
            return text.split("<|user|>")[0], False
    return tok.decode(out), False


def compare(args, device):
    base, tok, _ = load_checkpoint(args.base, device)
    chat, _, ckpt = load_checkpoint(args.out, device)
    width = min(term.width(), 100) - 8
    print(term.rule("before and after fine-tuning"))
    print(term.dim(f"  Same questions, same layout, same random seed. Before: {args.base}. After: {args.out}."))
    print()
    for q in PROBES:
        print(term.bold(f"  {q}"))
        for name, model, colour in [("before", base, (244, 114, 48)), ("after ", chat, (37, 125, 224))]:
            text, stopped = answer(model, tok, q)
            text = " ".join(text.split()) or "(nothing)"
            lines = textwrap.wrap(text, width)
            end = "■ stopped by itself" if stopped else "… cut off at 80 tokens"
            print(term.paint(f"  {name}  ", rgb=colour, bold=True) + term.paint(lines[0], rgb=colour))
            for line in lines[1:4]:
                print(" " * 10 + term.paint(line, rgb=colour))
            if len(lines) > 4:
                print(" " * 10 + term.paint("…", rgb=colour))
            print(" " * 10 + term.dim(end))
        print()


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def learning_rate(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


@torch.no_grad()
def val_loss(model, val, eot, device, batch_size):
    model.eval()
    losses = [model(*make_batch(val[i: i + batch_size], eot, device))[1].item()
              for i in range(0, len(val), batch_size)]
    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    device = pick_device(args.device)
    if args.compare:
        compare(args, device)
        return
    if not Path(args.base).exists():
        sys.exit(f"No model at {args.base}. Get GPT-2 first (lesson 6):\n"
                 "  python scripts/download_gpt2.py && python scripts/convert_gpt2.py")
    if not Path(args.data).exists():
        sys.exit(f"No data at {args.data}. Download it first:  python scripts/download_sft_data.py")

    model, tok, base_ckpt = load_checkpoint(args.base, device)
    eot = tok.special_tokens["<|endoftext|>"]
    examples = load_examples(Path(args.data), tok, args.max_tokens)
    random.Random(args.seed).shuffle(examples)
    if args.show:
        show_examples(tok, examples, args.show)
        return
    val, train = examples[:200], examples[200:]
    graded = sum(sum(t != IGNORE for t in targets) for _, targets in train)

    torch.manual_seed(args.seed)
    model.train()
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=args.lr, betas=(0.9, 0.95))

    print(term.rule("supervised fine-tuning"))
    print(f"  model     {args.base}: {model.num_params():,} parameters")
    print(f"  data      {len(train):,} examples ({graded:,} answer tokens) + {len(val)} held out; "
          f"examples over {args.max_tokens} tokens skipped")
    print(f"  training  {args.steps} steps × {args.batch_size} examples "
          f"(≈ {args.steps * args.batch_size / len(train):.2f} passes over the data), peak lr {args.lr}")
    print(term.dim("  Watch the answer to the probe question change from rambling to answering."))
    print(term.rule())

    history = {"steps": [], "train": [], "val": [], "samples": []}
    probe = PROBES[0]

    def evaluate(step, train_loss, elapsed):
        v = val_loss(model, val, eot, device, args.batch_size)
        model.eval()
        text, stopped = answer(model, tok, probe, max_new=40)
        model.train()
        history["steps"].append(step)
        history["train"].append(round(train_loss, 4) if train_loss else None)
        history["val"].append(round(v, 4))
        history["samples"].append({"step": step, "text": text, "stopped": stopped})
        tl = f"{train_loss:.3f}" if train_loss else "  -  "
        shown = " ".join(text.split())[:70] + (" ■" if stopped else " …")
        print(f"  step {step:>4}/{args.steps} │ train {tl} │ val {term.bold(f'{v:.3f}')} │ {elapsed:5.0f}s │ "
              + term.paint(shown, rgb=(135, 175, 215)), flush=True)

    def save(step):
        about = {"name": "GPT-2 + SFT on Dolly-15k (lesson 7)",
                 "description": f"GPT-2 small, fine-tuned for {step} steps on questions and answers. "
                                "It answers in the chat layout; it still knows only what GPT-2 knew.",
                 "mode": "assistant", "top_k": 0, "top_p": 0.9, "temperature": 0.7}
        save_checkpoint(args.out, model, tok, history, step=step, about=about)
        Path(args.out).with_suffix(".json").write_text(json.dumps(history, indent=1))

    t0 = time.time()
    rng = random.Random(args.seed + 1)
    running = None
    step = 0
    evaluate(0, None, 0.0)
    try:
        for step in range(1, args.steps + 1):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step - 1, args)
            x, y = make_batch(rng.sample(train, args.batch_size), eot, device)
            _, loss, _ = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running = loss.item() if running is None else 0.9 * running + 0.1 * loss.item()
            if step % args.eval_interval == 0 or step == args.steps:
                evaluate(step, running, time.time() - t0)
    except KeyboardInterrupt:
        print(term.dim(f"\n  stopped at step {step}; saving"))
    save(step)
    print(term.rule())
    print(f"  saved {args.out}  ({time.time() - t0:.0f}s)")
    print("  next:  python sft.py --compare          before and after")
    print(f"         python chat.py --ckpt {args.out}")


if __name__ == "__main__":
    main()
