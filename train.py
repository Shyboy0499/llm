"""
Train a tiny GPT from scratch on a text file, entirely offline.

    python train.py                       # default: 'small' model on Shakespeare (~5-10 min on a laptop CPU)
    python train.py --preset tiny         # 1-2 minute version, to see the whole loop quickly
    python train.py --data my_notes.txt   # learn the style of any text you like
    python train.py --resume              # keep training an existing checkpoint

What happens on every step (this is how every LLM is trained, Claude included,
just at a vastly larger scale):

    1. grab a batch of random text slices           (data.get_batch)
    2. the model predicts the next character        (forward pass)
    3. measure how wrong it was                     (cross-entropy loss)
    4. work out how each weight should change       (loss.backward(): backpropagation)
    5. nudge every weight a tiny bit in that direction (optimizer.step())
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from tinygpt import GPT, CharTokenizer, GPTConfig, load_checkpoint, pick_device, save_checkpoint
from tinygpt import term
from tinygpt.data import encode_dataset, get_batch, load_text

# Model size and training length. Bigger = better text, slower training.
PRESETS = {
    #            layers heads width context  steps  batch  learning rate
    "tiny":   dict(n_layer=2, n_head=2, n_embd=64,  block_size=64,  max_iters=1000, batch_size=32, lr=2e-3),
    "small":  dict(n_layer=4, n_head=4, n_embd=128, block_size=128, max_iters=3000, batch_size=32, lr=1e-3),
    "medium": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, max_iters=5000, batch_size=64, lr=6e-4),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/shakespeare.txt", help="any UTF-8 text file")
    p.add_argument("--out", default="checkpoints/shakespeare.pt", help="where to save the model")
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--resume", action="store_true", help="continue training the checkpoint at --out")
    # Anything below overrides the preset.
    p.add_argument("--n-layer", type=int)
    p.add_argument("--n-head", type=int)
    p.add_argument("--n-embd", type=int)
    p.add_argument("--block-size", type=int)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-iters", type=int, help="total training steps")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=100, help="steps to ramp the learning rate up")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-interval", type=int, default=250, help="measure loss every N steps")
    p.add_argument("--eval-iters", type=int, default=40, help="batches averaged per measurement")
    p.add_argument("--sample-interval", type=int, default=500, help="print a text sample every N steps")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def learning_rate(step: int, args) -> float:
    """Warm up linearly, then glide down a cosine curve to 10% of the peak."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.max_iters - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


@torch.no_grad()
def estimate_loss(model, splits, args, device):
    """Average the loss over several batches, without dropout, for a steady reading."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, model.cfg.block_size, args.batch_size, device))[1].item()
                  for _ in range(args.eval_iters)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


@torch.no_grad()
def sample_text(model, tokenizer, device, length=240, temperature=0.8):
    model.eval()
    start = torch.tensor([tokenizer.encode("\n", skip_unknown=True) or [0]], device=device)
    text = tokenizer.decode(model.generate(start, length, temperature=temperature))
    model.train()
    return text


def make_optimizer(model, args):
    # Weight decay gently pulls weight matrices toward zero (keeps them from
    # growing wild). Biases and LayerNorm gains are left alone.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.99))


def print_header(model, tokenizer, args, device, n_train, n_val, start_step):
    cfg = model.cfg
    print(term.rule("tinygpt training"))
    print(f"  data      {args.data}  ({n_train:,} train / {n_val:,} validation characters)")
    print(f"  vocab     {tokenizer.vocab_size} characters: {term.dim(''.join(term.show_char(c) for c in tokenizer.chars))}")
    print(f"  model     {cfg.n_layer} layers x {cfg.n_head} heads, width {cfg.n_embd}, "
          f"context {cfg.block_size} -> {term.bold(f'{model.num_params():,} parameters')}")
    print(f"  training  steps {start_step}->{args.max_iters}, batch {args.batch_size}, "
          f"peak lr {args.lr}, device {device}")
    baseline = math.log(tokenizer.vocab_size)
    print(term.dim(f"  A model that guesses randomly scores loss {baseline:.2f} "
                   f"(= choosing among all {tokenizer.vocab_size} characters). Watch it fall."))
    print(term.rule())


def report(step, losses, elapsed, vocab_size, args):
    val = losses["val"]
    # exp(loss) = how many characters the model is effectively choosing between.
    choices = math.exp(val)
    progress = 1 - (val - 1.0) / (math.log(vocab_size) - 1.0)  # rough 0..1 gauge of progress
    gauge = term.paint(term.bar(progress, 20), rgb=term.viridis(progress))
    print(f"  step {step:>5}/{args.max_iters} │ train {losses['train']:.3f} │ "
          f"val {term.bold(f'{val:.3f}')} │ {gauge} like choosing among "
          f"{choices:4.1f} chars │ {elapsed:5.0f}s", flush=True)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out_path = Path(args.out)
    text = load_text(args.data)

    if args.resume:
        model, tokenizer, ckpt = load_checkpoint(out_path, device)
        model.train()
        history = ckpt.get("history") or {}
        start_step = ckpt.get("step", 0)
    else:
        tokenizer = CharTokenizer.from_text(text)
        cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size,
                        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                        dropout=args.dropout)
        model = GPT(cfg).to(device)
        history, start_step, ckpt = {}, 0, None
    if args.resume and args.max_iters <= start_step:
        args.max_iters = start_step + PRESETS[args.preset]["max_iters"]
        print(term.dim(f"  checkpoint is at step {start_step}; training on to step {args.max_iters}"))

    history.setdefault("steps", [])
    history.setdefault("train", [])
    history.setdefault("val", [])
    history.setdefault("samples", [])
    history["data"] = args.data

    train_data, val_data = encode_dataset(text, tokenizer)
    splits = {"train": train_data, "val": val_data}
    optimizer = make_optimizer(model, args)
    if ckpt and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    print_header(model, tokenizer, args, device, len(train_data), len(val_data), start_step)

    def checkpoint(step):
        save_checkpoint(out_path, model, tokenizer, history, optimizer, step)
        out_path.with_suffix(".json").write_text(json.dumps(history, indent=1))

    if start_step == 0:
        history["samples"].append({"step": 0, "text": sample_text(model, tokenizer, device)})

    t0 = time.time()
    step = start_step
    try:
        for step in range(start_step, args.max_iters + 1):
            already_measured = bool(history["steps"]) and history["steps"][-1] == step
            if (step % args.eval_interval == 0 or step == args.max_iters) and not already_measured:
                losses = estimate_loss(model, splits, args, device)
                history["steps"].append(step)
                history["train"].append(round(losses["train"], 4))
                history["val"].append(round(losses["val"], 4))
                report(step, losses, time.time() - t0, tokenizer.vocab_size, args)
                if step > start_step and (step % args.sample_interval == 0 or step == args.max_iters):
                    sample = sample_text(model, tokenizer, device)
                    history["samples"].append({"step": step, "text": sample})
                    indented = "\n".join("      " + line for line in sample.strip().splitlines()[:6])
                    print(term.dim(f"    sample at step {step}:"))
                    print(term.paint(indented, rgb=(135, 175, 215)))
                if step > start_step:
                    checkpoint(step)
            if step == args.max_iters:
                break

            # ---- the actual learning: five lines -------------------------
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, args)
            x, y = get_batch(train_data, model.cfg.block_size, args.batch_size, device)  # 1. data
            _, loss, _ = model(x, y)                                                     # 2-3. predict, score
            optimizer.zero_grad(set_to_none=True)
            loss.backward()                                                              # 4. backprop
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)                     # (safety: cap huge updates)
            optimizer.step()                                                             # 5. update weights
            # ------------------------------------------------------------------
    except KeyboardInterrupt:
        print(term.accent(f"\n  stopped at step {step}, saving..."))
        checkpoint(step)

    print(term.rule())
    first, last = history["val"][0], history["val"][-1]
    print(f"  validation loss  {term.sparkline(history['val'], 60)}  "
          f"{first:.2f} -> {term.bold(f'{last:.2f}')}")
    print(f"  saved to {term.bold(str(out_path))}  ({time.time() - t0:.0f}s)")
    print(term.dim("  next:  python chat.py      talk to it"))
    print(term.dim("         python peek.py \"ROMEO:\"   look inside it"))


if __name__ == "__main__":
    main()
