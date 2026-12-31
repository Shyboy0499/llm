"""
Train a tiny GPT from scratch on a text file, entirely offline.

    python train.py                       # default: 'small' model on Shakespeare (~5-10 min on a laptop CPU)
    python train.py --preset tiny         # 1-2 minute version, to see the whole loop quickly
    python train.py --data my_notes.txt   # learn the style of any text you like
    python train.py --resume              # keep training an existing checkpoint
    python train.py --tokenizer bpe       # lesson 2: sub-word tokens instead of characters
    python train.py --arch modern         # lesson 3: the Llama / DeepSeek block (RMSNorm, SwiGLU, RoPE)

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

from tinygpt import GPT, BPETokenizer, CharTokenizer, GPTConfig, load_checkpoint, pick_device, save_checkpoint
from tinygpt import term
from tinygpt.data import encode_dataset, encode_in_pieces, get_batch, load_text, split_text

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
    p.add_argument("--val-data", help="test on this file instead of the last 10%% of --data "
                                      "(then all of --data is learned from)")
    p.add_argument("--out", help="where to save the model (default: checkpoints/shakespeare.pt, "
                                 "shakespeare-bpe.pt with --tokenizer bpe, shakespeare-modern.pt with --arch modern)")
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--resume", action="store_true", help="continue training the checkpoint at --out")
    p.add_argument("--tokenizer", choices=["char", "bpe"], default="char",
                   help="one token per character, or byte-pair encoding (lesson 2)")
    p.add_argument("--vocab-size", type=int, default=1024, help="BPE vocabulary size (256 bytes + merges)")
    p.add_argument("--bpe-chars", type=int, default=20_000_000,
                   help="learn the BPE merges from at most this many characters (a big text's start is enough)")
    p.add_argument("--arch", choices=["gpt2", "modern"], default="gpt2",
                   help="GPT-2's block, or the modern one: RMSNorm, SwiGLU, RoPE, no biases (lesson 3)")
    p.add_argument("--norm", choices=["layernorm", "rmsnorm"], help="override one part of --arch")
    p.add_argument("--mlp", choices=["gelu", "swiglu"], help="override one part of --arch")
    p.add_argument("--pos", choices=["learned", "rope"], help="override one part of --arch")
    p.add_argument("--n-kv-head", type=int, default=0,
                   help="key/value heads; fewer than --n-head = grouped-query attention (lesson 3)")
    # Anything below overrides the preset.
    p.add_argument("--moe", type=int, default=0, metavar="N",
                   help="lesson 8: replace each MLP by N experts and a router (0 = dense)")
    p.add_argument("--moe-top-k", type=int, default=2, help="experts per token")
    p.add_argument("--moe-shared", type=int, default=0, choices=[0, 1], help="1 = add an expert every token uses")
    p.add_argument("--moe-aux", type=float, default=0.01, help="weight of the load-balancing loss (0 = off)")
    p.add_argument("--n-layer", type=int)
    p.add_argument("--n-head", type=int)
    p.add_argument("--n-embd", type=int)
    p.add_argument("--block-size", type=int)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-iters", type=int, help="total training steps")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=100, help="steps to ramp the learning rate up")
    p.add_argument("--weight-decay", type=float,
                   help="pull weights toward zero (default 0.1; with --resume, the checkpoint's)")
    p.add_argument("--eval-interval", type=int, default=250, help="measure loss every N steps")
    p.add_argument("--eval-iters", type=int, default=40, help="batches averaged per measurement")
    p.add_argument("--sample-interval", type=int, default=500, help="print a text sample every N steps")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    # Lesson 5: the switches that matter once you train on a GPU.
    p.add_argument("--grad-accum", type=int, default=1, metavar="N",
                   help="split each batch into N pieces run one after another: same result, 1/N the memory")
    p.add_argument("--amp", action="store_true",
                   help="mixed precision: do the heavy maths in bfloat16 (much faster on modern GPUs)")
    p.add_argument("--compile", action="store_true", help="torch.compile the model: fuse operations (GPU)")
    p.add_argument("--seed", type=int, default=1337)
    # A big model on a small text learns it by heart: its test loss falls, then rises.
    p.add_argument("--keep-best", action="store_true",
                   help="also save the model with the lowest test loss so far, as NAME-best.pt next to --out")
    p.add_argument("--patience", type=int, default=0, metavar="N",
                   help="stop early once the test loss hasn't improved for N measurements (0 = never)")
    args = p.parse_args()
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.out is None:
        suffix = ("-bpe" if args.tokenizer == "bpe" else "") + ("-modern" if args.arch == "modern" else "") \
                 + (f"-moe{args.moe}" if args.moe else "")
        args.out = f"checkpoints/shakespeare{suffix}.pt"
    return args


def build_config(tokenizer, args) -> GPTConfig:
    make = GPTConfig.modern if args.arch == "modern" else GPTConfig
    parts = {k: getattr(args, k) for k in ("norm", "mlp", "pos") if getattr(args, k)}
    return make(vocab_size=tokenizer.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
                n_kv_head=args.n_kv_head, moe_experts=args.moe, moe_top_k=args.moe_top_k,
                moe_shared=args.moe_shared, moe_aux=args.moe_aux, **parts)


def build_tokenizer(text: str, args):
    if args.tokenizer == "char":
        return CharTokenizer.from_text(text)
    # Learn the merges from the training part only: the validation text must
    # stay unseen by every part of the pipeline, tokenizer included.
    train_text = (text if args.val_data else split_text(text)[0])[: args.bpe_chars]
    print(term.dim(f"  learning {args.vocab_size - 256} BPE merges from {len(train_text):,} characters..."), flush=True)
    t0 = time.time()
    tokenizer = BPETokenizer.train(train_text, args.vocab_size)
    first = " ".join(term.show_text(tokenizer.token_str(i)) for i in range(256, 266))
    last = " ".join(term.show_text(tokenizer.token_str(i)) for i in range(tokenizer.vocab_size - 8, tokenizer.vocab_size))
    print(term.dim(f"  done in {time.time() - t0:.1f}s. first merges: {first}   last: {last}"))
    return tokenizer


def learning_rate(step: int, args) -> float:
    """Warm up linearly, then glide down a cosine curve to 10% of the peak.
    The curve starts at args.schedule_start: 0, unless --resume carries on a
    run that had already finished its curve (then a new warm-up and curve
    for the extra steps, instead of jumping from 10% back up mid-curve)."""
    start = getattr(args, "schedule_start", 0)
    step -= start
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.max_iters - start - args.warmup)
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
def sample_text(model, tokenizer, device, chars_per_token=1.0, length=240, temperature=0.8):
    """About `length` characters of the model's writing, starting from a line break."""
    model.eval()
    start = torch.tensor([tokenizer.encode("\n", skip_unknown=True) or [0]], device=device)
    n_tokens = max(1, round(length / chars_per_token))
    text = tokenizer.decode(model.generate(start, n_tokens, temperature=temperature))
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


def print_header(model, tokenizer, args, device, n_train, n_val, start_step, chars_per_token):
    cfg = model.cfg
    unit = "characters" if tokenizer.kind == "char" else "tokens"
    print(term.rule("tinygpt training"))
    print(f"  data      {args.data}  ({n_train:,} train / {n_val:,} validation {unit})")
    if tokenizer.kind == "char":
        print(f"  vocab     {tokenizer.vocab_size} characters: {term.dim(''.join(term.show_char(c) for c in tokenizer.chars))}")
    else:
        examples = " ".join(term.show_text(tokenizer.token_str(i)) for i in range(tokenizer.vocab_size - 6, tokenizer.vocab_size))
        print(f"  vocab     {tokenizer.vocab_size} BPE tokens (256 bytes + {tokenizer.vocab_size - 256} merges), "
              f"{chars_per_token:.2f} characters per token, e.g. {term.dim(examples)}")
    print(f"  model     {cfg.n_layer} layers x {cfg.n_head} heads, width {cfg.n_embd}, "
          f"context {cfg.block_size} -> {term.bold(f'{model.num_params():,} parameters')}")
    kv = f", {cfg.kv_heads} key/value heads (GQA)" if cfg.kv_heads != cfg.n_head else ""
    bias = "" if cfg.bias else ", no biases"
    print(f"  block     {cfg.norm}, {cfg.mlp} MLP, {cfg.pos} positions{kv}{bias}")
    if cfg.moe_experts:
        shared = " + 1 shared" if cfg.moe_shared else ""
        print(f"  experts   {cfg.moe_experts} per block{shared}, each token uses {cfg.moe_top_k} -> "
              f"{model.active_params():,} of the parameters are active per token")
    print(f"  training  steps {start_step}->{args.max_iters}, batch {args.batch_size}, "
          f"peak lr {args.lr}, device {device}")
    baseline = math.log(tokenizer.vocab_size)
    print(term.dim(f"  A model that guesses randomly scores loss {baseline:.2f} "
                   f"(= choosing among all {tokenizer.vocab_size} {unit}). Watch it fall."))
    if tokenizer.kind != "char":
        print(term.dim("  Loss is per token. 'per char' divides it by the characters in a token, so it can be"))
        print(term.dim("  compared with a character model (the included one reaches 1.63 per char)."))
    print(term.rule())


def report(step, losses, elapsed, vocab_size, chars_per_token, args):
    val = losses["val"]
    per_char = val / chars_per_token
    # exp(loss) = how many tokens the model is effectively choosing between.
    choices = math.exp(min(val, 700))
    unit = "chars" if chars_per_token == 1.0 else "tokens"
    shown = f"{choices:5.1f}" if choices < 1e5 else f"{choices:.0e}"
    if val > 1.05 * math.log(vocab_size):     # it got worse than knowing nothing: training blew up
        unit += " (worse than random guessing!)"
    if math.isnan(val):
        unit += " (the loss is NaN, not a number: training broke)"
    # A rough 0..1 gauge: from random guessing down to 1.0 nats per character.
    progress = 1 - (per_char - 1.0) / (math.log(vocab_size) / chars_per_token - 1.0)
    progress = 0.0 if math.isnan(progress) else progress
    gauge = term.paint(term.bar(progress, 20), rgb=term.viridis(progress))
    extra = "" if chars_per_token == 1.0 else f"per char {per_char:.3f} │ "
    print(f"  step {step:>5}/{args.max_iters} │ train {losses['train']:.3f} │ "
          f"val {term.bold(f'{val:.3f}')} │ {extra}{gauge} like choosing among "
          f"{shown} {unit} │ {elapsed:5.0f}s", flush=True)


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
        tokenizer = build_tokenizer(text, args)
        model = GPT(build_config(tokenizer, args)).to(device)
        history, start_step, ckpt = {}, 0, None
    # Different random batches after a resume: with the same seed, every
    # stretch of a long run would replay the first stretch's batches.
    torch.manual_seed(args.seed + start_step)
    # Where the learning-rate curve starts (see learning_rate). Carrying on a
    # run that had already finished its curve starts a new one, with its own
    # warm-up: otherwise the rate would jump from 10% straight back up.
    args.schedule_start = history.get("schedule_start", 0)
    finished = args.resume and start_step >= history.get("max_iters", float("inf"))
    if args.resume and args.max_iters <= start_step:
        args.max_iters = start_step + PRESETS[args.preset]["max_iters"]
        finished = True
    if finished and args.max_iters > start_step:
        args.schedule_start = start_step
        print(term.dim(f"  checkpoint is at step {start_step}; training on to step {args.max_iters} "
                       f"with a new warm-up and learning-rate curve for the extra steps"))
    if args.resume and args.val_data is None and history.get("val_data"):
        args.val_data = history["val_data"]           # keep testing on the file the run started with
        print(term.dim(f"  testing on {args.val_data}, as the run did before"))

    history.setdefault("steps", [])
    history.setdefault("train", [])
    history.setdefault("val", [])
    history.setdefault("samples", [])
    history["data"] = args.data
    history["max_iters"] = args.max_iters
    history["schedule_start"] = args.schedule_start
    if args.val_data:
        history["val_data"] = args.val_data

    if args.val_data:
        # A separate test file (e.g. other books than the ones learned from).
        val_text = load_text(args.val_data)
        if tokenizer.kind == "char" and tokenizer.unknown_chars(val_text):
            raise SystemExit(f"--val-data has characters --data never uses: {tokenizer.unknown_chars(val_text)!r}")
        train_data, val_data = encode_in_pieces(text, tokenizer), encode_in_pieces(val_text, tokenizer)
    else:
        train_data, val_data = encode_dataset(text, tokenizer)
        val_text = split_text(text)[1]
    splits = {"train": train_data, "val": val_data}
    # How many characters one token covers on average (1.0 for a char model).
    chars_per_token = len(val_text) / len(val_data)
    history["tokenizer"] = tokenizer.kind
    history["chars_per_token"] = round(chars_per_token, 4)
    history.setdefault("val_per_char", [])
    resumed_decay = args.weight_decay
    if args.weight_decay is None:
        args.weight_decay = 0.1
    optimizer = make_optimizer(model, args)
    if ckpt and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])   # this also brings back the run's own weight decay...
        if resumed_decay is not None:                  # ...unless --weight-decay asks for another one
            optimizer.param_groups[0]["weight_decay"] = resumed_decay
        args.weight_decay = optimizer.param_groups[0]["weight_decay"]

    print_header(model, tokenizer, args, device, len(train_data), len(val_data), start_step, chars_per_token)
    # Lesson 5: torch.compile returns a faster version of the same model
    # (sharing its weights); `model` itself is what gets saved.
    fast_model = torch.compile(model) if args.compile else model
    # Mixed precision: bfloat16 where the hardware has it. Older GPUs (like
    # Colab's free T4) only have float16, whose small range needs the loss
    # scaled up before backprop so tiny gradients don't round to zero.
    kind = device.split(":")[0]
    half = torch.float16 if kind == "cuda" and not torch.cuda.is_bf16_supported() else torch.bfloat16
    amp = torch.autocast(device_type=kind, dtype=half, enabled=args.amp)
    use_scaler = args.amp and half == torch.float16
    if hasattr(torch.amp, "GradScaler"):   # PyTorch 2.3+
        scaler = torch.amp.GradScaler(kind, enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    if args.batch_size % args.grad_accum:
        raise SystemExit("--batch-size must be divisible by --grad-accum")

    def checkpoint(step):
        save_checkpoint(out_path, model, tokenizer, history, optimizer, step)
        out_path.with_suffix(".json").write_text(json.dumps(history, indent=1))

    best_path = out_path.with_name(out_path.stem + "-best.pt")
    # The best measurement so far (also after a resume, from the saved history).
    best = history.get("best") or {}
    if not best and history["val"]:
        i = min(range(len(history["val"])), key=history["val"].__getitem__)
        best = {"step": history["steps"][i], "val": history["val"][i]}

    if start_step == 0:
        history["samples"].append({"step": 0, "text": sample_text(model, tokenizer, device, chars_per_token)})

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
                history["val_per_char"].append(round(losses["val"] / chars_per_token, 4))
                report(step, losses, time.time() - t0, tokenizer.vocab_size, chars_per_token, args)
                if step > start_step and (step % args.sample_interval == 0 or step == args.max_iters):
                    sample = sample_text(model, tokenizer, device, chars_per_token)
                    history["samples"].append({"step": step, "text": sample})
                    indented = "\n".join("      " + line for line in sample.strip().splitlines()[:6])
                    print(term.dim(f"    sample at step {step}:"))
                    print(term.paint(indented, rgb=(135, 175, 215)))
                if not best or losses["val"] < best["val"]:
                    best = {"step": step, "val": round(losses["val"], 4)}
                    history["best"] = best
                    if args.keep_best and step > start_step:
                        save_checkpoint(best_path, model, tokenizer, history, None, step)
                if step > start_step:
                    checkpoint(step)
                waited = (step - best["step"]) // args.eval_interval
                if args.patience and waited >= args.patience:
                    print(term.accent(f"  no better test loss for {waited} measurements: stopping early "
                                      f"(best {best['val']:.4f} at step {best['step']})"))
                    break
            if step == args.max_iters:
                break

            # ---- the actual learning: five lines -------------------------
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, args)
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):  # usually once; more pieces = less memory (lesson 5)
                x, y = get_batch(train_data, model.cfg.block_size,
                                 args.batch_size // args.grad_accum, device)            # 1. data
                with amp:
                    _, loss, _ = fast_model(x, y)                                        # 2-3. predict, score
                scaler.scale(loss / args.grad_accum).backward()                          # 4. backprop
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)                     # (safety: cap huge updates)
            scaler.step(optimizer)                                                       # 5. update weights
            scaler.update()
            # ------------------------------------------------------------------
    except KeyboardInterrupt:
        print(term.accent(f"\n  stopped at step {step}, saving..."))
        checkpoint(step)

    print(term.rule())
    first, last = history["val"][0], history["val"][-1]
    print(f"  validation loss  {term.sparkline(history['val'], 60)}  "
          f"{first:.2f} -> {term.bold(f'{last:.2f}')}")
    print(f"  saved to {term.bold(str(out_path))}  ({time.time() - t0:.0f}s)")
    # Lesson 5: training compute is about 6 x parameters x tokens floating-point
    # operations (2 for the forward pass, 4 for the backward pass).
    tokens = (step - start_step) * args.batch_size * model.cfg.block_size
    seconds = max(time.time() - t0, 1e-9)
    active = model.active_params()
    print(term.dim(f"  read {tokens:,} tokens, {tokens / seconds:,.0f} per second; "
                   f"compute ≈ 6 × {active:,} params × tokens = {6 * active * tokens:.2e} FLOPs "
                   f"({6 * active * tokens / seconds / 1e9:.1f} GFLOP/s)"))
    flag = "" if str(out_path) == "checkpoints/shakespeare.pt" else f" --ckpt {out_path}"
    print(term.dim(f"  next:  python chat.py{flag}      talk to it"))
    print(term.dim(f"         python peek.py \"ROMEO:\"{flag}   look inside it"))


if __name__ == "__main__":
    main()
