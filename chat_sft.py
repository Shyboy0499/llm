"""
LESSON 11: turn a small story model into a chat model.

Why the small models "go weird" in the chat window: they were only ever trained
to continue text. Ask the story model "What is the capital of France?" and it
treats your question as the first line of a story, writes 300 tokens, and then
starts a brand new story ("Once upon a time..."). It never saw a conversation,
so it has no idea a conversation is happening.

The fix is the same one that turned GPT-2 into an assistant in lesson 7, and
that every chat model goes through (it's called supervised fine-tuning, SFT):
keep training it on examples of the thing you want, here 3,200 conversations
written for it in simple words, laid out the way the chat window lays them out:

    <|user|>
    My dog is called Rex.
    <|assistant|>
    Rex is a great name for a dog.
    <|user|>
    What is my dog called?
    <|assistant|>
    Your dog is called Rex.<|endoftext|>

Only the assistant's words are graded (tinygpt/chat_template.py, encode_chat),
including the marker that ends its turn, so it learns three things: to answer
the newest message, to use what was said earlier, and to stop.

    python chat_sft.py                                    # trained/stories.pt -> checkpoints/stories-chat.pt
    python chat_sft.py --show 2                           # what the model is graded on
    python chat_sft.py --base checkpoints/yours.pt --out checkpoints/yours-chat.pt
    python chat_app.py --ckpt checkpoints/stories-chat.pt # talk to it
    python scripts/chat_eval.py --ckpt checkpoints/stories-chat.pt --dialogues data/chat/test.jsonl

About 20 minutes on a laptop CPU for the 6.8M story model. --resume carries
on from the last save, so it can run in stretches.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from tinygpt import load_checkpoint, pick_device, save_checkpoint
from tinygpt.chat_template import IGNORE, encode_chat

PROBES = [  # a few chats to print as it learns; none of them are in the data
    [{"role": "user", "content": "Hi! How are you today?"}],
    [{"role": "user", "content": "What do cows eat?"}],
    [{"role": "user", "content": "My name is Sam."}, {"role": "assistant", "content": "Hi Sam! Nice to meet you."},
     {"role": "user", "content": "What is my name?"}],
    [{"role": "user", "content": "Tell me a story about a brave little mouse."}],
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="trained/stories.pt", help="the model to start from")
    p.add_argument("--out", default="checkpoints/stories-chat.pt")
    p.add_argument("--train", default="data/chat/train.jsonl")
    p.add_argument("--test", default="data/chat/test.jsonl")
    p.add_argument("--stories", default="data/stories.txt",
                   help="mix in some plain story text so it doesn't forget how to tell stories ('' = none)")
    p.add_argument("--story-share", type=float, default=0.15, help="share of each batch that is story text")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--dropout", type=float, default=0.1, help="dropout while fine-tuning (small data overfits)")
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="carry on from --out's last save")
    p.add_argument("--max-minutes", type=float, default=0, help="stop (and save) after this long; 0 = no limit")
    p.add_argument("--show", type=int, metavar="N", help="show N training examples and exit")
    return p.parse_args()


def load_chats(path, tok, block):
    rows = [json.loads(line)["messages"] for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
    out = [encode_chat(tok, m, block) for m in rows]
    return [e for e in out if e is not None]


_TEXT: dict = {}


def story_windows(path, tok, block, n, rng):
    """n random windows of plain story text, every token graded (ordinary pretraining)."""
    text = _TEXT.get(path) or _TEXT.setdefault(path, Path(path).read_text(encoding="utf-8"))
    out = []
    for _ in range(n):
        start = rng.randrange(0, len(text) - 6 * block)
        start = text.find("\n\n", start) + 2         # begin at the start of a story
        ids = tok.encode(text[start: start + 6 * block])[: block + 1]
        out.append((ids[:-1], ids[1:]))
    return out


def make_batch(examples, device):
    """Pad to the same length. Padding is never graded."""
    width = max(len(x) for x, _ in examples)
    x = torch.zeros((len(examples), width), dtype=torch.long)
    y = torch.full((len(examples), width), IGNORE, dtype=torch.long)
    for i, (ids, targets) in enumerate(examples):
        x[i, : len(ids)] = torch.tensor(ids)
        y[i, : len(targets)] = torch.tensor(targets)
    return x.to(device), y.to(device)


@torch.no_grad()
def test_loss(model, test, device, batch_size=64):
    """Mean loss per graded token on the held-out conversations."""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(test), batch_size):
        x, y = make_batch(test[i: i + batch_size], device)
        n = (y != IGNORE).sum().item()
        total += model(x, y)[1].item() * n
        count += n
    model.train()
    return total / count


@torch.no_grad()
def reply(model, tok, messages, block, temperature=0.7, max_new=80, seed=0):
    from tinygpt.chat_template import conversation_text
    torch.manual_seed(seed)
    turns = [(q["content"], a["content"]) for q, a in zip(messages[:-1:2], messages[1::2])]
    ids = tok.encode(conversation_text(turns, messages[-1]["content"]))[-(block - 1):]
    out = []
    for i in model.generate(torch.tensor([ids]), max_new, temperature=temperature, repetition_penalty=1.15):
        out.append(i)
        text = tok.decode(out)
        if "<|" in text:
            return text.split("<|")[0].strip()
    model.train()
    return tok.decode(out).strip() + " …"


def learning_rate(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def main():
    args = parse_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    start = args.out if args.resume and Path(args.out).exists() else args.base
    model, tok, ckpt = load_checkpoint(start, device)
    block = model.cfg.block_size
    train = load_chats(args.train, tok, block)
    test = load_chats(args.test, tok, block)
    if args.show:
        for ids, targets in train[: args.show]:
            graded = tok.decode([t for t in targets if t != IGNORE])
            print(tok.decode(ids), "\n  graded:", repr(graded), "\n")
        return
    print(f"  {start}: {model.num_params():,} parameters, window {block} tokens")
    print(f"  {len(train)} training chats, {len(test)} held-out chats, "
          f"{sum(sum(t != IGNORE for t in y) for _, y in train):,} graded tokens")

    for m in model.modules():          # small data: a little dropout keeps it from learning by heart
        if isinstance(m, torch.nn.Dropout):
            m.p = args.dropout
    model.train()
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    history = {"steps": [], "train": [], "test": []}
    step = 0
    if args.resume and start == args.out:
        step = ckpt.get("step", 0)
        history = ckpt.get("history") or history
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        rng = random.Random(args.seed + step)   # don't replay the batches already trained on
    best = min(history["test"]) if history["test"] else float("inf")
    n_story = int(round(args.batch_size * args.story_share)) if args.stories else 0
    about = {"name": "Story chat (lesson 11)",
             "description": f"{model.num_params() / 1e6:.1f}M parameters: the story model, fine-tuned on "
                            f"{len(train):,} short conversations so it answers, remembers and stops",
             "mode": "assistant", "template": "lesson7", "temperature": 0.7, "top_p": 0.9,
             "repetition_penalty": 1.15, "stop_at": "\n\n", "base": str(args.base)}

    def save(path, with_optimizer):
        save_checkpoint(path, model, tok, history=history, optimizer=opt if with_optimizer else None,
                        step=step, about=about)

    t0, running = time.time(), None
    while step < args.steps:
        if step % args.eval_interval == 0:
            loss = test_loss(model, test, device)
            history["steps"].append(step)
            history["train"].append(running)
            history["test"].append(round(loss, 4))
            print(f"  step {step:5d}/{args.steps} │ train {running or float('nan'):.3f} │ held-out {loss:.3f} "
                  f"│ {time.time() - t0:5.0f}s", flush=True)
            if loss < best:
                best = loss
                save(Path(args.out).with_name(Path(args.out).stem + "-best.pt"), False)
            if step % (args.eval_interval * 5) == 0:
                for probe in PROBES:
                    print(f"      {probe[-1]['content']!r} -> {reply(model, tok, probe, block)!r}")
            save(args.out, True)
            if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
                print("  time's up: saved, carry on with --resume")
                return
        for g in opt.param_groups:
            g["lr"] = learning_rate(step, args)
        batch = rng.sample(train, args.batch_size - n_story)
        if n_story:
            batch += story_windows(args.stories, tok, block, n_story, rng)
        x, y = make_batch(batch, device)
        _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running = loss.item() if running is None else 0.9 * running + 0.1 * loss.item()
        step += 1
    loss = test_loss(model, test, device)
    history["steps"].append(step)
    history["train"].append(running)
    history["test"].append(round(loss, 4))
    if loss < best:
        save(Path(args.out).with_name(Path(args.out).stem + "-best.pt"), False)
    save(args.out, True)
    print(f"  done: held-out {loss:.3f} (best {min(history['test']):.3f}) -> {args.out}")


if __name__ == "__main__":
    main()
