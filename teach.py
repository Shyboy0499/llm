"""
LESSON 10: teach Qwen your own stuff, with LoRA (tinygpt/lora.py).

    python teach.py --show                                  # what it would learn from, then stop
    python teach.py                                         # learn from your 👍 and ✏️ answers in my_chats/
    python teach.py --qa data/teach_example.txt --no-chats  # or from a file of Q: / A: pairs
    python chat_app.py --ckpt checkpoints/qwen-mine.pt      # talk to the result

Where the examples come from:
  - my_chats/: chat_app.py saves every chat there. Each answer you marked 👍,
    or corrected with ✏️, becomes one example: the conversation up to it is
    the prompt, and that answer is what to learn. (--all-chats: every answer.)
  - --qa FILE: Q: and A: pairs (see data/teach_example.txt), or a .jsonl file
    with {"messages": [...]} on each line, the format most chat datasets use.

How: lesson 7's recipe (only the answer's tokens are graded), but the model
stays frozen and only the LoRA add-on trains: 8.1 million numbers instead of
494 million. First it answers a few questions; after training, the same
questions again, so you can see what changed. Then the add-on is merged
into the weights and saved as an ordinary checkpoint.

Each run starts again from --base and learns from all your examples, so the
more you 👍 and ✏️, the more it knows; nothing is lost between runs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import date
from pathlib import Path

import torch
import torch.nn.functional as F

from sft import make_batch, show_examples
from tinygpt import load_checkpoint, pick_device, save_checkpoint, term
from tinygpt.chat_template import IGNORE, chatml_text, conversation_text
from tinygpt.lora import add_lora, lora_layers, merge_lora

ROOT = Path(__file__).resolve().parent
# Questions that have nothing to do with the lesson, asked before and after to
# check it still answers them as before. They're never trained on.
CHECKS = ["What is the capital of France?", "Give me two tips for sleeping on a plane."]
# Everyday questions for --keep (rehearsal): the model's own answers to these
# become extra examples, so training learns "change this, keep the rest".
KEEP = ["What is 12 times 7?", "Write a haiku about the ocean.", "Explain photosynthesis in two sentences.",
        "Translate 'good morning' into Spanish.", "Suggest three healthy breakfasts.",
        "How do I reverse a list in Python?", "Who wrote Romeo and Juliet?", "What does a firewall do?",
        "Give me a word that means 'happy'.", "How many legs does a spider have?",
        "Write one sentence about autumn.", "What's the difference between weather and climate?"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="checkpoints/qwen-chat.pt", help="the model to teach")
    p.add_argument("--out", default="checkpoints/qwen-mine.pt")
    p.add_argument("--chats", default="my_chats", help="where chat_app.py saves your chats")
    p.add_argument("--no-chats", action="store_true", help="don't use my_chats/")
    p.add_argument("--all-chats", action="store_true", help="learn every answer in your chats, not just 👍 and ✏️")
    p.add_argument("--qa", action="append", default=[], metavar="FILE", help="a file of Q:/A: pairs or .jsonl (repeatable)")
    p.add_argument("--epochs", type=int, default=8, help="how many times to read every example")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4,
                   help="peak learning rate (10x lesson 7's: LoRA's few numbers need bigger steps)")
    p.add_argument("--rank", type=int, default=16, help="r: how many directions the change to each layer may use")
    p.add_argument("--alpha", type=float, default=32.0, help="the change is scaled by alpha / r")
    p.add_argument("--keep", type=int, default=8, metavar="N",
                   help="rehearsal: also learn the model's own answers to N everyday questions, "
                        "so the lesson changes only what it should (0: off)")
    p.add_argument("--max-tokens", type=int, default=1024, help="skip examples longer than this")
    p.add_argument("--ask", action="append", default=[], metavar="QUESTION",
                   help="also ask this before and after (repeatable)")
    p.add_argument("--half", action="store_true", help="keep the frozen model in 2-byte numbers: half the memory")
    p.add_argument("--show", type=int, nargs="?", const=3, metavar="N",
                   help="list the examples, show N of them token by token, and stop")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# reading the examples
# ---------------------------------------------------------------------------

def read_qa(path: Path) -> list[dict]:
    """Q:/A: pairs (blank line between them), or JSONL. Returns conversations."""
    if path.suffix == ".jsonl":
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if "messages" in row:
                    # The system prompt: top-level, or (as most chat datasets
                    # have it) the first message with role "system".
                    system = row.get("system") or next(
                        (m["content"] for m in row["messages"] if m.get("role") == "system"), None)
                    out.append({"messages": row["messages"], "system": system})
                else:   # {"question": ..., "answer": ...}
                    out.append({"messages": [{"role": "user", "content": row["question"]},
                                             {"role": "assistant", "content": row["answer"]}]})
        return out
    out, field, q, a = [], None, [], []

    def flush():
        if q and a:
            out.append({"messages": [{"role": "user", "content": "\n".join(q).strip()},
                                     {"role": "assistant", "content": "\n".join(a).strip()}]})
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        if line.startswith("Q:"):
            flush()
            field, q, a = "q", [line[2:].strip()], []
        elif line.startswith("A:"):
            field, a = "a", [line[2:].strip()]
        elif field == "q":
            q.append(line)
        elif field == "a":
            a.append(line)
    flush()
    return out


def read_chats(folder: Path, every: bool) -> list[dict]:
    """Saved chats, with their 👍 and ✏️ marks."""
    out = []
    for f in sorted(folder.glob("*.json")):
        chat = json.loads(f.read_text(encoding="utf-8"))
        chat["file"] = f.name
        out.append(chat)
    return out if every else [c for c in out if any(m.get("feedback") for m in c.get("messages", []))]


def examples_from(chat: dict, every: bool) -> list[tuple[list[tuple[str, str]], str, str, str | None]]:
    """One example per chosen answer: (earlier turns, question, answer, system)."""
    msgs = [m for m in chat["messages"] if m.get("role") in ("user", "assistant") and m.get("content")]
    out, turns = [], []
    for q, a in zip(msgs[0::2], msgs[1::2]):
        if q["role"] != "user" or a["role"] != "assistant":
            break
        if every or a.get("feedback") in ("good", "corrected"):
            out.append((list(turns), q["content"], a["content"], chat.get("system")))
        turns.append((q["content"], a["content"]))
    return out


def encode(tok, about: dict, turns, question: str, answer: str, system: str | None, ends: bool = True):
    """Token ids and targets: the prompt is read but not graded (lesson 7).
    ends=False leaves off the end token, for an answer that was cut short."""
    special = tok.special_tokens
    if about.get("template") == "chatml":
        prompt = chatml_text(turns, question, system or about.get("system", ""))
        end = special["<|im_end|>"]
    else:   # lesson 7's layout, for gpt2-chat
        prompt = conversation_text(turns, question)
        end = special["<|endoftext|>"]
    p, reply = tok.encode(prompt), tok.encode(answer.strip()) + [end] * ends
    return p + reply, [IGNORE] * (len(p) - 1) + reply


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def graded_loss(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """model(x, y)'s loss, but the scores are only computed where they're graded.
    Qwen's output table has 151,936 rows: scoring every prompt token would be
    most of the work and most of the memory, only to be thrown away."""
    h = model.tok_emb(x)
    rope = None
    if model.cfg.pos == "rope":
        rope = (model.rope_cos, model.rope_sin)
    else:
        h = h + model.pos_emb(torch.arange(x.size(1), device=x.device))
    for block in model.blocks:
        h, _ = block(h, False, rope, None)
    graded = y != IGNORE
    logits = model.lm_head(model.ln_f(h)[graded])        # [graded tokens, vocab]
    return F.cross_entropy(logits.float(), y[graded])


@torch.no_grad()
def answer(model, tok, about: dict, question: str, max_new: int = 80) -> tuple[str, bool]:
    """Greedy (temperature 0), so before and after differ only because of the lesson.
    Returns the answer, and whether it finished (False: cut off at max_new)."""
    ids, _ = encode(tok, about, [], question, "", None, ends=False)
    stops = {tok.special_tokens[t] for t in about.get("stop", ["<|endoftext|>"]) if t in tok.special_tokens}
    out, finished = [], False
    for t in model.generate(torch.tensor([ids], device=next(model.parameters()).device), max_new, temperature=0,
                            repetition_penalty=about.get("repetition_penalty", 1.0)):
        if t in stops:
            finished = True
            break
        out.append(t)
    text = tok.decode(out).strip()
    if about.get("template") != "chatml" and "<|" in text:
        text, finished = text.split("<|")[0].strip(), True
    return text, finished


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device(args.device)

    # 1. Gather the conversations to learn from.
    sources = []
    if not args.no_chats and (ROOT / args.chats).is_dir():
        for chat in read_chats(ROOT / args.chats, args.all_chats):
            sources += [(f"my_chats/{chat['file']}", e) for e in examples_from(chat, args.all_chats)]
    for f in args.qa:
        for chat in read_qa(Path(f)):
            sources += [(f, e) for e in examples_from(chat, True)]
    if not sources:
        sys.exit("Nothing to learn from yet. Either:\n"
                 "  - chat in python chat_app.py and press 👍 or ✏️ under answers, then run this again, or\n"
                 "  - write questions and answers in a file (see data/teach_example.txt) and run\n"
                 "    python teach.py --qa yourfile.txt")

    if not Path(args.base).exists():
        sys.exit(f"No model at {args.base}. Get Qwen first: python scripts/preflight.py")
    t0 = time.time()
    model, tok, ckpt = load_checkpoint(args.base, device, torch.bfloat16 if args.half else None)
    about = ckpt.get("about") or {}
    model.eval()     # no dropout: the examples are few, and we want the exact effect of the lesson
    print(term.rule("teach"))
    print(f"  model     {args.base}: {about.get('name', '')} ({model.num_params():,} parameters, loaded in {time.time() - t0:.0f}s)")

    examples, skipped = [], 0
    for _, (turns, q, a, system) in sources:
        ids, targets = encode(tok, about, turns, q, a, system)
        if len(ids) > args.max_tokens:
            skipped += 1
            continue
        examples.append((ids, targets))
    counts = {}
    for name, _ in sources:
        counts[name] = counts.get(name, 0) + 1
    for name, n in counts.items():
        print(f"  examples  {n:>4} from {name}")
    if skipped:
        print(term.dim(f"  ({skipped} longer than --max-tokens {args.max_tokens} skipped)"))
    graded = sum(sum(t != IGNORE for t in targets) for _, targets in examples)
    print(f"  in total  {len(examples)} examples, {graded:,} answer tokens to learn")

    if args.show is not None:
        print()
        for name, (turns, q, a, _) in sources:
            print(f"  {term.dim(name)}  {term.bold(q[:70])}")
            print(f"      -> {a[:90]!r}" + (term.dim(f"   (after {len(turns)} earlier turns)") if turns else ""))
        print()
        show_examples(tok, examples, args.show)
        return

    # 2. What it says before the lesson. With B = 0, the LoRA model *is* the
    #    original, so we ask now and again after training.
    questions = [q for _, (turns, q, _, _) in sources if not turns][:3] + args.ask + CHECKS
    questions = list(dict.fromkeys(questions))
    print(term.rule("before"))
    before = {}
    for q in questions:
        before[q] = answer(model, tok, about, q)[0]
        print(f"  {term.bold(q)}\n    {before[q]}")

    # Rehearsal: a few examples of what *not* to change. Without them, training
    # on 14 answers in one style nudges every answer towards that style.
    taught_n = len(examples)
    if args.keep:
        print(term.rule("keep"))
        print(term.dim("  The model's own answers to everyday questions, added as examples of what to keep:"))
        for q in [q for q in KEEP if q not in questions][: args.keep]:
            text, finished = answer(model, tok, about, q, max_new=120)
            examples.append(encode(tok, about, [], q, text, None, ends=finished))
            print(f"  {q} {term.dim('-> ' + text.replace(chr(10), ' ')[:70])}")

    # 3. Add the LoRA add-on and train only it.
    params = add_lora(model, args.rank, args.alpha)
    trainable = sum(p.numel() for p in params)
    steps = args.epochs * math.ceil(len(examples) / args.batch_size)
    print(term.rule("training"))
    wrapped = list(dict.fromkeys(name for _, name, _ in lora_layers(model)))
    print(f"  LoRA      rank {args.rank} on every {', '.join(wrapped[:-1])} and {wrapped[-1]} layer: {trainable:,} numbers train "
          f"({100 * trainable / model.num_params():.1f}% of the model); the rest is frozen")
    print(f"  steps     {steps} ({args.epochs} pass{'es' if args.epochs != 1 else ''} over {len(examples)} examples: {taught_n} to learn, "
          f"{len(examples) - taught_n} to keep; {args.batch_size} at a time), peak lr {args.lr}")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, steps // 10)
    losses, order, t0 = [], [], time.time()
    for step in range(steps):
        if not order:
            order = random.sample(range(len(examples)), len(examples))
        batch = [examples[order.pop()] for _ in range(min(args.batch_size, len(order)))]
        x, y = make_batch(batch, tok.special_tokens.get("<|endoftext|>", 0), device)
        lr = args.lr * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in opt.param_groups:
            group["lr"] = lr
        loss = graded_loss(model, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())
        if step == 0 or (step + 1) % max(1, steps // 12) == 0 or step == steps - 1:
            print(f"  step {step + 1:>4}/{steps} │ loss {loss.item():6.3f} │ "
                  f"chance of the right next token {math.exp(-loss.item()):6.1%} │ {time.time() - t0:5.0f}s")

    # 4. The same questions after the lesson.
    print(term.rule("after"))
    for q in questions:
        now = answer(model, tok, about, q)[0]
        print(f"  {term.bold(q)}\n    {term.dim('before: ' + before[q][:110])}\n    after:  {now}")

    # 5. Bake the change into the weights, and save a normal checkpoint.
    merge_lora(model)
    taught = {"base": args.base, "examples": taught_n, "kept": len(examples) - taught_n,
              "answer_tokens": graded, "rank": args.rank,
              "alpha": args.alpha, "epochs": args.epochs, "lr": args.lr, "on": str(date.today()),
              "losses": [round(v, 4) for v in losses]}
    new_about = dict(about, name=f"{about.get('name', Path(args.base).stem)} + your lessons",
                     description=f"{about.get('description', '')} Then taught {taught_n} examples "
                                 f"on this laptop with teach.py (LoRA, lesson 10).".strip(),
                     taught=taught)
    if model.num_params() > 100_000_000:
        model.to(torch.bfloat16)      # big models are kept in 2-byte numbers, like the original download
    save_checkpoint(args.out, model, tok, about=new_about)
    print(term.rule())
    print(f"  saved {args.out} ({Path(args.out).stat().st_size / 1e6:.0f} MB). Talk to it:")
    print(f"    python chat_app.py --ckpt {args.out}")
    print(f"    python chat.py --ckpt {args.out}" + (" --half" if args.half else ""))


if __name__ == "__main__":
    main()
