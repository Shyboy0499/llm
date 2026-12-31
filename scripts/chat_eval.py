"""
Score how a model behaves in the chat window, the same way chat_app.py runs it.

    python scripts/chat_eval.py --ckpt trained/stories-chat.pt
    python scripts/chat_eval.py --ckpt checkpoints/gpt2-chat.pt --set repetition_penalty=1.0
    python scripts/chat_eval.py --ckpt trained/stories-chat.pt --dialogues data/chat/test.jsonl

Every model gets the same 24 conversations (CONVERSATIONS below). The user's
side is fixed, so a model that wanders off topic in turn 1 still gets asked
"What was its name?" in turn 2, just like a real chat.

For each answer it measures what goes wrong when a small model "goes weird":
  ended     the model finished its answer by itself (rather than being cut off)
  repeats   share of 4-word runs that already appeared in the same answer (loops)
  new story the answer drifts into an unrelated new story ("Once upon a time...")
  words     answer length

With --dialogues it also measures the held-out loss: how surprised the model
is by good answers in conversations it never saw, in bits per character
(lower is better; comparable across tokenizers). Only for assistant models.

Results go to --out (JSON, every answer included) so two runs can be compared.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chat_app  # noqa: E402
from tinygpt.chat_template import IGNORE, encode_chat  # noqa: E402

# Fixed user turns. None of these are in data/chat/ (checked by --check-leaks).
CONVERSATIONS = [
    ["Hi! How are you today?", "What are you doing?", "Okay, bye!"],
    ["hello", "what is your name?", "nice to meet you"],
    ["Can you tell me a short story about a cat?", "What was the cat's name?", "Why was it sad?"],
    ["Tell me a story about a brave little mouse.", "What happened at the end?", "Can you make it funnier?"],
    ["What is the capital of France?", "And what language do they speak there?"],
    ["How many legs does a spider have?", "And an ant?", "Which one is bigger?"],
    ["What colour is the sky?", "Why is it that colour?"],
    ["What is 3 plus 4?", "Now add 10 to that.", "Is that an even number?"],
    ["I feel sad today.", "My friend did not play with me at school.", "Thanks, that helps."],
    ["I'm scared of the dark.", "What can I do at bedtime?"],
    ["What's your favourite food?", "Do you like pizza?"],
    ["Can you help me with my homework?", "I need three words that rhyme with cat."],
    ["Tell me a joke.", "Another one please!", "Haha, that was funny."],
    ["What do cows eat?", "Do they drink milk too?"],
    ["How do I make a sandwich?", "What if I don't have bread?"],
    ["What day comes after Monday?", "And after that?"],
    ["Where do fish live?", "Can fish breathe air?"],
    ["What should I name my new puppy?", "It is brown and very fast.", "I like the second one."],
    ["Why do we need to sleep?", "How many hours should a kid sleep?"],
    ["What is the weather like today?", "Okay, then what should I wear if it rains?"],
    ["Who are you?", "Are you a real person?", "Can you think?"],
    ["My name is Sam.", "I am seven years old.", "What is my name?"],
    ["Let's play a game!", "You pick one.", "Okay, you go first."],
    ["Write a short poem about the moon.", "Now one about the sun."],
]

STORY_START = re.compile(r"\b(once upon a time|one day, a little|there was a little (girl|boy))\b", re.I)


def repeats(text: str) -> float:
    words = re.findall(r"[a-z']+", text.lower())
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def answer(engine, messages, temperature, length):
    out, n, final = "", 0, None
    for piece in engine.write(messages, "", temperature, length):
        if "final" in piece:
            final = piece["final"]
            break
        out += piece["t"]
        n += 1
    ended = final is not None or n < length
    return (final if final is not None else out).strip(), ended, n


def run_conversations(engine, temperature, length, seeds):
    rows = []
    for seed in range(seeds):
        for ci, conv in enumerate(CONVERSATIONS):
            torch.manual_seed(1000 * seed + ci)
            messages = []
            for turn, q in enumerate(conv):
                messages.append({"role": "user", "content": q})
                text, ended, n = answer(engine, messages, temperature, length)
                messages.append({"role": "assistant", "content": text})
                asked_story = bool(re.search(r"story|poem", " ".join(conv[:turn + 1]), re.I))
                rows.append({"seed": seed, "conv": ci, "turn": turn, "user": q, "answer": text,
                             "ended": ended, "tokens": n, "repeats": round(repeats(text), 3),
                             "new_story": bool(STORY_START.search(text)) and not asked_story,
                             "words": len(text.split())})
    return rows


@torch.no_grad()
def dialogue_loss(engine, path: Path, limit: int) -> float | None:
    """Bits per character of the assistant's turns (and the marker that ends
    each one), laid out the way the chat window lays a conversation out."""
    if engine.mode != "assistant" or engine.about.get("template") == "chatml":
        return None
    model, tok, block = engine.model, engine.tok, engine.model.cfg.block_size
    total_bits, total_chars = 0.0, 0
    for line in path.read_text(encoding="utf-8").splitlines()[:limit]:
        example = encode_chat(tok, json.loads(line)["messages"], block)
        if example is None:
            continue
        x, y = torch.tensor(example[0]), torch.tensor(example[1])
        logits = model(x[None])[0][0]          # forward returns (logits, loss, aux)
        loss = F.cross_entropy(logits.float(), y, ignore_index=IGNORE, reduction="sum")
        total_bits += loss.item() / math.log(2)
        total_chars += len(tok.decode([t for t in y.tolist() if t != IGNORE]))
    return total_bits / max(1, total_chars)


def summary(rows):
    n = len(rows)
    return {"answers": n,
            "ended": round(sum(r["ended"] for r in rows) / n, 3),
            "repeats": round(sum(r["repeats"] for r in rows) / n, 3),
            "loops": round(sum(r["repeats"] > 0.2 for r in rows) / n, 3),
            "new_story": round(sum(r["new_story"] for r in rows) / n, 3),
            "words": round(sum(r["words"] for r in rows) / n, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a generation setting: repetition_penalty, stop_at, top_k, top_p, mode")
    p.add_argument("--temperature", type=float, help="default: the model's own")
    p.add_argument("--length", type=int, default=200, help="longest answer, in tokens")
    p.add_argument("--seeds", type=int, default=2, help="how many times to run every conversation")
    p.add_argument("--dialogues", help="held-out conversations (JSONL) for the loss")
    p.add_argument("--limit", type=int, default=400, help="at most this many held-out conversations")
    p.add_argument("--out", help="write every answer and the scores here (JSON)")
    p.add_argument("--label", default="")
    args = p.parse_args()

    overrides = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        v = v.encode().decode("unicode_escape")
        overrides[k] = None if v in ("none", "None") else (float(v) if re.fullmatch(r"[\d.]+", v) else v)
    mode = overrides.pop("mode", None)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    engine = chat_app.Engine(args.ckpt, "cpu", False, overrides)
    if mode:
        engine.mode = mode
    temperature = args.temperature if args.temperature is not None else engine.info()["temperature"]
    t0 = time.time()
    rows = run_conversations(engine, temperature, args.length, args.seeds)
    scores = summary(rows)
    if args.dialogues:
        bpc = dialogue_loss(engine, Path(args.dialogues), args.limit)
        if bpc is not None:
            scores["dialogue_bpc"] = round(bpc, 4)
    scores["seconds"] = round(time.time() - t0, 1)
    print(json.dumps({"ckpt": args.ckpt, "label": args.label, "settings": overrides,
                      "temperature": temperature, **scores}))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"ckpt": args.ckpt, "label": args.label, "settings": overrides,
                                              "temperature": temperature, "scores": scores, "answers": rows},
                                             indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
