"""
Build data/chat/train.jsonl and data/chat/test.jsonl from the conversations
Claude wrote for lesson 11 (one JSON conversation per line, in raw/*.jsonl).

    python scripts/make_chat_data.py --raw path/to/raw

Checks every conversation (user first, turns alternate, assistant last, no
"<|" markers inside, at most 900 characters), drops exact repeats, keeps the
TEST_* files apart as the held-out set, and drops any training conversation
that starts like one of scripts/chat_eval.py's 24 test chats, so the chat
scores aren't measured on conversations the model learned by heart.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from chat_eval import CONVERSATIONS  # noqa: E402


def valid(messages) -> bool:
    return (bool(messages) and len(messages) % 2 == 0
            and all(m.get("role") == ("user", "assistant")[i % 2] and isinstance(m.get("content"), str)
                    and m["content"].strip() and "<|" not in m["content"] for i, m in enumerate(messages))
            and sum(len(m["content"]) for m in messages) <= 900)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True)
    p.add_argument("--out", default=str(ROOT / "data" / "chat"))
    args = p.parse_args()
    eval_starts = {c[0].strip().lower() for c in CONVERSATIONS}
    train, test, seen, dropped = [], [], set(), {"invalid": 0, "repeat": 0, "like an eval chat": 0}
    for f in sorted(Path(args.raw).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            msgs = [{"role": m["role"], "content": m["content"].strip()} for m in json.loads(line)["messages"]]
            key = json.dumps(msgs, sort_keys=True)
            if not valid(msgs):
                dropped["invalid"] += 1
            elif key in seen:
                dropped["repeat"] += 1
            elif f.name.startswith("TEST"):
                seen.add(key)
                test.append({"topic": "test", "messages": msgs})
            elif msgs[0]["content"].lower() in eval_starts:
                dropped["like an eval chat"] += 1
            else:
                seen.add(key)
                train.append({"topic": f.stem.rsplit("_", 1)[0], "messages": msgs})
    random.Random(0).shuffle(train)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"train {len(train)}  test {len(test)}  dropped {dropped}")


if __name__ == "__main__":
    main()
