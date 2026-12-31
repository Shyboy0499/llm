"""
LESSON 2 in the terminal: see how text becomes tokens. Offline, colourful.

    python tokenizer_lab.py "To be, or not to be"   # one text, cut three ways: bytes, characters, BPE
    python tokenizer_lab.py --explain " gentleman"  # replay BPE's merges on a word, one step at a time
    python tokenizer_lab.py --learn                 # watch BPE learn its first merges from Shakespeare
    python tokenizer_lab.py --vocab                 # browse everything the tokenizer learned
    python tokenizer_lab.py "你好 🙂 naïve"          # any language works: it's all bytes underneath
    python tokenizer_lab.py --vocab-size 4096 "..." # train a bigger tokenizer on the spot (a few seconds)

The BPE tokenizer comes from checkpoints/shakespeare-bpe.pt (the one the
sub-word model was trained with). See tinygpt/bpe.py for the code and
docs/lessons/02-tokenizer.md for the lesson.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tinygpt import term
from tinygpt.bpe import BPETokenizer, learn_merges
from tinygpt.data import load_text, split_text
from tinygpt.term import bold, dim, show_text
from tinygpt.tokenizer import CharTokenizer, tokenizer_from_dict

DEFAULT_TEXT = "ROMEO:\nBut soft, what light through yonder window breaks?"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", default=None, help="text to tokenize (\\n for a line break)")
    p.add_argument("--explain", metavar="TEXT", help="replay the merges on this text, step by step")
    p.add_argument("--learn", action="store_true", help="watch BPE training pick its merges")
    p.add_argument("--vocab", action="store_true", help="show the learned vocabulary")
    p.add_argument("-n", type=int, default=40, help="how many merges --learn shows (default 40)")
    p.add_argument("--ckpt", default="checkpoints/shakespeare-bpe.pt", help="take the BPE tokenizer from here")
    p.add_argument("--vocab-size", type=int, help="train a fresh BPE tokenizer of this size instead")
    p.add_argument("--data", default="data/shakespeare.txt")
    return p.parse_args()


def load_bpe(args) -> BPETokenizer:
    if args.vocab_size is None and Path(args.ckpt).exists():
        import torch
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        tok = tokenizer_from_dict(ckpt["tokenizer"])
        if tok.kind == "bpe":
            return tok
    size = args.vocab_size or 1024
    print(dim(f"(training a {size}-token BPE on {args.data}...)"), flush=True)
    return BPETokenizer.train(split_text(load_text(args.data))[0], size)


def blocks(pieces, start_colour=0, highlight=()) -> str:
    """Tokens side by side, each on its own background colour (or split by | without
    colour). Tokens at the positions in `highlight` are drawn in yellow."""
    if not term.COLOR:
        return "|".join(show_text(p) for p in pieces)
    out = []
    for n, p in enumerate(pieces):
        if n in highlight:
            out.append(term.paint(show_text(p), rgb=(0, 0, 0), bg=(255, 230, 0), bold=True))
        else:
            out.append(term.token_block(show_text(p), start_colour + n))
    return "".join(out)


def visible_width(pieces) -> int:
    return sum(len(show_text(p)) for p in pieces) + (0 if term.COLOR else max(0, len(pieces) - 1))


def wrap_blocks(pieces, indent, width):
    """Print tokens as coloured blocks, wrapping at token boundaries."""
    line, used, n0 = [], indent, 0
    for n, p in enumerate(pieces):
        w = len(show_text(p)) + (0 if term.COLOR else 1)
        if used + w > width and line:
            print(" " * indent + blocks(line, n0))
            line, used, n0 = [], indent, n
        line.append(p)
        used += w
    if line:
        print(" " * indent + blocks(line, n0))


def compare(text: str, bpe: BPETokenizer, chars: CharTokenizer):
    width = min(term.width(), 110)
    raw = text.encode("utf-8")
    rows = [("UTF-8 bytes", "256 tokens, no merges",
             [bytes([b]).decode("utf-8", errors="backslashreplace") for b in raw])]
    missing = chars.unknown_chars(text)
    if missing:
        rows.append(("characters", f"{chars.vocab_size} tokens", None))
    else:
        rows.append(("characters", f"{chars.vocab_size} tokens, like lesson 1", list(text)))
    ids = bpe.encode(text)
    rows.append(("BPE", f"{bpe.vocab_size:,} tokens = 256 bytes + {bpe.vocab_size - 256:,} merges",
                 [bpe.token_str(i) for i in ids]))

    print(term.rule("one text, three tokenizers"))
    longest = max(len(r[2]) for r in rows if r[2])
    for name, about, pieces in rows:
        if pieces is None:
            print(f"  {bold(name):<12} {dim(about)}")
            print("    " + term.accent(f"can't encode it: {''.join(missing)!r} never appeared in training"))
            print()
            continue
        count = len(pieces)
        bar = term.paint(term.bar(count / longest, 30), rgb=(95, 160, 230) if name == "BPE" else (150, 150, 150))
        print(f"  {bold(name):<12} {dim(about):<48}  {bar} {bold(str(count))} tokens")
        wrap_blocks(pieces, 4, width)
        print()

    print(term.rule("what the model receives"))
    print(f"    {dim('BPE ids:')} {' '.join(str(i) for i in ids)}")
    n_chars = len(text)
    print(dim(f"    {n_chars} characters -> {len(ids)} BPE tokens ({n_chars / len(ids):.1f} characters per token)."))
    print(dim(f"    Attention compares every token with every earlier one: {n_chars * (n_chars + 1) // 2:,} pairs"
              f" as characters, {len(ids) * (len(ids) + 1) // 2:,} as BPE tokens."))
    print()


def explain(text: str, bpe: BPETokenizer):
    print(term.rule("BPE encoding, step by step"))
    print(dim("  1. cut the text into chunks (words keep the space in front of them)"))
    print(dim("  2. in each chunk, start from the bytes and keep merging the pair that was learned earliest"))
    print()
    chunks = bpe.chunks(text)
    print("  chunks: " + "  ".join(term.token_block(show_text(c), n) for n, c in enumerate(chunks)))
    print()
    for chunk in chunks:
        steps = list(bpe.merge_steps(chunk))
        print(f"  {bold(repr(chunk))}")
        for ids, pair in steps:
            pieces = [bpe.token_str(i) for i in ids]
            new = set() if pair is None else {n for n, i in enumerate(ids) if i == 256 + bpe.ranks[pair]}
            if pair is None:
                note = dim(f"start: {len(ids)} bytes")
            else:
                rank = bpe.ranks[pair]
                glued = show_text(bpe.token_str(pair[0])) + " + " + show_text(bpe.token_str(pair[1]))
                note = f"merge #{rank + 1:<4} {glued} {dim('->')} {term.accent(show_text(bpe.token_str(256 + rank)))}"
            print("    " + blocks(pieces, highlight=new) + " " * max(2, 26 - visible_width(pieces)) + note)
        print(dim(f"    -> ids {[ids for ids, _ in steps][-1]}"))
        print()
    print(dim("  A low merge number means a common pair: it was learned early, so it's applied first."))
    print()


def learn(data: str, n: int):
    text = split_text(load_text(data))[0]
    n_bytes = len(text.encode("utf-8"))
    print(term.rule(f"BPE learning its first {n} merges from {data}"))
    print(dim(f"  start: {n_bytes:,} bytes = {n_bytes:,} tokens. Each step glues the most common neighbouring pair."))
    print()
    live = term.COLOR and sys.stdout.isatty()
    vocab = [bytes([b]) for b in range(256)]
    show = lambda t: show_text(t.decode("utf-8", errors="backslashreplace"))  # noqa: E731
    first = None
    for m in learn_merges(text, n):
        vocab.append(m.token)
        first = first or m.count
        glued = f"{show(vocab[m.pair[0]])} + {show(vocab[m.pair[1]])}"
        bar = term.paint(term.bar(m.count / first, 24), rgb=term.viridis(m.count / first))
        print(f"  #{m.new_id - 255:<4} {glued:>16} -> {term.accent(show(m.token).ljust(10))} {bar} {m.count:>7,} times   "
              f"{dim(f'text: {m.total_tokens:,} tokens ({n_bytes / m.total_tokens:.2f} bytes each)')}")
        if live:
            time.sleep(0.04)
    print()
    print(dim("  The first merges are spaces + common letters (' t', 'he'); then whole short words (' the', ' and');"))
    print(dim("  later merges are rarer: names, endings ('ing', 'est'), whole long words."))
    print(dim("  Try: python tokenizer_lab.py --learn -n 300"))
    print()


def vocab(bpe: BPETokenizer):
    learned = [bpe.token_str(i) for i in range(256, bpe.vocab_size)]
    if not learned:
        print(dim("  no learned tokens yet: only the 256 bytes. Try --vocab-size 512"))
        return
    print(term.rule(f"the {len(learned):,} learned tokens, in the order they were learned"))
    width = min(term.width(), 110)
    wrap_blocks(learned, 2, width)
    print()
    lengths = [len(t) for t in learned]
    print(term.rule("how long are they?"))
    most = max(lengths.count(k) for k in set(lengths))
    for k in range(2, max(lengths) + 1):
        c = lengths.count(k)
        examples = ", ".join(show_text(t) for t in learned if len(t) == k)[:60]
        print(f"  {k:>2} chars {term.paint(term.bar(c / most, 30), rgb=term.viridis(k / max(lengths)))} {c:>4}  {dim(examples)}")
    longest = sorted(learned, key=len, reverse=True)[:10]
    print()
    print("  longest: " + "  ".join(term.accent(show_text(t)) for t in longest))
    print()


def main():
    args = parse_args()
    if args.learn:
        learn(args.data, args.n)
        return
    bpe = load_bpe(args)
    if args.vocab:
        vocab(bpe)
        return
    if args.explain is not None:
        explain(args.explain.replace("\\n", "\n"), bpe)
        return
    text = (args.text if args.text is not None else DEFAULT_TEXT).replace("\\n", "\n")
    if not text:
        sys.exit("give some text")
    compare(text, bpe, CharTokenizer.from_text(load_text(args.data)))
    print(dim("  more:  --explain \" gentleman\"   --learn   --vocab   --vocab-size 4096"))


if __name__ == "__main__":
    main()
