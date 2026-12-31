"""
LESSON 4 in the terminal: generation with and without a KV cache, racing.

    python kv_cache_race.py                      # the included model, 500 tokens
    python kv_cache_race.py -n 1000 --window 1024  # a longer window shows the gap growing

Both runners get equal slices of CPU time, taking turns, so the bars move at
their real relative speeds. The "without cache" runner reruns the model on
the whole text for every new token; the cached one runs only the newest
token and reuses the keys and values it stored (tinygpt/model.py, KVCache).

--window builds an untrained model of the same shape with a longer context
window (its text is gibberish, but speed doesn't depend on the weights).
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from tinygpt import GPT, GPTConfig, StreamDecoder, load_checkpoint
from tinygpt import term


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/shakespeare.pt")
    p.add_argument("-n", "--tokens", type=int, default=500)
    p.add_argument("--window", type=int, help="use an untrained model with this context window instead")
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.tokens < 1:
        p.error("-n must be at least 1")
    return args


class Runner:
    def __init__(self, name, model, idx, n, use_cache, colour):
        self.name, self.n, self.colour = name, n, colour
        self.gen = model.generate(idx, n, temperature=0.8, use_cache=use_cache)
        self.ids: list[int] = []
        self.cpu = 0.0  # seconds spent working

    @property
    def done(self):
        return len(self.ids) >= self.n

    def step(self):
        t0 = time.perf_counter()
        self.ids.append(next(self.gen))
        self.cpu += time.perf_counter() - t0

    def line(self, width):
        rate = len(self.ids) / self.cpu if self.cpu else 0.0
        bar = term.paint(term.bar(len(self.ids) / self.n, width), rgb=self.colour)
        return f"  {self.name:<14} {bar} {len(self.ids):>5}/{self.n} tokens  {rate:7.0f} tokens/s"


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    model, tok, _ = load_checkpoint(args.ckpt, "cpu")
    if args.window:
        cfg = GPTConfig(**{**model.cfg.to_dict(), "block_size": args.window, "dropout": 0.0})
        model = GPT(cfg).eval()
    idx = torch.tensor([tok.encode(args.prompt, skip_unknown=True) or [0]])
    window = model.cfg.block_size
    print(term.rule("KV cache race"))
    print(term.dim(f"  writing {args.tokens} tokens with a {window}-token window, "
                   f"{model.num_params():,} parameters, on the CPU"))
    print(term.dim("  both runners get equal turns on the CPU: the bars move at their true relative speed"))
    print()
    runners = [Runner("without cache", model, idx, args.tokens, False, (244, 114, 48)),
               Runner("with KV cache", model, idx, args.tokens, True, (37, 125, 224))]
    width = max(10, min(term.width(), 100) - 52)
    live = term.COLOR and sys.stdout.isatty()
    last_draw = 0.0
    frozen = None  # both bars at the moment the first runner crossed the line
    with torch.no_grad():
        while not all(r.done for r in runners):
            r = min((r for r in runners if not r.done), key=lambda r: r.cpu)  # whoever has used less CPU
            r.step()
            if frozen is None and r.done:
                frozen = [runners[0].line(width), runners[1].line(width)]
            now = time.perf_counter()
            if live and now - last_draw > 0.05:
                sys.stdout.write("\r" + runners[0].line(width) + "\n" + runners[1].line(width) + "\033[1A")
                sys.stdout.flush()
                last_draw = now
    if live:
        sys.stdout.write("\r" + runners[0].line(width) + "\n" + runners[1].line(width) + "\n")
    else:
        print(runners[0].line(width))
        print(runners[1].line(width))
    slow, fast = runners
    print()
    print(term.dim("  the moment the cached runner finished, with the same CPU time spent on each:"))
    print(frozen[0])
    print(frozen[1])
    print()
    print(f"  {term.bold(f'{slow.cpu / fast.cpu:.1f}x faster')} with the cache "
          f"({slow.cpu:.1f}s vs {fast.cpu:.1f}s of CPU time for the same {args.tokens} tokens)")
    print(term.dim(f"  Without a cache, every new token reruns the model on up to {window} tokens."))
    print(term.dim("  With it, only the newest token goes through the model; earlier keys and values are reused."))
    if not args.window:
        decoder = StreamDecoder(tok)
        text = "".join(decoder.feed(i) for i in fast.ids[:200])
        print()
        print(term.dim("  what the cached runner wrote (first 200 tokens):"))
        print(term.paint("\n".join("    " + line for line in (args.prompt + text).splitlines()[:8]), rgb=(135, 175, 215)))
    print()


if __name__ == "__main__":
    main()
