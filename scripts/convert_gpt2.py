"""
LESSON 6, step 2: turn the downloaded GPT-2 into a tinygpt checkpoint.

    python scripts/download_gpt2.py     # once, needs internet
    python scripts/convert_gpt2.py      # -> checkpoints/gpt2.pt (offline from here on)

    python chat.py --ckpt checkpoints/gpt2.pt
    python peek.py "The capital of France is" --ckpt checkpoints/gpt2.pt
    python gpt2_lab.py

The conversion itself is in tinygpt/gpt2.py: rename each weight, transpose
some, build the tokenizer from vocab.json and merges.txt. This script just
runs it, checks the result, and saves it in tinygpt's format.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinygpt import save_checkpoint  # noqa: E402
from tinygpt.gpt2 import load_gpt2  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=str(ROOT / "models" / "gpt2"))
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "gpt2.pt"))
    args = p.parse_args()
    if not (Path(args.src) / "model.safetensors").exists():
        sys.exit(f"No GPT-2 in {args.src}. Download it first:  python scripts/download_gpt2.py")

    t0 = time.time()
    model, tok = load_gpt2(args.src)
    cfg = model.cfg
    print(f"loaded GPT-2 from {args.src} in {time.time() - t0:.1f}s")
    print(f"  {model.num_params():,} parameters: {cfg.n_layer} blocks, width {cfg.n_embd}, "
          f"{cfg.n_head} heads, {cfg.block_size}-token window, {tok.vocab_size:,} tokens")

    # Two checks against values published for GPT-2:
    #  - "Hello world" is tokens 15496, 995
    #  - greedy decoding of "I enjoy walking with my cute dog" gives the text
    #    in Hugging Face's guide to text generation
    assert tok.encode("Hello world") == [15496, 995], "tokenizer mismatch"
    prompt = "I enjoy walking with my cute dog"
    ids = torch.tensor([tok.encode(prompt)])
    text = prompt + tok.decode(model.generate(ids, 20, temperature=0))
    expected = "I enjoy walking with my cute dog, but I'm not sure if I'll ever be able to walk with my dog."
    print(f"  greedy test: {text!r}")
    assert text.startswith(expected), "weights don't reproduce GPT-2's known output"
    print("  matches GPT-2's published output")

    name = Path(args.src).name
    about = {
        "name": f"GPT-2 ({name}, OpenAI 2019)",
        "description": "Trained by OpenAI on 40 GB of web pages (WebText). It continues text; "
                       "it was never trained to chat or follow instructions.",
        "mode": "continue", "top_k": 40,
    }
    save_checkpoint(args.out, model, tok, history={}, step=0, about=about)
    out = Path(args.out).resolve()
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"saved {shown} ({out.stat().st_size / 1e6:.0f} MB). Try:")
    print(f"  python chat.py --ckpt {shown}")
    print(f"  python gpt2_lab.py lens \"The Eiffel Tower is in the city of\"")


if __name__ == "__main__":
    main()
