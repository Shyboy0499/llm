"""
LESSON 9, step 2: turn the downloaded Qwen2.5-Instruct into a tinygpt checkpoint.

    python scripts/download_qwen.py     # once, needs internet
    python scripts/convert_qwen.py      # -> checkpoints/qwen-chat.pt (offline from here on)

    python chat.py --ckpt checkpoints/qwen-chat.pt

The conversion itself is in tinygpt/qwen.py: rename each weight, glue the
query, key and value layers together, reorder RoPE's pairs, build the
tokenizer. This script runs it, checks the result against Qwen's own code,
and saves it in tinygpt's format, in bfloat16 as Alibaba released it (1 GB;
it becomes float32 again when it loads).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from download_qwen import MODELS, folder_for  # noqa: E402
from tinygpt import load_checkpoint  # noqa: E402
from tinygpt.chat_template import chatml_text  # noqa: E402
from tinygpt.gpt2 import read_safetensors  # noqa: E402
from tinygpt.qwen import DEFAULT_SYSTEM, qwen_config, qwen_tokenizer, to_tinygpt  # noqa: E402

# What Hugging Face's own Qwen code answers, greedily, to this question
# (checked with the transformers library; the 0.5B and 1.5B models agree).
CHECK_QUESTION = "What is the capital of France?"
CHECK_ANSWER = [785, 6722, 315, 9625, 374, 12095, 13, 151645]   # "The capital of France is Paris.<|im_end|>"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", choices=MODELS, default="0.5b")
    p.add_argument("--out", help="default: checkpoints/qwen-chat.pt (or qwen-chat-1.5b.pt)")
    args = p.parse_args()
    src = folder_for(args.size)
    out = Path(args.out or ROOT / "checkpoints" / ("qwen-chat.pt" if args.size == "0.5b" else f"qwen-chat-{args.size}.pt"))
    if not (src / "model.safetensors").exists():
        sys.exit(f"No Qwen in {src}. Download it first:  python scripts/download_qwen.py"
                 + ("" if args.size == "0.5b" else f" --size {args.size}"))

    # 1. Rename and rearrange the weights (no model needed, so no second copy in memory).
    t0 = time.time()
    cfg = qwen_config(src)
    weights = to_tinygpt(read_safetensors(src / "model.safetensors"), cfg)
    tok = qwen_tokenizer(src)
    about = {
        "name": f"{MODELS[args.size][0].split('/')[1]} (Alibaba 2024)",
        "description": "Read 18 trillion tokens, then fine-tuned on conversations. Knows many languages "
                       "and some code. It still makes mistakes, often confidently: check what matters.",
        "mode": "assistant", "template": "chatml", "system": DEFAULT_SYSTEM,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        # Qwen's own recommended settings (generation_config.json)
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # The same layout as save_checkpoint, with the weights in bfloat16 as released.
    torch.save({"config": cfg.to_dict(), "tokenizer": tok.to_dict(), "model": weights,
                "history": {}, "step": 0, "about": about}, out)
    del weights
    print(f"converted {MODELS[args.size][0]} in {time.time() - t0:.0f}s: {cfg.n_layer} blocks, width {cfg.n_embd}, "
          f"{cfg.n_head} query heads sharing {cfg.kv_heads} key/value heads, {tok.vocab_size:,} tokens")

    # 2. Load it the way chat.py will, and check it answers like Qwen's own code.
    half = args.size != "0.5b"   # the bigger one is checked in half precision, to fit in memory
    model, tok, _ = load_checkpoint(out, dtype=torch.bfloat16 if half else None)
    print(f"  {model.num_params():,} parameters")
    prompt = torch.tensor([tok.encode(chatml_text([], CHECK_QUESTION, DEFAULT_SYSTEM))])
    answer = []
    for token in model.generate(prompt, len(CHECK_ANSWER), temperature=0):
        answer.append(token)
        if token == tok.special_tokens["<|im_end|>"]:
            break
    print(f"  greedy test: {CHECK_QUESTION!r} -> {tok.decode(answer)!r}")
    if answer != CHECK_ANSWER:
        out.unlink()
        sys.exit("The converted model doesn't give Qwen's own answer; nothing was saved.")
    print("  matches the answer from Qwen's own code")
    shown = out.resolve().relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else out
    print(f"saved {shown} ({out.stat().st_size / 1e6:.0f} MB). Try:")
    print(f"  python chat.py --ckpt {shown}" + (" --half" if half else ""))


if __name__ == "__main__":
    main()
