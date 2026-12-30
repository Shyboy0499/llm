"""
Saving and loading a trained model.

A checkpoint is one file holding everything needed to use the model later,
with no internet and no training data:
    - the config (how big the model is)
    - the tokenizer (which character or sub-word has which id)
    - the learned weights (the numbers training produced)
    - a small training log (losses and samples, used by the figures)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import tokenizer_from_dict


def save_checkpoint(path: str | Path, model: GPT, tokenizer,
                    history: dict | None = None, optimizer=None, step: int = 0,
                    about: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.cfg.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "model": model.state_dict(),
        "history": history or {},
        "step": step,
    }
    if about:  # e.g. for GPT-2 (lesson 6): where it came from, how chat.py should use it
        payload["about"] = about
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # write-then-rename: a crash never leaves half a file


# GitHub refuses files over 100 MB, so a model bigger than that (the
# fine-tuned GPT-2) is kept in the repo as numbered pieces:
#     trained/gpt2-chat/gpt2-chat.pt.part0, .part1, ...
# Asking for checkpoints/gpt2-chat.pt glues them back into one file, once.
PIECES = Path(__file__).resolve().parent.parent / "trained"


def pieces_of(path: str | Path) -> list[Path]:
    path = Path(path)
    parts = (PIECES / path.stem).glob(path.name + ".part*")
    return sorted(parts, key=lambda p: int(p.suffix[len(".part"):]))


def join_pieces(path: str | Path) -> bool:
    """Glue trained/<name>/<file>.part0, .part1, ... into `path`. False if there are no pieces."""
    path, parts = Path(path), pieces_of(path)
    if not parts:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as out:
        for part in parts:
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out)
    tmp.replace(path)
    return True


def _in_memory(obj):
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, dict):
        return {key: _in_memory(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_in_memory(value) for value in obj)
    return obj


def load_checkpoint(path: str | Path, device: str = "cpu", dtype: torch.dtype | None = None):
    """Returns (model, tokenizer, checkpoint_dict). The model is in eval mode.
    dtype=torch.bfloat16 keeps each number in 2 bytes instead of 4: half the
    memory, for big models like Qwen (lesson 9). Default: float32."""
    path = Path(path)
    if not path.exists() and pieces_of(path):
        print(f"(first time: putting {path} together from its pieces in trained/{path.stem}/)",
              file=sys.stderr, flush=True)
        join_pieces(path)
    # mmap: read the numbers straight from the file as they're needed, rather
    # than loading a second copy of a big model into memory first.
    ckpt = torch.load(path, map_location=device, weights_only=True, mmap=True)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype or torch.float32)   # build the model in that size of number
    try:
        model = GPT(GPTConfig(**ckpt["config"]), random_init=False)
    finally:
        torch.set_default_dtype(previous)
    model.load_state_dict(ckpt.pop("model"))   # copy in, then let go of the file's copy
    model.to(device=device, dtype=dtype or torch.float32).eval()
    # Copy anything else (the optimizer's state) out of the file too, so the
    # file is released: train.py --resume saves over it, and Windows won't
    # replace a file that is still mapped into memory.
    ckpt = {key: _in_memory(value) for key, value in ckpt.items()}
    tokenizer = tokenizer_from_dict(ckpt["tokenizer"])
    return model, tokenizer, ckpt


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    return "cpu"
