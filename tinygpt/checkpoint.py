"""
Saving and loading a trained model.

A checkpoint is one file holding everything needed to use the model later,
with no internet and no training data:
    - the config (how big the model is)
    - the tokenizer (which character has which id)
    - the learned weights (the numbers training produced)
    - a small training log (losses and samples, used by the figures)
"""

from __future__ import annotations

from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import CharTokenizer


def save_checkpoint(path: str | Path, model: GPT, tokenizer: CharTokenizer,
                    history: dict | None = None, optimizer=None, step: int = 0) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.cfg.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "model": model.state_dict(),
        "history": history or {},
        "step": step,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # write-then-rename: a crash never leaves half a file


def load_checkpoint(path: str | Path, device: str = "cpu"):
    """Returns (model, tokenizer, checkpoint_dict). The model is in eval mode."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
    return model, tokenizer, ckpt


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    return "cpu"
