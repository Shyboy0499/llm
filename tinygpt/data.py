"""
Training data: one long text file, turned into a long list of token ids.

The training task is hidden inside the text itself. Take any slice of the
text: the input is the slice, the target is the same slice shifted by one
character. No human labels needed, which is why LLMs can learn from huge
amounts of raw text.

    text:    F  i  r  s  t     C  i  t  i  z  e  n
    input x: F  i  r  s  t     C  i  t  i  z  e
    target y:   i  r  s  t     C  i  t  i  z  e  n

At every position the model must predict the next character, so one slice of
T characters gives T training examples at once.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .tokenizer import CharTokenizer


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def encode_dataset(text: str, tokenizer: CharTokenizer, val_fraction: float = 0.1):
    """Encode the whole text and split it: first 90% to learn from, last 10% to test on."""
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n_val = int(len(ids) * val_fraction)
    return ids[: len(ids) - n_val], ids[len(ids) - n_val:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int,
              device: str = "cpu", generator: torch.Generator | None = None):
    """Grab batch_size random slices of block_size tokens, plus their shifted targets."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[s: s + block_size] for s in starts])
    y = torch.stack([data[s + 1: s + 1 + block_size] for s in starts])
    return x.to(device), y.to(device)
