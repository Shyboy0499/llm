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


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_text(text: str, val_fraction: float = 0.1) -> tuple[str, str]:
    """First 90% of the text to learn from, last 10% to test on. Splitting the
    text (not the tokens) keeps the test set identical whichever tokenizer is used."""
    n_val = int(len(text) * val_fraction)
    return text[: len(text) - n_val], text[len(text) - n_val:]


def encode_dataset(text: str, tokenizer, val_fraction: float = 0.1):
    """Split the text, then encode both parts: (train_ids, val_ids)."""
    train_text, val_text = split_text(text, val_fraction)
    as_tensor = lambda t: torch.tensor(tokenizer.encode(t), dtype=torch.long)  # noqa: E731
    return as_tensor(train_text), as_tensor(val_text)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int,
              device: str = "cpu", generator: torch.Generator | None = None):
    """Grab batch_size random slices of block_size tokens, plus their shifted targets."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[s: s + block_size] for s in starts])
    y = torch.stack([data[s + 1: s + 1 + block_size] for s in starts])
    return x.to(device), y.to(device)
