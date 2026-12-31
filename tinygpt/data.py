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
    """Split the text, then encode both parts: (train_ids, val_ids).
    Ids are stored in 4 bytes each (int32), half the memory of PyTorch's
    default, which matters for big texts like the 400 MB of stories (lesson 10)."""
    train_text, val_text = split_text(text, val_fraction)
    return encode_in_pieces(train_text, tokenizer), encode_in_pieces(val_text, tokenizer)


def encode_in_pieces(text: str, tokenizer, piece: int = 4_000_000) -> torch.Tensor:
    """Encode a long text a few MB at a time, cutting only at line breaks, so
    the list of Python numbers never holds more than one piece."""
    parts, start = [], 0
    while start < len(text):
        end = len(text) if len(text) - start <= piece else text.find("\n", start + piece) + 1 or len(text)
        parts.append(torch.tensor(tokenizer.encode(text[start:end]), dtype=torch.int32))
        start = end
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int32)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int,
              device: str = "cpu", generator: torch.Generator | None = None):
    """Grab batch_size random slices of block_size tokens, plus their shifted targets."""
    if len(data) <= block_size:
        raise ValueError(f"the text is {len(data)} tokens long: it needs more than block_size={block_size}")
    # A slice may start anywhere that leaves room for its block_size targets,
    # so the last token of the text is a target too.
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[s: s + block_size] for s in starts]).long()
    y = torch.stack([data[s + 1: s + 1 + block_size] for s in starts]).long()
    return x.to(device), y.to(device)
