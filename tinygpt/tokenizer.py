"""
STEP 1 of every language model: turn text into numbers.

A neural network can only do arithmetic, so text has to become a list of
integers ("token ids") before the model can see it, and the model's output
integers have to be turned back into text.

We use the simplest scheme there is: one token per character.

    "Hi!"  ->  ['H', 'i', '!']  ->  [20, 47, 2]

Real models (Claude, GPT, DeepSeek, Kimi) use *sub-word* tokens learned with
Byte-Pair Encoding (BPE): " understanding" is one or two tokens instead of 14
characters, which makes sequences ~4x shorter. The idea is identical though:

    text -> integers -> model -> integers -> text
"""

from __future__ import annotations


class CharTokenizer:
    """Maps every distinct character in the training text to an integer."""

    def __init__(self, chars):
        self.chars = list(chars)
        # stoi = "string to integer", itos = "integer to string"
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """Build the vocabulary: every unique character, sorted."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def unknown_chars(self, text: str) -> list[str]:
        """Characters the model has never seen (it has no id for them)."""
        return sorted({c for c in text if c not in self.stoi})

    def encode(self, text: str, skip_unknown: bool = False) -> list[int]:
        """'Hi!' -> [20, 47, 2]"""
        if skip_unknown:
            return [self.stoi[c] for c in text if c in self.stoi]
        missing = self.unknown_chars(text)
        if missing:
            raise ValueError(f"characters not in the vocabulary: {missing!r}")
        return [self.stoi[c] for c in text]

    def decode(self, ids) -> str:
        """[20, 47, 2] -> 'Hi!'"""
        return "".join(self.itos[int(i)] for i in ids)

    # Saved inside the checkpoint so a trained model always travels with
    # the exact vocabulary it was trained on.
    def to_dict(self) -> dict:
        return {"type": "char", "chars": self.chars}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(d["chars"])
