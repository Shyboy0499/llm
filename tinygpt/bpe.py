"""
LESSON 2: a real tokenizer. Byte-level Byte-Pair Encoding (BPE), the kind
GPT-2, GPT-4, Llama 3, DeepSeek, Qwen and Kimi use. (Claude also reads and
bills text in sub-word tokens; Anthropic doesn't publish its tokenizer.)

The character tokenizer in tokenizer.py has two problems:
  1. sequences are long: " the" costs 4 tokens, and attention's cost grows
     with the square of the length
  2. it can't read anything it never saw in training: "é", "你", "🙂"

BPE fixes both with one idea:

  Start with the 256 possible byte values as the vocabulary. Any text in any
  language is a list of UTF-8 bytes, so nothing is ever unknown. Then,
  over and over, find the most common pair of neighbouring tokens in the
  training text and glue it into one new token.

    text:      "the theme then"
    start:     t h e ␣ t h e m e ␣ t h e n          (14 tokens)
    merge 1:   (t, h)   -> th     th e ␣ th e m e ␣ th e n
    merge 2:   (th, e)  -> the    the ␣ the m e ␣ the n
    merge 3:   (␣, the) -> ␣the   the ␣the m e ␣the n   (6 tokens)

Every merge adds one token to the vocabulary. You stop when it's the size you
want: tinygpt uses 1,024; GPT-2 has 50,257; GPT-4 about 100k; Llama 3,
DeepSeek-V3, Qwen and Kimi K2 between 128k and 164k.

To ENCODE new text, replay the merges in the order they were learned.
To DECODE, glue the bytes of each token back together.

Read in this order: SPLIT_PATTERN -> learn_merges -> BPETokenizer.encode.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator

# Before BPE runs, text is cut into chunks, and merges never cross a chunk
# boundary. Without this, BPE would happily learn tokens like "e t" or "d, "
# that glue the end of one word to the start of the next. Each word keeps the
# space in front of it, so " king" is a token and so is " kingdom".
#
# This is GPT-2's rule with GPT-4's handling of line breaks and numbers,
# written for Python's built-in re module ([^\W\d_] means "a letter, in any
# language").
SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"   # contractions: 's 't 'd 'm 'll 've 're
    r"| ?[^\W\d_]+"            # a word, with the space before it
    r"| ?\d{1,3}"              # numbers, in pieces of at most 3 digits
    r"| ?(?:[^\s\w]|_)+"       # punctuation and symbols (and emoji)
    r"|\s*\n"                  # line breaks, with any spaces before them
    r"|\s+(?!\S)"              # runs of spaces, leaving the last one for the next word
    r"|\s+"                    # any other whitespace
)

# GPT-2's original rule, written with Python's \w and \d. It's GPT-2's rule
# for ordinary text, but Python counts ², ½ and ₂ as letters where GPT-2
# counts them as numbers: lesson 6 loads GPT-2 with gpt2_split_pattern() below.
GPT2_SPLIT_PATTERN = r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"


def unicode_class(kind: str) -> str:
    """The characters of one Unicode kind ("L" letters, "N" numbers), as
    ranges for a [...] in a regular expression."""
    ranges, start = [], None
    for cp in range(sys.maxunicode + 2):
        inside = cp <= sys.maxunicode and unicodedata.category(chr(cp)).startswith(kind)
        if inside and start is None:
            start = cp
        elif not inside and start is not None:
            ranges.append(re.escape(chr(start)) + ("" if cp - 1 == start else "-" + re.escape(chr(cp - 1))))
            start = None
    return "".join(ranges)


@lru_cache(maxsize=None)
def gpt2_split_pattern() -> str:
    """GPT-2's rule exactly: OpenAI wrote it with \\p{L} (letters) and \\p{N}
    (numbers), which Python's re doesn't have, so the classes are spelled out."""
    L, N = unicode_class("L"), unicode_class("N")
    return rf"'(?:[sdmt]|ll|ve|re)| ?[{L}]+| ?[{N}]+| ?[^\s{L}{N}]+|\s+(?!\S)|\s+"


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every (a, b) next to each other in ids by new_id, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


@dataclass
class Merge:
    """One step of BPE training, reported as it happens."""
    pair: tuple[int, int]   # the two token ids that were glued
    new_id: int             # the id of the new token
    token: bytes            # what the new token spells
    count: int              # how often the pair occurred when it was picked
    total_tokens: int       # how many tokens the whole text takes after this merge


def learn_merges(text: str, n_merges: int, pattern: str = SPLIT_PATTERN) -> Iterator[Merge]:
    """
    BPE training. Yields each merge as it is learned, so callers can print
    or animate it (see tokenizer_lab.py).

    The naive version is three lines in a loop:
        counts = count every neighbouring pair in the text
        pair   = the most common one
        text   = merge(text, pair, new_id)
    Re-counting a million bytes 768 times is slow, so we do two things
    that every real implementation does:
      - count each distinct chunk once and remember how often it occurs
        (" the" appears 5,000 times in Shakespeare but is processed once)
      - after a merge, only update the pair counts of chunks that changed
    """
    chunk_counts = Counter(re.findall(pattern, text))
    words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]  # each chunk as byte ids
    freqs = list(chunk_counts.values())

    pair_counts: Counter = Counter()   # (a, b) -> how often it occurs in the whole text
    where = defaultdict(set)           # (a, b) -> which chunks contain it
    for w, (word, freq) in enumerate(zip(words, freqs)):
        for pair in zip(word, word[1:]):
            pair_counts[pair] += freq
            where[pair].add(w)

    total = sum(len(word) * freq for word, freq in zip(words, freqs))
    vocab = [bytes([b]) for b in range(256)]
    for new_id in range(256, 256 + n_merges):
        if not pair_counts:
            return  # every chunk is already a single token
        pair = max(pair_counts, key=pair_counts.get)  # the most common pair
        count = pair_counts[pair]
        vocab.append(vocab[pair[0]] + vocab[pair[1]])

        for w in where.pop(pair):
            word, freq = words[w], freqs[w]
            for p in zip(word, word[1:]):        # take this chunk's old pairs out...
                pair_counts[p] -= freq
                if pair_counts[p] <= 0:
                    del pair_counts[p]
            merged = merge(word, pair, new_id)
            total -= (len(word) - len(merged)) * freq
            word = words[w] = merged
            for p in zip(word, word[1:]):        # ...and put its new pairs in
                pair_counts[p] += freq
                where[p].add(w)
        yield Merge(pair, new_id, vocab[new_id], count, total)


class BPETokenizer:
    """
    Same interface as CharTokenizer (encode, decode, vocab_size, to_dict),
    so the model, train.py, chat.py and peek.py work with either.

    ids 0..255 are single bytes; id 256 + r is the token made by merge r.
    """

    kind = "bpe"

    def __init__(self, merges, pattern: str = SPLIT_PATTERN, byte_order=None,
                 special_tokens: dict[str, int] | None = None, normalize: str | None = None):
        # byte_order[i] = which byte value token i stands for. Ours is simply
        # 0..255; GPT-2's vocabulary orders them differently (lesson 6).
        self.byte_order = list(byte_order) if byte_order is not None else list(range(256))
        self.merges = [tuple(m) for m in merges]
        self.pattern = pattern
        self._split = re.compile(pattern)
        self.byte_to_id = {b: i for i, b in enumerate(self.byte_order)}
        # rank: a pair learned earlier is merged first when encoding.
        self.ranks = {pair: r for r, pair in enumerate(self.merges)}
        self.vocab = [bytes([b]) for b in self.byte_order]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        # Special tokens (like GPT-2's <|endoftext|>) are never produced by
        # merges; they are added on top of the vocabulary.
        self.special_tokens = dict(special_tokens or {})
        for text, i in sorted(self.special_tokens.items(), key=lambda kv: kv[1]):
            while len(self.vocab) <= i:
                self.vocab.append(b"")
            self.vocab[i] = text.encode("utf-8")
        # A special token written in the text (like "<|im_start|>", lesson 9)
        # becomes that one token, not the dozen pieces its letters would make.
        longest_first = sorted(self.special_tokens, key=len, reverse=True)
        self._special = re.compile("(" + "|".join(map(re.escape, longest_first)) + ")") if longest_first else None
        # Lesson 9: Qwen first rewrites accented letters in one standard way
        # ("NFC"), so "é" typed as e + accent and "é" as one character match.
        self.normalize = normalize
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, text: str, vocab_size: int, pattern: str = SPLIT_PATTERN) -> "BPETokenizer":
        if vocab_size < 256:
            raise ValueError("a byte-level BPE vocabulary has at least 256 tokens")
        return cls([m.pair for m in learn_merges(text, vocab_size - 256, pattern)], pattern)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ---- encoding -----------------------------------------------------------
    def chunks(self, text: str) -> list[str]:
        return self._split.findall(text)

    def merge_steps(self, chunk: str) -> Iterator[tuple[list[int], tuple[int, int] | None]]:
        """
        Encode one chunk, yielding the token list after every merge, with the
        pair that was just merged (None for the starting bytes). This is the
        whole encoding algorithm:

            start from the bytes
            while some neighbouring pair is in the merge list:
                merge the pair that was learned earliest
        """
        ids = [self.byte_to_id[b] for b in chunk.encode("utf-8")]
        yield ids, None
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break  # no learned merge applies any more
            ids = merge(ids, pair, len(self.byte_order) + self.ranks[pair])
            yield ids, pair

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is None:
            for cached, _ in self.merge_steps(chunk):
                pass
            if len(self._cache) > 200_000:
                self._cache.clear()
            self._cache[chunk] = cached
        return cached

    def encode(self, text: str, skip_unknown: bool = False) -> list[int]:
        """'To be' -> [397, 305], i.e. 'To' + ' be' (any text works: nothing is ever unknown)."""
        if self.normalize:
            text = unicodedata.normalize(self.normalize, text)
        ids: list[int] = []
        pieces = self._special.split(text) if self._special else [text]
        for n, piece in enumerate(pieces):
            if n % 2:                      # a special token (split() puts them at odd places)
                ids.append(self.special_tokens[piece])
                continue
            for chunk in self._split.findall(piece):
                ids.extend(self._encode_chunk(chunk))
        return ids

    def unknown_chars(self, text: str) -> list[str]:
        return []  # every character is made of bytes, and every byte has a token

    # ---- decoding -----------------------------------------------------------
    def token_bytes(self, i: int) -> bytes:
        return self.vocab[int(i)]

    def token_str(self, i: int) -> str:
        """A token as text. A token can hold part of a multi-byte character
        (half of "é"), which is shown as an escape like \\xc3."""
        return self.vocab[int(i)].decode("utf-8", errors="backslashreplace")

    def decode(self, ids) -> str:
        return b"".join(self.vocab[int(i)] for i in ids).decode("utf-8", errors="replace")

    # ---- saving -------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"type": "bpe", "merges": [list(m) for m in self.merges], "pattern": self.pattern}
        if self.byte_order != list(range(256)):
            d["byte_order"] = self.byte_order
        if self.special_tokens:
            d["special_tokens"] = self.special_tokens
        if self.normalize:
            d["normalize"] = self.normalize
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BPETokenizer":
        return cls(d["merges"], d.get("pattern", SPLIT_PATTERN), d.get("byte_order"),
                   d.get("special_tokens"), d.get("normalize"))
