"""Tests for the BPE tokenizer (lesson 2). Run: python -m unittest discover tests"""

import re
import tempfile
import unittest
from pathlib import Path

import torch

from tinygpt import GPT, BPETokenizer, GPTConfig, StreamDecoder, load_checkpoint, save_checkpoint
from tinygpt.bpe import GPT2_SPLIT_PATTERN, SPLIT_PATTERN, learn_merges, merge

ROOT = Path(__file__).resolve().parent.parent
SHAKESPEARE = (ROOT / "data" / "shakespeare.txt").read_text(encoding="utf-8")[:60_000]
ODD_TEXTS = ["", " ", "\n\n\n", "Héllo wörld", "你好，世界", "🙂🙂 emoji", "tab\there", "a_b 12345 x",
             "I'LL don't  you've", "  leading and trailing  ", "\r\nwindows\r\n"]


class TestBPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizer.train(SHAKESPEARE, 512)

    def test_split_pattern_keeps_every_character(self):
        for pattern in (SPLIT_PATTERN, GPT2_SPLIT_PATTERN):
            for text in [SHAKESPEARE[:5000]] + ODD_TEXTS:
                self.assertEqual("".join(re.findall(pattern, text)), text)

    def test_round_trip(self):
        for text in [SHAKESPEARE[:5000]] + ODD_TEXTS:
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_nothing_is_unknown(self):
        self.assertEqual(self.tok.unknown_chars("你好 🙂"), [])
        self.assertTrue(all(0 <= i < 256 for i in self.tok.encode("你好")))  # never merged: raw bytes

    def test_docstring_example(self):
        tok = BPETokenizer.train("the theme then", 256 + 3)
        self.assertEqual([tok.vocab[i] for i in range(256, 259)], [b"th", b"the", b" the"])
        self.assertEqual(len(tok.encode("the theme then")), 6)

    def test_first_merge_is_most_common_pair(self):
        tok = BPETokenizer.train("aaabdaaabac", 257)
        self.assertEqual(tok.merges[0], (ord("a"), ord("a")))

    def test_compresses(self):
        ids = self.tok.encode(SHAKESPEARE)
        self.assertGreater(len(SHAKESPEARE) / len(ids), 1.8)

    def test_total_tokens_reported_during_training_is_exact(self):
        merges = list(learn_merges(SHAKESPEARE, 100))
        tok = BPETokenizer([m.pair for m in merges])
        self.assertEqual(merges[-1].total_tokens, len(tok.encode(SHAKESPEARE)))

    def test_encode_equals_replaying_every_merge_in_order(self):
        # The fast encoder (merge the earliest-learned pair first) must give
        # the same tokens as replaying all merges one after another.
        for chunk in self.tok.chunks(SHAKESPEARE[:3000]):
            ids = list(chunk.encode("utf-8"))
            for rank, pair in enumerate(self.tok.merges):
                ids = merge(ids, pair, 256 + rank)
            self.assertEqual(self.tok.encode(chunk), ids)

    def test_save_and_load(self):
        again = BPETokenizer.from_dict(self.tok.to_dict())
        self.assertEqual(again.encode(SHAKESPEARE[:2000]), self.tok.encode(SHAKESPEARE[:2000]))

    def test_checkpoint_with_bpe(self):
        cfg = GPTConfig(vocab_size=self.tok.vocab_size, block_size=16, n_layer=1, n_head=2, n_embd=16)
        model = GPT(cfg)
        with tempfile.TemporaryDirectory() as d:
            save_checkpoint(Path(d) / "m.pt", model, self.tok)
            _, tok, _ = load_checkpoint(Path(d) / "m.pt")
        self.assertEqual(tok.kind, "bpe")
        self.assertEqual(tok.merges, self.tok.merges)

    def test_stream_decoder_waits_for_whole_characters(self):
        tok = BPETokenizer([])  # bytes only: "é" is two tokens
        decoder = StreamDecoder(tok)
        first, second = tok.encode("é")
        self.assertEqual(decoder.feed(first), "")
        self.assertEqual(decoder.feed(second), "é")


if __name__ == "__main__":
    unittest.main()
