"""Tests for lesson 7 (supervised fine-tuning). Run: python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sft import make_batch  # noqa: E402
from tinygpt import GPT, GPTConfig, BPETokenizer  # noqa: E402
from tinygpt.chat_template import IGNORE, conversation_text, encode_example, prompt_text  # noqa: E402


def tiny_tokenizer():
    text = "<|user|>\nWhat is the capital?\n<|assistant|>\nParis is the capital.\n" * 20
    tok = BPETokenizer.train(text, 300)
    return BPETokenizer(tok.merges, tok.pattern, special_tokens={"<|endoftext|>": 300})


class TestChatTemplate(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(prompt_text("Hi?"), "<|user|>\nHi?\n<|assistant|>\n")
        self.assertEqual(prompt_text("Sum it up.", "Some text."), "<|user|>\nSum it up.\n\nSome text.\n<|assistant|>\n")
        two = conversation_text([("Hi?", "Hello.")], "Bye?")
        self.assertEqual(two, "<|user|>\nHi?\n<|assistant|>\nHello.\n<|user|>\nBye?\n<|assistant|>\n")

    def test_only_the_answer_is_graded(self):
        tok = tiny_tokenizer()
        ids, targets = encode_example(tok, "What is the capital?", "", "Paris.", eot=300)
        self.assertEqual(len(targets), len(ids) - 1)          # targets[i] follows ids[i]
        n_prompt = len(tok.encode(prompt_text("What is the capital?")))
        self.assertTrue(all(t == IGNORE for t in targets[: n_prompt - 1]))
        self.assertEqual(targets[n_prompt - 1:], ids[n_prompt:])   # the answer, shifted by one
        self.assertEqual(ids[-1], 300)                           # it ends with <|endoftext|>
        self.assertEqual(tok.decode(ids[n_prompt:-1]), "Paris.")

    def test_padding_is_never_graded_and_loss_ignores_the_prompt(self):
        tok = tiny_tokenizer()
        a = encode_example(tok, "What is the capital?", "", "Paris.", eot=300)
        b = encode_example(tok, "What?", "", "Paris is the capital.", eot=300)
        x, y = make_batch([a, b], 300, "cpu")
        self.assertEqual(x.shape, y.shape)
        graded = (y != IGNORE).sum().item()
        self.assertEqual(graded, sum(t != IGNORE for _, ts in (a, b) for t in ts))
        torch.manual_seed(0)
        model = GPT(GPTConfig(vocab_size=301, block_size=64, n_layer=1, n_head=2, n_embd=16))
        logits, loss, _ = model(x, y)
        # the same loss computed by hand over the graded positions only
        mask = y != IGNORE
        manual = torch.nn.functional.cross_entropy(logits[mask], y[mask])
        self.assertAlmostEqual(loss.item(), manual.item(), places=5)


if __name__ == "__main__":
    unittest.main()
