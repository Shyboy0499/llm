"""Lesson 11: chat fine-tuning for the small models and the chat window fixes.
Run: python -m unittest tests.test_chat_sft

Uses a tiny random model and a few hand-written chats; nothing downloads."""

import tempfile
import unittest
from pathlib import Path

import torch

import chat_app
from tinygpt import CharTokenizer, save_checkpoint
from tinygpt.chat_template import IGNORE, conversation_text, encode_chat
from tinygpt.model import GPT, GPTConfig

CHAT = [{"role": "user", "content": "Hi! My dog is Rex."},
        {"role": "assistant", "content": "Rex is a great name."},
        {"role": "user", "content": "What is my dog called?"},
        {"role": "assistant", "content": "Your dog is called Rex."}]


class TestEncodeChat(unittest.TestCase):
    def setUp(self):
        self.tok = CharTokenizer("".join(sorted(set(
            "".join(m["content"] for m in CHAT) + "<|>\nuserasintdofx"))))

    def test_layout_matches_the_chat_window(self):
        ids, targets = encode_chat(self.tok, CHAT, 512)
        text = self.tok.decode(ids)
        window = conversation_text([(CHAT[0]["content"], CHAT[1]["content"])], CHAT[2]["content"])
        self.assertTrue(text.startswith(window), "training must see what the chat window writes")

    def test_only_answers_and_their_end_markers_are_graded(self):
        ids, targets = encode_chat(self.tok, CHAT, 512)
        self.assertEqual(len(ids), len(targets))
        graded = self.tok.decode([t for t in targets if t != IGNORE])
        self.assertEqual(graded, "Rex is a great name.\n<|Your dog is called Rex.<|endoftext|>")
        for t, nxt in zip(ids[1:], targets[:-1]):   # targets are the next token
            self.assertIn(nxt, (t, IGNORE))

    def test_long_chats_lose_their_oldest_exchange(self):
        ids, targets = encode_chat(self.tok, CHAT, 100)
        self.assertLessEqual(len(ids), 100)
        self.assertNotIn("Rex is a great", self.tok.decode(ids))
        self.assertIsNone(encode_chat(self.tok, CHAT, 10))


class TestChatWindowFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        torch.manual_seed(0)
        cls.tok = CharTokenizer("abcdefghijklmnopqrstuvwxyz .,!?\n<|>")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def engine(self, block, about, overrides=None):
        model = GPT(GPTConfig(vocab_size=self.tok.vocab_size, block_size=block, n_layer=1, n_head=2, n_embd=16))
        path = Path(self.tmp.name) / f"m{block}{about.get('mode')}.pt"
        save_checkpoint(path, model, self.tok, about=about)
        return chat_app.Engine(str(path), "cpu", False, overrides)

    def test_small_window_keeps_the_conversation(self):
        e = self.engine(256, {"mode": "assistant"})
        msgs = [{"role": "user", "content": "my dog is rex"}, {"role": "assistant", "content": "nice"},
                {"role": "user", "content": "his name?"}]
        self.assertIn("my dog is rex", e.prompt(msgs, ""))   # it used to drop every earlier turn

    def test_defaults_and_overrides(self):
        a = self.engine(64, {"mode": "assistant"})
        self.assertEqual(a.option("repetition_penalty"), 1.15)
        self.assertIsNone(a.option("stop_at"))
        c = self.engine(64, {"mode": "continue"})
        self.assertEqual(c.option("stop_at"), "\n\n")
        self.assertEqual(c.option("repetition_penalty"), 1.0)
        o = self.engine(64, {"mode": "continue", "repetition_penalty": 1.3}, {"stop_at": None})
        self.assertEqual(o.option("repetition_penalty"), 1.3)   # the checkpoint's own setting wins over defaults
        self.assertIsNone(o.option("stop_at"))                 # and this run's override wins over both

    def test_text_writers_stop_at_a_blank_line(self):
        e = self.engine(64, {"mode": "continue"})
        e.model.generate = lambda *a, **k: iter(
            (i, torch.ones(self.tok.vocab_size) / self.tok.vocab_size) for i in self.tok.encode("\n\nab.\n\nonce"))
        pieces = list(e.write([{"role": "user", "content": "hi"}], "", 1.0, 50))
        self.assertEqual(pieces[-1], {"final": "ab."})


if __name__ == "__main__":
    unittest.main()
