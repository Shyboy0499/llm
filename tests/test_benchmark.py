"""Tests for the benchmark (scripts/benchmark.py): every token is scored exactly
once, the score per character is right for character and BPE models alike, a
character the model can't write is charged, and the table is drawn.
No internet needed. Run: python -m unittest discover tests"""

import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark  # noqa: E402
from tinygpt import GPT, BPETokenizer, CharTokenizer, GPTConfig, load_checkpoint  # noqa: E402


def uniform_model(vocab_size: int, block_size: int = 16) -> GPT:
    """A model that gives every token the same chance: its loss is exactly ln(vocab) per token."""
    model = GPT(GPTConfig(vocab_size=vocab_size, block_size=block_size, n_layer=1, n_head=2, n_embd=16, dropout=0))
    with torch.no_grad():
        model.lm_head.weight.zero_()
    return model.eval()


def random_model(vocab_size: int, block_size: int = 16) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=vocab_size, block_size=block_size, n_layer=2, n_head=2, n_embd=16,
                         dropout=0)).eval()


class TestWindows(unittest.TestCase):
    def test_every_target_is_counted_once(self):
        for n in [1, 2, 7, 15, 16, 17, 33, 100, 257]:
            for context, stride in [(16, 8), (16, 16), (16, 1), (8, 3)]:
                with self.subTest(n=n, context=context, stride=stride):
                    counted = []
                    width = min(context, n)
                    for start, first_new in benchmark.windows(n, context, stride):
                        targets = range(start + 1, start + width + 1)
                        self.assertIn(first_new, targets)
                        counted += [t for t in targets if t >= first_new]
                        # every counted target past the first window has enough context
                        for t in targets:
                            if t >= first_new and t > context:
                                self.assertGreaterEqual(t - 1 - start + 1, context - stride)
                    self.assertEqual(counted, list(range(1, n + 1)))

    def test_nothing_to_score(self):
        self.assertEqual(benchmark.windows(0, 16, 8), [])


class TestTokenLosses(unittest.TestCase):
    def test_short_text_matches_one_pass(self):
        model = random_model(10)
        ids = torch.randint(10, (12,))
        logits = model(ids[None, :-1])[0][0]
        expected = F.cross_entropy(logits, ids[1:], reduction="none")
        self.assertTrue(torch.allclose(benchmark.token_losses(model, ids), expected, atol=1e-5))

    def test_long_text_matches_the_windows_it_was_read_with(self):
        model = random_model(10, block_size=8)
        ids = torch.randint(10, (50,))
        got = benchmark.token_losses(model, ids, stride=3, batch_size=4)
        self.assertEqual(len(got), 49)
        # target t, read from the window that counted it
        for start, first_new in benchmark.windows(49, 8, 3):
            logits = model(ids[None, start: start + 8])[0][0]
            losses = F.cross_entropy(logits, ids[start + 1: start + 9], reduction="none")
            for t in range(first_new, start + 9):
                self.assertAlmostEqual(got[t - 1].item(), losses[t - start - 1].item(), places=4)
        # the first window is read whole: the same as one pass over it
        first = F.cross_entropy(model(ids[None, :8])[0][0], ids[1:9], reduction="none")
        self.assertTrue(torch.allclose(got[:8], first, atol=1e-5))


class TestScore(unittest.TestCase):
    text = "the cat sat on the mat. " * 40

    def test_uniform_character_model_scores_log2_vocab(self):
        tok = CharTokenizer.from_text(self.text)
        score = benchmark.score_text(uniform_model(tok.vocab_size), tok, self.text)
        self.assertAlmostEqual(score["bits_per_char"], math.log2(tok.vocab_size), places=3)
        self.assertEqual(score["unknown_chars"], 0)
        self.assertEqual(score["chars"], len(self.text) - 1)       # the first character is never predicted

    def test_bpe_is_scored_per_character_not_per_token(self):
        tok = BPETokenizer.train(self.text, 300)
        ids = tok.encode(self.text)
        score = benchmark.score_text(uniform_model(tok.vocab_size), tok, self.text)
        chars = len(self.text) - len(tok.decode(ids[:1]))
        self.assertAlmostEqual(score["bits_per_char"], (len(ids) - 1) * math.log2(tok.vocab_size) / chars, places=3)
        self.assertGreater(score["chars_per_token"], 1.5)

    def test_missing_characters_are_charged_not_skipped(self):
        tok = CharTokenizer.from_text("the ca sat on t.")              # no "m" at all
        self.assertEqual(tok.unknown_chars(self.text), ["m"])
        score = benchmark.score_text(uniform_model(tok.vocab_size), tok, self.text)
        missing = self.text.count("m")
        self.assertEqual(score["unknown_chars"], missing)
        predicted = len(self.text) - missing - 1
        expected = (predicted * math.log2(tok.vocab_size) + missing * benchmark.UNKNOWN_BITS) / (predicted + missing)
        self.assertAlmostEqual(score["bits_per_char"], expected, places=3)
        # skipping the letter instead would have made the model look better than it is
        self.assertGreater(score["bits_per_char"], math.log2(tok.vocab_size) + 0.1)


class TestTestTexts(unittest.TestCase):
    def test_stories_are_cut_at_the_end_of_a_story(self):
        text = "\n\n".join(f"Story {i} is about a dog." for i in range(100))
        cut = benchmark.stories_text(text, 100)
        self.assertLessEqual(len(cut), 100)
        self.assertTrue(cut.endswith("dog."))
        self.assertTrue(text.startswith(cut))

    def test_suites_are_the_held_out_ends(self):
        suites = benchmark.load_suites()
        from tinygpt.data import split_text
        for name in benchmark.BOOKS:
            book = (ROOT / "data" / f"{name}.txt").read_text(encoding="utf-8")
            self.assertEqual(suites[name], split_text(book)[1])
            self.assertNotIn(suites[name][:2000], split_text(book)[0])
        self.assertGreater(len(suites["stories"]), benchmark.STORIES_CHARS - 2000)
        self.assertLessEqual(len(suites["stories"]), benchmark.STORIES_CHARS)


class TestOnRealModels(unittest.TestCase):
    def test_a_book_model_is_scored_and_writes(self):
        name, row = benchmark.score_model((str(ROOT / "trained" / "jekyll.pt"), 3000, True, 2))
        self.assertEqual(name, "trained/jekyll.pt")
        self.assertEqual(set(row["scores"]), set(benchmark.load_suites(3000)))
        for score in row["scores"].values():
            self.assertTrue(0.3 < score["bits_per_char"] < 6.6)
        # its own book is easier for it than the stories
        self.assertLess(row["scores"]["jekyll"]["bits_per_char"], row["scores"]["stories"]["bits_per_char"])
        self.assertEqual(set(row["samples"]), set(benchmark.PROMPTS))
        self.assertTrue(all(len(s) == benchmark.SAMPLE_CHARS for s in row["samples"].values()))
        self.assertIsInstance(row["leaks"], dict)

    def test_samples_repeat(self):
        model, tok, _ = load_checkpoint(ROOT / "trained" / "wells.pt")
        self.assertEqual(benchmark.write_sample(model, tok, "The Martians", 60),
                         benchmark.write_sample(model, tok, "The Martians", 60))

    def test_the_adding_machine_is_quizzed(self):
        model, tok, ckpt = load_checkpoint(ROOT / "trained" / "addition_padded-modern.pt")
        self.assertTrue(benchmark.is_adding_machine(ckpt))
        sums = benchmark.sums_score(model, tok, ckpt, n=20)
        self.assertGreaterEqual(sums["right"], 18)            # it got 400 of 400 when it was trained
        self.assertEqual(sums["of"], 20)


class TestTable(unittest.TestCase):
    def test_table_marks_best_missing_and_stale(self):
        def row(bits, unknown=0, hashes=None):
            return {"params": 830_000, "context": 128, "tokenizer": "char 65", "trained_on": "data/x.txt",
                    "scores": {n: {"bits_per_char": bits, "unknown_chars": unknown, "loss_per_token": 1.0,
                                   "chars_per_token": 1.0} for n in benchmark.SUITES},
                    "suite_hashes": hashes or {n: "h" for n in benchmark.SUITES},
                    "samples": {p: "and then" for p in benchmark.PROMPTS},
                    "leaks": {n: 0 for n in benchmark.SUITES}}
        results = {"suites": {n: {"hash": "h"} for n in benchmark.SUITES},
                   "models": {"a.pt": row(1.5), "b.pt": row(2.0, unknown=3, hashes={n: "old" for n in benchmark.SUITES}),
                              "sum.pt": {"params": 1000, "context": 128, "tokenizer": "char 13",
                                         "sums": {"right": 400, "of": 400, "carry_right": 200, "carries": 200}}}}
        table = benchmark.render_table(results)
        self.assertIn("**1.500**", table)
        self.assertIn("2.000*?", table)
        self.assertLess(table.index("`a.pt`"), table.index("`b.pt`"))     # best first
        self.assertIn("| `sum.pt` | 400 of 400 |", table)
        self.assertIn("and then", benchmark.render_samples(results))
        chart = benchmark.render_chart(results)
        self.assertTrue(chart.startswith("<svg") and chart.count("<rect") == 3)   # the background and two bars


if __name__ == "__main__":
    unittest.main()
