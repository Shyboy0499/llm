"""Tests for the big book text (scripts/download_books.py), the held-out scorer
(scripts/eval_heldout.py) and train.py --val-data. No internet needed.
Run: python -m unittest discover tests"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import download_books as books  # noqa: E402
import eval_heldout  # noqa: E402
from tinygpt import GPT, CharTokenizer, GPTConfig  # noqa: E402


class TestCleaning(unittest.TestCase):
    def test_clean_makes_plain_ascii(self):
        text = books.clean("“Café,” she said — œuvre…\u00a0£5\n\n\n\n\n\nNext   \n")
        self.assertEqual(text, '"Cafe," she said - oeuvre... L5\n\n\nNext')
        self.assertTrue(all(c == "\n" or " " <= c <= "~" for c in text))

    def test_english_check(self):
        english = "It was the best of times, it was the worst of times, and the town was full. " * 200
        french = "Il était une fois une petite fille que tout le monde aimait bien. " * 200
        old_english = "Hwæt! Wē Gār-Dena in gēar-dagum þēod-cyninga þrym gefrūnon. " * 200
        self.assertTrue(books.looks_english(english))
        self.assertFalse(books.looks_english(french))
        self.assertFalse(books.looks_english(old_english))


class TestLeakCheck(unittest.TestCase):
    held = ("The Time Traveller (for so it will be convenient to speak of him) was expounding "
            "a recondite matter to us. His pale grey eyes shone and twinkled.")

    def test_finds_a_copied_passage_even_rewrapped(self):
        prints = books.fingerprints(self.held)
        other_edition = "Some preface.\n\nThe Time Traveller (for so it will be\nconvenient to speak of him) " \
                        "was expounding a recondite\nmatter to us. More text follows here."
        self.assertGreater(books.find_leaks(other_edition, prints), 0)

    def test_unrelated_text_passes(self):
        prints = books.fingerprints(self.held)
        self.assertEqual(books.find_leaks("A different story about a ship at sea and a storm. " * 20, prints), 0)


class TestEvalHeldout(unittest.TestCase):
    def test_loss_per_char_matches_a_plain_average_for_a_char_model(self):
        torch.manual_seed(0)
        text = "abcab cabca bcabc " * 40
        tok = CharTokenizer.from_text(text)
        model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=16, n_layer=1, n_head=1, n_embd=16)).eval()
        loss, unknown = eval_heldout.loss_per_char(model, tok, text)
        self.assertEqual(unknown, 0)
        self.assertGreater(loss, 0)
        self.assertLess(loss, 2 * torch.log(torch.tensor(float(tok.vocab_size))).item())

    def test_counts_characters_a_char_model_cannot_read(self):
        tok = CharTokenizer.from_text("abc ")
        model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_layer=1, n_head=1, n_embd=8)).eval()
        _, unknown = eval_heldout.loss_per_char(model, tok, "abc xyz abc abc abc abc abc")
        self.assertEqual(unknown, 3)


class TestTrainValData(unittest.TestCase):
    def test_val_data_is_a_separate_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, val, out = Path(tmp, "a.txt"), Path(tmp, "b.txt"), Path(tmp, "m.pt")
            train.write_text("the cat sat on the mat. " * 300)
            val.write_text("the mat sat on the cat. " * 50)
            subprocess.run([sys.executable, str(ROOT / "train.py"), "--data", str(train), "--val-data", str(val),
                            "--preset", "tiny", "--max-iters", "20", "--eval-interval", "10", "--eval-iters", "2",
                            "--out", str(out)], check=True, capture_output=True, cwd=ROOT)
            history = torch.load(out, weights_only=True)["history"]
            self.assertEqual(history["val_data"], str(val))
            self.assertEqual(history["steps"], [0, 10, 20])


class TestResume(unittest.TestCase):
    def run_train(self, *extra):
        subprocess.run([sys.executable, str(ROOT / "train.py"), "--preset", "tiny", "--eval-interval", "10",
                        "--eval-iters", "2", "--warmup", "5", *extra], check=True, capture_output=True, cwd=ROOT)

    def test_learning_rate_restarts_after_a_finished_run(self):
        import argparse
        import train
        args = argparse.Namespace(lr=1e-3, warmup=10, max_iters=200, schedule_start=0)
        self.assertAlmostEqual(train.learning_rate(199, args), 1e-4, delta=2e-6)   # the end of the curve
        args = argparse.Namespace(lr=1e-3, warmup=10, max_iters=400, schedule_start=200)
        self.assertAlmostEqual(train.learning_rate(200, args), 1e-4)              # warms up again from low
        self.assertAlmostEqual(train.learning_rate(209, args), 1e-3)
        self.assertAlmostEqual(train.learning_rate(399, args), 1e-4, delta=2e-6)

    def test_resume_keeps_val_data_and_weight_decay(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, val, out = Path(tmp, "a.txt"), Path(tmp, "b.txt"), Path(tmp, "m.pt")
            train.write_text("the cat sat on the mat. " * 300)
            val.write_text("the mat sat on the cat. " * 50)
            self.run_train("--data", str(train), "--val-data", str(val), "--weight-decay", "0.03",
                           "--max-iters", "20", "--out", str(out))
            self.run_train("--data", str(train), "--resume", "--max-iters", "30", "--out", str(out))
            ckpt = torch.load(out, weights_only=True)
            self.assertEqual(ckpt["history"]["val_data"], str(val))
            self.assertEqual(ckpt["history"]["schedule_start"], 20)       # the finished run got a new curve
            self.assertEqual(ckpt["optimizer"]["param_groups"][0]["weight_decay"], 0.03)
            self.assertEqual(ckpt["step"], 30)


if __name__ == "__main__":
    unittest.main()
