"""Tests for play.py (you against the model). Run: python -m unittest discover tests"""

import random
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def answers(*typed):
    """Stand-in for input(): returns what the player 'types', in order."""
    it = iter(typed)
    return lambda prompt="": next(it)


class TestGuessing(unittest.TestCase):
    def test_read_guess(self):
        from play import read_guess
        self.assertEqual(read_guess(answers("")), "\n")        # Enter alone: a line break
        self.assertEqual(read_guess(answers("   ")), " ")      # spaces: a space
        self.assertEqual(read_guess(answers("?")), None)       # give up
        self.assertEqual(read_guess(answers("e")), "e")
        self.assertEqual(read_guess(answers(" th ")), "t")     # only the first character counts

    def test_your_round_counts_guesses(self):
        from play import MAX_GUESSES, your_round
        quiet = lambda *a, **k: None
        self.assertEqual(your_round("e", answers("e"), quiet), 1)
        self.assertEqual(your_round("e", answers("a", "o", "e"), quiet), 3)
        self.assertEqual(your_round("e", answers("a", "a", "e"), quiet), 2)    # a repeat costs nothing
        self.assertEqual(your_round("e", answers("?"), quiet), MAX_GUESSES + 1)
        self.assertEqual(your_round("e", answers(*"abcdfg"), quiet), MAX_GUESSES + 1)

    def test_pick_round_never_ends_on_an_unknown_character(self):
        from play import pick_round
        rng = random.Random(0)
        for _ in range(50):
            context, answer = pick_round("xxxxxxxxxxab", 4, rng, {"a"})
            self.assertEqual((context, answer), ("xxxx", "a"))


@unittest.skipUnless((ROOT / "checkpoints" / "shakespeare.pt").exists(), "needs the included model")
class TestModelView(unittest.TestCase):
    def test_rank_matches_the_probabilities(self):
        from play import model_view
        from tinygpt import load_checkpoint
        model, tok, _ = load_checkpoint(ROOT / "checkpoints" / "shakespeare.pt", "cpu")
        model.eval()
        context = "ROMEO:\nBut soft, what light through yonder window breaks?\nIt is the eas"
        view = model_view(model, tok, context, "t")
        self.assertLessEqual(view["rank"], 3)              # "eas" + "t": an easy one
        self.assertEqual(view["top"][view["rank"] - 1][0], "t")   # its rank is its place in the list
        probs = [p for _, p in view["top"]]
        self.assertEqual(probs, sorted(probs, reverse=True))
        hard = model_view(model, tok, context, "Z")        # a capital Z here would be a surprise
        self.assertGreater(hard["rank"], 5)
        self.assertGreater(hard["bits"], view["bits"])


if __name__ == "__main__":
    unittest.main()
