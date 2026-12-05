"""Tests for the practice texts in data/ and the scripts that make and quiz them.
Run: python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

BOOKS = ["wells", "frankenstein", "verne", "jekyll"]


class TestShippedTexts(unittest.TestCase):
    def test_books_are_clean_plain_text(self):
        for name in BOOKS:
            text = (ROOT / "data" / f"{name}.txt").read_text(encoding="utf-8")
            self.assertGreater(len(text), 100_000, name)
            self.assertNotIn("Project Gutenberg", text, name)   # licence header and footer removed
            self.assertNotIn("\r", text, name)
            for curly in "‘’“”—":                               # typeable from any keyboard
                self.assertNotIn(curly, text, name)

    def test_generated_texts_are_there(self):
        self.assertTrue((ROOT / "data" / "addition.txt").exists())
        self.assertTrue((ROOT / "data" / "addition_reversed.txt").exists())
        self.assertTrue((ROOT / "data" / "python.txt").exists())


class TestMakeData(unittest.TestCase):
    def test_addition_lines_are_right_and_repeatable(self):
        from make_data import addition_lines
        lines = addition_lines(500, 3)
        self.assertEqual(lines, addition_lines(500, 3))
        for line in lines:
            sum_, total = line.split("=")
            a, b = sum_.split("+")
            self.assertEqual(int(a) + int(b), int(total))
            self.assertLess(int(a), 1000)

    def test_reversed_lines_are_the_same_sums_written_backwards(self):
        from make_data import addition_lines
        plain, backwards = addition_lines(300, 3), addition_lines(300, 3, reverse=True)
        for p, b in zip(plain, backwards):
            sum_, total = p.split("=")
            self.assertEqual(b, f"{sum_}={total[::-1]}")

    def test_quiz_works_out_how_the_sums_are_written(self):
        from addition_quiz import SumFormat, sum_format
        from make_data import addition_lines
        self.assertEqual(sum_format(addition_lines(200, 3)), SumFormat(backwards=False, width=0))
        self.assertEqual(sum_format(addition_lines(200, 3, reverse=True)), SumFormat(backwards=True, width=0))
        padded = [f"{a:03d}+{b:03d}={str(a + b).zfill(4)[::-1]}" for a, b in [(864, 394), (430, 41), (7, 5)] * 9]
        fmt = sum_format(padded)
        self.assertEqual(fmt, SumFormat(backwards=True, width=3))
        self.assertEqual(fmt.question(7, 5), "007+005=")
        self.assertEqual(fmt.read("2100"), "12")
        self.assertEqual(SumFormat().read("1x"), "1x")      # nonsense comes back as it was written
        self.assertEqual(sum_format(["To be, or not to be", ""]), SumFormat())

    def test_needs_carry(self):
        from addition_quiz import needs_carry
        self.assertFalse(needs_carry(123, 456))
        self.assertTrue(needs_carry(15, 7))
        self.assertTrue(needs_carry(999, 1))
        self.assertFalse(needs_carry(0, 0))


if __name__ == "__main__":
    unittest.main()
