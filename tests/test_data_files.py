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

    def test_needs_carry(self):
        from addition_quiz import needs_carry
        self.assertFalse(needs_carry(123, 456))
        self.assertTrue(needs_carry(15, 7))
        self.assertTrue(needs_carry(999, 1))
        self.assertFalse(needs_carry(0, 0))


if __name__ == "__main__":
    unittest.main()
