"""The ready-trained models in trained/ load, and a model kept as pieces glues back together."""

import tempfile
import unittest
from pathlib import Path

import torch

import tinygpt.checkpoint as checkpoint
from tinygpt import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent


class TrainedModelsTest(unittest.TestCase):
    def test_every_model_loads_and_its_text_is_here(self):
        models = sorted((ROOT / "trained").glob("*.pt"))
        self.assertGreaterEqual(len(models), 21)
        for path in models:
            with self.subTest(model=path.name):
                model, tok, ckpt = load_checkpoint(path)
                self.assertNotIn("optimizer", ckpt)            # kept small: weights only
                data = ckpt["history"]["data"]
                if data.startswith("data/downloads/"):
                    # Big downloaded texts aren't in git (stories-big.txt, books-big.txt):
                    # the script that makes them must be, so a fresh clone can rebuild them.
                    maker = {"stories-big.txt": "download_stories.py", "books-big.txt": "download_books.py"}
                    self.assertIn(Path(data).name, maker, f"{path.name}: no script makes {data}")
                    self.assertTrue((ROOT / "scripts" / maker[Path(data).name]).exists())
                else:
                    self.assertTrue((ROOT / data).exists(), f"{path.name} learned from {data}, which is missing")
                self.assertEqual(model.cfg.vocab_size, tok.vocab_size)

    def test_gpt2_chat_pieces_are_all_here(self):
        parts = checkpoint.pieces_of("checkpoints/gpt2-chat.pt")
        self.assertEqual([p.name for p in parts], [f"gpt2-chat.pt.part{i}" for i in range(len(parts))])
        self.assertTrue(all(p.stat().st_size < 50_000_000 for p in parts))   # GitHub's limit is 100 MB
        self.assertAlmostEqual(sum(p.stat().st_size for p in parts) / 1e6, 249.6, delta=1)


class PiecesTest(unittest.TestCase):
    def test_pieces_join_in_number_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "big").mkdir()
            data = bytes(range(256)) * 50
            chunks = [data[i:i + 1000] for i in range(0, len(data), 1000)]   # 13 pieces: part10 sorts after part9
            for i, chunk in enumerate(chunks):
                (tmp / "big" / f"big.pt.part{i}").write_bytes(chunk)
            old, checkpoint.PIECES = checkpoint.PIECES, tmp
            try:
                out = tmp / "out" / "big.pt"
                self.assertTrue(checkpoint.join_pieces(out))
                self.assertEqual(out.read_bytes(), data)
                self.assertFalse(checkpoint.join_pieces(tmp / "nothing.pt"))
            finally:
                checkpoint.PIECES = old

    def test_load_checkpoint_glues_pieces_when_the_file_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            whole = (ROOT / "checkpoints" / "shakespeare.pt").read_bytes()
            (tmp / "small").mkdir()
            for i in range(3):
                (tmp / "small" / f"small.pt.part{i}").write_bytes(whole[i * len(whole) // 3:(i + 1) * len(whole) // 3])
            old, checkpoint.PIECES = checkpoint.PIECES, tmp
            try:
                model, tok, _ = load_checkpoint(tmp / "small.pt")
            finally:
                checkpoint.PIECES = old
            self.assertEqual((tmp / "small.pt").read_bytes(), whole)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 826_368)


if __name__ == "__main__":
    unittest.main()
