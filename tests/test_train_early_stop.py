"""train.py --keep-best and --patience: a model that starts learning its text by
heart stops early, and the best model so far is saved next to the last one."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class EarlyStopTest(unittest.TestCase):
    def test_stops_early_and_keeps_the_best_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = Path(tmp) / "small.txt"
            text.write_text((ROOT / "data" / "shakespeare.txt").read_text(encoding="utf-8")[:6000], encoding="utf-8")
            out = Path(tmp) / "small.pt"
            subprocess.run([sys.executable, "train.py", "--data", str(text), "--preset", "tiny",
                            "--n-embd", "128", "--max-iters", "3000", "--eval-interval", "50", "--eval-iters", "4",
                            "--sample-interval", "100000", "--keep-best", "--patience", "2", "--out", str(out)],
                           cwd=ROOT, check=True, capture_output=True, text=True)
            history = json.loads(out.with_suffix(".json").read_text())
            best = history["best"]
            self.assertLess(history["steps"][-1], 3000, "should have stopped before the last step")
            self.assertEqual(history["steps"][-1] - best["step"], 2 * 50)
            self.assertEqual(best["val"], min(history["val"]))
            import torch
            saved = torch.load(out.with_name("small-best.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(saved["step"], best["step"])


if __name__ == "__main__":
    unittest.main()
