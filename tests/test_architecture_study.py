"""Tests for lesson 11 (the architecture study): QK-norm, latent attention (MLA),
the JEPA side loss and scripts/ablate.py. Run: python -m unittest discover tests"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from tinygpt import GPT, GPTConfig, BPETokenizer  # noqa: E402
from tinygpt.model import LatentAttention  # noqa: E402
import ablate  # noqa: E402

SMALL = dict(vocab_size=50, block_size=32, n_layer=2, n_head=4, n_embd=32)
CONFIGS = {
    "qk-norm": GPTConfig.modern(**SMALL, qk_norm=True),
    "mla": GPTConfig.modern(**SMALL, attn="mla", mla_latent=16, mla_rope_dim=4),
    "mla, smaller latent": GPTConfig.modern(**SMALL, attn="mla", mla_latent=8, mla_rope_dim=2),
    "jepa": GPTConfig.modern(**SMALL, jepa_weight=0.5, jepa_span=4),
}


def model_for(name):
    torch.manual_seed(0)
    return GPT(CONFIGS[name]).eval()


class TestNewParts(unittest.TestCase):
    def test_fast_and_readable_attention_agree(self):
        x = torch.randint(0, 50, (2, 20))
        for name in CONFIGS:
            model = model_for(name)
            fast, _, _ = model(x)
            slow, _, maps = model(x, return_attention=True)
            self.assertTrue(torch.allclose(fast, slow, atol=1e-5), name)
            self.assertTrue(torch.allclose(maps[0].sum(-1), torch.ones(2, 4, 20), atol=1e-5), name)

    def test_causal(self):
        """Changing a later token must not change the scores at earlier positions."""
        for name in CONFIGS:
            model = model_for(name)
            x = torch.randint(0, 50, (1, 16))
            y = x.clone()
            y[0, 10] = (y[0, 10] + 1) % 50
            a, b = model(x)[0], model(y)[0]
            self.assertTrue(torch.allclose(a[0, :10], b[0, :10], atol=1e-5), name)

    def test_cache_gives_the_same_text_past_the_window(self):
        """Same text with and without the cache until the window fills, and no crash after it (60 tokens, 32-token window)."""
        for name in CONFIGS:
            model = model_for(name)
            prompt = torch.randint(0, 50, (1, 5))
            cached = list(model.generate(prompt, 60, temperature=0))
            plain = list(model.generate(prompt, 60, temperature=0, use_cache=False))
            self.assertEqual(cached[:27], plain[:27], name)   # identical until the window first fills

    def test_qk_norm_makes_scores_bounded(self):
        """With QK-norm, huge inputs can't make huge attention scores."""
        model = model_for("qk-norm")
        attn = model.blocks[0].attn
        x = torch.randn(1, 8, 32) * 1000
        q, k, _ = attn.qkv(x).split([32, 32, 32], dim=2)
        q = attn.q_norm(q.view(1, 8, 4, 8))
        self.assertTrue(torch.allclose(q.pow(2).mean(-1), torch.ones(1, 8, 4), atol=1e-3))

    def test_kv_cache_sizes(self):
        mha = GPTConfig.modern(**SMALL)
        self.assertEqual(mha.kv_cache_numbers_per_token(), 2 * 32 * 2)          # k and v, full width, 2 layers
        self.assertEqual(GPTConfig.modern(**SMALL, n_kv_head=1).kv_cache_numbers_per_token(), 2 * 8 * 2)
        self.assertEqual(CONFIGS["mla"].kv_cache_numbers_per_token(), (16 + 4) * 2)

    def test_mla_cache_really_holds_only_the_latent(self):
        model = model_for("mla")
        caches = [ablate_cache() for _ in model.blocks]
        model(torch.randint(0, 50, (1, 7)), caches=caches)
        self.assertEqual(tuple(caches[0].k.shape), (1, 1, 7, 16))  # latent c
        self.assertEqual(tuple(caches[0].v.shape), (1, 1, 7, 4))   # shared rotated key

    def test_mla_needs_rope(self):
        with self.assertRaises(AssertionError):
            LatentAttention(GPTConfig(**SMALL, attn="mla"))

    def test_old_checkpoints_still_load(self):
        """A config saved before lesson 11 has none of the new keys."""
        old = GPTConfig.modern(**SMALL).to_dict()
        for key in ("qk_norm", "attn", "mla_latent", "mla_rope_dim", "jepa_weight", "jepa_span"):
            old.pop(key)
        torch.manual_seed(0)
        a = GPT(GPTConfig(**old))
        b = GPT(GPTConfig.modern(**SMALL))
        b.load_state_dict(a.state_dict())   # same parameters, same names


def ablate_cache():
    from tinygpt.model import KVCache
    return KVCache()


class TestJepa(unittest.TestCase):
    def test_reported_loss_is_plain_next_token_loss_in_eval(self):
        model = model_for("jepa")
        x, y = torch.randint(0, 50, (2, 20)), torch.randint(0, 50, (2, 20))
        logits, loss, _ = model(x, y)
        self.assertAlmostEqual(loss.item(), F.cross_entropy(logits.view(-1, 50), y.view(-1)).item(), places=5)

    def test_training_adds_the_side_loss(self):
        model = model_for("jepa").train()
        model.cfg.dropout = 0.0
        x, y = torch.randint(0, 50, (2, 20)), torch.randint(0, 50, (2, 20))
        logits, loss, _ = model(x, y)
        plain = F.cross_entropy(logits.view(-1, 50), y.view(-1))
        self.assertAlmostEqual(loss.item(), plain.item() + 0.5 * model.last_jepa.item(), places=4)
        self.assertTrue(0.0 <= model.last_jepa.item() <= 2.0)   # 1 - cosine

    def test_target_is_the_mean_of_the_next_span_and_is_detached(self):
        model = model_for("jepa")
        model.jepa_head = torch.nn.Identity()          # guess = h itself, so the loss is easy to check
        h = torch.randn(1, 10, 32, requires_grad=True)
        loss = model.jepa_loss(h)
        future = torch.stack([h[0, t + 1: t + 5].mean(0) for t in range(6)])
        expected = (1 - F.cosine_similarity(h[0, :6], future, dim=-1)).mean()
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)
        loss.backward()
        self.assertTrue((h.grad[0, 6:] == 0).all())    # last positions are only targets: no gradient

    def test_short_text_has_no_side_loss(self):
        self.assertEqual(model_for("jepa").jepa_loss(torch.randn(1, 4, 32)).item(), 0.0)


class TestTrainFlags(unittest.TestCase):
    def test_recommended_arch_and_new_flags(self):
        sys.path.insert(0, str(ROOT))
        import train
        tok = BPETokenizer.train("hello world " * 50, 260)
        argv = sys.argv
        try:
            sys.argv = ["train.py", "--arch", "recommended", "--preset", "tiny"]
            cfg = train.build_config(tok, train.parse_args())
            self.assertTrue(cfg.qk_norm and cfg.norm == "rmsnorm" and cfg.pos == "rope")
            sys.argv = ["train.py", "--arch", "modern", "--attn", "mla", "--mla-latent", "16",
                        "--jepa-weight", "0.2", "--preset", "tiny"]
            args = train.parse_args()
            cfg = train.build_config(tok, args)
            self.assertEqual((cfg.attn, cfg.mla_latent, cfg.jepa_weight, cfg.qk_norm), ("mla", 16, 0.2, False))
            self.assertTrue(args.out.endswith("shakespeare-modern.pt"))
        finally:
            sys.argv = argv


class TestAblationScript(unittest.TestCase):
    def test_repeat_rate(self):
        self.assertEqual(ablate.repeat_rate("the cat sat on the mat today"), 0.0)
        loop = "and then he said " * 10
        self.assertGreater(ablate.repeat_rate(loop), 0.8)

    def test_every_variant_builds_at_about_the_same_size(self):
        args = ablate.parse_args([])
        ref = GPT(ablate.build("modern", 4096, args)[0]).num_params()
        about_parameters = {"modern+tied", "modern+gqa2", "modern+mqa", "modern+moe4",
                            "modern+mla64", "modern+mla128"}
        for name in ablate.VARIANTS:
            n = GPT(ablate.build(name, 4096, args)[0]).num_params()
            if name not in about_parameters:
                self.assertLess(abs(n / ref - 1), 0.06, f"{name}: {n:,} vs {ref:,}")

    def test_score_counts_every_token_once(self):
        torch.manual_seed(0)
        model = GPT(GPTConfig.modern(**SMALL)).eval()
        ids = torch.randint(0, 50, (101,), dtype=torch.int32)
        result = ablate.score(model, ids, chars=300)
        self.assertEqual(result["tokens"], 100)
        # with a window as long as the text, it is one plain forward pass
        long = GPT(GPTConfig.modern(**{**SMALL, "block_size": 128}))
        long.load_state_dict(model.state_dict(), strict=False)
        logits, _, _ = long.eval()(ids[:100].long()[None])
        exact = F.cross_entropy(logits[0], ids[1:].long(), reduction="sum").item()
        self.assertAlmostEqual(ablate.score(long, ids, 300)["loss_per_token"] * 100, exact, places=2)

    def test_a_tiny_study_runs_resumes_and_writes_a_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            text = (ROOT / "data" / "jekyll.txt").read_text()
            (tmp / "train.txt").write_text(text[:100_000])
            (tmp / "eval.txt").write_text(text[100_000:110_000])
            argv = ["--data", str(tmp / "train.txt"), "--eval-data", str(tmp / "eval.txt"), "--out", str(tmp),
                    "--vocab-size", "300", "--size", "n_layer=1,n_embd=32,n_head=4,block_size=32",
                    "--steps", "20", "--warmup", "5", "--batch-size", "4", "--jobs", "1",
                    "--variants", "modern", "modern+mla64", "--seeds", "1"]
            old = ablate.DOC, ablate.RESULTS, ablate.CHART
            ablate.DOC, ablate.RESULTS, ablate.CHART = tmp / "doc.md", tmp / "results.json", tmp / "chart.svg"
            (tmp / "doc.md").write_text("x\n<!-- table -->\n<!-- /table -->\ny\n")
            try:
                ablate.main(argv)
            finally:
                ablate.DOC, ablate.RESULTS, ablate.CHART = old
            result = json.loads((tmp / "results" / "modern-s1.json").read_text())
            self.assertEqual(result["curve"][-1]["step"], 20)
            self.assertGreater(result["bits_per_char"], 0)
            self.assertIn("modern+mla64", (tmp / "doc.md").read_text())
            self.assertIn("<svg", (tmp / "chart.svg").read_text())
            self.assertIsInstance(BPETokenizer.from_dict(json.loads((tmp / "tokenizer-300.json").read_text())),
                                  BPETokenizer)


if __name__ == "__main__":
    unittest.main()
