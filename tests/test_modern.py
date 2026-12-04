"""Tests for lesson 3 (modern block) and lesson 4 (KV cache). Run: python -m unittest discover tests"""

import math
import unittest

import torch

from tinygpt import GPT, GPTConfig
from tinygpt.model import KVCache, RMSNorm, apply_rope, rope_tables

CONFIGS = {
    "gpt2": GPTConfig(vocab_size=50, block_size=32, n_layer=2, n_head=4, n_embd=32),
    "gpt2 + GQA": GPTConfig(vocab_size=50, block_size=32, n_layer=2, n_head=4, n_embd=32, n_kv_head=2),
    "modern": GPTConfig.modern(vocab_size=50, block_size=32, n_layer=2, n_head=4, n_embd=32),
    "modern + MQA": GPTConfig.modern(vocab_size=50, block_size=32, n_layer=2, n_head=4, n_embd=32, n_kv_head=1),
}


def model_for(name):
    torch.manual_seed(0)
    return GPT(CONFIGS[name]).eval()


class TestModernParts(unittest.TestCase):
    def test_rmsnorm_gives_unit_rms(self):
        x = torch.randn(3, 7, 16) * 5 + 2
        y = RMSNorm(16)(x)
        self.assertTrue(torch.allclose(y.pow(2).mean(-1), torch.ones(3, 7), atol=1e-4))

    def test_rope_keeps_length_and_depends_only_on_distance(self):
        cos, sin = rope_tables(16, 64)
        q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
        rot = lambda v, p: apply_rope(v, cos, sin, start=p)  # noqa: E731
        self.assertAlmostEqual(rot(q, 9).norm().item(), q.norm().item(), places=4)  # a rotation
        score = lambda i, j: (rot(q, i) * rot(k, j)).sum().item()  # noqa: E731
        self.assertAlmostEqual(score(5, 2), score(40, 37), places=4)   # same distance, same score
        self.assertNotAlmostEqual(score(5, 2), score(5, 4), places=2)  # different distance

    def test_swiglu_and_gqa_parameter_counts(self):
        full, gqa = GPT(CONFIGS["modern"]), GPT(CONFIGS["modern + MQA"])
        self.assertLess(gqa.num_params(), full.num_params())  # fewer key/value weights
        gpt2_mlp = sum(p.numel() for p in GPT(CONFIGS["gpt2"]).blocks[0].mlp.parameters())
        swiglu = sum(p.numel() for p in full.blocks[0].mlp.parameters())
        self.assertLess(abs(swiglu - gpt2_mlp) / gpt2_mlp, 0.1)  # 8/3 width keeps the size similar

    def test_every_config_trains_and_is_causal(self):
        for name in CONFIGS:
            model = model_for(name)
            x = torch.randint(0, 50, (2, 20))
            logits, _, _ = model(x)
            x2 = x.clone()
            x2[:, 12:] = torch.randint(0, 50, (2, 8))
            logits2, _, _ = model(x2)
            self.assertTrue(torch.allclose(logits[:, :12], logits2[:, :12], atol=1e-5), name)
            model.train()
            _, loss, _ = model(x, x)
            self.assertAlmostEqual(loss.item(), math.log(50), delta=0.3)
            loss.backward()

    def test_readable_and_fast_attention_agree(self):
        for name in CONFIGS:
            model = model_for(name)
            x = torch.randint(0, 50, (1, 24))
            a, _, maps = model(x, return_attention=True)
            b, _, _ = model(x)
            self.assertTrue(torch.allclose(a, b, atol=1e-5), name)
            self.assertTrue(torch.allclose(maps[0].sum(-1), torch.ones(1, 4, 24), atol=1e-5))


class TestKVCache(unittest.TestCase):
    def test_cached_logits_match_full_forward(self):
        for name in CONFIGS:
            model = model_for(name)
            x = torch.randint(0, 50, (2, 30))
            full, _, _ = model(x)
            caches = [KVCache() for _ in model.blocks]
            parts = [model(x[:, :10], caches=caches)[0]]
            parts += [model(x[:, t:t + 1], caches=caches)[0] for t in range(10, 30)]
            self.assertTrue(torch.allclose(full, torch.cat(parts, 1), atol=1e-5), name)
            self.assertEqual(caches[0].length, 30)

    def test_cached_generation_matches_uncached_within_the_window(self):
        for name in CONFIGS:
            model = model_for(name)
            prompt = torch.randint(0, 50, (1, 5))
            fast = list(model.generate(prompt, 27, temperature=0, use_cache=True))
            slow = list(model.generate(prompt, 27, temperature=0, use_cache=False))
            self.assertEqual(fast, slow, name)

    def test_cached_generation_runs_past_the_window(self):
        model = model_for("modern")
        out = list(model.generate(torch.zeros(1, 1, dtype=torch.long), 100, temperature=1.0, use_cache=True))
        self.assertEqual(len(out), 100)

    def test_cache_cannot_overflow(self):
        model = model_for("gpt2")
        caches = [KVCache() for _ in model.blocks]
        model(torch.zeros(1, 32, dtype=torch.long), caches=caches)
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, dtype=torch.long), caches=caches)


if __name__ == "__main__":
    unittest.main()
