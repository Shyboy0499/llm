"""Tests for lesson 8 (mixture of experts). Run: python -m unittest discover tests"""

import unittest

import torch

from tinygpt import GPT, GPTConfig
from tinygpt.model import MoE

CFG = dict(vocab_size=50, block_size=32, n_layer=2, n_head=4, n_embd=32, dropout=0.0)


class TestMoE(unittest.TestCase):
    def test_each_token_goes_to_top_k_experts(self):
        torch.manual_seed(0)
        moe = MoE(GPTConfig(**CFG, moe_experts=6, moe_top_k=2))
        out = moe(torch.randn(3, 5, 32))
        self.assertEqual(out.shape, (3, 5, 32))
        choice = moe.last_choice
        self.assertEqual(choice.shape, (3, 5, 2))
        self.assertTrue((choice[..., 0] != choice[..., 1]).all())   # two different experts

    def test_one_expert_is_just_an_mlp(self):
        torch.manual_seed(0)
        moe = MoE(GPTConfig(**CFG, moe_experts=1, moe_top_k=1))
        x = torch.randn(2, 4, 32)
        self.assertTrue(torch.allclose(moe(x), moe.experts[0](x), atol=1e-6))

    def test_balance_loss_is_one_when_perfectly_even(self):
        torch.manual_seed(0)
        moe = MoE(GPTConfig(**CFG, moe_experts=4, moe_top_k=1))
        torch.nn.init.zeros_(moe.router.weight)   # every expert equally likely...
        moe(torch.randn(1, 8, 32))
        self.assertGreaterEqual(moe.aux_loss.item(), 1.0 - 1e-6)  # ...1 is the minimum

    def test_moe_model_trains_generates_and_counts_active_parameters(self):
        for mlp in ("gelu", "swiglu"):
            torch.manual_seed(0)
            dense = GPT(GPTConfig(**CFG, mlp=mlp))
            model = GPT(GPTConfig(**CFG, mlp=mlp, moe_experts=8, moe_top_k=2, moe_shared=0))
            self.assertGreater(model.num_params(), 3 * dense.num_params() // 2)
            # each token does about the same work as in the dense model
            self.assertLess(abs(model.active_params() - dense.num_params()) / dense.num_params(), 0.05)
            x = torch.randint(0, 50, (2, 20))
            model.train()
            _, loss, _ = model(x, x)
            loss.backward()
            self.assertIsNotNone(model.blocks[0].mlp.router.weight.grad)
            model.eval()
            prompt = torch.randint(0, 50, (1, 4))
            fast = list(model.generate(prompt, 20, temperature=0, use_cache=True))
            slow = list(model.generate(prompt, 20, temperature=0, use_cache=False))
            self.assertEqual(fast, slow)


class TestMoeLab(unittest.TestCase):
    def test_every_view_runs(self):
        import contextlib
        import io
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import moe_lab
        from tinygpt.tokenizer import CharTokenizer

        tok = CharTokenizer.from_text("the cat sat on the mat. ")
        torch.manual_seed(0)
        cfg = dict(CFG, vocab_size=tok.vocab_size)
        model = GPT(GPTConfig(**cfg, moe_experts=4, moe_top_k=2)).eval()
        ids = tok.encode("the cat sat on the mat. " * 6)
        choices = moe_lab.route_long(model, ids)
        self.assertEqual(len(choices), 2)
        self.assertEqual(choices[0].shape, (len(ids), 2))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            moe_lab.show_route(tok, ids[:32], moe_lab.route(model, ids[:32]), 4)
            moe_lab.show_usage(ids, choices, 4, 2)
            moe_lab.show_experts(tok, ids, choices, 2, 4)
            moe_lab.show_contexts(tok, ids, choices, 2, None)
            moe_lab.show_contexts(tok, ids, choices, 1, "a")
        self.assertIn("contexts", out.getvalue())
        # a router that always picks the same expert for the same token follows it 100%
        self.assertEqual(moe_lab.follows_token([1, 2, 1, 2], torch.tensor([3, 0, 3, 0])), 1.0)
        self.assertEqual(moe_lab.follows_token([1, 1, 1, 1], torch.tensor([3, 3, 0, 1])), 0.5)


if __name__ == "__main__":
    unittest.main()
