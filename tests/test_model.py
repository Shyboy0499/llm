"""
Checks that the model behaves like a transformer should.

    python -m unittest discover tests
"""

import unittest

import torch

from tinygpt import GPT, CharTokenizer, GPTConfig, sample_next


def small_model(**overrides):
    cfg = dict(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    cfg.update(overrides)
    torch.manual_seed(0)
    return GPT(GPTConfig(**cfg)).eval()


class TokenizerTest(unittest.TestCase):
    def test_round_trip(self):
        tok = CharTokenizer.from_text("hello world")
        self.assertEqual(tok.decode(tok.encode("hello")), "hello")
        self.assertEqual(tok.vocab_size, len(set("hello world")))

    def test_unknown_characters(self):
        tok = CharTokenizer.from_text("abc")
        with self.assertRaises(ValueError):
            tok.encode("abz")
        self.assertEqual(tok.encode("abz", skip_unknown=True), [0, 1])


class ModelTest(unittest.TestCase):
    def test_shapes(self):
        model = small_model()
        idx = torch.randint(0, 20, (3, 10))
        logits, loss, attn = model(idx, idx, return_attention=True)
        self.assertEqual(logits.shape, (3, 10, 20))
        self.assertEqual(loss.shape, ())
        self.assertEqual(len(attn), 2)
        self.assertEqual(attn[0].shape, (3, 2, 10, 10))

    def test_attention_rows_sum_to_one_and_ignore_the_future(self):
        model = small_model()
        _, _, attn = model(torch.randint(0, 20, (1, 8)), return_attention=True)
        for a in attn:
            torch.testing.assert_close(a.sum(-1), torch.ones(1, 2, 8))
            upper = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
            self.assertTrue((a[0, :, upper] == 0).all())

    def test_causal(self):
        """Changing a later token must not change predictions at earlier positions."""
        model = small_model()
        a = torch.randint(0, 20, (1, 12))
        b = a.clone()
        b[0, 8:] = (b[0, 8:] + 1) % 20
        la, _, _ = model(a)
        lb, _, _ = model(b)
        torch.testing.assert_close(la[0, :8], lb[0, :8])
        self.assertFalse(torch.allclose(la[0, 8:], lb[0, 8:]))

    def test_fast_and_readable_attention_agree(self):
        model = small_model()
        idx = torch.randint(0, 20, (2, 16))
        fast, _, _ = model(idx)
        readable, _, _ = model(idx, return_attention=True)
        torch.testing.assert_close(fast, readable, atol=1e-5, rtol=1e-4)

    def test_initial_loss_is_near_random_guessing(self):
        model = small_model()
        idx = torch.randint(0, 20, (8, 16))
        _, loss, _ = model(idx, torch.randint(0, 20, (8, 16)))
        self.assertAlmostEqual(loss.item(), torch.log(torch.tensor(20.0)).item(), delta=0.3)

    def test_can_memorise_one_batch(self):
        """If a model can't overfit a single batch, something is broken."""
        model = small_model().train()
        x = torch.randint(0, 20, (4, 16))
        y = torch.roll(x, -1, dims=1)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(200):
            _, loss, _ = model(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.2)

    def test_generate(self):
        model = small_model()
        out = list(model.generate(torch.zeros(1, 1, dtype=torch.long), 40, temperature=0.8, top_k=5))
        self.assertEqual(len(out), 40)  # runs past block_size by sliding the window
        self.assertTrue(all(0 <= t < 20 for t in out))

    def test_greedy_sampling_picks_the_max(self):
        logits = torch.tensor([[0.1, 3.0, 0.5]])
        self.assertEqual(sample_next(logits, temperature=0).item(), 1)


if __name__ == "__main__":
    unittest.main()
