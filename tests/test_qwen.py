"""Lesson 9: Qwen2.5 in tinygpt's own code. Run: python -m unittest tests.test_qwen

The architecture tests need nothing downloaded: they build a tiny random
Qwen-shaped model and compare tinygpt with a short, separate implementation
of Qwen's own formulas (written the way Hugging Face's code does it). The
tokenizer and real-model tests run only after scripts/download_qwen.py.
"""

import math
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from tinygpt import BPETokenizer, load_checkpoint
from tinygpt.chat_template import chatml_text
from tinygpt.model import GPT, GPTConfig, penalize_repeats
from tinygpt.qwen import DEFAULT_SYSTEM, qwen_tokenizer, rope_order, to_tinygpt

ROOT = Path(__file__).resolve().parent.parent
QWEN = ROOT / "models" / "qwen2.5-0.5b-instruct"
CHAT = ROOT / "checkpoints" / "qwen-chat.pt"


def random_qwen(cfg: GPTConfig, seed: int = 0) -> dict[str, torch.Tensor]:
    """Weights with Qwen's names and shapes, filled with random numbers."""
    g = torch.Generator().manual_seed(seed)
    hd, C, H = cfg.n_embd // cfg.n_head, cfg.n_embd, cfg.mlp_hidden

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.2

    w = {"model.embed_tokens.weight": r(cfg.vocab_size, C), "model.norm.weight": 1 + r(C)}
    if not cfg.tie_embeddings:   # bigger Qwens (7B) have a separate output table
        w["lm_head.weight"] = r(cfg.vocab_size, C)
    for i in range(cfg.n_layer):
        a = f"model.layers.{i}."
        w |= {a + "input_layernorm.weight": 1 + r(C), a + "post_attention_layernorm.weight": 1 + r(C),
              a + "self_attn.q_proj.weight": r(cfg.n_head * hd, C), a + "self_attn.q_proj.bias": r(cfg.n_head * hd),
              a + "self_attn.k_proj.weight": r(cfg.kv_heads * hd, C), a + "self_attn.k_proj.bias": r(cfg.kv_heads * hd),
              a + "self_attn.v_proj.weight": r(cfg.kv_heads * hd, C), a + "self_attn.v_proj.bias": r(cfg.kv_heads * hd),
              a + "self_attn.o_proj.weight": r(C, cfg.n_head * hd),
              a + "mlp.gate_proj.weight": r(H, C), a + "mlp.up_proj.weight": r(H, C), a + "mlp.down_proj.weight": r(C, H)}
    return w


def reference_qwen(w: dict, cfg: GPTConfig, ids: torch.Tensor) -> torch.Tensor:
    """Qwen2's forward pass, written independently of tinygpt: RoPE on the two
    halves of each head ("rotate_half"), as in Qwen's released code."""
    hd, nh, nkv = cfg.n_embd // cfg.n_head, cfg.n_head, cfg.kv_heads
    T = ids.shape[1]

    def rms(x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g

    inv = 1.0 / (cfg.rope_base ** (torch.arange(0, hd, 2).float() / hd))
    ang = torch.outer(torch.arange(T).float(), inv)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()

    def rotate_half(x):
        return torch.cat([-x[..., hd // 2:], x[..., : hd // 2]], -1)

    x = w["model.embed_tokens.weight"][ids]
    for i in range(cfg.n_layer):
        a = f"model.layers.{i}."
        h = rms(x, w[a + "input_layernorm.weight"])
        q = F.linear(h, w[a + "self_attn.q_proj.weight"], w[a + "self_attn.q_proj.bias"]).view(1, T, nh, hd).transpose(1, 2)
        k = F.linear(h, w[a + "self_attn.k_proj.weight"], w[a + "self_attn.k_proj.bias"]).view(1, T, nkv, hd).transpose(1, 2)
        v = F.linear(h, w[a + "self_attn.v_proj.weight"], w[a + "self_attn.v_proj.bias"]).view(1, T, nkv, hd).transpose(1, 2)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        k, v = k.repeat_interleave(nh // nkv, 1), v.repeat_interleave(nh // nkv, 1)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        att = att.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
        x = x + F.linear((att @ v).transpose(1, 2).reshape(1, T, -1), w[a + "self_attn.o_proj.weight"])
        h = rms(x, w[a + "post_attention_layernorm.weight"])
        x = x + F.linear(F.silu(F.linear(h, w[a + "mlp.gate_proj.weight"])) * F.linear(h, w[a + "mlp.up_proj.weight"]),
                         w[a + "mlp.down_proj.weight"])
    return rms(x, w["model.norm.weight"]) @ w.get("lm_head.weight", w["model.embed_tokens.weight"]).T


TINY = GPTConfig(vocab_size=97, block_size=64, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, dropout=0.0,
                 norm="rmsnorm", mlp="swiglu", pos="rope", bias=False, qkv_bias=True, rope_base=1e6,
                 mlp_hidden=88, tie_embeddings=True)


class TestQwenArchitecture(unittest.TestCase):
    def test_rope_order_pairs_the_halves(self):
        self.assertEqual(rope_order(8).tolist(), [0, 4, 1, 5, 2, 6, 3, 7])

    def test_tinygpt_computes_what_qwen_computes(self):
        w = random_qwen(TINY)
        model = GPT(TINY).eval()
        model.load_state_dict(to_tinygpt(w, TINY))
        ids = torch.randint(0, TINY.vocab_size, (1, 40), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            ours, _, _ = model(ids)
        self.assertLess((ours - reference_qwen(w, TINY, ids)).abs().max().item(), 1e-4)

    def test_separate_output_table(self):
        cfg = GPTConfig(**{**TINY.to_dict(), "tie_embeddings": False})
        w = random_qwen(cfg, 3)
        model = GPT(cfg).eval()
        model.load_state_dict(to_tinygpt(w, cfg))
        ids = torch.randint(0, cfg.vocab_size, (1, 20), generator=torch.Generator().manual_seed(4))
        with torch.no_grad():
            ours, _, _ = model(ids)
        self.assertLess((ours - reference_qwen(w, cfg, ids)).abs().max().item(), 1e-4)

    def test_only_the_qkv_layer_has_a_bias(self):
        model = GPT(TINY)
        self.assertIsNotNone(model.blocks[0].attn.qkv.bias)
        self.assertIsNone(model.blocks[0].attn.proj.bias)
        self.assertEqual(model.blocks[0].mlp.up.out_features, 88)

    def test_kv_cache_gives_the_same_text(self):
        model = GPT(TINY).eval()
        model.load_state_dict(to_tinygpt(random_qwen(TINY, 2), TINY))
        prompt = torch.tensor([[1, 2, 3, 4, 5]])
        fast = list(model.generate(prompt, 30, temperature=0))
        slow = list(model.generate(prompt, 30, temperature=0, use_cache=False))
        self.assertEqual(fast, slow)

    def test_repetition_penalty_lowers_tokens_already_seen(self):
        logits = torch.tensor([[2.0, -2.0, 1.0, 0.5]])
        out = penalize_repeats(logits, torch.tensor([[0, 1, 0]]), 2.0)
        self.assertEqual(out.tolist(), [[1.0, -4.0, 1.0, 0.5]])   # 0 and 1 seen; 2 and 3 untouched


class TestTokenizerExtras(unittest.TestCase):
    def test_special_tokens_in_the_text_become_one_token(self):
        tok = BPETokenizer([], special_tokens={"<|im_start|>": 256, "<|im_end|>": 257})
        self.assertEqual(tok.encode("a<|im_start|>b<|im_end|>"), [97, 256, 98, 257])
        self.assertEqual(tok.decode([97, 256, 98, 257]), "a<|im_start|>b<|im_end|>")

    def test_nfc_makes_both_spellings_of_e_acute_match(self):
        tok = BPETokenizer([], normalize="NFC")
        self.assertEqual(tok.encode("e\u0301"), tok.encode("\u00e9"))
        self.assertEqual(BPETokenizer.from_dict(tok.to_dict()).normalize, "NFC")

    def test_chatml_layout(self):
        text = chatml_text([("Hi", "Hello!")], "And you?", "Be brief.")
        self.assertEqual(text, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                               "<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nAnd you?<|im_end|>\n"
                               "<|im_start|>assistant\n")


@unittest.skipUnless((QWEN / "vocab.json").exists(), "Qwen not downloaded (python scripts/download_qwen.py)")
class TestQwenTokenizer(unittest.TestCase):
    def test_same_ids_as_qwens_own_tokenizer(self):
        tok = qwen_tokenizer(QWEN)
        # from Hugging Face's tokenizers library, with Qwen's tokenizer.json
        self.assertEqual(tok.encode("Hello, world!"), [9707, 11, 1879, 0])
        self.assertEqual(tok.encode("In 2024, 17×23=391."),
                         [641, 220, 17, 15, 17, 19, 11, 220, 16, 22, 17568, 17, 18, 28, 18, 24, 16, 13])
        self.assertEqual(tok.encode("Café ½ 你好 😀"), [34, 2577, 963, 220, 26062, 220, 108386, 90316])
        self.assertEqual(tok.encode("def f(x):\n    return x"), [750, 282, 2075, 982, 262, 470, 856])
        self.assertEqual(tok.encode("<|im_start|>user"), [151644, 872])


@unittest.skipUnless(CHAT.exists(), "no checkpoints/qwen-chat.pt (python scripts/convert_qwen.py)")
class TestQwenChat(unittest.TestCase):
    def test_answers_like_qwens_own_code(self):
        model, tok, ckpt = load_checkpoint(CHAT)
        ids = torch.tensor([tok.encode(chatml_text([], "What is the capital of France?", DEFAULT_SYSTEM))])
        answer = list(model.generate(ids, 8, temperature=0))
        self.assertEqual(tok.decode(answer), "The capital of France is Paris.<|im_end|>")
        self.assertEqual(ckpt["about"]["template"], "chatml")


if __name__ == "__main__":
    unittest.main()
