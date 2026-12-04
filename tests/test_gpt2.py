"""Tests for lesson 6 (loading GPT-2). Run: python -m unittest discover tests

The last test runs the real GPT-2 only if it has been downloaded
(python scripts/download_gpt2.py); the others build tiny fake files.
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import torch

from tinygpt import GPT, GPTConfig, load_checkpoint, next_token_probs, save_checkpoint
from tinygpt.gpt2 import bytes_to_unicode, gpt2_tokenizer, load_gpt2, read_safetensors

ROOT = Path(__file__).resolve().parent.parent
GPT2 = ROOT / "models" / "gpt2"


class TestLesson6Parts(unittest.TestCase):
    def test_top_p_keeps_the_smallest_set_that_covers_p(self):
        probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
        out = next_token_probs(probs.log(), top_p=0.75)
        self.assertTrue(torch.allclose(out, torch.tensor([0.625, 0.375, 0.0, 0.0])))
        out = next_token_probs(probs.log(), top_p=0.4)   # the top token alone is enough
        self.assertTrue(torch.allclose(out, torch.tensor([1.0, 0.0, 0.0, 0.0])))

    def test_tied_embeddings_share_one_matrix_and_survive_saving(self):
        cfg = GPTConfig(vocab_size=40, block_size=16, n_layer=1, n_head=2, n_embd=16,
                        tie_embeddings=True, mlp="gelu_tanh")
        model = GPT(cfg)
        self.assertIs(model.lm_head.weight, model.tok_emb.weight)
        untied = GPT(GPTConfig(vocab_size=40, block_size=16, n_layer=1, n_head=2, n_embd=16))
        self.assertEqual(untied.num_params() - model.num_params(), 40 * 16)
        from tinygpt import CharTokenizer
        with tempfile.TemporaryDirectory() as d:
            save_checkpoint(Path(d) / "m.pt", model, CharTokenizer("abc"))
            loaded, _, _ = load_checkpoint(Path(d) / "m.pt")
        self.assertIs(loaded.lm_head.weight, loaded.tok_emb.weight)
        x = torch.randint(0, 40, (1, 10))
        self.assertTrue(torch.allclose(model.eval()(x)[0], loaded(x)[0]))

    def test_read_safetensors(self):
        tensors = {"a": torch.arange(6, dtype=torch.float32).view(2, 3), "b": torch.tensor([1.5, -2.0])}
        header, data = {}, b""
        for name, t in tensors.items():
            raw = t.numpy().tobytes()
            header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [len(data), len(data) + len(raw)]}
            data += raw
        text = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.safetensors"
            path.write_bytes(struct.pack("<Q", len(text)) + text + data)
            back = read_safetensors(path)
        for name, t in tensors.items():
            self.assertTrue(torch.equal(back[name], t))

    def test_byte_stand_ins(self):
        m = bytes_to_unicode()
        self.assertEqual(len(set(m.values())), 256)
        self.assertEqual(m[ord(" ")], "Ġ")
        self.assertEqual(m[ord("\n")], "Ċ")
        self.assertEqual(m[ord("a")], "a")

    def test_tokenizer_from_gpt2_style_files(self):
        m = bytes_to_unicode()
        order = sorted(range(256), key=lambda b: (ord(m[b]) >= 256, ord(m[b])))  # printable first
        vocab = {m[b]: i for i, b in enumerate(order)}
        merges = [("Ġ", "t"), ("h", "e"), ("Ġt", "he")]
        for r, (a, b) in enumerate(merges):
            vocab[a + b] = 256 + r
        vocab["<|endoftext|>"] = 256 + len(merges)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "vocab.json").write_text(json.dumps(vocab))
            (Path(d) / "merges.txt").write_text("#version: 0.2\n" + "\n".join(" ".join(p) for p in merges) + "\n")
            tok = gpt2_tokenizer(d)
        ids = tok.encode("the the")
        self.assertEqual(ids, [vocab["t"], 257, 258])  # 't' 'he' ' the'
        self.assertEqual(tok.decode(ids), "the the")
        self.assertEqual(tok.special_tokens, {"<|endoftext|>": 259})
        self.assertEqual(tok.decode([259]), "<|endoftext|>")


@unittest.skipUnless((GPT2 / "model.safetensors").exists(), "GPT-2 not downloaded (scripts/download_gpt2.py)")
class TestRealGPT2(unittest.TestCase):
    def test_matches_published_gpt2_behaviour(self):
        model, tok = load_gpt2(GPT2)
        self.assertEqual(model.num_params(), 124_439_808)
        self.assertEqual(tok.encode("Hello world"), [15496, 995])
        self.assertEqual(tok.encode("Hello, my name is"), [15496, 11, 616, 1438, 318])
        ids = torch.tensor([tok.encode("I enjoy walking with my cute dog")])
        text = tok.decode(model.generate(ids, 13, temperature=0))
        self.assertEqual(text, ", but I'm not sure if I'll ever be able to")


if __name__ == "__main__":
    unittest.main()
