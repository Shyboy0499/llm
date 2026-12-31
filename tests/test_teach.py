"""Lesson 10: LoRA and teach.py. Run: python -m unittest tests.test_teach

Everything here uses tiny random models, so nothing needs downloading."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from teach import examples_from, graded_loss, read_qa
from tinygpt.chat_template import IGNORE
from tinygpt.lora import LoRALinear, add_lora, lora_layers, lora_state, merge_lora
from tinygpt.model import GPT, GPTConfig


def tiny(**kw) -> GPT:
    torch.manual_seed(0)
    cfg = dict(vocab_size=40, block_size=24, n_layer=2, n_head=4, n_embd=32, dropout=0.0,
               norm="rmsnorm", mlp="swiglu", pos="rope", n_kv_head=2, qkv_bias=True, bias=False)
    cfg.update(kw)
    return GPT(GPTConfig(**cfg)).eval()


class TestLoRA(unittest.TestCase):
    def test_starts_as_the_original(self):
        m = tiny()
        x = torch.randint(0, 40, (2, 12))
        before = m(x)[0]
        add_lora(m, rank=4)
        self.assertTrue(torch.equal(before, m(x)[0]), "B starts at zero, so nothing changes yet")

    def test_only_the_add_on_trains(self):
        m = tiny()
        total = sum(p.numel() for p in m.parameters())
        params = add_lora(m, rank=4)
        self.assertEqual(len(list(lora_layers(m))), 2 * 5)   # qkv, proj, gate, up, down in 2 blocks
        self.assertTrue(all(p.requires_grad for p in params))
        frozen = [p for p in m.parameters() if not p.requires_grad]
        self.assertEqual(sum(p.numel() for p in frozen), total)
        # r * (in + out) numbers per layer
        qkv = m.blocks[0].attn.qkv
        self.assertIsInstance(qkv, LoRALinear)
        self.assertEqual(qkv.A.numel() + qkv.B.numel(), 4 * (qkv.base.in_features + qkv.base.out_features))
        self.assertEqual(set(lora_state(m)), {n for n, _ in m.named_parameters() if n.endswith((".A", ".B"))})

    def test_merge_gives_the_same_model(self):
        m = tiny()
        x = torch.randint(0, 40, (2, 12))
        params = add_lora(m, rank=4)
        opt = torch.optim.AdamW(params, lr=1e-2)
        for _ in range(10):
            loss = m(x, targets=x)[1]
            opt.zero_grad()
            loss.backward()
            opt.step()
        trained = m(x)[0]
        merge_lora(m)
        self.assertEqual(len(list(lora_layers(m))), 0)
        self.assertTrue(torch.allclose(m(x)[0], trained, atol=1e-5))
        self.assertEqual(set(m.state_dict()), set(tiny().state_dict()), "an ordinary checkpoint again")

    def test_works_on_a_half_precision_model(self):
        m = tiny().to(torch.bfloat16)
        params = add_lora(m, rank=4)
        self.assertEqual(params[0].dtype, torch.float32, "the add-on trains in float32")
        x = torch.randint(0, 40, (1, 8))
        loss = m(x, targets=x)[1]
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in params))


class TestTeach(unittest.TestCase):
    def test_graded_loss_matches_the_model(self):
        for kw in ({}, {"pos": "learned", "norm": "layernorm", "mlp": "gelu", "n_kv_head": None, "qkv_bias": False}):
            m = tiny(**kw)
            x = torch.randint(0, 40, (2, 10))
            y = torch.randint(0, 40, (2, 10))
            y[:, :6] = IGNORE          # the prompt isn't graded
            y[1, 9] = IGNORE           # nor is padding
            self.assertAlmostEqual(graded_loss(m, x, y).item(), m(x, targets=y)[1].item(), places=5)

    def test_read_qa_text(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "qa.txt"
            f.write_text("# a note\nQ: First?\nA: One.\n\nQ: Two\nlines?\nA: Yes,\n\nreally.\n\n# end\n")
            chats = read_qa(f)
        self.assertEqual([c["messages"][0]["content"] for c in chats], ["First?", "Two\nlines?"])
        self.assertEqual(chats[1]["messages"][1]["content"], "Yes,\n\nreally.")

    def test_read_qa_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "qa.jsonl"
            f.write_text(json.dumps({"question": "Q1", "answer": "A1"}) + "\n" +
                         json.dumps({"messages": [{"role": "user", "content": "Q2"},
                                                  {"role": "assistant", "content": "A2"}]}) + "\n")
            chats = read_qa(f)
        self.assertEqual([examples_from(c, True)[0][1:3] for c in chats], [("Q1", "A1"), ("Q2", "A2")])

    def test_only_marked_answers_from_chats(self):
        chat = {"file": "x.json", "system": "Be brief.", "messages": [
            {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4", "feedback": "corrected",
                                                   "original": "5"},
            {"role": "user", "content": "Thanks"}, {"role": "assistant", "content": "Bye", "feedback": "good"}]}
        got = examples_from(chat, every=False)
        self.assertEqual([(q, a) for _, q, a, _ in got], [("2+2?", "4"), ("Thanks", "Bye")])
        turns, _, _, system = got[1]
        self.assertEqual(turns, [("Hi", "Hello!"), ("2+2?", "4")], "earlier turns use your corrections")
        self.assertEqual(system, "Be brief.")
        self.assertEqual(len(examples_from(chat, every=True)), 3)


if __name__ == "__main__":
    unittest.main()
