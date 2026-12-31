"""Bugs found in a code review, one test each. Every test here failed before its fix.

Run: python -m unittest tests.test_review_fixes"""

import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tinygpt import BPETokenizer, CharTokenizer, save_checkpoint  # noqa: E402
from tinygpt.data import get_batch  # noqa: E402
from tinygpt.model import GPT, GPTConfig, next_token_probs, sample_next  # noqa: E402


class TestSampling(unittest.TestCase):
    def test_top_p_zero_keeps_the_best_token(self):
        # Before: every probability became NaN and sampling crashed (chat.py /topp 0).
        probs = next_token_probs(torch.tensor([[2.0, 1.0, 0.5]]), top_p=0.0)
        self.assertFalse(torch.isnan(probs).any())
        self.assertEqual(probs.tolist(), [[1.0, 0.0, 0.0]])
        self.assertEqual(sample_next(torch.tensor([[2.0, 1.0]]), 1.0, top_k=1, top_p=0.0).item(), 0)

    def test_top_k_zero_or_negative_means_off(self):
        # Before: top_k=0 raised IndexError, top_k=-1 "selected index k out of range".
        logits = torch.tensor([[2.0, 1.0, 0.5]])
        for k in (0, -1):
            self.assertTrue(torch.allclose(next_token_probs(logits, top_k=k), next_token_probs(logits)))


class TestKVCache(unittest.TestCase):
    def test_several_new_tokens_after_a_cached_prefix(self):
        # Not a bug, but untested: the masked path (start > 0 and T > 1) that
        # chat-style prefills use. Cached pieces must give the same scores.
        from tinygpt.model import KVCache
        torch.manual_seed(0)
        for cfg in (GPTConfig(vocab_size=13, block_size=16, n_layer=2, n_head=4, n_embd=16, dropout=0.0),
                    GPTConfig.modern(vocab_size=13, block_size=16, n_layer=2, n_head=4, n_kv_head=2,
                                     n_embd=16, dropout=0.0)):
            model = GPT(cfg).eval()
            idx = torch.randint(13, (2, 16))
            full, _, _ = model(idx)
            caches = [KVCache() for _ in model.blocks]
            parts = [model(idx[:, a:b], caches=caches)[0] for a, b in ((0, 5), (5, 11), (11, 16))]
            self.assertTrue(torch.allclose(torch.cat(parts, 1), full, atol=1e-5))


class TestMoE(unittest.TestCase):
    def test_router_learns_from_the_loss_with_one_expert_per_token(self):
        # Before: with top_k=1 the gate weight was renormalised to exactly 1.0,
        # so the router got no gradient from the main loss (only the balance loss).
        torch.manual_seed(0)
        model = GPT(GPTConfig(vocab_size=11, block_size=8, n_layer=2, n_head=2, n_embd=16,
                              moe_experts=4, moe_top_k=1, moe_aux=0.0, dropout=0.0))
        x = torch.randint(11, (4, 8))
        _, loss, _ = model(x, torch.roll(x, -1, 1))
        loss.backward()
        self.assertGreater(model.blocks[0].mlp.router.weight.grad.norm().item(), 1e-5)


class TestBatches(unittest.TestCase):
    def test_last_token_can_be_a_target_and_one_window_is_enough(self):
        # Before: the last token was never a target, and data of exactly
        # block_size + 1 tokens (one whole window) raised a RuntimeError.
        data = torch.arange(10, dtype=torch.int32)
        g = torch.Generator().manual_seed(0)
        seen = set()
        for _ in range(200):
            _, y = get_batch(data, 4, 8, generator=g)
            seen.update(y.flatten().tolist())
        self.assertIn(9, seen)
        x, y = get_batch(torch.arange(5), 4, 2)
        self.assertEqual(x.tolist(), [[0, 1, 2, 3]] * 2)
        self.assertEqual(y.tolist(), [[1, 2, 3, 4]] * 2)
        with self.assertRaises(ValueError):
            get_batch(torch.arange(4), 4, 2)    # no whole window: a clear error


class TestChatAppFixes(unittest.TestCase):
    """The chat window's server, with a tiny character model."""

    @classmethod
    def setUpClass(cls):
        import chat_app
        cls.chat_app = chat_app
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        torch.manual_seed(0)
        tok = CharTokenizer("abcdefghijklmnopqrstuvwxyz .,!?\n")
        model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=2, n_embd=16))
        cls.ckpt = tmp / "tiny.pt"
        save_checkpoint(cls.ckpt, model, tok, about={"name": "Tiny", "mode": "continue"})
        cls.saved = chat_app.CHATS, getattr(chat_app.Handler, "models", None), getattr(chat_app.Handler, "engine", None)
        chat_app.CHATS = tmp / "chats"
        chat_app.Handler.models = [chat_app.describe(cls.ckpt)]
        chat_app.Handler.engine = chat_app.Engine(str(cls.ckpt), "cpu", half=False)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), chat_app.Handler)
        cls.port = cls.server.server_address[1]
        cls.url = f"http://127.0.0.1:{cls.port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.chat_app.CHATS, cls.chat_app.Handler.models, cls.chat_app.Handler.engine = cls.saved
        cls.tmp.cleanup()

    def call(self, path, body=None, method=None, headers=None, raw=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        req = urllib.request.Request(self.url + path, data=data, method=method or ("POST" if data else "GET"),
                                     headers=headers or {})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def test_characters_the_model_never_saw_are_skipped(self):
        # Before: {"error": "ValueError: characters not in the vocabulary: ['é']"}
        raw = self.call("/api/chat", {"messages": [{"role": "user", "content": "café ✨ <|"}], "length": 5})
        lines = [json.loads(line) for line in raw.decode().splitlines()]
        self.assertNotIn("error", lines[-1])
        self.assertEqual(lines[-1]["tokens"], 5)

    def test_a_failed_model_switch_keeps_the_old_model(self):
        # Before: the engine was left with model None, and every later request failed.
        real = self.chat_app.load_checkpoint

        def load(path, *a, **kw):
            if Path(path).name == "big.pt":
                raise MemoryError("out of memory")
            return real(path, *a, **kw)
        big = dict(self.chat_app.Handler.models[0], path=str(Path(self.tmp.name) / "big.pt"))
        self.chat_app.Handler.models.append(big)
        try:
            with mock.patch.object(self.chat_app, "load_checkpoint", side_effect=load):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    self.call("/api/model", {"path": big["path"]})
        finally:
            self.chat_app.Handler.models.remove(big)
        self.assertEqual(e.exception.code, 500)
        info = json.loads(self.call("/api/info"))
        self.assertEqual(info["model"]["name"], "Tiny")
        raw = self.call("/api/chat", {"messages": [{"role": "user", "content": "hello"}], "length": 3})
        self.assertTrue(json.loads(raw.decode().splitlines()[-1])["done"])

    def test_half_an_emoji_does_not_wipe_a_saved_chat(self):
        # The page cut titles at 60 UTF-16 units, which can leave half an
        # emoji: JSON "\ud83d". Before: the file was emptied, then writing failed.
        chat = {"id": "emoji", "title": "ok", "messages": [{"role": "user", "content": "hi"}]}
        self.call("/api/chats/emoji", chat)
        raw = b'{"id": "emoji", "title": "x\\ud83d", "messages": [{"role": "user", "content": "hi"}]}'
        self.call("/api/chats/emoji", raw=raw)
        saved = json.loads(self.call("/api/chats/emoji"))
        self.assertEqual(saved["messages"], chat["messages"])
        self.assertTrue(saved["title"].startswith("x"))

    def test_bad_json_gets_a_400(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call("/api/chats/bad", raw=b"{not json")
        self.assertEqual(e.exception.code, 400)

    def test_other_websites_cannot_use_the_server(self):
        # Before: any page the user visited could POST here (a "simple" request
        # needs no CORS check) and plant chats that teach.py trains on.
        chat = {"id": "evil", "title": "evil", "messages": [{"role": "user", "content": "hi"}]}
        for headers in ({"Origin": "http://evil.example", "Content-Type": "text/plain"},
                        {"Host": f"rebind.evil.example:{self.port}"}):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.call("/api/chats/evil", chat, headers=headers)
            self.assertEqual(e.exception.code, 403)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call("/api/chats", headers={"Host": "rebind.evil.example"})
        self.assertEqual(e.exception.code, 403)
        self.assertFalse((self.chat_app.CHATS / "evil.json").exists())
        # The page itself (same origin) still works.
        self.call("/api/chats/mine", chat, headers={"Origin": self.url})
        self.call("/api/chats/mine", method="DELETE", headers={"Origin": f"http://localhost:{self.port}"})


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestPageMarkdown(unittest.TestCase):
    def run_inline(self, text):
        page = (ROOT / "chat_app" / "page.html").read_text(encoding="utf-8")
        fn = re.search(r"function inline\(s\) \{.*?\n\}\n", page, re.S).group(0)
        js = fn + f"\nconsole.log(inline({json.dumps(text)}));"
        return subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout.strip()

    def test_stars_inside_code_stay_stars(self):
        # Before: "<code>a<em>b</code> and </em>c*" (tags mis-nested, star lost).
        self.assertEqual(self.run_inline("`a*b` and *c*"), "<code>a*b</code> and <em>c</em>")
        self.assertEqual(self.run_inline("**bold** `int *p`"), "<strong>bold</strong> <code>int *p</code>")


class TestChatCli(unittest.TestCase):
    def test_assistant_mode_on_a_character_model_survives_two_turns(self):
        # Before: the second turn's length check encoded "<|user|>" without
        # skipping unknown characters, and chat.py exited with a ValueError.
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace

        import chat
        torch.manual_seed(0)
        tok = CharTokenizer("abcdefghijklmnopqrstuvwxyz .,!?\n")
        model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=2, n_embd=16))
        model.eval()
        args = SimpleNamespace(temperature=1.0, top_k=None, top_p=1.0, length=5, mode="assistant",
                               name="you", repetition_penalty=1.0)
        session = chat.Session(model, tok, "cpu", args)
        with redirect_stdout(io.StringIO()):
            session.turn("hello")
            session.turn("again")
        self.assertEqual(len(session.turns), 2)


class TestTeach(unittest.TestCase):
    def test_a_system_message_inside_messages_is_kept(self):
        # Before: read_qa only looked at a top-level "system", so the usual
        # chat-dataset layout lost its system prompt.
        import teach
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.jsonl"
            f.write_text(json.dumps({"messages": [{"role": "system", "content": "You are Pip."},
                                                  {"role": "user", "content": "Hi"},
                                                  {"role": "assistant", "content": "Bonjour"}]}) + "\n")
            convo = teach.read_qa(f)[0]
        self.assertEqual(teach.examples_from(convo, every=True), [([], "Hi", "Bonjour", "You are Pip.")])


class TestSftCache(unittest.TestCase):
    def test_the_cache_belongs_to_one_tokenizer(self):
        # Before: the cache was named only by --max-tokens, so a second
        # tokenizer silently got the first one's ids.
        import sft
        a = BPETokenizer.train("hello world " * 50, 300)
        a = BPETokenizer(a.merges, a.pattern, special_tokens={"<|endoftext|>": 300})
        b = BPETokenizer([], special_tokens={"<|endoftext|>": 256})
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "dolly.jsonl"
            data.write_text(json.dumps({"instruction": "Say hello world", "context": "",
                                        "response": "hello world"}) + "\n")
            first = sft.load_examples(data, a, 256)
            second = sft.load_examples(data, b, 256)
        self.assertLess(max(max(ids) for ids, _ in second), b.vocab_size)
        self.assertNotEqual(first, second)


class TestAdditionQuiz(unittest.TestCase):
    def test_sums_are_distinct_and_the_search_ends(self):
        # Before: sums were drawn with replacement (the same 4 sums printed 20
        # times as "20 sums the model never saw"), and the loop never ended
        # when fewer than n unseen sums existed.
        from addition_quiz import pick_unseen
        question = lambda a, b: f"{a}+{b}="                       # noqa: E731
        seen = {f"{a}+{b}" for a in range(10) for b in range(10)} - {"1+2", "3+4"}
        sums = pick_unseen(random.Random(0), 10, 20, question, seen)
        self.assertEqual(sorted(sums), [(1, 2), (3, 4)])
        many = pick_unseen(random.Random(0), 100, 50, question, set())
        self.assertEqual(len(set(many)), 50)


class TestMoeLab(unittest.TestCase):
    def test_route_long_routes_every_token(self):
        # Before: a last window of one token was skipped (17 ids -> 16 routed).
        import moe_lab
        model = GPT(GPTConfig(vocab_size=11, block_size=8, n_layer=1, n_head=2, n_embd=16, moe_experts=4))
        model.eval()
        for n in (16, 17, 18):
            self.assertEqual(len(moe_lab.route_long(model, [i % 11 for i in range(n)])[0]), n)


class TestGPT2Split(unittest.TestCase):
    def test_numbers_that_are_not_digits_are_numbers(self):
        # GPT-2's rule is \p{L}+ and \p{N}+. Python's \w counts ², ½ and ₂ as
        # letters, so before: ['10', '²', ' km²'] instead of GPT-2's cut.
        from tinygpt.bpe import gpt2_split_pattern
        split = re.compile(gpt2_split_pattern()).findall
        self.assertEqual(split("10² km²"), ["10²", " km", "²"])
        self.assertEqual(split("H₂O x½"), ["H", "₂", "O", " x", "½"])
        self.assertEqual(split("Hello, world! It's 2024."), ["Hello", ",", " world", "!", " It", "'s", " 2024", "."])
        rng = random.Random(0)
        for _ in range(500):    # nothing is ever dropped
            text = "".join(rng.choice("ab ,.'s\n\t12²½xé😀_-") for _ in range(30))
            self.assertEqual("".join(split(text)), text)


if __name__ == "__main__":
    unittest.main()
