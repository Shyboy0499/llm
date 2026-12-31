"""Lesson 10: the chat window's server. Run: python -m unittest tests.test_chat_app

Starts chat_app.py's real server on a free port, with a tiny random model, and
talks to it the way the page does. Nothing needs downloading."""

import json
import string
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch

import chat_app
from tinygpt import CharTokenizer, save_checkpoint
from tinygpt.model import GPT, GPTConfig


class TestChatApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        torch.manual_seed(0)
        tok = CharTokenizer("abcdefghijklmnopqrstuvwxyz .,!?\n")
        model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=2, n_embd=16))
        cls.ckpt = tmp / "tiny.pt"
        save_checkpoint(cls.ckpt, model, tok, about={"name": "Tiny", "mode": "continue"})
        chat_app.CHATS = tmp / "chats"
        chat_app.Handler.models = [chat_app.describe(cls.ckpt)]
        chat_app.Handler.engine = chat_app.Engine(str(cls.ckpt), "cpu", half=False)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), chat_app.Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def call(self, path, body=None, method=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method or ("POST" if data else "GET"))
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def test_page_and_info(self):
        self.assertIn(b"<title>tinygpt chat</title>", self.call("/"))
        info = json.loads(self.call("/api/info"))
        self.assertEqual(info["model"]["name"], "Tiny")
        self.assertEqual(info["model"]["mode"], "continue")

    def test_answer_streams_token_by_token(self):
        raw = self.call("/api/chat", {"messages": [{"role": "user", "content": "hello"}],
                                      "temperature": 1.0, "length": 12})
        lines = [json.loads(line) for line in raw.decode().splitlines()]
        tokens, done = lines[:-1], lines[-1]
        self.assertEqual(done["done"], True)
        self.assertEqual(done["tokens"], len(tokens), 12)
        for t in tokens:
            self.assertIn(t["t"], "abcdefghijklmnopqrstuvwxyz .,!?\n")
            self.assertGreater(t["p"], 0)
            alternatives = [p for _, p in t["alts"]]
            self.assertEqual(alternatives, sorted(alternatives, reverse=True))
            self.assertLessEqual(sum(alternatives), 1.0001)

    def test_save_list_and_delete_chats(self):
        chat = {"id": "test-1", "title": "hello", "messages": [
            {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey", "feedback": "good"}]}
        self.call("/api/chats/test-1", chat)
        listed = json.loads(self.call("/api/chats"))
        self.assertEqual([(c["id"], c["messages"]) for c in listed], [("test-1", 2)])
        self.assertEqual(json.loads(self.call("/api/chats/test-1"))["messages"][1]["feedback"], "good")
        self.call("/api/chats/test-1", method="DELETE")
        self.assertEqual(json.loads(self.call("/api/chats")), [])

    def test_refuses_odd_names_and_models(self):
        for path in ("/api/chats/..%2F..%2Fsecret", "/api/chats/a.b"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.call(path, {"messages": []})
            self.assertEqual(e.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call("/api/model", {"path": "/etc/passwd"})
        self.assertEqual(e.exception.code, 400)

    def test_stops_where_the_model_starts_a_new_turn(self):
        # A lesson-7 style assistant that writes "Paris.\n<|user|>\n..." should
        # be cut at "<|": the page gets {"final": "Paris."}.
        engine = chat_app.Handler.engine
        tok = CharTokenizer(string.printable)
        text = "Paris.\n<|user|>\nABC"

        def fake_generate(idx, n, *a, **kw):
            for c in text:
                probs = torch.zeros(tok.vocab_size)
                probs[tok.encode(c)[0]] = 1.0
                yield tok.encode(c)[0], probs
        saved = engine.model, engine.tok, engine.mode, engine.about, engine.stops
        try:
            engine.tok, engine.mode, engine.about, engine.stops = tok, "assistant", {}, set()
            engine.model = type("M", (), {"generate": staticmethod(fake_generate),
                                          "cfg": type("C", (), {"block_size": 512})})()
            out = list(engine.write([{"role": "user", "content": "Paris?"}], "", 0.7, 50))
        finally:
            engine.model, engine.tok, engine.mode, engine.about, engine.stops = saved
        self.assertEqual(out[-1], {"final": "Paris."})


if __name__ == "__main__":
    unittest.main()
