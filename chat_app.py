"""
A chat window for the models in this repo: it opens in your browser and runs
entirely on your computer, offline.

    python chat_app.py                                   # Qwen2.5 (lesson 9), if downloaded
    python chat_app.py --ckpt checkpoints/gpt2-chat.pt   # any model in the repo
    python chat_app.py --half                            # half the memory (bigger models)

Then type in the box and press Enter (Shift+Enter for a new line).

What's on the page:
  - answers appear word by word, as the model writes them; Stop stops it
  - every chat is saved in my_chats/ on your computer (never uploaded, not in git)
  - under each answer: 👍 marks it good, ✏️ lets you correct it. Good and corrected
    answers are what `python teach.py` trains on (lesson 10): your chats become
    training data
  - 🔍 shows the answer as tokens: colour = how sure the model was; point at a
    token to see what else it nearly wrote
  - the menu at the top switches model; ⚙ sets the system message,
    temperature and answer length

How it works: this file is a small web server (Python's own http.server). The
page (chat_app/page.html) sends the conversation here; the model writes the
answer one token at a time (GPT.generate) and each token is sent back as soon
as it exists. Nothing leaves your computer: the server only listens on
127.0.0.1, which other computers can't reach.
"""

from __future__ import annotations

import argparse
import codecs
import json
import os
import re
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tinygpt import load_checkpoint, pick_device  # noqa: E402
from tinygpt.chat_template import chatml_text, conversation_text  # noqa: E402
from tinygpt.checkpoint import pieces_of  # noqa: E402

PAGE = ROOT / "chat_app" / "page.html"
CHATS = ROOT / "my_chats"
CHAT_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
ALTERNATIVES = 6        # how many runner-up tokens the 🔍 view shows


# ---------------------------------------------------------------- models

def describe(path: Path) -> dict | None:
    """Name, mode and settings of a checkpoint, without loading its weights."""
    if not path.exists():
        if pieces_of(path):   # gpt2-chat, kept in pieces in trained/ (lesson 7)
            return {"path": rel(path), "name": "GPT-2 chat (fine-tuned in lesson 7)", "mode": "assistant"}
        return None
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        return None
    about = ckpt.get("about") or {}
    name = about.get("name") or path.stem
    return {"path": rel(path), "name": name, "mode": about.get("mode", "continue"),
            "description": about.get("description", "")}


def rel(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def find_models() -> list[dict]:
    """Every model in checkpoints/ and trained/: assistants first, then text writers."""
    paths = sorted(set((ROOT / "checkpoints").glob("*.pt")) | set((ROOT / "trained").glob("*.pt"))
                   | {ROOT / "checkpoints" / "gpt2-chat.pt"})
    found = [d for d in map(describe, paths) if d]
    order = {"assistant": 0}
    found.sort(key=lambda d: (order.get(d["mode"], 1), "qwen" not in d["path"], d["path"]))
    return found


class Engine:
    """The loaded model, and the one lock that makes requests take turns."""

    def __init__(self, ckpt: str, device: str, half: bool, overrides: dict | None = None):
        self.device, self.half = device, half
        self.overrides = overrides or {}   # e.g. scripts/chat_eval.py trying other settings
        self.lock = threading.Lock()
        self.load(ckpt)

    def load(self, ckpt: str):
        t0 = time.time()
        old = getattr(self, "path", None)
        self.model = None   # let go of the old model before loading the new one
        try:
            self.model, self.tok, data = load_checkpoint(ROOT / ckpt, self.device,
                                                         torch.bfloat16 if self.half else None)
        except Exception:
            if old and old != ckpt:
                self.load(old)  # e.g. out of memory: go back to the model that worked
            raise
        self.path = ckpt
        self.about = data.get("about") or {}
        self.mode = self.about.get("mode", "continue")
        if self.mode == "chat":
            self.mode = "continue"   # the Shakespeare character chat: here it just continues your text
        special = getattr(self.tok, "special_tokens", {})
        self.stops = {special[t] for t in self.about.get("stop", ["<|endoftext|>"]) if t in special}
        print(f"  loaded {ckpt} ({self.model.num_params():,} parameters) in {time.time() - t0:.1f}s", flush=True)

    def info(self) -> dict:
        a = self.about
        return {"path": self.path, "name": a.get("name", Path(self.path).stem), "mode": self.mode,
                "description": a.get("description", ""),
                "params": self.model.num_params() if self.model is not None else None,  # None: loading
                "template": a.get("template", "lesson7" if self.mode == "assistant" else None),
                "system": a.get("system", ""), "temperature": a.get("temperature", 0.8),
                "length": 400 if self.mode == "assistant" else 300, "device": self.device}

    def prompt(self, messages: list[dict], system: str) -> str:
        """The conversation laid out the way this model was fine-tuned (lessons 7 and 9)."""
        if self.mode != "assistant":
            return messages[-1]["content"]          # text writers just continue your text
        turns, question = [], messages[-1]["content"]
        history = messages[:-1]
        for q, a in zip(history[0::2], history[1::2]):
            turns.append((q["content"], a["content"]))

        def layout():
            if self.about.get("template") == "chatml":
                return chatml_text(turns, question, system)
            return conversation_text(turns, question)
        text = layout()
        while turns and len(self.tok.encode(text, skip_unknown=True)) > self.model.cfg.block_size - self.room():
            turns.pop(0)          # forget the oldest exchange when the window is full
            text = layout()
        return text

    def room(self) -> int:
        """Tokens kept free for the answer when the history is trimmed. GPT-2 and
        Qwen see 1,024+ tokens, so 400 is fine; the small models see only 256,
        and keeping 400 free there threw away the whole conversation every time."""
        return min(400, self.model.cfg.block_size // 3)

    def option(self, key: str):
        """A generation setting: this run's override, else the checkpoint's own
        "about", else the default below. Small models loop and ramble without a
        repetition penalty, so assistants get a mild one unless they say otherwise;
        text writers (stories, books) stop at the first blank line, which is where
        one story or paragraph ends and the model would start an unrelated one.
        A small chat model can set "stop_at" too (lesson 11): its answers never
        hold a blank line, so one means it has drifted into a new story."""
        defaults = {"repetition_penalty": 1.15 if self.mode == "assistant" else 1.0,
                    "stop_at": None if self.mode == "assistant" else "\n\n",
                    "top_k": None, "top_p": None}
        if key in self.overrides:
            return self.overrides[key]
        return self.about.get(key, defaults[key])

    def write(self, messages: list[dict], system: str, temperature: float, length: int):
        """Yield one dict per token: its text, how likely it was, and the runners-up.
        If the model starts a new turn by itself (writes "<|user|>"), yield the
        answer without it, {"final": text}, and stop."""
        a = self.about
        # skip_unknown: a character model can't read characters it never saw (é, emoji, "<|")
        ids = self.tok.encode(self.prompt(messages, system), skip_unknown=True) or [0]
        idx = torch.tensor([ids[-(self.model.cfg.block_size - 1):]], device=self.device)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        stops = [t for t in ("<|" if self.mode == "assistant" and a.get("template") != "chatml" else None,
                             self.option("stop_at")) if t]
        written = ""
        for token, probs in self.model.generate(idx, length, temperature, self.option("top_k") or None,  # 0 = off
                                                top_p=self.option("top_p"),
                                                repetition_penalty=self.option("repetition_penalty"),
                                                with_probs=True):
            if token in self.stops:
                return
            text = decoder.decode(self.tok.token_bytes(token))
            written += text
            body = written.lstrip()       # (a blank line before any words doesn't count)
            hit = [body.index(t) for t in stops if t in body]
            if hit:
                yield {"final": body[: min(hit)].rstrip()}
                return
            best = torch.topk(probs, ALTERNATIVES)
            yield {"t": text, "raw": self.tok.token_str(token), "p": round(probs[token].item(), 4),
                   "alts": [[self.tok.token_str(i), round(p, 4)] for p, i in
                            zip(best.values.tolist(), best.indices.tolist()) if p > 0]}


# ---------------------------------------------------------------- saved chats

def list_chats() -> list[dict]:
    out = []
    for f in CHATS.glob("*.json"):
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"id": c.get("id", f.stem), "title": c.get("title", "chat"), "updated": c.get("updated", 0),
                    "messages": len(c.get("messages", []))})
    return sorted(out, key=lambda c: -c["updated"])


# ---------------------------------------------------------------- the web server

class Handler(BaseHTTPRequestHandler):
    engine: Engine
    models: list[dict]

    def log_message(self, *args):   # keep the terminal quiet
        pass

    def send(self, code: int, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def body(self) -> dict:
        n = max(0, int(self.headers.get("Content-Length") or 0))
        data = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        # A browser can send half an emoji (a lone "\ud83d"), which Python can't
        # write as UTF-8: turn any such piece into "?" here, once.
        return json.loads(json.dumps(data, ensure_ascii=False).encode("utf-8", "replace"))

    def allowed(self) -> bool:
        """Only this computer's own page may use the server. Binding to 127.0.0.1
        isn't enough: any website the user visits can send requests to it, and a
        site whose name points at 127.0.0.1 (DNS rebinding) could read the chats."""
        local = ("127.0.0.1", "localhost", "::1")
        try:
            host = urlsplit("//" + (self.headers.get("Host") or "")).hostname
            origin = self.headers.get("Origin")
            if origin is not None:
                o = urlsplit(origin)
                if o.hostname not in local or o.port != self.server.server_address[1]:
                    return False
        except ValueError:
            return False
        return host in local

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        if not self.allowed():      # checked before any do_GET/do_POST/do_DELETE runs
            self.close_connection = True
            self.send(403, {"error": "only the chat page on this computer may use this server"})
            return False
        return True

    def chat_file(self) -> Path | None:
        name = self.path.rsplit("/", 1)[-1]
        return CHATS / f"{name}.json" if CHAT_ID.match(name) else None

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/info":
            return self.send(200, {"model": self.engine.info(), "models": Handler.models})
        if self.path == "/api/chats":
            return self.send(200, list_chats())
        if self.path.startswith("/api/chats/"):
            f = self.chat_file()
            if f and f.exists():
                return self.send(200, f.read_bytes())
        self.send(404, {"error": "not found"})

    def do_DELETE(self):
        f = self.chat_file() if self.path.startswith("/api/chats/") else None
        if f and f.exists():
            f.unlink()
            return self.send(200, {"ok": True})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = self.body()
        except ValueError as e:     # not JSON, or not an object
            return self.send(400, {"error": f"bad request: {e}"})
        if self.path == "/api/chat":
            return self.stream_answer(body)
        if self.path == "/api/model":
            path = body.get("path", "")
            if not any(m["path"] == path for m in Handler.models):
                return self.send(400, {"error": "unknown model"})
            with self.engine.lock:
                try:
                    self.engine.load(path)
                except Exception as e:      # e.g. out of memory: say so on the page
                    return self.send(500, {"error": f"couldn't load {path}: {e}"})
            return self.send(200, {"model": self.engine.info()})
        if self.path.startswith("/api/chats/"):
            f = self.chat_file()
            if not f:
                return self.send(400, {"error": "bad id"})
            CHATS.mkdir(exist_ok=True)
            chat = body
            chat["updated"] = time.time()
            # Write a new file, then swap it in: if anything fails, the old chat stays.
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(chat, indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, f)
            return self.send(200, {"ok": True})
        self.send(404, {"error": "not found"})

    def stream_answer(self, req: dict):
        """Send the answer as it's written: one JSON line per token (NDJSON)."""
        messages = [m for m in req.get("messages", []) if m.get("role") in ("user", "assistant")]
        if not messages or messages[-1]["role"] != "user":
            return self.send(400, {"error": "the last message must be yours"})
        temperature = float(req.get("temperature", 0.7))
        length = max(1, min(int(req.get("length", 400)), 2000))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with self.engine.lock:          # one answer at a time
            t0, n, reason = time.time(), 0, "end"
            try:
                for piece in self.engine.write(messages, req.get("system", ""), temperature, length):
                    n += "t" in piece
                    self.wfile.write((json.dumps(piece) + "\n").encode("utf-8"))
                    self.wfile.flush()
                if n >= length:
                    reason = "length"
                summary = {"done": True, "tokens": n, "seconds": round(time.time() - t0, 2), "reason": reason}
                self.wfile.write((json.dumps(summary) + "\n").encode("utf-8"))
            except (BrokenPipeError, ConnectionResetError):
                pass                    # the page pressed Stop (or was closed)
            except Exception as e:      # show it on the page, and the details here
                traceback.print_exc()
                self.wfile.write((json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n").encode("utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", help="default: checkpoints/qwen-chat.pt if it exists, else gpt2-chat")
    p.add_argument("--half", action="store_true", help="keep the numbers in 2 bytes: half the memory")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser by itself")
    args = p.parse_args()

    Handler.models = find_models()
    if not Handler.models:
        sys.exit("No models found in checkpoints/ or trained/. Run python scripts/preflight.py first.")
    preferred = "checkpoints/qwen-chat.pt"   # the small Qwen: quick, and fits in any laptop's memory
    ckpt = args.ckpt or next((m["path"] for m in Handler.models if m["path"] == preferred), Handler.models[0]["path"])
    if args.ckpt and not any(m["path"] == rel(ROOT / args.ckpt) for m in Handler.models):
        if not (ROOT / args.ckpt).exists():
            sys.exit(f"No model at {args.ckpt}.")
        Handler.models.insert(0, describe(ROOT / args.ckpt))
    sys.stdout.reconfigure(line_buffering=True)   # show each line at once, even in a log file
    print("tinygpt chat window")
    Handler.engine = Engine(rel(ROOT / ckpt), pick_device(args.device), args.half)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit(f"Port {args.port} is busy (is the chat window already running?). Try --port {args.port + 1}")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"  open {url} in your browser (it should open by itself)")
    print(f"  chats are saved in {rel(CHATS)}/ · Ctrl+C here closes it")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  closed")


if __name__ == "__main__":
    main()
