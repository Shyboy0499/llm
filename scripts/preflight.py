"""
Get ready to use everything offline (on a flight, say). Run it once while you
still have internet:

    python scripts/preflight.py            # check, download what's missing (GPT-2 and Qwen, ~1.5 GB), test every tool
    python scripts/preflight.py --no-gpt2  # skip the GPT-2 download (lesson 6)
    python scripts/preflight.py --no-qwen  # skip the Qwen download (lesson 9): with both, nothing is downloaded
    python scripts/preflight.py --check    # download nothing: see what works right now (e.g. on the plane)

It checks Python and PyTorch, fetches the original GPT-2 (lesson 6; the
fine-tuned one that answers questions is already in the repo) and Qwen2.5,
a modern chat model (lesson 9), then runs every tool once, offline, the way you will on the plane, and
measures how fast this computer trains so you can plan. Its last lines say
what's ready. Then open docs/FLIGHT.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
GPT2_FILES = ["config.json", "vocab.json", "merges.txt", "model.safetensors"]
OK, BAD, SKIP = "✓", "✗", "–"
results: list[tuple[str, str, str]] = []   # (mark, what, note)


def report(mark: str, what: str, note: str = ""):
    results.append((mark, what, note))
    print(f"  {mark} {what}" + (f"  ({note})" if note else ""), flush=True)


def run(args: list[str], timeout: int = 600) -> tuple[bool, str, float]:
    """Run one of the repo's tools the way you would, without colours."""
    env = dict(os.environ, NO_COLOR="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    try:
        out = subprocess.run([PY, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
        return out.returncode == 0, out.stdout + out.stderr, time.time() - t0
    except subprocess.TimeoutExpired:
        return False, f"took longer than {timeout}s", time.time() - t0


def last_line(text: str) -> str:
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1][:120] if lines else ""


def human(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"


# ---------------------------------------------------------------------------

def check_python() -> bool:
    print("\nPython and PyTorch")
    if sys.version_info < (3, 9):
        report(BAD, f"Python {sys.version.split()[0]}", "3.9 or newer is needed")
        return False
    report(OK, f"Python {sys.version.split()[0]}")
    try:
        import torch
    except ImportError:
        report(BAD, "PyTorch", "not installed: pip install -r requirements.txt")
        return False
    device = "cuda (NVIDIA GPU)" if torch.cuda.is_available() else \
        "mps (Apple Silicon GPU)" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    report(OK, f"PyTorch {torch.__version__}", f"will use {device}, {os.cpu_count()} CPU cores")
    for name, why in [("numpy", "needed"), ("matplotlib", "optional: only to redraw the figures")]:
        try:
            __import__(name)
            report(OK, name)
        except ImportError:
            report(BAD if why == "needed" else SKIP, name, why)
    return True


def check_included():
    print("\nIncluded models and pages (in the repo, nothing to download)")
    for name in ["shakespeare", "shakespeare-bpe", "shakespeare-modern", "shakespeare-modern-moe8"]:
        path = ROOT / "checkpoints" / f"{name}.pt"
        report(OK if path.exists() else BAD, f"checkpoints/{name}.pt",
               f"{path.stat().st_size / 1e6:.1f} MB" if path.exists() else "missing: is this the right branch?")
    names = ["wells", "frankenstein", "verne", "jekyll", "addition", "addition_padded",
             "addition_backwards", "addition_padded_backwards", "python", "stories"]
    texts = [n for n in names if (ROOT / "data" / f"{n}.txt").exists()]
    report(OK if len(texts) == len(names) else BAD, f"{len(texts)} practice texts to train on in data/",
           "see data/README.md" if len(texts) == len(names) else "missing: run git pull while online")
    models = sorted((ROOT / "trained").glob("*.pt"))
    report(OK if len(models) >= 21 else BAD, f"{len(models)} ready-trained models in trained/",
           "see trained/README.md" if len(models) >= 21 else "missing: run git pull while online")
    sys.path.insert(0, str(ROOT))
    from tinygpt.checkpoint import join_pieces, pieces_of  # needs PyTorch, checked above
    chat = ROOT / "checkpoints" / "gpt2-chat.pt"
    if not chat.exists() and pieces_of(chat):
        join_pieces(chat)
        report(OK, "checkpoints/gpt2-chat.pt (GPT-2 that answers questions)",
               f"put together from trained/gpt2-chat/, {chat.stat().st_size / 1e6:.0f} MB")
    else:
        report(OK if chat.exists() else BAD, "checkpoints/gpt2-chat.pt (GPT-2 that answers questions)",
               f"{chat.stat().st_size / 1e6:.0f} MB" if chat.exists() else "missing: run git pull while online")
    pages = sorted((ROOT / "docs" / "explainer").glob("*.html"))
    report(OK if len(pages) >= 7 else BAD, f"{len(pages)} interactive pages in docs/explainer/",
           "open them in a browser; they work offline")


def fetch_qwen(args) -> None:
    print("\nDownload for lesson 9 (Qwen2.5, a modern chat model)")
    if args.no_qwen:
        report(SKIP, "Qwen2.5-0.5B-Instruct", "skipped (--no-qwen)")
        return
    ckpt = ROOT / "checkpoints" / "qwen-chat.pt"
    weights = ROOT / "models" / "qwen2.5-0.5b-instruct" / "model.safetensors"
    if ckpt.exists():
        report(OK, "checkpoints/qwen-chat.pt", f"{ckpt.stat().st_size / 1e6:.0f} MB")
        return
    if not weights.exists():
        if args.check:
            report(BAD, "Qwen2.5 weights", "not downloaded: run without --check while online")
            return
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < 2.5:
            report(BAD, "Qwen2.5 weights", f"only {free:.1f} GB free; it needs about 2 GB")
            return
        print("    downloading Qwen2.5-0.5B-Instruct (1 GB, once)...", flush=True)
        ok, out, t = run(["scripts/download_qwen.py"], timeout=3600)
        report(OK if ok else BAD, "Qwen2.5 weights downloaded", human(t) if ok else last_line(out))
        if not ok:
            return
    print("    converting Qwen to this repo's format...", flush=True)
    ok, out, t = run(["scripts/convert_qwen.py"], timeout=1800)
    report(OK if ok else BAD, "checkpoints/qwen-chat.pt", human(t) if ok else last_line(out))


def fetch_downloads(args) -> None:
    print("\nDownload for lesson 6 (the original GPT-2)")
    if args.no_gpt2:
        report(SKIP, "the original GPT-2", "skipped (--no-gpt2)")
        return
    gpt2_dir = ROOT / "models" / "gpt2"
    have = all((gpt2_dir / f).exists() for f in GPT2_FILES)
    ckpt = ROOT / "checkpoints" / "gpt2.pt"
    if not have and not ckpt.exists():
        if args.check:
            report(BAD, "GPT-2 weights", "not downloaded: run without --check while online")
        else:
            free = shutil.disk_usage(ROOT).free / 1e9
            if free < 1.5:
                report(BAD, "GPT-2 weights", f"only {free:.1f} GB free; it needs about 1.1 GB")
            else:
                print("    downloading GPT-2 (550 MB, once)...", flush=True)
                ok, out, t = run(["scripts/download_gpt2.py"], timeout=3600)
                report(OK if ok else BAD, "GPT-2 weights downloaded", human(t) if ok else last_line(out))
    elif have or ckpt.exists():
        report(OK, "GPT-2 weights", "already here")
    if not ckpt.exists() and all((gpt2_dir / f).exists() for f in GPT2_FILES):
        print("    converting GPT-2 to this repo's format...", flush=True)
        ok, out, t = run(["scripts/convert_gpt2.py"], timeout=1800)
        report(OK if ok else BAD, "checkpoints/gpt2.pt", human(t) if ok else last_line(out))
    elif ckpt.exists():
        report(OK, "checkpoints/gpt2.pt", f"{ckpt.stat().st_size / 1e6:.0f} MB")

    dolly = ROOT / "data" / "downloads" / "dolly-15k.jsonl"
    if dolly.exists():
        report(OK, "fine-tuning examples (dolly-15k)", "already here")
    elif args.check:
        report(BAD, "fine-tuning examples (dolly-15k)", "not downloaded: run without --check while online")
    else:
        ok, out, t = run(["scripts/download_sft_data.py"], timeout=1800)
        report(OK if ok else BAD, "fine-tuning examples (dolly-15k)", "13 MB" if ok else last_line(out))


def smoke_tests(tmp: Path) -> float | None:
    print("\nEvery tool, once, offline")
    tests = [
        ("chat.py (talk to the Shakespeare model)", ["chat.py", "--prompt", "ROMEO:", "-n", "60", "--seed", "1"]),
        ("peek.py (look inside it)", ["peek.py", "ROMEO:"]),
        ("play.py (you against the model)", ["play.py", "--rounds", "1"]),
        ("tokenizer_lab.py (lesson 2)", ["tokenizer_lab.py", "Hello there, gentle friend"]),
        ("kv_cache_race.py (lesson 4)", ["kv_cache_race.py", "-n", "80"]),
        ("moe_lab.py (lesson 8)", ["moe_lab.py"]),
    ]
    if (ROOT / "checkpoints" / "gpt2.pt").exists():
        tests.append(("gpt2_lab.py (lesson 6)", ["gpt2_lab.py", "sample", "The best thing about flying is", "-n", "12"]))
        if (ROOT / "data" / "downloads" / "dolly-15k.jsonl").exists():
            tests.append(("sft.py --show (lesson 7)", ["sft.py", "--show", "1"]))
    if (ROOT / "checkpoints" / "qwen-chat.pt").exists():
        tests.append(("chat with Qwen2.5 (lesson 9)", ["chat.py", "--ckpt", "checkpoints/qwen-chat.pt",
                                                       "--prompt", "What is the capital of France?", "-n", "20"]))
    if (ROOT / "checkpoints" / "gpt2-chat.pt").exists():
        tests.append(("chat with the fine-tuned GPT-2", ["chat.py", "--ckpt", "checkpoints/gpt2-chat.pt",
                                                         "--prompt", "What is the capital of France?", "-n", "20"]))
    if (ROOT / "trained" / "stories.pt").exists():
        tests.append(("the story model (lesson 10)", ["chat.py", "--ckpt", "trained/stories.pt",
                                                      "--prompt", "Once upon a time", "-n", "40"]))
    if (ROOT / "checkpoints" / "qwen-chat.pt").exists():
        tests.append(("teach.py --show (lesson 10)", ["teach.py", "--qa", "data/teach_example.txt",
                                                      "--no-chats", "--show", "1"]))
    for what, cmd in tests:
        ok, out, t = run(cmd)
        report(OK if ok else BAD, what, human(t) if ok else last_line(out))
    ok, note, t = smoke_chat_app()
    report(OK if ok else BAD, "chat_app.py (the chat window, lesson 10)", note)

    # training, and how fast this computer is at it
    ok, out, t = run(["train.py", "--max-iters", "60", "--eval-interval", "1000", "--eval-iters", "5",
                      "--sample-interval", "100000", "--out", str(tmp / "speed.pt")])
    speed = None
    m = re.search(r"\(([\d.]+) GFLOP/s\)", out)
    if ok and m:
        speed = float(m.group(1)) * 1e9
        report(OK, "train.py (train from scratch)", f"{speed / 1e9:.0f} GFLOP/s on this computer")
    else:
        report(BAD, "train.py (train from scratch)", last_line(out))
    return speed


def smoke_chat_app() -> tuple[bool, str, float]:
    """Start the chat window's server, ask it one thing the way the page does, close it."""
    with socket.socket() as s:      # a free port
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    t0 = time.time()
    proc = subprocess.Popen([PY, "chat_app.py", "--no-browser", "--port", str(port), "--ckpt", "checkpoints/shakespeare.pt"],
                            cwd=ROOT, env=dict(os.environ, NO_COLOR="1", PYTHONIOENCODING="utf-8"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            if proc.poll() is not None:
                return False, last_line(proc.stdout.read().decode("utf-8", "replace")), time.time() - t0
            try:
                urllib.request.urlopen(url + "/api/info", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)
        page = urllib.request.urlopen(url + "/", timeout=10).read()
        ask = json.dumps({"messages": [{"role": "user", "content": "ROMEO:"}], "length": 30}).encode()
        reply = urllib.request.urlopen(urllib.request.Request(url + "/api/chat", data=ask, method="POST"),
                                       timeout=120).read().decode()
        done = json.loads(reply.splitlines()[-1])
        ok = b"tinygpt chat" in page and done.get("done") and done["tokens"] > 0
        return bool(ok), f"page and answer work, {human(time.time() - t0)}" if ok else reply[-120:], time.time() - t0
    except OSError as e:
        return False, f"{e}", time.time() - t0
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def summary(speed: float | None):
    print("\n" + "─" * 72)
    bad = [w for m, w, _ in results if m == BAD]
    if speed:
        default = 6 * 826_368 * 3000 * 32 * 128       # train.py's default model and run (lesson 1)
        print(f"  Planning: a full `python train.py` (3,000 steps) takes about {human(default / speed)} here;")
        print("  `python train.py --preset tiny` about a minute.")
        print("  Fine-tuning GPT-2 (python sft.py) took about 6 s a step on a 4-core CPU: 100 steps")
        print("  (enough to see it answer) is roughly 10 minutes; 500 steps, under an hour.")
    if bad:
        print(f"\n  {len(bad)} thing(s) to fix before you go:")
        for w in bad:
            print(f"    {BAD} {w}")
    else:
        print("\n  Ready for the flight. Everything above works without internet.")
    print("  Next: open docs/FLIGHT.md (it opens offline too: any text editor, or VS Code's preview).")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="download nothing; just check and test")
    p.add_argument("--no-gpt2", action="store_true", help="skip the GPT-2 download (lesson 6)")
    p.add_argument("--no-qwen", action="store_true", help="skip the Qwen download (lesson 9)")
    args = p.parse_args()
    for stream in (sys.stdout, sys.stderr):      # a Windows console that can't print ✓: show ? instead
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    print("Pre-flight check for tinygpt" + (" (check only, no downloads)" if args.check else ""))
    if not check_python():
        summary(None)
        sys.exit(1)
    check_included()
    fetch_downloads(args)
    fetch_qwen(args)
    with tempfile.TemporaryDirectory() as tmp:
        speed = smoke_tests(Path(tmp))
    summary(speed)
    sys.exit(1 if any(m == BAD for m, _, _ in results) else 0)


if __name__ == "__main__":
    main()
