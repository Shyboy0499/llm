"""
Talk to your trained model in the terminal. No internet needed.

    python chat.py                                # chat as ROMEO; the model answers as some other character
    python chat.py --mode continue                # type the start of a text, the model carries on
    python chat.py --prompt "KING RICHARD:" -n 400   # one-shot, no interaction
    python chat.py --ckpt checkpoints/shakespeare-bpe.pt   # the sub-word model from lesson 2

Inside the chat, type /help for commands (temperature, length, mode, ...).

How "chat" works, here and in Claude:
A language model only ever continues text. A chat app wraps your message in
a fixed layout and lets the model write what comes next. Our layout is the
one in the Shakespeare data:

    ROMEO:
    <your message>

    <the model writes a speaker name and a reply here>

Claude's layout is different ("Human: ... Assistant: ..." plus special
tokens), and Claude was further trained on conversations to be helpful,
but the mechanism underneath is this same loop.
"""

from __future__ import annotations

import argparse
import sys

import torch

from tinygpt import StreamDecoder, load_checkpoint, pick_device
from tinygpt import term

HELP = """commands:
  /temp 0.8     randomness (0 = always the most likely token, 1 = as trained, 1.5 = wild)
  /topk 20      only pick from the 20 most likely tokens (0 = no limit)
  /len 300      maximum tokens per reply (a token is one character in the character model)
  /mode chat    you speak as a character, the model replies as another
  /mode continue  the model just continues whatever you type
  /name JULIET  the character you speak as in chat mode
  /reset        forget the conversation so far
  /quit         leave (Ctrl+D works too)"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/shakespeare.pt")
    p.add_argument("--mode", choices=["chat", "continue"], default="chat")
    p.add_argument("--name", default="ROMEO", help="who you speak as in chat mode")
    p.add_argument("--prompt", help="generate once from this text and exit")
    p.add_argument("-n", "--length", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="auto")
    return p.parse_args()


class Session:
    def __init__(self, model, tokenizer, device, args):
        self.model, self.tok, self.device = model, tokenizer, device
        self.temperature = args.temperature
        self.top_k = args.top_k
        self.length = args.length
        self.mode = args.mode
        self.name = args.name.upper()
        self.transcript = ""   # the whole conversation, as one text

    def encode(self, text: str) -> list[int]:
        missing = self.tok.unknown_chars(text)
        if missing:
            print(term.dim(f"  (the model has never seen {''.join(missing)!r}, so those characters are skipped)"))
        return self.tok.encode(text, skip_unknown=True)

    def stream(self, prompt_text: str, stop_at_blank_line: bool) -> str:
        """Feed the prompt, print the model's text as it arrives."""
        ids = self.encode(prompt_text) or self.tok.encode("\n", skip_unknown=True) or [0]
        idx = torch.tensor([ids], device=self.device)
        top_k = self.top_k or None
        decoder = StreamDecoder(self.tok)  # holds back half-finished characters
        text = ""
        for token in self.model.generate(idx, self.length, self.temperature, top_k):
            piece = decoder.feed(token)
            text += piece
            sys.stdout.write(term.paint(piece, rgb=(135, 175, 215)))
            sys.stdout.flush()
            # A blank line ends a speech in the play's layout.
            if stop_at_blank_line and len(text) > 20 and text.endswith("\n\n"):
                break
        return text

    def turn(self, user_text: str) -> None:
        if self.mode == "continue":
            sys.stdout.write(term.bold(user_text))
            self.stream(user_text, stop_at_blank_line=False)
            print()
            return
        # Chat mode: format the message as a line in the play.
        self.transcript += f"{self.name}:\n{user_text}\n\n"
        reply = self.stream(self.transcript, stop_at_blank_line=True)
        self.transcript += reply.rstrip("\n") + "\n\n"
        # Only the last block_size characters fit in the model's view.
        self.transcript = self.transcript[-4 * self.model.cfg.block_size:]
        if not reply.endswith("\n"):
            print()

    def command(self, line: str) -> bool:
        """Handle /commands. Returns False to quit."""
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        try:
            if cmd in ("quit", "exit", "q"):
                return False
            elif cmd == "help":
                print(term.dim(HELP))
            elif cmd == "temp":
                self.temperature = float(arg)
            elif cmd == "topk":
                self.top_k = int(arg)
            elif cmd == "len":
                self.length = int(arg)
            elif cmd == "mode" and arg in ("chat", "continue"):
                self.mode = arg
            elif cmd == "name" and arg:
                self.name = arg.upper()
            elif cmd == "reset":
                self.transcript = ""
            else:
                print(term.dim("  unknown command, try /help"))
                return True
        except ValueError:
            print(term.dim(f"  /{cmd} needs a number"))
            return True
        print(term.dim(f"  temp {self.temperature} · top-k {self.top_k or 'off'} · "
                       f"length {self.length} · mode {self.mode} · you are {self.name}"))
        return True


def main():
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = pick_device(args.device)
    try:
        model, tokenizer, ckpt = load_checkpoint(args.ckpt, device)
    except FileNotFoundError:
        sys.exit(f"No model at {args.ckpt}. Train one first:  python train.py")
    session = Session(model, tokenizer, device, args)

    if args.prompt is not None:
        session.mode = "continue"
        session.turn(args.prompt)
        return

    val = ckpt.get("history", {}).get("val") or [float("nan")]
    print(term.rule("tinygpt chat"))
    print(f"  {model.num_params():,} parameters · trained {ckpt.get('step', '?')} steps · "
          f"validation loss {val[-1]:.2f} · running offline on {device}")
    how = "one character at a time" if tokenizer.kind == "char" else f"in {tokenizer.vocab_size} sub-word tokens"
    print(term.dim(f"  This model has only read Shakespeare, {how}. It knows spelling,"))
    print(term.dim("  rhythm and the layout of a play, not facts. Expect confident nonsense: that's the point."))
    print(term.dim("  /help for commands"))
    print(term.rule())

    while True:
        try:
            prompt = f"{session.name}: " if session.mode == "chat" else "start: "
            line = input(term.accent(prompt))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line.strip():
            continue
        if line.startswith("/"):
            if not session.command(line):
                break
            continue
        try:
            session.turn(line)
        except KeyboardInterrupt:
            print(term.dim("  (stopped)"))


if __name__ == "__main__":
    main()
