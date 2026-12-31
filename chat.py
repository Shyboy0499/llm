"""
Talk to your trained model in the terminal. No internet needed.

    python chat.py                                # chat as ROMEO; the model answers as some other character
    python chat.py --mode continue                # type the start of a text, the model carries on
    python chat.py --prompt "KING RICHARD:" -n 400   # one-shot, no interaction
    python chat.py --ckpt checkpoints/shakespeare-bpe.pt   # the sub-word model from lesson 2
    python chat.py --ckpt checkpoints/gpt2.pt     # OpenAI's GPT-2, after lesson 6's download
    python chat.py --ckpt checkpoints/gpt2-chat.pt   # GPT-2 fine-tuned to answer (lesson 7)
    python chat.py --ckpt checkpoints/qwen-chat.pt   # Qwen2.5, a modern chat model (lesson 9)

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
from tinygpt.chat_template import chatml_text, conversation_text

HELP = """commands:
  /temp 0.8     randomness (0 = always the most likely token, 1 = as trained, 1.5 = wild)
  /topk 20      only pick from the 20 most likely tokens (0 = no limit)
  /topp 0.9     only pick from the most likely tokens that together make 90% (1 = no limit)
  /len 300      maximum tokens per reply (a token is one character in the character model)
  /mode chat    you speak as a character, the model replies as another
  /mode continue  the model just continues whatever you type
  /mode assistant  question and answer, in the layout of lesson 7 (for fine-tuned models)
  /name JULIET  the character you speak as in chat mode
  /system ...   instructions for the assistant, e.g. /system Always answer in French. (Qwen, lesson 9)
  /reset        forget the conversation so far
  /quit         leave (Ctrl+D works too)"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/shakespeare.pt")
    p.add_argument("--mode", choices=["chat", "continue", "assistant"],
                   help="default: chat for the Shakespeare models, continue for GPT-2, "
                        "assistant for the fine-tuned GPT-2")
    p.add_argument("--name", default="ROMEO", help="who you speak as in chat mode")
    p.add_argument("--prompt", help="generate once from this text and exit")
    p.add_argument("-n", "--length", type=int, default=300)
    p.add_argument("--temperature", type=float, help="default: 0.8 (0.7 for the fine-tuned GPT-2)")
    p.add_argument("--top-k", type=int, help="default: off (40 for GPT-2)")
    p.add_argument("--top-p", type=float, help="default: off (0.9 for the fine-tuned GPT-2)")
    p.add_argument("--half", action="store_true",
                   help="keep the numbers in 2 bytes instead of 4: half the memory (for the bigger Qwen)")
    p.add_argument("--repetition-penalty", type=float,
                   help="make words already said less likely (default: 1.1 for Qwen, else off)")
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="auto")
    return p.parse_args()


class Session:
    def __init__(self, model, tokenizer, device, args, about=None):
        self.model, self.tok, self.device = model, tokenizer, device
        about = about or {}
        self.temperature = args.temperature
        self.top_k = args.top_k
        self.top_p = args.top_p
        self.length = args.length
        self.mode = args.mode
        self.name = args.name.upper()
        self.transcript = ""   # the whole conversation, as one text
        self.turns: list[tuple[str, str]] = []   # assistant mode: (question, answer) pairs
        self.repetition_penalty = args.repetition_penalty
        # The token(s) a trained assistant writes when it's done: GPT-2's
        # <|endoftext|>, or Qwen's <|im_end|> (lesson 9).
        special = getattr(tokenizer, "special_tokens", {})
        self.stops = {special[t] for t in about.get("stop", ["<|endoftext|>"]) if t in special}
        self.template = about.get("template", "lesson7")
        self.system = about.get("system", "")

    def encode(self, text: str) -> list[int]:
        missing = self.tok.unknown_chars(text)
        if missing:
            print(term.dim(f"  (the model has never seen {''.join(missing)!r}, so those characters are skipped)"))
        return self.tok.encode(text, skip_unknown=True)

    def stream(self, prompt_text: str, stop_at_blank_line: bool, stop_text: str | None = None) -> str:
        """Feed the prompt, print the model's text as it arrives."""
        ids = self.encode(prompt_text) or self.tok.encode("\n", skip_unknown=True) or [0]
        idx = torch.tensor([ids[-self.model.cfg.block_size:]], device=self.device)
        top_k = self.top_k or None
        top_p = self.top_p if self.top_p < 1 else None
        decoder = StreamDecoder(self.tok)  # holds back half-finished characters
        text, pending = "", ""

        def show(piece):
            sys.stdout.write(term.paint(piece, rgb=(135, 175, 215)))
            sys.stdout.flush()

        for token in self.model.generate(idx, self.length, self.temperature, top_k, top_p=top_p,
                                         repetition_penalty=self.repetition_penalty):
            if token in self.stops:  # the model says it's done
                break
            pending += decoder.feed(token)
            if stop_text:
                # The model may start writing the user's next turn: stop there,
                # holding back anything that could be the start of stop_text.
                if stop_text in pending:
                    pending = pending.split(stop_text)[0]
                    break
                keep = next((k for k in range(min(len(pending), len(stop_text) - 1), 0, -1)
                             if stop_text.startswith(pending[-k:])), 0)
                piece, pending = pending[: len(pending) - keep], pending[len(pending) - keep:]
            else:
                piece, pending = pending, ""
            text += piece
            show(piece)
            # A blank line ends a speech in the play's layout.
            if stop_at_blank_line and len(text) > 20 and text.endswith("\n\n"):
                break
        text += pending
        show(pending)
        return text

    def turn(self, user_text: str) -> None:
        if self.mode == "assistant":
            # Lesson 7: the conversation in the fine-tuning layout; the model
            # writes the answer and ends it with <|endoftext|>. Lesson 9: Qwen's
            # layout (ChatML), which it ends with <|im_end|>.
            def layout():
                if self.template == "chatml":
                    return chatml_text(self.turns, user_text, self.system)
                return conversation_text(self.turns, user_text)
            prompt = layout()
            while self.turns and len(self.tok.encode(prompt, skip_unknown=True)) > self.model.cfg.block_size - self.length:
                self.turns.pop(0)  # forget the oldest exchange when the window is full
                prompt = layout()
            sys.stdout.write(term.accent("assistant: "))
            # Stop where the model starts a new turn itself (<|user|> or <|assistant|>).
            stop_text = None if self.template == "chatml" else "<|"
            reply = self.stream(prompt, stop_at_blank_line=False, stop_text=stop_text)
            self.turns.append((user_text, reply.strip()))
            print()
            return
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
            elif cmd == "topp":
                self.top_p = float(arg)
            elif cmd == "len":
                self.length = int(arg)
            elif cmd == "mode" and arg in ("chat", "continue", "assistant"):
                self.mode = arg
            elif cmd == "name" and arg:
                self.name = arg.upper()
            elif cmd == "system" and arg:
                self.system, self.turns = arg, []
                print(term.dim("  new system message; the conversation starts again"))
            elif cmd == "reset":
                self.transcript = ""
                self.turns = []
            else:
                print(term.dim("  unknown command, try /help"))
                return True
        except ValueError:
            print(term.dim(f"  /{cmd} needs a number"))
            return True
        print(term.dim(f"  temp {self.temperature} · top-k {self.top_k or 'off'} · "
                       f"top-p {self.top_p if self.top_p < 1 else 'off'} · "
                       f"length {self.length} · mode {self.mode}"
                       + (f" · you are {self.name}" if self.mode == "chat" else "")))
        return True


def main():
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = pick_device(args.device)
    try:
        model, tokenizer, ckpt = load_checkpoint(args.ckpt, device, torch.bfloat16 if args.half else None)
    except FileNotFoundError:
        if "qwen" in args.ckpt:
            size = "" if args.ckpt.endswith("qwen-chat.pt") else " --size 1.5b"
            sys.exit(f"No model at {args.ckpt}. Get Qwen first (lesson 9; needs internet once):\n"
                     f"  python scripts/download_qwen.py{size} && python scripts/convert_qwen.py{size}")
        if "gpt2" in args.ckpt:
            sys.exit(f"No model at {args.ckpt}. Get GPT-2 first (lesson 6):\n"
                     "  python scripts/download_gpt2.py && python scripts/convert_gpt2.py")
        sys.exit(f"No model at {args.ckpt}. Train one first:  python train.py")
    about = ckpt.get("about", {})
    if args.mode is None:
        args.mode = about.get("mode", "chat")
    if args.top_k is None:
        args.top_k = about.get("top_k", 0)
    if args.top_p is None:
        args.top_p = about.get("top_p", 1.0)
    if args.temperature is None:
        args.temperature = about.get("temperature", 0.8)
    if args.repetition_penalty is None:
        args.repetition_penalty = about.get("repetition_penalty", 1.0)
    session = Session(model, tokenizer, device, args, about)

    if args.prompt is not None:
        if session.mode != "assistant":  # one-shot: a question for an assistant, else a text to continue
            session.mode = "continue"
        session.turn(args.prompt)
        return

    print(term.rule("tinygpt chat"))
    if about:
        print(f"  {about['name']} · {model.num_params():,} parameters · running offline on {device}")
        print(term.dim(f"  {about['description']}"))
        if args.mode == "assistant" and about.get("template") == "chatml":
            print(term.dim("  Ask it anything, in any language. It answers, then stops by itself."))
            print(term.dim("  It remembers the conversation; /reset forgets it. /system changes who it is."))
        elif args.mode == "assistant":
            print(term.dim("  Ask it something. It answers, then stops by itself (it learned to, in lesson 7)."))
        else:
            print(term.dim("  Type the start of a text and it carries on: a headline, a recipe, a letter, code."))
    else:
        val = ckpt.get("history", {}).get("val") or [float("nan")]
        print(f"  {model.num_params():,} parameters · trained {ckpt.get('step', '?')} steps · "
              f"validation loss {val[-1]:.2f} · running offline on {device}")
        how = "one character at a time" if tokenizer.kind == "char" else f"in {tokenizer.vocab_size} sub-word tokens"
        print(term.dim(f"  This model has only read Shakespeare, {how}. It knows spelling,"))
        print(term.dim("  rhythm and the layout of a play, not facts. Expect confident nonsense: that's the point."))
    print(term.dim("  /help for commands"))
    print(term.rule())

    while True:
        try:
            prompt = {"chat": f"{session.name}: ", "assistant": "you: "}.get(session.mode, "start: ")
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
