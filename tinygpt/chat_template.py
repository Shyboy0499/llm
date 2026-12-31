"""
LESSON 7. The chat template: how a conversation becomes one text.

A language model only continues text. To make it answer, we lay every
conversation out in a fixed pattern and fine-tune the model on thousands of
examples of it:

    <|user|>
    What is the capital of France?
    <|assistant|>
    The capital of France is Paris.<|endoftext|>

After fine-tuning, the app writes everything up to "<|assistant|>\\n" and the
model writes the answer, then the end-of-text token, which tells the app to
stop. Claude, ChatGPT and Llama do exactly this with their own markers
(Llama 3 uses <|start_header_id|>assistant<|end_header_id|>, for example).
Theirs are dedicated special tokens; ours are spelled out in ordinary
tokens, because GPT-2 has only one special token, <|endoftext|>.
"""

from __future__ import annotations

USER = "<|user|>\n"
ASSISTANT = "\n<|assistant|>\n"
IGNORE = -100  # cross_entropy skips targets with this value


def prompt_text(question: str, context: str = "") -> str:
    """Everything the app writes before the model's turn."""
    body = question.strip()
    if context.strip():
        body += "\n\n" + context.strip()
    return USER + body + ASSISTANT


def conversation_text(turns: list[tuple[str, str]], question: str) -> str:
    """Several turns: earlier (question, answer) pairs, then the new question."""
    return "".join(prompt_text(q) + a.strip() + "\n" for q, a in turns) + prompt_text(question)


# ---------------------------------------------------------------------------
# Lesson 9: ChatML, the layout Qwen (and many open models) were fine-tuned on.
# <|im_start|> and <|im_end|> ("im" = input message) are special tokens, one
# id each (151644 and 151645). A "system" message at the top gives standing
# instructions:
#
#     <|im_start|>system
#     You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
#     <|im_start|>user
#     What is the capital of France?<|im_end|>
#     <|im_start|>assistant
#     The capital of France is Paris.<|im_end|>
#
# The model ends its answer with <|im_end|>, which tells the app to stop.
# ---------------------------------------------------------------------------

def chatml_message(role: str, text: str) -> str:
    return f"<|im_start|>{role}\n{text.strip()}<|im_end|>\n"


def chatml_text(turns: list[tuple[str, str]], question: str, system: str) -> str:
    """The system message, earlier (question, answer) pairs, the new question,
    and the start of the assistant's turn for the model to carry on."""
    text = chatml_message("system", system)
    for q, a in turns:
        text += chatml_message("user", q) + chatml_message("assistant", a)
    return text + chatml_message("user", question) + "<|im_start|>assistant\n"


def encode_example(tok, question: str, context: str, answer: str, eot: int) -> tuple[list[int], list[int]]:
    """
    Token ids for one training example, and the targets to train on.

    The model learns to predict every next token, but we only *grade* it on
    the answer: the targets for the prompt are set to IGNORE (-100), so the
    loss doesn't push the model to write questions. The answer ends with the
    end-of-text token, so the model also learns when to stop.
    """
    prompt = tok.encode(prompt_text(question, context))
    reply = tok.encode(answer.strip()) + [eot]
    ids = prompt + reply
    # targets[i] is the token that should follow ids[i]
    targets = [IGNORE] * (len(prompt) - 1) + reply
    return ids, targets


# ---------------------------------------------------------------------------
# Lesson 11: whole conversations, several turns, for the small models.
#
# The chat window lays a conversation out like this (conversation_text):
#
#     <|user|>
#     Hi! My dog is called Rex.
#     <|assistant|>
#     Rex is a great name for a dog.
#     <|user|>
#     What is my dog called?
#     <|assistant|>
#     Your dog is called Rex.<|endoftext|>
#
# We train on exactly that layout, grading only the assistant's words, plus the
# "<|" that starts the next marker (or the whole <|endoftext|> at the end): that
# is how the model learns to *stop* when its answer is done, instead of writing
# on into a new story. The chat window stops as soon as the model writes "<|".
# ---------------------------------------------------------------------------

END = "<|endoftext|>"


def chat_pieces(messages: list[dict]) -> list[tuple[str, bool]]:
    """(text, graded) pieces of one conversation, in the chat window's layout."""
    pieces = []
    for i, m in enumerate(messages):
        text = m["content"].strip()
        if m["role"] == "user":
            # after an answer, the "<|" of "<|user|>" was already graded with it
            pieces.append(((USER if i == 0 else "user|>\n") + text + ASSISTANT, False))
        else:
            last = i == len(messages) - 1
            pieces.append((text + (END if last else "\n<|"), True))
    return pieces


def encode_chat(tok, messages: list[dict], block_size: int) -> tuple[list[int], list[int]] | None:
    """Token ids and targets for one conversation (targets[i] follows ids[i]).
    If it's longer than the model's window, the oldest exchanges are dropped,
    as the chat window does. None if not even the last exchange fits."""
    while messages:
        ids, graded = [], []
        for text, g in chat_pieces(messages):
            piece = tok.encode(text)
            ids += piece
            graded += [g] * len(piece)
        if len(ids) <= block_size + 1:
            targets = [t if g else IGNORE for t, g in zip(ids[1:], graded[1:])]
            return ids[:-1], targets
        messages = messages[2:]
    return None
