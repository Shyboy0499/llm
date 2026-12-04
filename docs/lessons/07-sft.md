# Lesson 7 · From base model to assistant: supervised fine-tuning

GPT-2 continues web pages. Ask it a question and it may answer, or write
five more questions, or a forum signature. Claude and ChatGPT answer. The
first step from one to the other is **supervised fine-tuning (SFT)**: keep
training the same model, the same way, on examples of conversations. In
this lesson we fine-tune GPT-2 on 12,000 questions and answers, on a CPU, in
under an hour, and compare it with the original.

📄 `sft.py` · `tinygpt/chat_template.py` · ▶ `python sft.py --compare`

```bash
python scripts/download_sft_data.py    # once: databricks-dolly-15k (13 MB)
python sft.py --show 2                 # how one example is laid out and graded
python sft.py                          # fine-tune GPT-2 -> checkpoints/gpt2-chat.pt (~50 min on CPU)
python sft.py --compare                # the same questions, before and after
python chat.py --ckpt checkpoints/gpt2-chat.pt
```

> **Interactive version:** open [`docs/explainer/sft.html`](../explainer/sft.html)
> in a browser (it works offline). Replay the fine-tuning run, see one
> example token by token with what's graded and how surprised each model is
> by every answer token, and read both models' answers side by side.

---

## 1 · A conversation is just a text

A language model can only continue text, so a chat app lays the
conversation out in a fixed pattern and lets the model write the next part.
Ours:

```text
<|user|>
What is the capital of France?
<|assistant|>
The capital of France is Paris.<|endoftext|>
```

The app writes everything up to `<|assistant|>` and a line break; the model
writes the answer and then `<|endoftext|>`, which tells the app to stop. Every
chat model works this way, with its own markers:

| model family | how the assistant's turn starts |
|---|---|
| ours | `<|user|>` … `<|assistant|>` |
| ChatML (Qwen, many open models) | `<|im_start|>user` … `<|im_end|>` `<|im_start|>assistant` |
| Llama 3 | `<|start_header_id|>assistant<|end_header_id|>` |

Theirs are dedicated special tokens, added to the vocabulary before
fine-tuning; ours are spelled with ordinary tokens (`<`, `|`, `user`, ...),
because GPT-2 has only one special token, `<|endoftext|>`.

Before fine-tuning, GPT-2 has never seen this layout. Here's what it does
with it:

```text
<|user|>
What is the capital of France?
<|assistant|>
What is the capital of France?
<|computer|>
What is the capital of France?
<|computer|>
What is the capital of France?
<|computer|>
...
```

```text
<|user|>
Give me three tips for sleeping better.
<|assistant|>
[f]Wake up your morning, your morning, your morning, your morning.
<|wisdom|>
[f]Rest. Sleep.
<|doubt|>
[f]Make your nights brighter.
<|chaos|>
...
```

It picks up the *pattern* (a tag in `<|...|>`, a line of text, repeat) and
plays along: it invents new speakers, repeats the question, and never stops.
It has no idea that `<|assistant|>` means "now answer". (Run it yourself:
`python chat.py --ckpt checkpoints/gpt2.pt --mode assistant`.)

## 2 · The data

`databricks-dolly-15k`: 15,011 instructions and answers written by people at
Databricks in 2023 (licence: CC BY-SA 3.0). Eight kinds: open questions, questions
about a given passage, brainstorming, classification, summarisation,
information extraction, creative writing. We keep the 12,000 that fit in 256
tokens and hold 200 out to measure progress.

Real assistants are fine-tuned on hundreds of thousands to millions of
conversations, written by people and, increasingly, by other models, with
careful filtering. The method is the same.

## 3 · Grade only the answer

![One training example: grey tokens are read, coloured tokens are graded](../images/terminal_sft_example.png)

Training still predicts every next token, but the loss only counts the
**answer** (coloured). The prompt tokens get the target `-100`, which
PyTorch's `cross_entropy` skips. Otherwise we'd also be teaching the model
to write questions. `<|endoftext|>` is graded too: that's how the model
learns to stop.

```python
targets = [IGNORE] * (len(prompt) - 1) + reply    # tinygpt/chat_template.py
```

## 4 · Training

It's `train.py`'s loop again, with three differences:

1. it starts from GPT-2's weights instead of random ones,
2. the learning rate is small (5 × 10⁻⁵, about a tenth of pretraining's),
   so the model adapts without forgetting what it knows,
3. it's short: 500 steps of 8 examples: 4,000 examples, about a third of the data, seen once.

Every 50 steps it asks the model a question it hasn't seen:

![The answer to one question as training goes](../images/terminal_sft_training.png)

The answer changes at the first evaluation. By step 50 (400 examples, five
minutes) the model answers "The capital of France is Paris" and writes
`<|endoftext|>` to stop. The held-out loss says the same: most of its drop,
from 2.83 to 2.50, comes in those 50 steps, and the other 450 only take it to
2.41. Learning the *layout* is quick. After that there's little left to
learn, because the knowledge was already in GPT-2.

The training loss jumps around (between 2.2 and 2.7) because each step sees
only 8 examples, some easy and some hard. The validation loss, on the same
200 held-out examples every time, is the one to watch.

## 5 · Before and after

![The same questions, before and after fine-tuning](../images/terminal_sft_compare.png)

Four of the six are now answers that stop by themselves. Look at what is
fixed and what isn't:

- **Fixed: the behaviour.** No more repeated questions or invented
  `<|speakers|>`. It answers in the assistant's turn and, mostly, stops.
- **Not fixed: what it knows.** A tomato is botanically a fruit, and granite
  is not an animal. Four thousand examples of answering didn't teach GPT-2
  these facts; its mistakes now just come in the confident shape of an
  answer.
- **Not quite: stopping.** The sleep tips and the virus answer run on until
  they're cut off. Stopping is a habit learned from examples too; more steps
  or more data make it more reliable.

The interactive page measures this token by token on held-out examples: the
chance the model gives the stop token at the end of an answer rises from
under 1% before fine-tuning to between 17% and 80% after.

## 6 · What SFT does, and doesn't

SFT teaches **form and behaviour**: answer the question, in this layout,
then stop. It adds almost no knowledge: a few thousand short answers are
nothing next to GPT-2's 40 GB of pretraining. So the fine-tuned model is
just as wrong as GPT-2 about the things GPT-2 didn't know; it's now wrong
*confidently and politely*, in the shape of an answer.

Modern assistants add more stages after SFT:

| stage | what it teaches | how |
|---|---|---|
| pretraining (lessons 1-6) | language and knowledge | predict the next token on trillions of tokens |
| **SFT (this lesson)** | the format, following instructions | predict the answers in curated conversations |
| preference training (RLHF, DPO) | which of two answers is better: helpful, honest, harmless | people (or a model, guided by written principles, as in Anthropic's Constitutional AI) compare answers; the model is pushed toward the preferred ones |
| reinforcement learning for reasoning | to think step by step and check its work | reward answers that turn out right (maths, code), as in OpenAI's o1 and DeepSeek-R1 |

## 7 · In the code

| File | What changed |
|---|---|
| `tinygpt/chat_template.py` | new: the layout, and `encode_example` with its loss mask |
| `sft.py` | new: `--show`, training, `--compare` |
| `scripts/download_sft_data.py` | new: the dataset, once |
| `chat.py` | `assistant` mode: the conversation in the template, stop at `<|endoftext|>` |
| `tests/test_sft.py` | the layout; only answers are graded; padding is never graded |

## Exercises

1. **Grade everything.** In `encode_example`, set `targets = ids[1:]` (no
   mask) and fine-tune again. What does the model do after its answer?
2. **Too much learning rate.** `python sft.py --lr 1e-3 --out checkpoints/hot.pt`.
   Ask it something GPT-2 knew, like `gpt2_lab.py facts --ckpt checkpoints/hot.pt`.
   What happened to its knowledge?
3. **Your own assistant.** Write 50 questions and answers in your own style
   into a JSON-lines file (`{"instruction": ..., "context": "", "response": ...}`)
   and fine-tune on it with `--data`.
4. **Multi-turn.** In `chat.py --ckpt checkpoints/gpt2-chat.pt`, ask a
   follow-up question. Dolly has only single questions: does the model use
   the earlier turns?

Next: [lesson 8, mixture of experts](08-moe.md).
