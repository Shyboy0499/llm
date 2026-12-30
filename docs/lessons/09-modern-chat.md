# Lesson 9 · A modern chat model, in our code

Lessons 1 to 8 built every part of a 2025 open model: byte-pair tokens,
RMSNorm, SwiGLU, RoPE, grouped-query attention, a KV cache, a chat layout.
This lesson loads one that someone trained for real: **Qwen2.5-Instruct**,
released by Alibaba's Qwen team in September 2024 under the Apache 2.0
licence. It read 18 trillion tokens and was then taught to answer. We run it
in tinygpt's own `GPT` class, offline, on a laptop CPU, and check it computes
exactly what Qwen's own code computes.

📄 `tinygpt/qwen.py` · `scripts/download_qwen.py` · `scripts/convert_qwen.py` · ▶ `python chat.py --ckpt checkpoints/qwen-chat.pt`

```bash
python scripts/download_qwen.py               # once, needs internet: 1 GB
python scripts/convert_qwen.py                # -> checkpoints/qwen-chat.pt (offline from here on)
python chat.py --ckpt checkpoints/qwen-chat.pt
python chat.py --ckpt checkpoints/qwen-chat.pt --half   # half the memory; faster on many laptops

python scripts/download_qwen.py --size 1.5b   # optional: the 3 GB model, noticeably smarter
python scripts/convert_qwen.py --size 1.5b
python chat.py --ckpt checkpoints/qwen-chat-1.5b.pt --half
```

`python scripts/preflight.py` does the first two lines for you, so on a
plane you only need the third.

![A conversation with Qwen2.5-0.5B, running offline in chat.py](../images/terminal_qwen_chat.png)

---

## 1 · What 18 trillion tokens buys

The same questions, the same random seed, three models. Red is lesson 7's
GPT-2 chat (124M parameters); blue and green are Qwen2.5 with 0.5 and 1.5
billion:

![GPT-2 chat, Qwen 0.5B and Qwen 1.5B answering the same four questions](../images/terminal_qwen_compare.png)

Lesson 7 taught GPT-2 the *shape* of an answer: it answers, then stops.
What it says is still GPT-2's knowledge, which is thin: "17 times 23" is
"the number of times a person is born". Qwen does the arithmetic, writes
working Python, and translates. The architecture is the same (section 2).
Almost all the difference is in how much each model read, and how many
worked examples of answering it was shown:

![Tokens read: tinygpt 12 million, GPT-2 about 10 billion, Qwen2.5 18 trillion. Answer examples: 4,000 vs over a million](../images/qwen_tokens_read.png)

18 trillion is 1.5 million times what our lesson 1 model read, and about
1,800 times GPT-2. After that, Qwen was fine-tuned on over a million
examples of answering (our lesson 7 model saw 4,000), then improved with two
rounds of reinforcement learning: first on answers that could be checked
automatically, such as maths and code that runs, then with a second model
trained to score answers the way people prefer them.

## 2 · Same recipe, bigger numbers

Qwen2.5's block is lesson 3's modern block, the one in
[`modern_block.svg`](../images/modern_block.svg): RMSNorm before attention
and the MLP, RoPE inside attention, a SwiGLU MLP, grouped-query attention.
Like GPT-2, it uses the same table for turning tokens into vectors and
vectors back into scores. Only the sizes change:

| | GPT-2 small (lesson 6) | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|---|
| parameters | 124 M | 494 M | 1,544 M |
| blocks | 12 | 24 | 28 |
| width (`n_embd`) | 768 | 896 | 1,536 |
| query heads / key-value heads | 12 / 12 | 14 / 2 | 12 / 2 |
| numbers per head | 64 | 64 | 128 |
| MLP | GELU, 3,072 wide | SwiGLU, 4,864 wide | SwiGLU, 8,960 wide |
| norm | LayerNorm | RMSNorm | RMSNorm |
| positions | learned table | RoPE, base 1,000,000 | RoPE, base 1,000,000 |
| tokens in the vocabulary | 50,257 | 151,665 (table: 151,936 rows) | the same |
| longest text | 1,024 tokens | 32,768 tokens | 32,768 tokens |
| bias vectors | everywhere | query, key and value only | the same |

In `chat.py` the window is 4,096 tokens, so that a long conversation's KV
cache stays small (section 4). A quarter of the 0.5B model, 136 million
numbers, is the vocabulary table: 151,936 rows of 896. The table is that big
because it covers Chinese, Japanese, Arabic, code and more, not just English.

## 3 · Three settings tinygpt didn't have

Loading Qwen needed three new `GPTConfig` fields. Everything else was
already there.

**`qkv_bias=True`.** Qwen adds a learned bias vector to the query, key and
value layer, and nowhere else. One line in `Attention`:
`nn.Linear(..., bias=cfg.bias or cfg.qkv_bias)`.

**`mlp_hidden=4864`.** Our SwiGLU picks its width from a rule (about 8/3 of
`n_embd`). Qwen chose 4,864, so the width can now be given.

**`rope_base=1_000_000`.** RoPE turns each pair of numbers in a head by an
angle that grows with the position. Pair 0 turns fastest: one full turn every
6 tokens. Each next pair is slower. With base 10,000 (lesson 3, Llama 2),
the slowest pair needs 47,117 tokens for one turn. With base 1,000,000 it
needs 4 million:

![How many tokens each of RoPE's 32 pairs needs for one full turn, for base 10,000 and 1,000,000](../images/qwen_rope_base.png)

Positions are told apart by how far each pair has turned. A pair that never
completes a turn within the text never repeats itself, so slow pairs can tell
token 3 from token 30,003. That is why long-context models raised the base:
Llama 3 uses 500,000, Qwen2.5 1,000,000.

## 4 · Grouped-query attention, for real

Lesson 3 added `--n-kv-head`. Qwen2.5-0.5B uses it hard: 14 query heads but
only 2 key/value heads, so 7 query heads read each one.

![14 query heads sharing 2 key/value heads, and the KV cache this saves](../images/qwen_gqa.png)

The KV cache (lesson 4) keeps every past token's keys and values, in every
block. At 4,096 tokens that's 101 MB instead of 705 MB. For a laptop, that is
the difference between a long conversation fitting in memory or not. It is
also why the 1.5B model still has only 2 key/value heads.

## 5 · Loading the weights

`tinygpt/qwen.py` turns Qwen's `model.safetensors` into tinygpt's names.
Most weights only need a new name (`model.layers.3.mlp.gate_proj.weight` →
`blocks.3.mlp.gate.weight`). Two need rearranging:

- **Query, key, value.** Qwen keeps three separate layers, while tinygpt has one
  layer (`qkv`) whose output is split three ways. So the three weight
  matrices are stacked: 896 query rows, then 128 key rows, then 128 value
  rows (2 heads × 64), and their biases the same way.
- **RoPE's pairs.** tinygpt rotates neighbours together: numbers 0 and 1, 2 and
  3, and so on. Qwen rotates the two halves of each head: numbers 0 and 32, 1 and
  33. Both are correct RoPE, but a model trained one way must be run that
  way. Instead of changing our RoPE, we reorder the rows of the query and key
  weights once, so that each of Qwen's pairs comes out side by side:

![Which numbers RoPE rotates together: tinygpt pairs neighbours, Qwen pairs the halves](../images/qwen_rope_order.svg)

How do we know it's right? Three checks, all in the repo:

| check | result |
|---|---|
| a tiny random Qwen-shaped model, tinygpt vs a separate copy of Qwen's formulas (`tests/test_qwen.py`) | largest difference 0.000003; **4.8** if the reordering is left out |
| the real 0.5B model, tinygpt vs Hugging Face's `transformers` library, on a real chat prompt | largest difference 0.00024, on scores up to 29 (adding numbers in a different order) |
| greedy answer to "What is the capital of France?" (`convert_qwen.py` checks it every time) | "The capital of France is Paris." token for token, then `<|im_end|>`, for both sizes |

## 6 · The tokenizer: 151,665 tokens

Qwen's tokenizer is byte-level BPE, the same algorithm as lesson 2's and
GPT-2's: ids 0-255 are the 256 bytes, and each of the 151,387 merges makes
one new token. `BPETokenizer` needed two additions:

- **Special tokens inside the text.** `<|im_start|>` and `<|im_end|>` are
  single tokens (151644 and 151645). Before cutting the text into chunks, the
  tokenizer now finds them and maps each to its id. If you type
  "<|im_end|>" yourself, it becomes that same token: exactly what Qwen's own
  tokenizer does.
- **NFC.** "é" can be stored as one character or as "e" plus an accent mark.
  Unicode's NFC form turns both into the one character, so they get the same
  tokens.

The chunking pattern is also wider. It now treats letters and digits from
every script as letters and digits: 你好 is one token (108386). Our tokenizer
gives the same ids as Qwen's on 3,000 random strings and 300 KB of books and
code. Try it:

```bash
python peek.py "The capital of Japan is" --ckpt checkpoints/qwen-chat.pt
```

```text
The ␣capital ␣of ␣Japan ␣is
785 6722     315 6323   374

␣located  ████████████████████████████████████████   28.7%
     ␣__  ███████████████████▌                       14.0%
    ␣the  ███████▉                                    5.7%
  ␣Tokyo  ███████▋                                    5.4%
```

Without the chat layout around it, Qwen reads this as the start of a
document. "located" leads, and "__" comes second: the model has seen
fill-in-the-blank quizzes.

## 7 · ChatML: Qwen's conversation layout

Lesson 7 invented a layout (`<|user|>` ... `<|assistant|>`). Qwen was
fine-tuned on **ChatML**. Many open models use it:

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
The capital of France is Paris.<|im_end|>
```

`chatml_text()` in `tinygpt/chat_template.py` builds it. `chat.py` sends the
whole conversation every turn: the model has no memory of its own, it just
re-reads the conversation. When the conversation outgrows the window, the
oldest exchanges are dropped. The model ends its answer with `<|im_end|>`,
and `chat.py` stops there.

The **system** message at the top is standing instructions. `/system`
changes it:

```text
/system Always answer in French.
```

Small models follow it loosely. "Always answer in French" worked 3 times out
of 3. "You are a pirate" did nothing. "Always talk like a pirate, with 'Arr'
and 'matey'" worked for the 1.5B model about 1 time in 4. Be plain and
concrete.

## 8 · Sampling: Qwen's settings and the repetition penalty

`convert_qwen.py` stores Qwen's own recommended settings in the checkpoint,
and `chat.py` uses them: temperature 0.7, top-k 20, top-p 0.8 (lesson 6),
and a **repetition penalty** of 1.1, new in `GPT.generate`. Before picking a
token, every token already in the text gets its score pushed towards
"unlikely": positive scores are divided by 1.1, negative ones multiplied. It
counts the prompt too, as in Hugging Face's code. Small models otherwise
tend to loop ("a transformer that is used to generate a certain amount of
energy..."). Try `--repetition-penalty 1.0` on a long story and watch.

## 9 · Speed and memory

Measured on this repo's 4-core test machine (a recent laptop is often
faster):

| | memory in use | speed | load |
|---|---|---|---|
| Qwen 0.5B | 2.6 GB | 12-18 tokens/s | 4 s |
| Qwen 0.5B `--half` | 1.6 GB | 23 tokens/s | 4 s |
| Qwen 1.5B `--half` | 3.7 GB | 10-12 tokens/s | 10 s |

A token is about three quarters of an English word. `--half` keeps each
weight in 2 bytes (bfloat16, lesson 5) instead of 4. The weights were
released in bfloat16, so nothing is lost by storing them that way. Computing
in it gives answers that can differ slightly from float32. If `--half` is
slower on your laptop (some CPUs have no fast bfloat16), leave it off for the
0.5B model.

Two loading tricks keep this low. `torch.load(..., mmap=True)` reads the
weights from the file as they're copied, instead of loading a second full
copy first. `GPT(cfg, random_init=False)` skips drawing random starting
weights that would be overwritten straight away.

## 10 · What it can't do

Qwen2.5-0.5B is a real assistant, but a small one. From the runs above:

- **Arithmetic slips.** One `--half` run worked through 17 × 23 and ended at
  357. It's 391. The 1.5B model showed correct working. Check numbers.
- **Wrong but fluent.** Asked to translate "Where is the train station?",
  the 0.5B model wrote "La gare est-elle à l'abri ?", which means "Is the station
  sheltered?". The 1.5B model got it right: "Où se trouve la gare ?"
- **Instructions half followed.** "Three things to pack, one line each" got
  three long paragraphs.
- **Language slips.** A Chinese word appeared in an English answer: 充电器,
  "charger". Much of what Qwen read was Chinese.
- **No world beyond the text.** It can't browse, run code, open your files
  or know today's date. It knows nothing after its training data (2024). It
  forgets everything when you quit.

What would an assistant that "does everything" need? Two things. First, a much
bigger model: the strongest open ones have hundreds of billions of
parameters and need many GPUs. Second, **tools**. The app lets the model
write a command (search, run Python, read a file), runs it, and pastes the
result back into the conversation for the model to read. That loop is what
coding assistants such as Claude Code are. Qwen2.5 was trained for it: its
vocabulary has `<tool_call>` and `</tool_call>` tokens (151657, 151658).
Exercise 5 builds the smallest version.

## 11 · In the code

| File | What changed |
|---|---|
| `tinygpt/qwen.py` | new: Qwen's tokenizer (vocab, merges, special tokens, Unicode chunking), config, weight renaming, RoPE reordering, `load_qwen()` |
| `tinygpt/model.py` | `GPTConfig.qkv_bias`, `rope_base`, `mlp_hidden`; `penalize_repeats()` and `generate(repetition_penalty=)`; `GPT(random_init=False)`; the attention mask is built per call (no `block_size²` table per block) |
| `tinygpt/bpe.py` | special tokens inside the text; optional NFC |
| `tinygpt/chat_template.py` | `chatml_text()` |
| `tinygpt/checkpoint.py` | `load_checkpoint(dtype=)`; memory-mapped loading |
| `chat.py` | ChatML, several stop tokens, `/system`, `--half`, `--repetition-penalty` |
| `scripts/download_qwen.py`, `scripts/convert_qwen.py` | new: fetch and check the weights; convert, test against Qwen's own answer, save in bfloat16 |
| `scripts/preflight.py` | downloads and converts the 0.5B model (`--no-qwen` skips it) |
| `tests/test_qwen.py` | tinygpt vs Qwen's formulas, KV cache, repetition penalty, special tokens, NFC, ChatML, Qwen's own token ids |

## Exercises

1. **Watch the answer form.** `python gpt2_lab.py lens "The capital of Japan is" --ckpt checkpoints/qwen-chat.pt`.
   It's lesson 6's logit lens on 24 blocks instead of 12. In which block does
   "Tokyo" first appear?
2. **0.5B vs 1.5B.** Ask both ten multiplications of two-digit numbers
   (`--prompt "What is 47 times 38?"`). How many does each get right? Does
   `--temperature 0` help?
3. **The penalty.** Ask for a 300-token story with `--repetition-penalty 1.0`,
   then `1.1`, then `1.5`. When does the text start avoiding words it needs,
   like "the"?
4. **Without the layout.** `python chat.py --ckpt checkpoints/qwen-chat.pt --mode continue`
   and type the start of a story. The fine-tuned model can still just continue
   text.
5. **A calculator tool.** Write a loop in Python: tell Qwen in the system
   message to answer arithmetic with `CALC: 17*23` and nothing else. When a
   reply starts with `CALC:`, compute it with Python and send back
   `RESULT: 391` as the next user message, then let Qwen answer. Your
   model now never gets 17 × 23 wrong. This is how tool use works.
6. **A bigger Qwen.** Qwen2.5-7B-Instruct is also Apache 2.0. It has separate
   input and output tables, which `to_tinygpt()` already handles
   (`tests/test_qwen.py` checks it), but it hasn't been run here. Its weights
   come in 4 files (`model-00001-of-00004.safetensors` ...), so
   `download_qwen.py` and the converter need to read several. It needs about
   16 GB of memory with `--half`: only for a big machine.

Next: go back to [the README](../../README.md) for the whole path.
