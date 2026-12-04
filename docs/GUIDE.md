# How a transformer works, by building one

This guide walks through `tinygpt`, chapter by chapter. Every picture comes from
the real model in this repo, and every chapter points at the code that does it
and a command you can run in your terminal.

> **Prefer to play with it?** Open [`docs/explainer/index.html`](explainer/index.html)
> in a browser. It runs the trained model live: type text, click characters and
> see the attention, the probabilities and the training history. It works
> offline (fonts fall back to your system's).

![The whole pipeline](images/architecture.svg)

---

## 0 · The one idea: predict the next token

Every model in this family (GPT, Claude, DeepSeek, Kimi, and `tinygpt`) does one
thing: **given some text, give a probability for every possible next token.**

Everything else follows from that:

- **Writing** is a loop: predict, pick one, append it, predict again.
- **Training** is grading those predictions against real text and nudging the
  weights so the right answer gets a higher probability next time.
- **Chatting** is writing where the text so far happens to be a conversation.

The rest of this guide opens the box between "text in" and "probabilities out".

---

## 1 · Tokens: text becomes numbers

📄 `tinygpt/tokenizer.py` · ▶ `python peek.py "ROMEO:"` (section 1)

A network can only do arithmetic, so text has to become integers. `tinygpt`
gives every distinct character in the training text an id. Shakespeare has 65
of them:

```
 ⏎   ␣   !   $   &   '   ,   -   .   3   :   ;   ?   A   B  …   a   b   c  …   z
 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  …  39  40  41  …  64

"ROMEO:"  ->  [30, 27, 25, 17, 27, 10]
```

**In the big models:** they use *sub-word* tokens learned with Byte-Pair
Encoding (BPE). Common chunks like `ing`, ` the` or ` transform` become single
tokens, and the vocabulary has 100,000 to 200,000 entries. Sequences get about
4× shorter than with characters, which matters because attention's cost grows
with length. The idea is unchanged: text → integers → model → integers → text.
[Lesson 2](lessons/02-tokenizer.md) builds one and retrains tinygpt with it.

---

## 2 · Embeddings: numbers become meaning

📄 `GPT.tok_emb`, `GPT.pos_emb` in `tinygpt/model.py`

An id like `43` says nothing about the character. So the first layer is a
lookup table: each id gets a row of **128 learned numbers** (its *embedding*).
Those numbers start random. Training moves them so that characters that behave
alike end up near each other:

![Character embeddings](images/embeddings.png)

Nobody told the model what a vowel or a capital letter is. It found those
groups because they help it predict text.

**Position.** Attention (next chapter) treats its input as a *set*, so on its
own it can't tell "dog bites man" from "man bites dog". A second table gives
each position (0, 1, 2 … 127) its own learned vector, which is added to the
character's vector. After this step each character is a point in 128-D space
that encodes both *what* it is and *where* it is.

---

## 3 · Attention: characters look at each other

📄 `CausalSelfAttention` in `tinygpt/model.py` · ▶ `python peek.py "your text" --layer 4 --head 2`

This is the part that makes a transformer a transformer. It is the **only**
place where information moves between positions.

Every character makes three vectors from its embedding:

| vector | plain-English role |
|---|---|
| **query** `q` | "what am I looking for?" |
| **key** `k` | "here's what I contain" |
| **value** `v` | "if you pick me, here's what I'll hand over" |

Then, for each character *i*:

```python
scores  = q_i · k_j / sqrt(head_dim)   for every earlier j   # how well does j match what i wants?
weights = softmax(scores)                                    # make them positive, sum to 1
output  = Σ weights_j * v_j                                  # a blend of what the matches offer
```

Plot `weights` for every character and you get an **attention pattern**. Rows
are the characters doing the looking, columns are what they look at:

![One attention head](images/attention_one_head.png)

The empty upper triangle is the **causal mask**. A character may only look at
itself and earlier characters, because when the model writes, the future
doesn't exist yet. (In code, those scores are set to `-inf` before softmax, so
they become exactly 0.)

**Multi-head.** Each block runs several attention *heads* side by side, each on
a slice of the vector with its own q/k/v weights. They specialise: one head
tracks the previous character, another the spaces between words, another
the line break before a speech. With 4 layers × 4 heads, `tinygpt` has 16
patterns:

![All 16 heads](images/attention_heads.png)

---

## 4 · The block: talk, then think

📄 `Block` and `MLP` in `tinygpt/model.py`

A transformer **block** is attention followed by an **MLP** (a small two-layer
network applied to each character separately):

```python
x = x + attention(layernorm(x))   # characters gather information from each other
x = x + mlp(layernorm(x))         # each character processes what it gathered
```

Three details matter more than they look:

1. **Residual connections** (`x = x + ...`). Each sub-layer *adds* to `x`
   instead of replacing it. Think of `x` as a running stream of notes per
   character that every layer can read from and write to. This is what lets
   you stack many blocks and still train them: the signal (and the gradient)
   always has a straight path through.
2. **LayerNorm** rescales each vector to a steady range before each sub-layer,
   which keeps training stable.
3. **The MLP** widens each vector 4× (128 → 512), applies a non-linearity
   (GELU), and narrows it back. Most of a model's parameters, and much of
   what it "knows", sit in these layers.

`tinygpt` stacks 4 blocks. GPT-3 stacks 96. After the last block, a final
LayerNorm and one linear layer (`lm_head`) turn each 128-number vector into 65
scores, one per possible next character.

---

## 5 · From scores to text

📄 `generate`, `next_token_probs` in `tinygpt/model.py` · ▶ `python peek.py "KING" --steps 15`

The scores (called **logits**) go through **softmax**, which makes them
positive and makes them add up to 1:

![Top guesses](images/next_char.png)

Then one character is **sampled** with those probabilities, appended, and the
model runs again. That loop is all that generation is, in every LLM.

**Temperature** divides the logits before softmax. Below 1 the favourite
becomes more likely (safe, repetitive). Above 1 long shots get a real chance
(creative, then nonsense). At 0, it always takes the top pick (greedy).

![Temperature](images/temperature.png)

**Top-k** keeps only the k most likely tokens before sampling, which cuts off
the long tail of unlikely picks. Try both live in `python chat.py` with
`/temp 1.2` or `/topk 5`.

---

## 6 · Training: how the weights get their values

📄 `train.py` · ▶ `python train.py --preset tiny` (1–2 minutes)

The training data is the text itself. Take any slice, and the target is the
same slice shifted by one character:

```
input:   F  i  r  s  t  ␣  C  i  t  i  z  e
target:  i  r  s  t  ␣  C  i  t  i  z  e  n
```

One slice of 128 characters gives 128 predictions to grade at once. Each
training step does five things:

```python
x, y = get_batch(train_data)      # 1. 32 random slices of Shakespeare
logits, loss, _ = model(x, y)     # 2-3. predict every next character and grade it
loss.backward()                   # 4. backpropagation: how should each weight move?
optimizer.step()                  # 5. move every weight a tiny bit that way
```

**The loss** is *cross-entropy*: `-log(probability given to the right
character)`, averaged. A model that guesses uniformly among 65 characters
scores `ln(65) = 4.17`. A handy reading: `e^loss` is roughly how many
characters the model is still hesitating between.

![Loss curve](images/loss_curve.png)

**Two curves, on purpose.** The blue line is measured on text the model trains
on. The orange line is measured on the last 10% of Shakespeare, which it never
trains on. While both fall, the model is learning patterns that carry over to
new text. If blue keeps falling while orange turns back up, it is
**overfitting** (memorising), and it's time to stop, add data or add dropout.

**The other moving parts in `train.py`:**

- **AdamW**: the optimizer. It keeps a running average of each weight's
  gradient, which makes for smoother, better-scaled steps than plain gradient
  descent. "W" is *weight decay*: a gentle pull of the weights toward zero.
- **Learning-rate schedule**: a short *warm-up* (big steps on random weights
  are unstable), then a cosine glide down to 10% (small steps for fine-tuning
  at the end).
- **Gradient clipping**: caps unusually large updates so a single bad batch
  can't wreck the run.
- **Dropout**: randomly zeroes 10% of activations during training, so the model
  can't lean on any single path. It is switched off when the model is used.

What the model wrote along the way (from `checkpoints/shakespeare.json`):

**Step 0** (random weights, val loss 4.18)

```text
A-HXVafNznb-jhdb'u.snvgoZeTc?LyJdp$:mV3jZmoxfOxF?eno;KEDxxXJ;JLiPY A&y3DlR$.KiId ZtVd,yV&NaxcbWupK&cUGIXDMQ'k-qa:WKbsk HQH KNMHKBQrtY&QhmDnGkLnY.:YGS?-.G-Po&gOcHFyVpwUjwp
AtG.vd&fGJA bxGS:alnONDUjpG!GW
3.ufrAnite QlG,KLySvuzmkZtY;LwdQtT,TLD
```

**Step 500** (val loss 2.15)

```text
DARRIIZA:
Whis I slay: the shear therum mysingse
Poods, your ingh my you. Clove,
Pour, it nomare omers thein momf thest of this shat wip.
```

**Step 1,500** (val loss 1.76)

```text
Cond Murdal like come with me to the raves.
CORIOLANUS:
But hears with for the bart and my peace and stould a warought,
By my in hand all chare sleaves the purge
```

**Step 3,000** (the end, val loss 1.63)

```text
As is all dead's daughter subjects from my earth.
Greats with your widows, and gone draw them,
But it his since, since nature have the intent
There Edward bring on Rushame, queen yew best my father,
```

---

## 7 · From tinygpt to Claude, DeepSeek and Kimi

The big models are the same machine. What changes is size, data and a list of
refinements, most of which are drop-in swaps for parts you've just read.

| | `tinygpt` | Big modern models |
|---|---|---|
| Parameters | 0.83 million | GPT-3: 175 billion · DeepSeek-V3: 671B · Kimi K2: 1 trillion |
| Tokens | characters, 65 | BPE sub-words, ~100k–200k |
| Context | 128 characters | 128k+ tokens |
| Position | learned table, added once | **RoPE**: rotates queries and keys by position in every layer |
| Normalisation | LayerNorm | **RMSNorm** (simpler, same job) |
| MLP | GELU | **SwiGLU**. DeepSeek and Kimi use a **mixture of experts**: hundreds of MLPs in most blocks, a router sends each token to 8 of them, so only 3–6% of the weights run for any one token |
| Attention | 4 heads with their own keys and values | **GQA** (heads share keys/values) or **MLA** (DeepSeek, Kimi: compressed keys/values) to save memory |
| Training data | 1 MB of Shakespeare | ~15 trillion tokens of web pages, books and code |
| Compute | ~10 minutes on a laptop CPU | thousands of GPUs for weeks or months |
| After pre-training | nothing: it only continues text | **instruction tuning** on example conversations, then **reinforcement learning** from human and AI feedback, which turns a text-continuer into an assistant |

Anthropic and OpenAI don't publish the sizes or exact designs of Claude and
GPT-4/5. The open-weight models (DeepSeek, Kimi, Llama, Qwen) publish theirs,
and they all follow the decoder-only shape in `tinygpt/model.py`.

**Why does a chat model answer questions when `tinygpt` just rambles?** A
model pre-trained on raw text is a *base model*: it continues documents. To
make an assistant, it's further trained on conversations laid out as
`User: … Assistant: …`, and the app wraps your message in that layout. `chat.py`
plays the same trick with Shakespeare's layout (`ROMEO:\n…\n\n`), which is why
it "answers" as another character.

---

## 8 · Things to try

1. **Watch it learn**: `python train.py --preset tiny --out checkpoints/tiny.pt`,
   then `python chat.py --ckpt checkpoints/tiny.pt`. Compare with the shipped model.
2. **Your own text**: `python train.py --data my_text.txt --out checkpoints/mine.pt`.
   Song lyrics, your notes, code: anything over ~200 KB works.
3. **Break it on purpose**: train with `--n-layer 1`, or `--block-size 8` (it
   can only see 8 characters back), and watch what it can no longer do.
4. **Overfit**: `--dropout 0 --max-iters 8000` on a small text and watch the
   orange line turn up.
5. **Hunt for heads**: `python peek.py "First Citizen:" --layer 1 --head 1` …
   go through all 16 and name each one's habit.

Next: [lesson 2, a real tokenizer](lessons/02-tokenizer.md). All lessons are listed in the [README roadmap](../README.md#roadmap).
