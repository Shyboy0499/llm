# Lesson 3 · The modern block

tinygpt's block is GPT-2's, from 2019. The open models of 2023-2025 (Llama 3,
DeepSeek-V3, Qwen, Kimi K2) still stack the same kind of block, but four
parts have been swapped for better ones. This lesson adds all four to
tinygpt as switches, trains a model of the same size with them, and
measures what each one is worth.

> **Interactive version:** open [`docs/explainer/modern.html`](../explainer/modern.html)
> in a browser (it works offline). Turn RoPE's clock hands and watch the
> attention score depend only on distance; normalise your own vector; see the
> matrices to scale.

📄 `tinygpt/model.py` (`RMSNorm`, `SwiGLU`, `rope_tables`, `apply_rope`, `n_kv_head`) · ▶ `train.py --arch modern`

```bash
python train.py --arch modern                    # ~15 min on a laptop CPU
python chat.py --ckpt checkpoints/shakespeare-modern.pt
python train.py --pos rope --out checkpoints/rope-only.pt   # change one part only
python train.py --arch modern --n-kv-head 1      # grouped-query attention, taken to the extreme
```

![GPT-2's block next to the modern block](../images/modern_block.svg)

The yellow boxes are what changed. The shape didn't: embeddings, then a stack
of blocks (attention, then MLP, each added back to the residual stream), then
the output layer.

| | GPT-2 (lesson 1) | modern | used by |
|---|---|---|---|
| normalisation | LayerNorm | **RMSNorm** | Llama, DeepSeek, Qwen, Kimi, Gemma, Mistral |
| MLP | GELU, 4× wide | **SwiGLU**, 8/3× wide | the same (Gemma: GeGLU, the same idea with GELU) |
| positions | a learned table, added once | **RoPE**: rotations inside every attention layer | the same |
| keys and values | one set per head | **shared by groups of heads (GQA)** | Llama 3, Qwen, Mistral (DeepSeek and Kimi use MLA, see below) |
| bias vectors | yes | **none** | most (Qwen 2 kept them for queries, keys and values) |

---

## 1 · RMSNorm: rescale, don't re-centre

Before attention and before the MLP, each token's vector is normalised so
its numbers stay in a steady range however deep the stack gets.

LayerNorm subtracts the vector's mean, then divides by its spread. RMSNorm
skips the mean and only divides by the root-mean-square. For the vector
`[2, 4, 6]`:

| | step by step | result |
|---|---|---|
| LayerNorm | mean 4 → `[-2, 0, 2]`, spread 1.63 → | `[-1.22, 0.00, 1.22]` |
| RMSNorm | RMS = √((4 + 16 + 36) / 3) = 4.32 → | `[0.46, 0.93, 1.39]` |

RMSNorm keeps the vector's direction (it only shrinks it) and does less
arithmetic. It trains as well, so everyone switched. Both then multiply by
learned gains (`self.weight`); LayerNorm also adds a learned bias, RMSNorm
doesn't.

```python
def forward(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
```

## 2 · SwiGLU: an MLP with a gate

GPT-2's MLP widens each vector 4×, applies GELU, and narrows it back:

```python
down(gelu(up(x)))                    # 2 matrices: 128 -> 512 -> 128
```

SwiGLU computes two projections side by side. One goes through SiLU (a
smooth curve like GELU) and acts as a **gate**: multiplied element by element
with the other, it can turn each hidden feature up, down or off depending on
the input.

```python
down(silu(gate(x)) * up(x))          # 3 matrices: 128 -> 344 (twice) -> 128
```

Three matrices instead of two, so the hidden layer is 8/3 as wide (344
instead of 512) to keep the size equal: 132,096 parameters per block against
GPT-2's 131,712. Why gating works so well isn't fully understood. The paper
that introduced it (Shazeer, 2020) famously credits "divine benevolence".

## 3 · RoPE: positions as rotations

Attention by itself has no idea of order. GPT-2 fixes that with a table of
128 learned vectors, one per position, added to the tokens at the very start.
RoPE (rotary position embedding) does something cleverer, inside every
attention layer:

1. Read each query and key vector as pairs of numbers, i.e. as arrows in 2-D.
2. At position `p`, turn pair `i` by the angle `p × fᵢ`. The first pair turns
   1 radian per position, the last only 0.0002: fast and slow clock hands.
3. Compute attention scores as usual.

![RoPE: each pair is a clock hand; scores depend only on distance](../images/rope.png)

Turning both arrows changes their dot product only by the **difference** of
their angles, so the score between a query at position 40 and a key at 37 is
the same as between 5 and 2. Look at the right panel: every diagonal (one
fixed distance) has a single colour. The model learns *relative* positions
("the token 3 back") for free, and it gets them in every layer, not just at
the bottom. There's also no table to learn: 16,384 fewer parameters here.

```python
x1, x2 = x[..., 0::2], x[..., 1::2]                       # the pairs
rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
```

That's the 2-D rotation formula from school, applied to every pair at once.
Because position is just an angle, RoPE models can be stretched to longer
contexts after training by slowing the clocks down (Llama 3.1 does this to
reach 128k tokens).

## 4 · Grouped-query attention: share keys and values

With 4 heads, GPT-2 computes 4 queries, 4 keys and 4 values per token. GQA
keeps all the queries but lets groups of heads **share** one key and one
value:

```
standard (4 KV heads)    q1 q2 q3 q4     k1 k2 k3 k4     v1 v2 v3 v4
GQA      (2 KV heads)    q1 q2 q3 q4     k1    k2        v1    v2
MQA      (1 KV head)     q1 q2 q3 q4     k1              v1
```

It barely changes quality, and it shrinks the thing that limits big models
when they write: the **KV cache** of lesson 4. Llama 3 70B has 64 query heads
and only 8 key/value heads, so its cache is 8× smaller. In tinygpt:
`--n-kv-head 2` or `--n-kv-head 1`. The code is one line: each key/value
head is copied for its group (`repeat_interleave`) before attention.

DeepSeek-V3 and Kimi K2 go further with **multi-head latent attention (MLA)**:
they store one small compressed vector per token and rebuild the keys and
values from it, which makes the cache smaller still.

## 5 · No biases

Every linear layer computes `x @ W + b`. Modern models drop the `b`: it
costs parameters and memory, adds nothing measurable at scale, and makes
training a little more stable. In tinygpt, `bias=False`.

---

## 6 · Does it work? Same size, same data, same steps

| | GPT-2 block | modern block |
|---|---|---|
| parameters | 826,368 | 808,320 |
| validation loss after 3,000 steps | 1.630 | **1.510** |
| steps to reach 1.63 | 3,000 | **≈ 1,000** |
| training time | the same | the same |

![The modern block trains faster and ends lower](../images/modern_vs_gpt2.png)

The modern block is slightly *smaller*, and it reaches the old block's final
loss in a third of the steps. Its writing after 3,000 steps:

```text
Messenger:
It is not by load.

CAMILLO:
What's the face of priest.

FLORIZEL:
Seek you have King Henry is any of my lord,
And I will not be to such a time to know.
```

## 7 · Which part matters?

The modern block changes several things at once. To see what each is worth,
train GPT-2's block with **one** modern part swapped in, and nothing else:

```bash
python train.py --norm rmsnorm --out checkpoints/ablation-rmsnorm.pt
python train.py --mlp swiglu   --out checkpoints/ablation-swiglu.pt
python train.py --pos rope     --out checkpoints/ablation-rope.pt
```

Researchers call this an **ablation**: remove (or add) one part, keep
everything else fixed, measure.

![GPT-2's block with one modern part at a time](../images/modern_ablations.png)

All five have between 808 and 831 thousand parameters and trained on the same
text for the same 3,000 steps.

- **RoPE gives the most: 62% of the gain on its own**, and it gives it
  earliest (loss 2.06 at step 250, against 2.38). With RoPE the model doesn't
  have to learn a table of 128 positions first: "3 characters back" comes
  built in, in every layer.
- **SwiGLU gives half the gain.** The gate lets each hidden feature switch
  itself on or off depending on the input, and that is worth more than the
  same number of parameters in a plain MLP.
- **RMSNorm gives almost nothing**: its curve lies on top of GPT-2's, and
  its 0.015 at the end is about as big as the wobble between evaluations
  (GPT-2's own run went from 1.619 to 1.630 in its last 250 steps). That's
  expected. Models switched to RMSNorm because it's *cheaper* and just as
  good, not because it's better.
- **The parts don't add up.** 0.015 + 0.061 + 0.074 = 0.150, but all of them
  together give 0.120. Improvements overlap: once RoPE has made the early
  steps easy, SwiGLU has less left to fix. This is why researchers test each
  change in the full recipe, not only alone.

One run each, with one random seed: differences under about 0.01 here are
noise. Real labs run ablations like these at several sizes before they
choose a recipe for a model that costs millions to train.

## 8 · In the code

| File | What changed |
|---|---|
| `tinygpt/model.py` | `GPTConfig` gains `norm`, `mlp`, `pos`, `n_kv_head`, `bias` and `GPTConfig.modern()`; new `RMSNorm`, `SwiGLU`, `rope_tables`, `apply_rope` |
| `train.py` | `--arch modern`, and `--norm`, `--mlp`, `--pos`, `--n-kv-head` to change one part at a time |
| `tests/test_modern.py` | RMSNorm gives unit RMS; RoPE preserves length and depends only on distance; every combination is causal and trains |

With the default settings, the model computes exactly what it did before
(the lesson 1 checkpoint still loads and gives identical outputs).

## Exercises

1. **GQA.** Train `--arch modern --n-kv-head 2` and `--n-kv-head 1`. How much
   does the loss change? How many parameters did you save?
2. **Modern minus RoPE.** `--arch modern --pos learned`. How much of the gain
   is left?
3. **Slow clocks.** In `rope_tables`, change `base` from 10,000 to 100. Which
   positions can the model still tell apart? Retrain and compare.
4. **Look inside.** `python peek.py "ROMEO:" --ckpt checkpoints/shakespeare-modern.pt`.
   Do its heads look like the GPT-2 block's heads?
5. **Do the arithmetic.** Check the LayerNorm and RMSNorm results for
   `[2, 4, 6]` by hand, then with `RMSNorm(3)(torch.tensor([2., 4., 6.]))`.

Next: [lesson 4, the KV cache](04-kv-cache.md).
