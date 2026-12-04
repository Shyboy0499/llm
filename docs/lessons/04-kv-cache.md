# Lesson 4 · The KV cache: writing without redoing work

When a model writes, it adds one token at a time, and lesson 1's `generate`
reran the whole model on the whole text for every new token. Every LLM you
use avoids that with a **KV cache**: it remembers each token's keys and
values, so a new token only has to compute its own. This lesson adds one to
tinygpt, races the two versions, and works out why the cache, not the
model's weights, decides how long a context a big model can serve.

> **Interactive version:** open [`docs/explainer/kvcache.html`](../explainer/kvcache.html)
> in a browser (it works offline). Step through generation with and without a
> cache, watch the shelves fill, and size the cache of Llama 3 or DeepSeek-V3
> for any context and number of users.

📄 `tinygpt/model.py` (`KVCache`, `CausalSelfAttention.forward`, `GPT.generate`) · ▶ `kv_cache_race.py`

```bash
python kv_cache_race.py                        # the Shakespeare model, 500 tokens
python kv_cache_race.py -n 1000 --window 1024  # a longer window: the gap grows
python kv_cache_race.py --ckpt checkpoints/gpt2.pt -n 300   # the real GPT-2 (lesson 6)
```

![The race in the terminal](../images/terminal_kv_race.png)

Both runners get the same CPU time, in turns. When the cached one has
written 1,000 tokens, the other has written 351.

---

## 1 · The waste

Writing 12 tokens the simple way runs the model on 1 token, then 2, then 3,
... then 12: 78 token computations, of which 66 repeat earlier work.

![Without a cache: 78 computations. With one: 12](../images/kv_cache_work.png)

Each row is one generation step. On the left, every step recomputes every
token so far. On the right, only the newest token (dark) goes through the
model; everything it needs from the earlier ones (light) is read from the
cache.

## 2 · Why it's allowed

In attention, token `i` compares its query with the keys of tokens `0..i`
and averages their values. Two facts make the cache possible:

1. **Causal masking.** A token never looks at later tokens, so adding a new
   token at the end can't change anything computed for the earlier ones.
2. **The only thing a later token needs from an earlier one is its key and
   value**, in every layer. Not its query, not its MLP output.

So the past keys and values are fixed forever, and that's all we keep: per
layer, two tensors of shape `[batch, heads, tokens so far, head_dim]`.

## 3 · The code

The cache itself is a few lines:

```python
class KVCache:
    def append(self, k, v):
        """Add the newest keys/values and return all of them."""
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)
        return self.k, self.v
```

Attention changes in three places:

```python
start = cache.length                     # where the new token sits in the text
q = apply_rope(q, cos, sin, start)       # rotate by its real position (lesson 3)
k, v = cache.append(k, v)                # attend to old + new keys and values
visible = causal_mask[:, :, start:start + T, :k.size(2)]   # this row of the mask
```

and `generate` runs the prompt once to fill the caches, then feeds only the
newest token:

```python
logits = self(idx[:, -1:], caches=caches)   # one token in, one prediction out
```

`tests/test_modern.py` checks that the cached model gives **the same logits**
as the full one (to 0.00001) and the same greedy text, for every
architecture from lesson 3.

## 4 · Measured

![Time per token grows without a cache and stays flat with one](../images/kv_cache_speed.png)

Without the cache, each token costs more than the last, because the text it
reruns keeps growing. With it, the cost per token is flat (attending over a
longer cache does cost a little more, but it's small next to running every
layer). Over 1,000 tokens, the cache is **7× faster**, and the gap keeps
widening with length.

On the real GPT-2 (124M parameters, lesson 6), for 300 tokens on a 4-core CPU:

| | tokens per second |
|---|---|
| without cache | 7 |
| with KV cache | **48** |

## 5 · When the window is full

tinygpt's window is 128 tokens. Once the cache holds 128, the oldest token
has to go, but positions are baked into the cached keys (RoPE rotated them;
in the GPT-2 block, the position vectors are mixed into everything), so we
can't just drop the first entry and shift. `generate` starts a fresh cache
from the most recent 3/4 of the window: one slower step every 32 tokens
instead of a slow step every time. Big models mostly avoid the problem with
huge windows (128k-1M tokens); some, like Mistral 7B and Gemma 2 and 3, also use
*sliding-window* layers that only ever attend to the last few thousand tokens.

## 6 · The price: memory

The cache trades computation for memory. Per token it stores, in every layer,
one key and one value per key/value head:

```
bytes per token = 2 (k and v) × layers × kv_heads × head_dim × bytes per number
```

| model | per token | for a full window |
|---|---|---|
| tinygpt (4 layers, 4 heads × 32, float32) | 4 KB | 128 tokens: 0.5 MB |
| GPT-2 small (12 layers, 12 heads × 64, float32) | 72 KB | 1,024 tokens: 75 MB |
| Llama 3 70B (80 layers, **8** KV heads × 128, bf16) | 320 KB | 128k tokens: **43 GB** |
| the same without GQA (64 KV heads) | 2.5 MB | 128k tokens: **344 GB** |
| DeepSeek-V3 (61 layers, MLA: 576 numbers per layer, bf16) | 69 KB | 128k tokens: 9 GB |

For a long conversation, the cache outgrows the GPU memory long before the
weights do, and it's per user: a server answering 50 people holds 50 caches.
That's why lesson 3's grouped-query attention (8× smaller here) and
DeepSeek's latent attention exist: they're **cache-shrinking** inventions.

## 7 · Two phases: prefill and decode

Serving a request has two very different parts:

- **Prefill**: the prompt is processed in one go. All its tokens go through
  the model in parallel, filling the cache. Lots of arithmetic, done
  efficiently.
- **Decode**: one token at a time. Each step does little arithmetic but has to
  read every weight and the whole cache from memory. Memory speed, not
  arithmetic, is the limit.

This is why an answer streams in word by word while a long prompt is read in
a second or two, and why API price lists charge more for output tokens than for input
tokens.

**Prompt caching** (Claude, GPT, Gemini, DeepSeek all offer it) is the same
idea one level up: if many requests start with the same long prefix (a
system prompt, a document, a codebase), the server keeps that prefix's KV
cache and skips its prefill next time. That's why cached input tokens are
cheaper and faster.

## 8 · In the code

| File | What changed |
|---|---|
| `tinygpt/model.py` | `KVCache`; attention takes a `cache`; `GPT.forward(..., caches=)`; `generate(use_cache=True)` |
| `kv_cache_race.py` | new: the race |
| `tests/test_modern.py` | cached = uncached, for logits and for generated text; the cache can't overflow the window |

## Exercises

1. **Find the crossover.** Run `kv_cache_race.py -n 50` and `-n 2000 --window 2048`.
   How does the speed-up depend on length? Why?
2. **Turn it off.** In `chat.py`, call `generate(..., use_cache=False)`. Can you
   feel the difference with the GPT-2 checkpoint?
3. **Size it.** How big is the cache for GPT-2 at its full 1,024 tokens with a
   batch of 32 users? What if it used 4 KV heads instead of 12?
4. **Break it.** In `apply_rope`, ignore `start` (always rotate from position
   0). Which test fails, and why?

Next: [lesson 6, running GPT-2](06-gpt2.md). (Lesson 5, scaling up on a GPU,
is still to come.)
