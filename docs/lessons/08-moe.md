# Lesson 8 · Mixture of experts

DeepSeek-V3 has 671 billion parameters but uses only 37 billion for each
token. Kimi K2 has a trillion and uses 32 billion. Qwen3, Mixtral, Llama 4
and (reportedly) GPT-4 work the same way: they are **mixtures of experts
(MoE)**. Instead of one big MLP that every token goes through, each block
has many small MLPs, the *experts*, and a *router* that picks a few of them
for each token. This lesson adds MoE to tinygpt, trains one, and shows what
its experts learned to specialise in, with nobody telling them to.

📄 `tinygpt/model.py` (`MoE`) · ▶ `moe_lab.py`

```bash
python train.py --arch modern --moe 8      # 8 experts per block, 2 per token
python moe_lab.py                          # see the routing
python moe_lab.py --layer 4                # what block 4's experts took
python moe_lab.py --layer 4 --char e       # where block 4 sends the letter e, and why
python chat.py --ckpt checkpoints/shakespeare-modern-moe8.pt
```

> **Interactive version:** open [`docs/explainer/moe.html`](../explainer/moe.html)
> in a browser (it works offline). The trained model runs in the page: type
> any text and see which experts each block sends every character to, and
> how sure the router was.

---

## 1 · The idea: more parameters, same work per token

An MLP's parameters are where a transformer stores most of what it knows.
More parameters, more knowledge, but every parameter costs arithmetic for
every token. MoE breaks that link:

```
dense block:   x ──► MLP (hidden 344) ──────────────────────────────► out

MoE block:     x ──► router: a score for each of 8 experts
                     │  keep the top 2, e.g. expert 3 (0.7) and expert 6 (0.3)
                     ├─► expert 3 (hidden 172) ──► × 0.7 ─┐
                     └─► expert 6 (hidden 172) ──► × 0.3 ─┴─► out
```

Each expert is half as wide as the dense MLP, and a token uses 2 of them,
so it does the same arithmetic as before. But the block now holds 8 experts:
4× the MLP parameters. Different tokens use different experts, so the model
as a whole knows more than any one token pays for.

| | dense modern (lesson 3) | MoE, 8 experts, top 2 |
|---|---|---|
| parameters | 808,320 | 2,397,568 |
| used per token | 808,320 | 812,416 (the extra 4,096 are the routers) |

The real ones, for scale:

| model | experts per block | used per token | total parameters | active per token |
|---|---|---|---|---|
| Mixtral 8x7B | 8 | 2 | 47 B | 13 B |
| DeepSeek-V3 | 256 + 1 shared | 8 + 1 | 671 B | 37 B |
| Kimi K2 | 384 + 1 shared | 8 + 1 | 1,000 B | 32 B |
| Qwen3-235B-A22B | 128 | 8 | 235 B | 22 B |

The **shared expert** in DeepSeek and Kimi is one expert that every token
uses, for common knowledge, so the routed experts can specialise more.
`--moe-shared 1` adds one to tinygpt.

## 2 · The router

The router is one linear layer: it turns each token's vector into one score
per expert. Softmax makes the scores probabilities; the top 2 are kept and
renormalised to sum to 1; the two experts' outputs are mixed with those
weights.

```python
probs = F.softmax(self.router(flat), dim=-1)              # [tokens, experts]
weights, chosen = probs.topk(self.top_k, dim=-1)          # each token's top_k experts
weights = weights / weights.sum(-1, keepdim=True)
for e, expert in enumerate(self.experts):
    rows, slot = (chosen == e).nonzero(as_tuple=True)     # the tokens that picked expert e
    out.index_add_(0, rows, weights[rows, slot, None] * expert(flat[rows]))
```

The router learns like everything else: through the weights, the loss
reaches it, and it learns which expert serves which token best.

## 3 · Keeping the experts busy

Left alone, routers collapse: an expert that's slightly better early gets
more tokens, so it learns faster, so it gets even more tokens, and the rest
starve. A small extra loss prevents this (from Google's Switch Transformer):

```
balance loss = number of experts × Σ (share of tokens sent to expert e) × (average router probability of e)
```

It's smallest (exactly 1) when both are even across experts. tinygpt adds
0.01 × this to the training loss (`--moe-aux`). DeepSeek-V3 mostly replaces
it with a simpler trick: after each step, raise a small bias on the scores of
under-used experts and lower it on over-used ones.

## 4 · Results

Same data, same 3,000 steps of 32 × 128 characters, and the same arithmetic
per token as lesson 3's dense modern model:

![Validation loss of the dense and MoE models, and their parameters](../images/moe_vs_dense.png)

| | dense modern (lesson 3) | MoE, 8 experts, top 2 |
|---|---|---|
| validation loss at step 500 | 1.786 | 1.708 |
| validation loss at step 3,000 | 1.510 | **1.483** |
| training loss at step 3,000 | 1.286 | 1.224 |

The MoE is ahead at every one of the 12 evaluations, by 0.02 to 0.08: three
times the parameters, for the same work per token. Two things to notice:

- **The lead shrinks** (0.078 at step 500, 0.027 at the end). Both models
  are approaching what 1 MB of Shakespeare can teach.
- **The gap in training loss (0.062) is twice the gap in validation loss.**
  Part of the extra capacity went into memorising this small text rather than
  into anything that carries over to unseen lines. Real MoEs train on
  trillions of tokens, where there's always more to learn than to memorise:
  that's where their extra parameters pay off.

One run each, like lesson 3's ablations, so the exact size of the gap would
wobble with another seed; that it holds at every evaluation is the solid part.

## 5 · What did the experts learn?

![Routing in the terminal](../images/terminal_moe.png)

Nobody told the experts what to do. Routers and experts started random, and
the only signal was the loss. Still, a pattern appears (expert numbers as
`moe_lab.py` shows them):

**Block 1 sorts by letter.** Its experts split the alphabet among themselves
almost cleanly. Expert 7 takes r, l, d, k, the colon and capital T and R
(98-100% of each); expert 6 takes n, u, h, full stops and apostrophes;
expert 4 takes t, y, commas and capital A. 87% of tokens go to the expert
their character usually gets. In block 1 a token's vector is still mostly
*which character it is*, so that's what the router can go on.

**Later blocks sort by context.** By block 4 that share falls to 65%:

```
  block 1   ██████████████████████████▏     87%
  block 2   ██████████████████████▌         75%
  block 3   █████████████████████▍          71%
  block 4   ███████████████████▍            65%
```

Some block 4 experts still own something easy to name: expert 7 takes 99% of
spaces; expert 2 takes line breaks and the capitals that start a line or a
speaker's name (⏎ 89%, W 96%, H 76%); expert 8 takes capital vowels. But
common letters are now split. The letter r goes to four experts, and the
contexts view finds the clue: expert 5 gets r's that follow an e (*whereby*,
*chamber*), expert 4 the r's that end a word (*wear*, *your*). The
character's own vector is identical every time; what differs is what
attention has mixed into it on the way to block 4.

Mistral found the same in Mixtral: experts don't line up with topics like
biology or philosophy, but with syntax, such as Python's `self` or
indentation. Experts specialise in whatever helps predict the next token,
which is rarely a neat human category.

## 6 · The catch

- **Memory.** All 8 experts must be in memory even though each token uses
  2. DeepSeek-V3 needs hundreds of GB of GPU memory to serve; that's why
  MoE models run on many GPUs at once, with different experts on different
  GPUs (*expert parallelism*).
- **Uneven work.** On a real batch, some experts get more tokens than
  others; servers cap each expert's load (*capacity*) and drop or reroute the
  overflow.
- **On a CPU, small MoE is slow.** tinygpt runs the experts one after
  another in a Python loop, so it trains slower than the dense model even
  though it does the same arithmetic. GPU kernels group tokens by expert and
  run them all at once.

## 7 · In the code

| File | What changed |
|---|---|
| `tinygpt/model.py` | `MoE` (router, experts, balance loss); `MLP` and `SwiGLU` take a width; `GPT.active_params()`; the balance loss is added while training |
| `train.py` | `--moe N`, `--moe-top-k`, `--moe-shared`, `--moe-aux` |
| `moe_lab.py` | new: routing, usage, specialisation and context views |
| `tests/test_moe.py` | top-k routing, one expert = an MLP, the balance loss's minimum, cached generation |

## Exercises

1. **No balancing.** Train with `--moe-aux 0` and run `moe_lab.py` on it.
   How many experts does each block really use?
2. **Top-1.** `--moe 8 --moe-top-k 1` (the Switch Transformer's choice). Each
   expert is then as wide as the dense MLP. Better or worse?
3. **A shared expert.** `--moe 8 --moe-shared 1`. Do the routed experts
   specialise more?
4. **More, smaller experts.** `--moe 16 --moe-top-k 4`: DeepSeek's
   "fine-grained experts" idea. Same arithmetic per token; is the loss lower?

Next: you've now built, piece by piece, the architecture of a 2025 open
model. Go back to [the README](../../README.md) for the whole path.
