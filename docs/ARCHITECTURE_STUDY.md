# The architecture study: which changes really make the model better?

Every lesson so far added a part that big labs use: RMSNorm, SwiGLU and RoPE
(lesson 3), the KV cache (lesson 4), mixture of experts (lesson 8). Lesson 3
tested three of them once each, on 1 MB of Shakespeare. One run on a text
that small can't tell a real gain from luck. This study asks the question
again, properly, and adds the newer ideas people talk about now: QK-norm,
grouped-query and latent attention (the KV cache tricks of DeepSeek), and a
JEPA-style objective.

```
python scripts/ablate.py --list        # the variants
python scripts/ablate.py --jobs 4      # the whole study (about 7 hours on 4 CPU cores)
python scripts/ablate.py --speed       # time generation again, one model at a time (about 3 min)
python scripts/ablate.py --table       # rebuild the table below from the saved runs
python train.py --arch recommended     # use what it found (the modern block + QK-norm)
```

## How the test is kept fair

| kept the same | value |
|---|---|
| training text | 261 PG-19 books, 102 MB (`python scripts/download_books.py --books 300` on the books branch) |
| held-out text | the middle 40,000 characters of each of PG-19's 50 validation books (2 MB, never trained on) |
| tokenizer | BPE, 4,096 tokens, learned once from the first 20M training characters, shared by every run |
| size | 4 blocks, width 256, 8 heads of 32, context 256: about 5.3M parameters |
| training | 2,000 steps x 16 sequences x 256 tokens = 8.2M tokens (a quarter of the text, so nothing is seen twice), AdamW, peak learning rate 1e-3, 150 warm-up steps, cosine to 10%, weight decay 0.1, gradient clipping 1.0, dropout 0 |
| batches | the same batches in the same order for every variant with the same seed |
| seeds | 2 per variant (1 and 2); 3 for the reference and for QK-norm, whose first two seeds were a close call |

Changing one part changes the parameter count a little; the deep and wide
variants were sized to land within 3% of the reference. Where the change is
*about* parameters (tied embeddings, GQA, MQA, MLA, MoE) the table shows the
count, so you can see what was traded.

**The score** is bits per character on the whole held-out text, with every
token predicted once from up to a full window of context (the same rule as
`scripts/benchmark.py`). Lower is better. 0.01 bits per character is about
0.7% of the loss.

**The verdict** compares each variant with its reference (GPT-2's block for
the `gpt2+` rows, the modern block for the rest) seed by seed, on the same
batches. "better" or "worse" means *both* seeds moved the same way by more
than 0.005; anything else is "no clear change". That is a deliberately
cautious rule: with two seeds, a small real effect can still read as "no
clear change", but a "better" is unlikely to be luck.

The other columns:

- **KV cache / token**: numbers the model keeps per token while it writes,
  summed over all layers (x2 for bytes in 16-bit floats). This, not the
  weights, is what limits context length and the number of users per GPU in
  big models.
- **s/step**: training time per step, on one CPU thread, with 4 runs sharing
  the machine (so only big gaps mean anything).
- **gen tok/s**: tokens written per second with the KV cache, greedy, one
  thread, each model timed alone (`--speed`, best of 3).
- **repeats** (samples in [architecture_study/samples.md](architecture_study/samples.md)): the share of 4-word phrases in the model's writing (4 prompts,
  160 tokens each, temperature 0.8, top-50) that already appeared earlier in
  the same sample. A model stuck in a loop scores high.

## Results

<!-- table -->
| variant | bits/char | vs reference | verdict | params | KV cache / token | s/step | gen tok/s | repeats |
|---|---|---|---|---|---|---|---|---|
| `gpt2` | 1.926 ±0.003 |  | reference | 5.32M | 2,048 | 1.28 | 667 | 0.0% |
| `gpt2+rmsnorm` | 1.927 ±0.004 | +0.000 (-0.001 to +0.001) vs gpt2 | no clear change | 5.32M | 2,048 | 1.32 | 574 | 0.0% |
| `gpt2+swiglu` | 1.889 ±0.001 | -0.037 (-0.040 to -0.035) vs gpt2 | better | 5.34M | 2,048 | 1.27 | 691 | 0.1% |
| `gpt2+rope` | 1.811 ±0.002 | -0.115 (-0.116 to -0.114) vs gpt2 | better | 5.26M | 2,048 | 1.34 | 553 | 0.0% |
| `modern` | 1.793 ±0.008 |  | reference | 5.26M | 2,048 | 1.33 | 546 | 0.1% |
| `modern+qknorm` | 1.784 ±0.006 | -0.010 (-0.019 to -0.001) vs modern | no clear change | 5.26M | 2,048 | 1.38 | 506 | 0.1% |
| `modern+tied` | 1.793 ±0.006 | +0.002 (+0.001 to +0.004) vs modern | no clear change | 4.21M | 2,048 | 1.36 | 548 | 0.5% |
| `modern+gqa2` | 1.800 ±0.008 | +0.009 (+0.009 to +0.009) vs modern | worse | 4.87M | 512 | 1.26 | 535 | 0.1% |
| `modern+mqa` | 1.810 ±0.002 | +0.019 (+0.013 to +0.025) vs modern | worse | 4.80M | 256 | 1.26 | 538 | 0.3% |
| `modern+mla64` | 1.823 ±0.001 | +0.032 (+0.026 to +0.038) vs modern | worse | 5.08M | 320 | 1.62 | 374 | 0.0% |
| `modern+mla128` | 1.818 ±0.000 | +0.027 (+0.019 to +0.035) vs modern | worse | 5.28M | 576 | 1.69 | 331 | 0.0% |
| `modern+moe4` | 1.780 ±0.001 | -0.011 (-0.020 to -0.002) vs modern | no clear change | 7.38M (5.27M active) | 2,048 | 1.53 | 355 | 0.2% |
| `modern+jepa` | 1.796 ±0.003 | +0.005 (-0.000 to +0.010) vs modern | no clear change | 5.39M | 2,048 | 1.43 | 549 | 0.0% |
| `modern+jepa-0.1` | 1.793 ±0.006 | +0.002 (+0.000 to +0.003) vs modern | no clear change | 5.39M | 2,048 | 1.39 | 543 | 0.0% |
| `modern-deep` | 1.796 ±0.000 | +0.005 (-0.002 to +0.012) vs modern | no clear change | 5.12M | 3,072 | 1.64 | 367 | 0.1% |
| `modern-wide` | 1.811 ±0.000 | +0.020 (+0.012 to +0.028) vs modern | worse | 5.09M | 1,280 | 1.11 | 792 | 0.0% |
| `modern+dropout` | 1.826 ±0.007 | +0.035 (+0.034 to +0.036) vs modern | worse | 5.26M | 2,048 | 1.95 | 532 | 0.0% |
| `modern-lr2x` | 1.785 ±0.001 | -0.006 (-0.014 to +0.002) vs modern | no clear change | 5.26M | 2,048 | 1.31 | 559 | 0.0% |
| `modern-lr0.5x` | 1.822 ±0.007 | +0.031 (+0.031 to +0.031) vs modern | worse | 5.26M | 2,048 | 1.31 | 531 | 0.0% |
| `modern+qknorm-lr2x` | 1.779 ±0.003 | -0.015 (-0.022 to -0.007) vs modern | better | 5.26M | 2,048 | 1.55 | 515 | 0.2% |
<!-- /table -->

![change in bits per character for every variant](images/architecture_study.svg)

43 runs, about 35 CPU-hours. Runs were stopped by a 2-hour job limit several
times and carried on from their last save; a resumed run gets exactly the
batches and random numbers it would have had (the generators are saved too).

## What it means

**The modern block is a big, real gain, and almost all of it is RoPE.** GPT-2's
block scores 1.926 bits per character; the modern block 1.793, 0.13 better on
both seeds it was paired with (about 7% of the loss). Added alone: RoPE -0.115, SwiGLU -0.037,
RMSNorm 0.000. So RMSNorm is kept because it is cheaper, not because it
learns better, and learned positions are what GPT-2 got most wrong at this
size.

**One new part is worth adding: QK-norm, and it pays off most with a higher
learning rate.** On its own it helped on all three seeds (by 0.001, 0.008 and
0.019), which my cautious rule still calls "no clear change". Its job is to
keep attention scores from running away, which is what makes a higher
learning rate safe, and that is where it shows: QK-norm with a learning rate
of 2e-3 beat the modern block on all three seeds, by 0.015 on average (0.007
to 0.022). The doubled rate without QK-norm was a coin toss (+0.002 and
-0.014). `GPTConfig.recommended()` and `train.py --arch recommended` are the
modern block with QK-norm; give it `--lr 2e-3 --dropout 0` when the text is
big.

**The KV cache tricks save memory and cost quality, in this order of value:**

| variant | cache per token | quality cost |
|---|---|---|
| GQA, 2 key/value heads | 4x smaller | +0.009 |
| MQA, 1 key/value head | 8x smaller | +0.019 |
| MLA, 128-number latent | 3.6x smaller | +0.027 |
| MLA, 64-number latent | 6.4x smaller | +0.032 |

At this size GQA is the best trade and MLA the worst: it loses more than
MQA while saving less, and it trains and writes slower here because this
version rebuilds keys and values at every step. A likely reason: MLA's keys
carry position only through a 16-number rotated part shared by all heads,
and at width 256 that is a big squeeze. DeepSeek reports MLA matching or
beating full attention at hundreds of billions of parameters and long
contexts; this study can't test that and doesn't contradict it. For a model
this small, the cache is a few kilobytes, so none of these is needed.

**The JEPA side loss didn't help.** Weight 0.5: +0.005 (-0.000 and +0.010);
weight 0.1: +0.002 (both seeds slightly worse). Asking the model to predict
the meaning of the next 8 tokens as well as the next token costs a little
next-token quality and gives nothing back that this score can see. That is
in line with LLM-JEPA's own results, whose gains came from tasks with two
natural views of the same thing (text and code), not from plain text.

**Everything else:**

- **Tied embeddings** lose almost nothing (+0.0025) with 20% fewer
  parameters, a good trade when memory matters.
- **Mixture of experts** (4 experts, 2 per token): -0.011 on average but
  uneven (-0.002 and -0.020), with 40% more parameters and 35% slower writing
  on a CPU. Not worth it here.
- **Shape:** 8 narrow blocks tie with 4 (+0.005, mixed) and write 33% slower;
  2 wide blocks are clearly worse (+0.020) but write 45% faster. 4 x 256 is a
  sensible middle.
- **Dropout 0.1, the repo's default, costs +0.035 on every seed**, as much as
  SwiGLU gains. Dropout fights memorising; with 102 MB of text and less than
  one pass over it there is nothing to memorise. Use `--dropout 0` for big
  texts and keep 0.1 for the 1 MB books.
- **Learning rate** matters as much as most architecture changes: 5e-4 costs
  +0.031.

**Why chatting goes weird is not the architecture.** The repeats column is
near 0% for every variant: none of these models gets stuck in loops at
temperature 0.8. Their writing is grammatical-looking and meaningless
("I'm darling back with you, Monsieur legender"), which is what 5M
parameters and 8M tokens of books give you whatever the block. What fixes
chatting is training on conversations, a bigger model and more data, and the
sampling settings of lesson 9.

## The three new parts

**QK-norm** (`qk_norm=True`; OLMo 2, Gemma 3, Qwen3). Before a query meets a
key, both are rescaled to a steady size with RMSNorm. Attention scores then
can't grow without limit, which is a known cause of loss spikes when big
models train for a long time with a high learning rate.

**Multi-head latent attention** (`attn="mla"`; DeepSeek-V2, V3, Kimi K2).
Each token is squeezed into one small latent vector (`mla_latent` numbers),
and only that is cached; every head's key and value are rebuilt from it. A
small extra key that carries RoPE's rotation is shared by all heads and
cached too (`mla_rope_dim`). GQA saves cache by giving several heads one
key/value; MLA saves it by compressing. The version here rebuilds the keys
and values at every step, which is easy to read but slow; DeepSeek folds the
rebuild into the query ("weight absorption"), so the saving is real there.

**The JEPA side loss** (`jepa_weight`, `jepa_span`). JEPA (Joint-Embedding
Predictive Architecture) is Yann LeCun's proposal: predict the
*representation* of what comes next, not the exact words or pixels. I-JEPA
and V-JEPA do this for images and video. LLM-JEPA (Huang, LeCun and
Balestriero, 2025) added it to language models as an extra loss next to the
usual one, using two views of the same thing (for example a description and
its code). Plain books have no second view, so this version uses the nearest
thing: from the model's final vector at position t, a small predictor guesses
the average final vector of the next 8 positions, scored by cosine
similarity. The target gets no gradient (as in BYOL and I-JEPA), so the model
can't cheat by making every vector the same. The reported loss is always the
plain next-token loss, so the comparison is fair.

## What this study can't tell you

It is one small size (5M parameters), one kind of text and 8M training
tokens. Some ideas are meant for a different scale:

- GQA, MQA and MLA exist to shrink the KV cache. At 5M parameters and 256
  tokens of context the cache is a few kilobytes, so the only question here
  is how much quality they cost. At 100k tokens of context on a 70B model,
  the cache is the whole problem.
- MoE pays off when memory is cheap and compute is not. On one CPU thread,
  the routing loop costs more than it saves.
- QK-norm is mostly a stability fix for long, high-learning-rate runs; a
  short run at a safe learning rate may not need it.
- JEPA for text is still a research idea. LLM-JEPA reported gains on tasks
  with two natural views; nobody has shown it beats plain next-token loss for
  pretraining at scale.

None of these, alone or together, is a step toward general intelligence.
They make the same kind of model cheaper, faster or a little better at
predicting text. What makes a model better at chatting is mostly the data it
learns from (conversations, not books), its size, and how its replies are
sampled (lesson 9's repetition penalty, temperature and top-p).
