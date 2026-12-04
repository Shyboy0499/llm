# Lesson 5 · Scaling up

Everything so far trained in minutes on a laptop CPU. Frontier models run
the same five-line training loop, on ten thousand GPUs, for months. This
lesson measures how loss improves with size and compute on your own machine,
does the arithmetic that connects tinygpt to GPT-3 and Llama, and adds the
switches you need to train on a GPU.

📄 `train.py` (`--amp`, `--grad-accum`, `--compile`) · ▶ `scripts/scaling.py`

```bash
python scripts/scaling.py                        # 4 model sizes, same data (~40 min on CPU)
python train.py --preset medium --amp --out checkpoints/medium.pt   # 10.8M parameters: wants a GPU
python train.py --preset medium --amp --grad-accum 4 --out checkpoints/medium.pt   # 1/4 of the memory
```

> **Interactive version:** open [`docs/explainer/scaling.html`](../explainer/scaling.html)
> in a browser (it works offline). Price any model's training with 6ND and
> see it on a ruler from tinygpt to Llama 3.1; drag a compute budget across
> the scaling curves; type a number and see which bits float16 and bfloat16
> keep.

---

## 1 · Bigger is better, eventually

`scripts/scaling.py` trains four models on the same Shakespeare text, for the
same 1,500 steps of 32 × 128 characters, and records the validation loss as
training goes:

| | layers | width | parameters |
|---|---|---|---|
| XS | 2 | 32 | 34 K |
| S | 3 | 64 | 167 K |
| M | 4 | 128 | 826 K (tinygpt's default) |
| L | 6 | 192 | 2.7 M |

![Loss against compute for four model sizes](../images/scaling.png)

| | parameters | final loss | compute used |
|---|---|---|---|
| XS | 34 K | 1.99 | 1.2 × 10¹² |
| S | 167 K | 1.87 | 6.1 × 10¹² |
| M | 826 K | 1.76 | 3.1 × 10¹³ |
| L | 2.7 M | 1.63 | 1.0 × 10¹⁴ |

Three things to see:

- **Same data, same steps: bigger is better** (right). Each step up in size,
  3 to 5 times the parameters, lowers the final loss by 0.11 to 0.13.
- **But not at first** (left). A bigger model's steps cost more, so for
  the same compute it has taken fewer of them. Early on, a small model that
  has finished beats a big one that has barely started.
- **The envelope** (dashed: the best loss any size reaches within each
  budget) steps down from size to size. Each bigger model overtakes the
  smaller one's best after spending 2 to 3 times as much compute in total.
  With many more sizes and far more compute, that envelope becomes the
  smooth line of a scaling law.

The x-axis is **compute**: how many arithmetic operations training has done
so far. For a transformer it's well approximated by

```
training compute ≈ 6 × parameters × tokens
```

(2 operations per parameter per token for the forward pass, 4 for the
backward pass). A bigger model costs more per token, so its curve starts
further right. The dashed line traces the best size for each budget: that
envelope is what "scaling laws" describe. In 2020, OpenAI measured it over
seven orders of magnitude and found that loss falls as a smooth power law in
compute, model size and data. That's why labs were confident that GPT-3,
100× bigger than GPT-2, would be worth building.

## 2 · Where the compute goes

`train.py` now ends with a compute summary. On this repo's 4-core test
machine the default model trains at about 85 billion operations per second
(85 GFLOP/s). At that speed:

| model | parameters | training tokens | compute (6ND) | on this laptop |
|---|---|---|---|---|
| tinygpt (lesson 1) | 0.83 M | 12 M | 6 × 10¹³ | 12 minutes |
| GPT-2 small, reproduced on 10B tokens | 124 M | 10 B | 7 × 10¹⁸ | 3 years |
| GPT-3 (2020) | 175 B | 300 B | 3 × 10²³ | 120,000 years |
| DeepSeek-V3 (2024), 37B active | 671 B | 14.8 T | 3 × 10²⁴ | 1.2 million years |
| Llama 3.1 405B (2024) | 405 B | 15.6 T | 4 × 10²⁵ | 14 million years |

One H100 GPU does around 400 trillion useful operations per second in
bfloat16 (about 40% of its peak), roughly 5,000 times this laptop.
DeepSeek-V3 took 2.8 million GPU-hours; Llama 3.1 405B, about 30 million.

**How many tokens per parameter?** DeepMind's Chinchilla paper (2022) found
that for a fixed compute budget, the loss is lowest with about **20 tokens
per parameter**. GPT-3 had only 1.7. Modern models go far past 20 on purpose
(Llama 3 8B: about 1,900 tokens per parameter): a smaller model trained
longer costs more to train but much less to run for millions of users.

## 3 · Training on a GPU

`train.py` already uses a GPU when PyTorch sees one (`--device auto`:
NVIDIA, or Apple Silicon's `mps`). Three switches matter once you do:

**`--amp`: mixed precision.** Do the heavy matrix maths in 16-bit numbers,
keep the weights and optimizer in 32-bit. Half the memory traffic, and
modern GPUs have special units for 16-bit maths, often several times faster.

![float32, float16 and bfloat16](../images/number_formats.png)

`bfloat16` keeps float32's 8 exponent bits, so numbers have the same range,
and gives up precision, which training tolerates well. Older GPUs (like
Colab's free T4) only have `float16`, whose largest number is 65,504; there
`train.py` also *scales the loss* up before backprop so tiny gradients don't
round to zero, and back down before the update (`GradScaler`).

**`--grad-accum N`: gradient accumulation.** Run each batch as N smaller
pieces, adding up their gradients before one update. Same result, 1/N of the
activation memory. Big runs use it to reach batch sizes of millions of tokens.

**`--compile`: `torch.compile`.** PyTorch traces the model and fuses many
small operations into fewer, faster GPU kernels. It spends a minute
compiling first, so it only pays off on long runs.

### On Google Colab (free GPU)

```python
!git clone https://github.com/Shyboy0499/llm.git
%cd llm
!python train.py --preset medium --amp --out checkpoints/medium.pt
!python chat.py --ckpt checkpoints/medium.pt --prompt "ROMEO:" -n 400
```

The `medium` preset (6 layers, width 384, 256-character window, 10.8M
parameters) should get to a validation loss of about 1.5 on Shakespeare (a
very similar configuration in nanoGPT reaches 1.47), against 1.63 for the
default model. Download the
checkpoint afterwards and everything else in this repo runs it offline.

## 4 · What else changes at real scale

| | tinygpt | a frontier model |
|---|---|---|
| data | 1 MB of Shakespeare | 10-40 trillion tokens of web, books, code, papers, filtered and de-duplicated |
| hardware | one CPU | 10,000-100,000 GPUs |
| parallelism | none | data parallel (copies of the model on different batches), tensor parallel (one layer split across GPUs), pipeline parallel (layers on different GPUs), expert parallel (lesson 8) |
| batch | 4,096 tokens | millions of tokens per step |
| precision | float32 | bfloat16, increasingly 8-bit (DeepSeek-V3 trained in FP8) |
| failures | Ctrl+C | GPUs fail every few hours; training restarts from checkpoints automatically |
| stability | gradient clipping | also careful initialisation, warmup, watching for loss spikes |

The loop itself, `predict → score → backprop → update`, is the one in
`train.py`.

## 5 · In the code

| File | What changed |
|---|---|
| `train.py` | `--amp` (bfloat16, or float16 with loss scaling), `--grad-accum`, `--compile`; a compute summary at the end |
| `scripts/scaling.py` | new: the scaling experiment and its figure |
| `scripts/lesson_figures.py` | the number-format figure |

## Exercises

1. **Your machine's speed.** Run `python train.py --preset tiny` and read the
   GFLOP/s in the last line, then the default model. The tiny one is slower
   per operation (51 against 85 GFLOP/s here): small matrices keep the CPU
   less busy. How long would GPT-3 take?
2. **Same compute, different size.** Train L for 500 steps and S for 1,500.
   Roughly equal compute: which ends lower?
3. **Mixed precision on CPU.** Time `python train.py --preset tiny` with and
   without `--amp`. (CPUs often gain nothing: the speed-up comes from GPU
   hardware.)
4. **Chinchilla for tinygpt.** By the 20-tokens-per-parameter rule, how many
   characters should the default 0.83M model see? How many steps is that?

Next: [lesson 6, running GPT-2](06-gpt2.md).
