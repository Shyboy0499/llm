# Bigger model or more steps? (10 MB of stories)

Lesson 10's story model (6.8 million numbers, 400 MB of TinyStories, 10,000
steps) reached a test loss of 1.58 per token. The quick 1.8 million model on
the 10 MB `data/stories.txt` reached 2.36 after 3,000 steps. Which helps more,
a bigger model or a longer run?

These runs answer that for the 10 MB file only. The 400 MB file couldn't be
downloaded on the cloud machine that ran them, so the question for 400 MB is
still open (see the end).

## The runs

All three learn from the first 90% of `data/stories.txt` and are tested on the
last 10% (251,234 tokens nobody trained on). Same BPE tokenizer (4,096 tokens,
learned from the training part), modern block, dropout 0.1, learning rate 1e-3,
batch 32, on 4 CPU cores. Each one stops by itself once the test loss hasn't
improved for 8 measurements (`--patience`), and keeps its best model
(`--keep-best`).

| model | layers x heads x width | context | numbers | best test loss | at step | epochs read | time to best |
|---|---|---|---|---|---|---|---|
| small | 4 x 4 x 128 | 128 | 1.8M | **2.108** | 11,250 | 20 | ~1 h |
| mid | 6 x 8 x 256 | 256 | 6.8M | **1.991** | 4,000 | 14 | ~3 h |
| large | 8 x 8 x 384 | 256 | 17.3M | **2.054** | 2,500 | 9 | ~3 h |

The small run passed 2.36 at step 3,000 (2.361), so it reproduces lesson 10's
number before carrying on.

Scored again the same way for every model, on the whole test text with as much
context as each model holds (`loss per character` can be compared across
tokenizers):

| model | trained on | per token | per character |
|---|---|---|---|
| small, best | 10 MB | 2.004 | 0.503 |
| mid, best | 10 MB | **1.931** | **0.485** |
| large, best | 10 MB | 1.989 | 0.500 |
| `trained/stories.pt` (lesson 10) | 400 MB | 1.481* | **0.372** |

\* its own tokenizer, learned from the 400 MB file, so only the per-character
column compares. `data/stories.txt` comes from TinyStories' validation file,
which the 400 MB training text doesn't contain, so this is a fair test for it too.

## Test loss as training goes on

| step | small | mid | large |
|---|---|---|---|
| 500 | 2.99 | 2.59 | 2.50 |
| 1,000 | 2.72 | 2.31 | 2.22 |
| 1,500 | 2.56 | 2.19 | 2.09 |
| 2,000 | 2.45 | 2.09 | 2.09 |
| 2,500 | 2.43 | 2.04 | **2.05** |
| 3,000 | 2.36 | 2.01 | 2.09 |
| 4,000 | 2.29 | **1.99** | stopped |
| 6,000 | 2.20 | stopped | |
| 9,000 | 2.15 | | |
| 11,250 | **2.11** | | |

Where each one starts to learn the text by heart: the gap between the training
loss and the test loss.

- **large:** at its best step the training loss was 1.40 against 2.05 on the
  test text; by step 3,300 training was 1.15 and the test loss was rising.
- **mid:** 1.39 against 1.99 at its best; flat after that.
- **small:** 1.80 against 2.11; still improving slowly at the end.

## What it says

1. **On 10 MB, bigger helps up to a point, then hurts.** 1.8M to 6.8M is a
   clear win (2.11 to 1.99). 6.8M to 17.3M is a loss (2.05): the large model
   learns fastest per step, but it starts memorising the 2.3 million training
   tokens after about 9 passes and never gets as low.
2. **More steps help a small model a lot.** The 1.8M model went from 2.36 at
   3,000 steps to 2.11 at 11,250, and was still edging down. It never caught
   the 6.8M model.
3. **More data beats both, by far.** The lesson 10 model, the same 6.8M size
   trained on 400 MB, scores 0.372 per character on this test text. The best
   10 MB model scores 0.485. That gap is much bigger than anything size or
   steps did here.

So for this 10 MB file the best use of compute is the 6.8M model trained until
its test loss stops falling. To make a 17M model worth it, it needs more text.

## Samples

From each best model, starting from the same line, temperature 0.8, top-k 50:

> **small:** Once upon a time, there was a little girl named Lily. She was very excited when she saw something new. She wanted to see what was inside. She thought it was very pretty. Lily opened the box and found a big, red ball. She played with the ball for a while, and it rolled around the yard. Lily went back to put the ball in her mouth.

> **mid:** Once upon a time, there was a little girl named Lily. She was very independent and liked her cat, Fluffy. One day, Lily's cat, Fluffy, was playing with her cat, Fluffy. Fluffy ran and ran, trying to catch her cat, but she could not catch it.

> **large:** Once upon a time, there was a little girl named Lily. She was very excited because her mom and dad had made tasty treats for her. One day, Lily got a big jar of yogurt. It was very sour. She didn't know what it was, so she asked her mom for help.

> **lesson 10 (400 MB):** Once upon a time, there was a little girl named Lily. She loved to play outside in her backyard. One day, she found a big, green avocado on the ground. Lily thought it was a very pretty grape, so she picked it up and showed it to her mom. "Mom, look what I found!" said Lily.

## Caveats

- The learning rate followed a curve planned for 6,000 steps (12,000 for the
  small model). The mid and large runs stopped early, while the rate was still
  fairly high. A curve that ends where each run ends would probably take
  every model a little lower; it shouldn't change the order.
- One run each, one seed. Differences of 0.01 to 0.02 are within the noise of
  the measurement; the larger gaps aren't.
- The 1.8M model has half the context (128 tokens), as in lesson 10.

## Do it yourself

```bash
python train.py --data data/stories.txt --tokenizer bpe --vocab-size 4096 --arch modern \
    --n-layer 6 --n-head 8 --n-embd 256 --block-size 256 --batch-size 32 --lr 1e-3 --warmup 200 \
    --max-iters 6000 --eval-interval 100 --patience 8 --keep-best --out checkpoints/my-stories-mid.pt
```

Swap in `--n-layer 8 --n-embd 384` for the large model, or `--preset small
--max-iters 12000 --eval-interval 250 --patience 6` (and no `--n-*`,
`--block-size`, `--batch-size`) for the small one. The best model is saved as
`checkpoints/my-stories-mid-best.pt`. On 4 CPU cores the large model takes
about 4.5 s a step, the mid one about 2.6 s, the small one about 0.3 s.

The loss histories are in `checkpoints/stories-10mb-{small,mid,large}.json`.

## Still open: the same test on 400 MB

With 400 MB (about 100 million tokens), even 6,000 steps of the large model
read less than half of it once, so memorising stops being the limit and the
bigger model should win. Testing that needs the 400 MB download
(`python scripts/download_stories.py`) from huggingface.co.
