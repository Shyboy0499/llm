# Ready-trained models

Every model trained for these lessons, kept so you can use them straight away,
offline, with no waiting. Each one learned from a text that is also in this repo
(the `data` it names below), so you can train your own copy and compare.

Your own training goes into `checkpoints/`, so it never overwrites these.

## Talk to them

**All of them in one place:** `python chat_app.py` opens the chat window
(lesson 10); the menu at the top lists every model here.

**The books:** type the start of a sentence, press Enter, and the model carries on.

```
python chat.py --ckpt trained/wells.pt --mode continue
python chat.py --ckpt trained/frankenstein.pt --mode continue
python chat.py --ckpt trained/verne.pt --mode continue
python chat.py --ckpt trained/jekyll.pt --mode continue
```

Try `The Martians`, `I beheld the wretch`, `Captain Nemo` and `Mr. Utterson the lawyer`.
Type `/quit` to leave.

**Guess the next letter against a model** (the game, on the part of the book it never saw):

```
python play.py --ckpt trained/wells.pt --data data/wells.txt
```

**The adding machine:** 20 sums it never saw, each one marked right or wrong.

```
python scripts/addition_quiz.py --ckpt trained/addition_padded-modern.pt
python scripts/addition_quiz.py --ckpt trained/addition_padded-modern.pt --ask 999+1
```

Then try the same with `trained/addition.pt`, which never learned to add.

**The code writer:** type `def ` or `class ` and press Enter.

```
python chat.py --ckpt trained/python.pt --mode continue
```

**The story writer** (lesson 10): give it the start of a story.

```
python chat.py --ckpt trained/stories.pt --prompt "Once upon a time, a little dragon"
```

**GPT-2 that answers questions** (lesson 7): type a question, press Enter.

```
python chat.py --ckpt checkpoints/gpt2-chat.pt
```

The first time takes a few seconds more: it glues the model back together
(see [The big one](#the-big-one-gpt-2-that-answers-questions) below).

## What's here

### Books and code

All have the default settings (4 layers, 830,000 numbers to learn) and were
trained for 3,000 steps, about 10 minutes each on a 4-core laptop.

| model | learned from | val loss | what it does |
| --- | --- | --- | --- |
| `wells.pt` | `data/wells.txt` | 1.46 | writes like H. G. Wells |
| `frankenstein.pt` | `data/frankenstein.txt` | 1.38 | writes like Mary Shelley |
| `verne.pt` | `data/verne.txt` | 1.38 | writes like Jules Verne |
| `jekyll.pt` | `data/jekyll.txt` | 1.52 | writes like R. L. Stevenson |
| `jekyll-memorised.pt` | `data/jekyll.txt`, with `--dropout 0` | 2.61 | learned the book by heart and got worse at new text |
| `python.pt` | `data/python.txt` | 1.21 | writes code-shaped text |

Start `jekyll-memorised.pt` with `Mr. Utterson the lawyer was a man of a rugged`
and it carries on with the book's next word, `countenance`. Its `val` loss is the
worst of all: it remembers the book instead of knowing how English goes.

### The adding machines

The same sums, written four ways, each trained with the default model and
with `--arch modern`. The score is on 400 sums it never saw, with numbers up to 999.

| model | learned from | sums right |
| --- | --- | --- |
| `addition.pt` | `data/addition.txt`: `347+589=936` | 2 of 400 |
| `addition-modern.pt` | the same, `--arch modern` | 362 of 400, but only 7 of 200 short sums like `7+5` |
| `addition_padded.pt` | `data/addition_padded.txt`: `347+589=0936` | 372 of 400 |
| `addition_padded-modern.pt` | the same, `--arch modern` | **400 of 400** |
| `addition_backwards.pt` | `data/addition_backwards.txt`: `347+589=639` | 3 of 400 |
| `addition_backwards-modern.pt` | the same, `--arch modern` | 5 of 400 |
| `addition_padded_backwards.pt` | `data/addition_padded_backwards.txt`: `347+589=6390` | 2 of 400 |
| `addition_padded_backwards-modern.pt` | the same, `--arch modern` | **400 of 400** |

Check any of them yourself: `python scripts/addition_quiz.py --ckpt trained/addition.pt -n 400`.
The quiz works out which way the model writes its sums. `data/README.md` explains
why padding is the trick.

### Lesson 3: one change at a time

The default Shakespeare model with one part swapped for the modern version.
Trained for 3,000 steps on `data/shakespeare.txt`. The default model reaches a
val loss of 1.63 (`checkpoints/shakespeare.pt`).

| model | the one change | val loss |
| --- | --- | --- |
| `ablation-rmsnorm.pt` | RMSNorm instead of LayerNorm | 1.61 |
| `ablation-swiglu.pt` | SwiGLU instead of the GELU MLP | 1.57 |
| `ablation-rope.pt` | RoPE instead of learned positions | 1.56 |

### Lesson 5: the scaling experiment

Four sizes of the same model, each trained for 1,500 steps on `data/shakespeare.txt`.

| model | layers × width | numbers to learn | val loss |
| --- | --- | --- | --- |
| `scaling-XS.pt` | 2 × 32 | 34,000 | 1.99 |
| `scaling-S.pt` | 3 × 64 | 167,000 | 1.87 |
| `scaling-M.pt` | 4 × 128 | 826,000 | 1.76 |
| `scaling-L.pt` | 6 × 192 | 2,719,000 | 1.63 |

Chat with the smallest and the biggest and hear the difference:

```
python chat.py --ckpt trained/scaling-XS.pt
python chat.py --ckpt trained/scaling-L.pt
```

### Lesson 10: the story writer

`stories.pt` learned from 400 MB of TinyStories, short stories that GPT-4
wrote for Ronen Eldan and Yuanzhi Li (Microsoft Research, 2023) using only
words a small child knows. 6 layers x 8 heads, width 256, the modern block
(lesson 3) and BPE with 4,096 tokens (lesson 2): 6,843,648 numbers to learn.
It trained for 10,000 steps (82 million tokens) in the cloud, 4.75 hours in
three stretches of under 2 hours each, and reached a val loss of 1.58 per token
(0.40 per character).

```
python chat.py --ckpt trained/stories.pt --prompt "Once upon a time, a little dragon"
```

The 400 MB isn't in the repo (`python scripts/download_stories.py` fetches it);
`data/stories.txt` is 10 MB of the same stories. Its training log is in
`logs/stories.log`.

### More data: the book writer

`books.pt` learned from 636 MB of old books: 1,702 public-domain books from
PG-19 (DeepMind, 2019), published before 1919. The same shape as `stories.pt`
(6,843,648 numbers to learn), 25,000 steps, about 8 hours on a 4-core CPU.
On 50 old books it never read it scores 1.00 loss per character; the best
model here before scored 1.76. It also beats each book model above on that
model's own book. The whole experiment, with every score: `docs/MORE_DATA.md`.

```
python chat.py --ckpt trained/books.pt --mode continue
```

The 636 MB isn't in the repo (`python scripts/download_books.py --books 2000`
makes it). Its training log is in `logs/books.log`, and its scores next to
every other model in `books-heldout.json`.

### The big one: GPT-2 that answers questions

`gpt2-chat/` holds GPT-2 (124 million numbers, from OpenAI) after 500 steps of
fine-tuning on 15,000 questions and answers (lesson 7, `python sft.py`). That
took just under an hour on a 4-core laptop.

GitHub won't take a file over 100 MB, so the model is stored as six pieces of
45 MB or less, in half precision (each number stored in 2 bytes instead of 4, 250 MB
in all; its answers came out word for word the same). The first time you ask
for `checkpoints/gpt2-chat.pt`, `chat.py` glues the pieces into that one file.
`python scripts/preflight.py` does it too.

The examples it learned from are in `data/downloads/dolly-15k.jsonl`.

**Not saved here:** the original GPT-2 (`checkpoints/gpt2.pt`, lesson 6).
Nothing in it was made here, so `python scripts/preflight.py` downloads it from
where OpenAI's files live (550 MB, once, while you have internet). You need it
for `gpt2_lab.py` and to fine-tune your own with `sft.py`; you don't need it to
talk to `gpt2-chat`.

## Keep training one

These files hold the model but not the optimizer's running averages (that
would triple their size). Training on still works; the loss may bump up for a
few steps while the optimizer gets going again.

```
cp trained/wells.pt checkpoints/wells.pt
python train.py --data data/wells.txt --out checkpoints/wells.pt --resume
```

It trains another 3,000 steps, to step 6,000. On Windows use `copy` instead of `cp`.

## The other files

- `<name>.json`: the model's loss every 100 steps, and what it wrote along the
  way. The lesson figures are drawn from these.
- `logs/<name>.log`: everything `train.py` printed while that model trained.

Where the texts come from, and their licences: `data/README.md`. The GPT-2
weights are OpenAI's, released under the MIT licence. dolly-15k is by Databricks,
CC BY-SA 3.0, so `gpt2-chat` is shared under CC BY-SA 3.0 too.

**Also not saved here:** Qwen2.5-Instruct (`checkpoints/qwen-chat.pt`,
lesson 9), the modern assistant. It wasn't trained here either, and at 1 GB
it is bigger than everything in this folder together, so `python
scripts/preflight.py` downloads it from Hugging Face and converts it.
