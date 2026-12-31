# Texts to train on

Everything here is already on your laptop once you have the repo, so it all
works offline. Pick a file, train on it, then talk to what you made.

A model already trained on every file is in [`trained/`](../trained/README.md),
so you can try the result first, or compare it with yours.

| file | what it is | size | good for |
| --- | --- | --- | --- |
| `shakespeare.txt` | Tiny Shakespeare: 40,000 lines of plays (the included models learned from it) | 1.1 MB | the standard run |
| `wells.txt` | H. G. Wells: *The Time Machine*, *The War of the Worlds*, *The Invisible Man*, *The Island of Doctor Moreau* | 1.0 MB | a full-size run in a different voice |
| `frankenstein.txt` | Mary Shelley: *Frankenstein* | 0.4 MB | gothic horror in letters and long sentences |
| `verne.txt` | Jules Verne: *Twenty Thousand Leagues under the Sea* | 0.6 MB | submarines, sea creatures and Captain Nemo |
| `jekyll.txt` | R. L. Stevenson: *The Strange Case of Dr. Jekyll and Mr. Hyde* | 0.14 MB | too small on purpose: watch the model memorise |
| `addition.txt` | 100,000 sums like `347+589=936` and `47+5=52` | 1.2 MB | adding, written the normal way: it can't even do 7+5 |
| `addition_padded.txt` | the same sums with zeros in front: `347+589=0936`, `047+005=0052` | 1.3 MB | adding, written so a transformer can learn it |
| `addition_backwards.txt` | the sums of `addition.txt`, answer written units digit first: `347+589=639` | 1.2 MB | a trick from research papers (it didn't help here) |
| `addition_padded_backwards.txt` | the padded sums, answer backwards: `347+589=6390` | 1.3 MB | padded and backwards |
| `python.txt` | every Python file in this repo, one after another | 0.4 MB | a model that writes code-shaped text |
| `stories.txt` | 12,523 short stories for small children, from TinyStories (lesson 10) | 10 MB | the most fluent English a small model can learn |
| `downloads/books-big.txt` | 1,702 old books from PG-19, made by `python scripts/download_books.py --books 2000` (not in the repo) | 636 MB | the book writer: `docs/MORE_DATA.md` |
| `teach_example.txt` | 17 questions and answers that give Qwen a new name and teach it about this course | 3 KB | `python teach.py --qa` (lesson 10) |

## The commands

Each one is two or three lines: train, then use. Swap the file name for any
other. Training the default model takes about 13 minutes on a 4-core laptop.

**A book** (the same for `wells`, `frankenstein`, `verne`):

```
python train.py --data data/wells.txt --out checkpoints/wells.pt
python chat.py --ckpt checkpoints/wells.pt --mode continue
python play.py --ckpt checkpoints/wells.pt --data data/wells.txt
```

The second line lets you type the start of a sentence and the model finishes
it. The third is the guessing game, on the book's last 10% (which the model
never trained on).

**Memorising a small book:**

```
python train.py --data data/jekyll.txt --dropout 0 --out checkpoints/jekyll.pt
```

Watch `val`: it falls until about step 1,250, then climbs while `train` keeps
falling. `--dropout 0` turns off dropout, the trick that normally slows
memorising down.

**Teaching it to add** (the one that works):

```
python train.py --data data/addition_padded.txt --arch modern --out checkpoints/addition_padded.pt
python scripts/addition_quiz.py --ckpt checkpoints/addition_padded.pt
python scripts/addition_quiz.py --ckpt checkpoints/addition_padded.pt --ask 999+1
```

The quiz asks 20 sums the model never saw and marks each answer. `--ask` asks
one sum of your own. Type the numbers normally: the quiz adds the zeros.

**Watching it fail to add** (the same sums, written the normal way):

```
python train.py --data data/addition.txt --out checkpoints/addition.pt
python scripts/addition_quiz.py --ckpt checkpoints/addition.pt
```

**Writing code:**

```
python train.py --data data/python.txt --out checkpoints/python.pt
python chat.py --ckpt checkpoints/python.pt --mode continue
```

Type `def ` or `class ` and press Enter.

**Children's stories** (BPE tokens and the modern block suit them best):

```
python train.py --data data/stories.txt --tokenizer bpe --vocab-size 4096 --arch modern --out checkpoints/my-stories.pt
python chat.py --ckpt checkpoints/my-stories.pt --prompt "Once upon a time, a little dragon"
```

**Change the sums** (offline, a few seconds): `python scripts/make_data.py --digits 2`
for easier ones, `--digits 4` for harder ones. It rewrites the four `addition`
files and `python.txt`; with no options it writes them back the way they came.

## What we got

Every run below is the default model trained for its full 3,000 steps, with
the commands above, on a 4-core CPU.

### Teaching it to add

| the sums look like | default model | `--arch modern` |
| --- | --- | --- |
| `347+589=936`, `47+5=52` (`addition.txt`) | 2 of 400 right; short sums 3 of 200 | 362 of 400 right; short sums **7 of 200** |
| `347+589=0936`, `047+005=0052` (`addition_padded.txt`) | 372 of 400 right; short sums 190 of 200 | **400 of 400 right; short sums 200 of 200** |

*Sums the model never saw: `python scripts/addition_quiz.py --ckpt ... -n 400`
for any numbers up to 999, and `--digits 2 -n 200` for short sums, where both
numbers are under 100.*

![Why padding works](../docs/images/addition_padding.png)

**The left picture is the whole trick.** Digits of the same colour are the ones
you add together. In `addition.txt` they sit in different places in every sum,
because `7`, `47` and `347` have different lengths. In `addition_padded.txt`
every number has three digits, so every digit of the answer is made from the
digits exactly 5 and 9 characters before it, in every sum.

**Look at the top right of the table.** The modern model on `addition.txt` got
362 of 400, yet only 7 of 200 short sums. Most sums of numbers up to 999 are two
3-digit numbers, where the digits happen to line up, and that is the only case
it learned:

```
  123 + 456 = 579   right
  7 + 5 = 81        wrong: it is 12
  1 + 1 = 11        wrong: it is 2
```

Padding makes every sum line up, so the padded models get short sums right too.

**`--arch modern` makes it fast and sure.** The default model knows each
character's position in its 128-character window ("this is character 37").
Training cuts the text into windows that start anywhere, so the same sum lands
at a different position every time. The modern model uses RoPE (lesson 3),
which measures how far apart two characters are ("this one is 5 back"), and
that is the same wherever the sum lands. In the chart, the padded sums were
learned by step 500 with `--arch modern`, and only after step 2,000 without
it. With a different random start, the default model may not get there within
3,000 steps at all.

**What a model that can't add writes.** The default model on `addition.txt`
learned what a sum looks like, and nothing more:

```
  999 + 1 = 960      wrong: it is 1000
  1 + 1 = 106        wrong: it is 2
  123 + 456 = 576    wrong: it is 579
```

The padded modern one gets every sum right, carries included:

```
  999 + 1 = 1000     right
  7 + 5 = 12         right
  695 + 321 = 1016   right
```

**Writing the answer backwards** (units digit first, the way you add on paper,
in `addition_backwards.txt` and `addition_padded_backwards.txt`) is a trick
from research papers. We tried it too. It did not help the unpadded sums (3 of
400 with the default model, 5 of 400 with `--arch modern`). Padded and
backwards, `--arch modern` got 400 of 400 and the default model 2 of 400. Here,
padding is what matters.

### The books and the code

| file | size | train loss | val loss | gap |
| --- | --- | --- | --- | --- |
| `wells.txt` | 1.0 MB | 1.40 | 1.46 | 0.06 |
| `verne.txt` | 0.6 MB | 1.33 | 1.38 | 0.05 |
| `frankenstein.txt` | 0.4 MB | 1.27 | 1.38 | 0.11 |
| `python.txt` | 0.28 MB | 0.93 | 1.21 | 0.28 |
| `jekyll.txt` | 0.14 MB | 1.13 | 1.52 | **0.40** |

*The loss after 3,000 steps. A run on its own took about 10 minutes on a 4-core CPU.*

**The gap is the thing to look at.** `train` is the loss on the text the model
learns from; `val` is the loss on the last 10%, which it never sees. The
smaller the file, the bigger the gap: on a small file the model starts to
learn the text itself (memorise it) instead of how such text is written.

Jekyll and Hyde, the smallest, has the biggest gap. Its `val` levels off but
does not climb, because of dropout: while training, 10% of the signals inside
the model are switched off at random, which makes learning the text by heart
harder. With `--dropout 0` it climbs:

```
  step   500/3000 │ train 1.868 │ val 1.928
  step  1250/3000 │ train 1.273 │ val 1.666     ← val is lowest here
  step  2000/3000 │ train 0.823 │ val 1.951
  step  3000/3000 │ train 0.469 │ val 2.609
```

Started at the first line of chapter 1, `Mr. Utterson the lawyer was a man of
a rugged`, that model carries on with the book's next word, `countenance`, then
loses its way.

**What each one wrote**, from `chat.py --mode continue` and the start we typed:

`The Martians` (Wells):

```
The Martians and traced by somethings blooken in the
dim intence of its cartianted known at the bottle road for an even
perhaps terror, reached getry.
```

`I beheld the wretch` (Frankenstein):

```
I beheld the wretched it the come of the same
most and passion of Several being broken and said. In the shoulders of
proceeded me, and I am began the murderer, which placed his part and
regreed. I do not believe made my heart
```

`Captain Nemo` (Verne):

```
Captain Nemo surface to the
Red Sea, the _Nautilus_ came 61° leathern's intering more fathoms.
```

`Mr. Utterson the lawyer` (Jekyll):

```
Mr. Utterson the lawyer like a little worder terror; and the lawyer, which
was alass, in the doctor's eyes.
```

`def ` (this repo's Python code):

```
def token_probs(context: list[int, : int]) -> str:
     """Same as repeak values as how ith for it a returns it the model runs the
```

and after `class `:

```
    self.assertEqual(tok.encode(model, idx))


def width():
     print(f"   {max(text:.2f}% ")
    return {name}
```

None of it is perfect: a 13-minute model gets common words, punctuation, names
and the voice right, and makes up the rest. The code model has learned what
Python looks like (`def`, a docstring under it, `self.`, indents, `return`),
not what it means; none of its code would run. Its loss is the lowest because
code repeats itself: the same names come back again and again.

### The stories

The command above took 12 minutes on a 4-core CPU: 1.8 million numbers, 3,000
steps, train loss 2.21, val loss 2.36. These are per BPE token, about 4
characters, so they can't be set next to the books' losses, which are per
character (per character it's 0.59). It writes English words and story
phrases, but its sentences don't follow each other:

```
"What are you doing?" the boy asked.
"I don't care for it, but I'm too small to get out." the boy said.
She took the boy to the park and sat down to get a one.
```

`trained/stories.pt` is what the same text does at scale: 4 times the size,
trained for 4.75 hours on 400 MB of these stories, val loss 1.58. It writes
whole stories with a beginning, a problem and an end (lesson 10).

## Where the texts come from

The books are public domain. They come from Project Gutenberg (ebooks #35, #36,
#5230, #159, #84, #164 and #42), by way of the
[stas/gutenberg-100](https://huggingface.co/datasets/stas/gutenberg-100)
collection. Project Gutenberg's header and licence text were removed, and curly
quotes and long dashes were changed to plain `'` `"` and `--` so that what you
type matches what the model saw. `shakespeare.txt` is Andrej Karpathy's Tiny
Shakespeare. The four `addition` files and `python.txt` are made by
`scripts/make_data.py`.

`stories.txt` is 10 MB of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(Ronen Eldan and Yuanzhi Li, Microsoft Research, 2023: short stories that GPT-4
wrote using only words a 3- or 4-year-old knows), under the
[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) licence, which lets you use and
share it as long as you pass it on under the same licence. It is the first
12,523 stories of the GPT-4 validation file, with curly quotes made plain and the
few stories with non-English characters left out. `python scripts/download_stories.py`
fetches the full 2.2 GB set and writes 400 MB of it to `downloads/stories-big.txt`,
which the story model in `trained/` learned from (lesson 10).

`downloads/books-big.txt` (made by `python scripts/download_books.py`, not in
the repo) is 1,702 books from [PG-19](https://github.com/google-deepmind/pg19)
(Jack Rae and others, DeepMind, 2019): Project Gutenberg books published
before 1919, public domain, packaged under the Apache-2.0 licence. The script
cleans them the same way as the books above and drops any book that shares a
passage with the test text; `docs/MORE_DATA.md` has the details.

`downloads/dolly-15k.jsonl` holds the 15,000 questions and answers that GPT-2 is
fine-tuned on in lesson 7: [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
by Databricks, under the CC BY-SA 3.0 licence.
