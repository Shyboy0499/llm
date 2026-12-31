# More data: a book writer trained on 1,702 books

The book models in `trained/` (`wells.pt`, `frankenstein.pt`, `verne.pt`,
`jekyll.pt`) each learned from one text of about 1 MB. That isn't much
English: a model learns it in ten minutes and then starts to memorise it
(`jekyll-memorised.pt` shows where that leads). This experiment asks what the
same kind of model does with 600 times more text in the same style.

**The result:** `trained/books.pt` scores **1.00 loss per character** on 50 old
books it never read. The best model here before scored **1.76** on the same
text. It also beats every specialist on that specialist's own held-out text,
even though it never read the specialist's book.

![Held-out loss while training, and each test text against the best model before](images/books_results.svg)

## The data

`scripts/download_books.py` makes it:

```
python scripts/download_books.py --books 2000    # downloads about 800 MB
```

- **Source:** [PG-19](https://github.com/google-deepmind/pg19) (DeepMind, 2019),
  28,752 Project Gutenberg books published before 1919, with the licence text
  already removed. The books are public domain; PG-19's packaging is Apache-2.0.
  It downloads from PG-19's public bucket (`storage.googleapis.com/deepmind-gutenberg`).
- **Picked:** 2,000 random books from PG-19's train split (seed 1919).
- **Cleaned:** curly quotes and dashes made straight, accents dropped, anything
  else outside plain ASCII removed, runs of blank lines shortened.
- **Skipped:** 155 books that aren't mostly English, 2 second editions of a
  title already in, and every book by an author already in `data/`
  (Shakespeare, Wells, Shelley, Verne, Stevenson).
- **Leak check:** every remaining book was compared, in 64-character passages
  with the line breaks squashed out, against all the test text below. Any book
  sharing even one passage was dropped (141 books, mostly ones that quote
  Shakespeare).
- **Left:** 1,702 books, 636 MB, 198 million BPE tokens. It's in
  `data/downloads/books-big.txt` (gitignored, too big for git);
  `books-big.ids.txt` lists the books.

## The test text

Nothing here trained on any of it.

- `pg19-validation`: 40,000 characters from the middle of each of PG-19's 50
  validation books (2 MB, `data/downloads/books-eval.txt`).
- the last 10% of `data/shakespeare.txt`, `wells.txt`, `frankenstein.txt`,
  `verne.txt` and `jekyll.txt`: the same text each specialist was tested on.

`scripts/eval_heldout.py` scores any checkpoints on all of it, in **loss per
character**, so character models and BPE models can be compared. Every model
reads with as much context as it holds, half a window at a time.

## The model and the run

The same shape as `stories.pt` (lesson 10): 6 layers x 8 heads, width 256,
context 256 tokens, `--arch modern`, BPE with 4,096 tokens. 6,843,648 numbers
to learn, 8 times `wells.pt`. At this compute, about 20 tokens per parameter
is the best trade between size and data (the Chinchilla rule, lesson 5), and
this run read 205 million tokens, 30 per parameter.

```
python train.py --data data/downloads/books-big.txt --val-data data/downloads/books-eval.txt \
    --tokenizer bpe --vocab-size 4096 --arch modern --n-layer 6 --n-head 8 --n-embd 256 \
    --block-size 256 --batch-size 32 --max-iters 25000 --lr 1e-3 --warmup 300 --dropout 0 \
    --eval-interval 500 --eval-iters 20 --out checkpoints/books.pt
```

25,000 steps, about 8 hours on a 4-core cloud CPU, in stretches of under 2
hours with `--resume` (`trained/logs/books.log`). `--dropout 0` because the run
reads the text about once, so there is nothing to memorise. Two honest notes:
the run was planned for 16,000 steps, then raised to 19,500 and to 25,000 as
the machine's speed changed, so the learning-rate curve has two small bumps
(the second, at step 8,553, from 65% to 77% of the peak). And the machine
restarted once at step 22,500; the run carried on from that save.

## The scores

Loss per character, lower is better. `*` = the model's alphabet lacks some
characters of that text; those were skipped, which flatters it slightly.

| model | learned from | 50 other old books | Shakespeare | Wells | Frankenstein | Verne | Jekyll |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `checkpoints/shakespeare.pt` | Shakespeare, 1.1 MB | 2.07* | 1.60 | 1.93* | 1.76* | 1.93* | 1.78* |
| `checkpoints/shakespeare-modern.pt` | Shakespeare | 1.99* | 1.49 | 1.83* | 1.63* | 1.85* | 1.67* |
| `checkpoints/shakespeare-bpe.pt` | Shakespeare | 2.19 | 1.49 | 2.03 | 1.75 | 2.11 | 1.73 |
| `trained/scaling-L.pt` | Shakespeare | 2.13* | 1.61 | 1.96* | 1.80* | 1.97* | 1.82* |
| `trained/wells.pt` | Wells, 1.0 MB | 1.76* | 2.31 | 1.44 | 1.60* | 1.63* | 1.54 |
| `trained/frankenstein.pt` | Shelley, 0.4 MB | 1.85* | 2.64* | 1.72* | 1.36 | 1.70* | 1.52 |
| `trained/verne.pt` | Verne, 0.6 MB | 1.90* | 2.36 | 1.66* | 1.60 | 1.35 | 1.63 |
| `trained/jekyll.pt` | Stevenson, 0.14 MB | 2.08* | 2.59* | 1.83* | 1.71* | 1.92* | 1.50 |
| `trained/stories.pt` | TinyStories, 400 MB | 2.25 | 2.67 | 2.06 | 2.07 | 2.10 | 2.10 |
| books, after 25 minutes (5.3M, 1,500 steps on 190 MB) | 521 books | 1.22 | 1.65 | 1.19 | 1.13 | 1.18 | 1.17 |
| **`trained/books.pt`** | **1,702 books, 636 MB** | **1.00** | **1.27** | **1.00** | **0.96** | **0.96** | **1.00** |

All the scores are in `trained/books-heldout.json`. 1.00 loss per character is
1.44 bits per character.

What it shows:

- **Data was what held the book models back.** After only 25 minutes, the
  books model already beat every specialist on its own book. The specialists
  had learned all their 1 MB could teach.
- **It isn't only data.** `books.pt` is also 8 times bigger and reads about
  830 characters of context, where the character models read 128. Part of
  its lead comes from that. The clean test of data alone would be the same
  0.8M character model trained on the books; that's the next run to do.
- **Old books carry over; children's stories don't.** `stories.pt` learned from
  400 MB, but its simple English scores worst of all on old books (2.25).
  What text you train on matters as much as how much.
- **Shakespeare too:** `books.pt` never read a book by Shakespeare (and no
  book that quotes the test passages), yet it beats the models trained on Shakespeare (1.27
  against 1.49). Other old plays and verse in PG-19 teach the layout and the
  language.

## What it writes

The same start, the same temperature (0.8, top-k 50):

```
wells.pt:   It was a dark and stormy night of the was a sunning comder
            of light about, running attent my first, and I take could we so have light down

books.pt:   It was a dark and stormy night, for the two girls were in the
            frozen, and with their long pots on the floor, and their hands covered
            with their knee, so that the storm was very dark. A tall, thin young
            man had seen from the window in the pantry,
```

`books.pt` spells every word right and writes proper sentences, but the
sentences don't add up to a story. With 6.8M numbers that's as far as it goes;
`stories.pt` holds a story together only because its stories are so simple.

```
python chat.py --ckpt trained/books.pt --mode continue
```

## Problems found in the code on the way (fixed on this branch)

- **`--resume` replayed the same batches.** The random seed was reset to the
  same value on every resume, so each stretch of a long run trained on the
  first stretch's batches again. Now it reseeds with the seed plus the step.
- **`--resume` after a finished run** jumped the learning rate from 10% of the
  peak back up to the middle of the curve, with no warm-up. Now the extra
  steps get their own warm-up and curve.
- **`--resume` ignored `--weight-decay`** (the saved optimizer state overwrote
  it) and forgot the run's test file without `--val-data`. Both fixed.
- **`tests/test_trained.py` failed on a fresh clone**: it wanted
  `data/downloads/stories-big.txt`, which is gitignored. It now accepts a
  downloaded text when the script that makes it is in the repo.
- **train.py's `val` is a rough reading:** 20 to 40 random windows, so it
  moves by about 0.02 between readings, and the first tokens of each window
  have almost no context. Use `scripts/eval_heldout.py` for numbers to compare.

## What to try next

1. The clean control: the default 0.8M character model on `books-big.txt`,
   same steps as `wells.pt`, to measure data alone.
2. A bigger model (15M to 30M) for one pass over the 198M tokens. On this CPU
   that's 1 to 3 days; on a free Colab GPU it's a few hours (`--amp`).
3. More books: PG-19 has 28,000; this used 1,702.
