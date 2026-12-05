# Texts to train on

Everything here is already on your laptop once you have the repo, so it all
works offline. Pick a file, train on it, then talk to what you made.

| file | what it is | size | good for |
| --- | --- | --- | --- |
| `shakespeare.txt` | Tiny Shakespeare: 40,000 lines of plays (the included models learned from it) | 1.1 MB | the standard run |
| `wells.txt` | H. G. Wells: *The Time Machine*, *The War of the Worlds*, *The Invisible Man*, *The Island of Doctor Moreau* | 1.0 MB | a full-size run in a different voice |
| `frankenstein.txt` | Mary Shelley: *Frankenstein* | 0.4 MB | gothic horror in letters and long sentences |
| `verne.txt` | Jules Verne: *Twenty Thousand Leagues under the Sea* | 0.6 MB | submarines, sea creatures and Captain Nemo |
| `jekyll.txt` | R. L. Stevenson: *The Strange Case of Dr. Jekyll and Mr. Hyde* | 0.14 MB | too small on purpose: watch the model memorise |
| `addition.txt` | 100,000 sums like `347+589=936` | 1.2 MB | can a transformer learn to add from examples alone? |
| `addition_reversed.txt` | the same sums with each answer written backwards: `347+589=639` | 1.2 MB | does setting the sum out differently help it learn? |
| `python.txt` | every Python file in this repo, one after another | 0.27 MB | a model that writes code-shaped text |

## The commands

Each one is three steps: train, then use. Swap the file name for any other.
Training the default model takes about 13 minutes on a 4-core laptop.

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
python train.py --data data/jekyll.txt --out checkpoints/jekyll.pt
```

**Learning to add:**

```
python train.py --data data/addition.txt --out checkpoints/addition.pt
python scripts/addition_quiz.py --ckpt checkpoints/addition.pt
python scripts/addition_quiz.py --ckpt checkpoints/addition.pt --ask 999+1
```

The quiz asks 20 sums the model never saw and marks each answer.

**Learning to add, the easier way round:**

```
python train.py --data data/addition_reversed.txt --out checkpoints/addition_reversed.pt
python scripts/addition_quiz.py --ckpt checkpoints/addition_reversed.pt
```

Each answer is written backwards, units digit first, as you add on paper. The
quiz turns the model's answers the right way round before it marks them.

**Writing code:**

```
python train.py --data data/python.txt --out checkpoints/python.pt
python chat.py --ckpt checkpoints/python.pt --mode continue
```

Type `def ` or `class ` and press Enter.

**Change the sums** (offline, a few seconds): `python scripts/make_data.py --digits 2`
for easier ones, `--digits 4` for harder ones. It rewrites `addition.txt`,
`addition_reversed.txt` and `python.txt`.

## Where the texts come from

The books are public domain. They come from Project Gutenberg (ebooks #35, #36,
#5230, #159, #84, #164 and #42), by way of the
[stas/gutenberg-100](https://huggingface.co/datasets/stas/gutenberg-100)
collection. Project Gutenberg's header and licence text were removed, and curly
quotes and long dashes were changed to plain `'` `"` and `--` so that what you
type matches what the model saw. `shakespeare.txt` is Andrej Karpathy's Tiny
Shakespeare. `addition.txt`, `addition_reversed.txt` and `python.txt` are made by `scripts/make_data.py`.
