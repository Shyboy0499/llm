# The benchmark: every model, the same held-out text

Made by `python scripts/benchmark.py --all`. Add a new model with
`python scripts/benchmark.py checkpoints/yours.pt`: it is scored the same way
and this page is rewritten with it in. How the scores are made, and why, is at
the top of [`scripts/benchmark.py`](../scripts/benchmark.py).

## Writing English: bits per character, lower is better

Each column is a text none of the models trained on (checked: see
[Leaks](#leaks)). 1.0 bit per character is as unsure as a coin toss about
each next character; 6.58 is a blind guess among all 96 plain-text characters.
To turn a score into the "loss per character" train.py prints, multiply by 0.693.

![Every model's score on 50 old books none of them read](images/benchmark.svg)

| model | size | steps | context | tokenizer | shakespeare | wells | frankenstein | verne | jekyll | pg19 | stories | mean |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `checkpoints/gpt2-chat.pt` | 124.4M | 500 | 1024 | bpe 50257 | **1.621** | **1.328** | **1.305** | **1.272** | **1.374** | **1.309** | 0.821 | 1.290 |
| `checkpoints/books-6x256.pt` | 6.8M | 21,420 | 256 | bpe 4096 | 1.845 | 1.457 | 1.393 | 1.397 | 1.457 | 1.455 | 1.492 | 1.499 |
| `trained/wells.pt` | 831k | 3,000 | 128 | char 85 | 3.332 | 2.077 | 2.310* | 2.356* | 2.224 | 2.549* | 2.731 | 2.511 |
| `checkpoints/shakespeare-modern-moe8.pt` | 2.4M | 3,000 | 128 | char 65 | 2.095 | 2.660* | 2.325* | 2.669* | 2.401* | 2.877* | 2.920* | 2.564 |
| `trained/verne.pt` | 833k | 3,000 | 128 | char 91 | 3.399 | 2.400* | 2.310 | 1.946 | 2.355 | 2.746* | 2.881 | 2.577 |
| `checkpoints/shakespeare-modern.pt` | 808k | 3,000 | 128 | char 65 | 2.145 | 2.669* | 2.364* | 2.704* | 2.412* | 2.900* | 2.931* | 2.589 |
| `trained/ablation-rope.pt` | 810k | 3,000 | 128 | char 65 | 2.199 | 2.663* | 2.386* | 2.707* | 2.448* | 2.891* | 2.897* | 2.599 |
| `trained/frankenstein.pt` | 830k | 3,000 | 128 | char 80 | 3.807* | 2.480* | 1.955 | 2.455* | 2.195 | 2.670* | 2.936* | 2.642 |
| `trained/ablation-swiglu.pt` | 831k | 3,000 | 128 | char 65 | 2.244 | 2.758* | 2.479* | 2.782* | 2.532* | 2.965* | 3.027* | 2.684 |
| `checkpoints/shakespeare.pt` | 826k | 3,000 | 128 | char 65 | 2.309 | 2.808* | 2.542* | 2.815* | 2.569* | 3.013* | 3.095* | 2.736 |
| `trained/ablation-rmsnorm.pt` | 825k | 3,000 | 128 | char 65 | 2.314 | 2.802* | 2.554* | 2.830* | 2.581* | 3.028* | 3.113* | 2.746 |
| `trained/scaling-L.pt` | 2.7M | 1,500 | 128 | char 65 | 2.329 | 2.855* | 2.606* | 2.878* | 2.632* | 3.107* | 3.041* | 2.778 |
| `checkpoints/shakespeare-bpe.pt` | 1.1M | 3,000 | 128 | bpe 1024 | 2.144 | 2.929 | 2.528 | 3.042 | 2.499 | 3.158 | 3.346 | 2.807 |
| `trained/stories.pt` | 6.8M | 10,000 | 256 | bpe 4096 | 3.858 | 2.964 | 2.991 | 3.026 | 3.023 | 3.247 | **0.544** | 2.807 |
| `trained/jekyll.pt` | 828k | 3,000 | 128 | char 71 | 3.732* | 2.636* | 2.473* | 2.766* | 2.167 | 3.006* | 3.119* | 2.843 |
| `trained/scaling-M.pt` | 826k | 1,500 | 128 | char 65 | 2.503 | 2.911* | 2.727* | 2.965* | 2.759* | 3.132* | 3.183* | 2.883 |
| `trained/scaling-S.pt` | 167k | 1,500 | 128 | char 65 | 2.675 | 3.072* | 2.924* | 3.098* | 2.906* | 3.256* | 3.312* | 3.035 |
| `trained/scaling-XS.pt` | 34k | 1,500 | 128 | char 65 | 2.872 | 3.118* | 3.000* | 3.175* | 2.991* | 3.306* | 3.133* | 3.085 |
| `trained/python.pt` | 849k | 3,000 | 128 | char 155 | 4.207 | 3.692 | 3.631* | 3.730* | 3.562 | 3.683 | 3.566 | 3.724 |
| `trained/jekyll-memorised.pt` | 828k | 3,000 | 128 | char 71 | 6.141* | 4.717* | 4.499* | 4.939* | 3.928 | 5.196* | 5.388* | 4.972 |

**Bold**: the best score on that text. `*`: the model's alphabet lacks some
characters of that text; each one was charged 6.58 bits (the JSON says how many).
`?`: scored on a different version of that text than the one here now: score it again.
`mean`: the plain average of the seven columns, a rough "general English" score.
A model's own book is one of the five book columns, so a book model looks best there.

- `checkpoints/books-6x256.pt`: the PG-19 books model (6 layers x 256, BPE 4096), a save from step 21,420 of its 25,000-step run, copied from the training machine. Add the finished model with one more run of this script.
- `checkpoints/gpt2-chat.pt`: OpenAI's GPT-2 small, fine-tuned for 500 steps in lesson 7 (glued back together from trained/gpt2-chat/); a yardstick, not one of yours (see [Leaks](#leaks)).

## Adding: sums right, out of 400

The same 400 sums for every model, none of them in its training text (seed 2026).

| model | right | of the sums that need carrying |
| --- | ---: | ---: |
| `trained/addition_padded-modern.pt` | 400 of 400 | 343 of 343 |
| `trained/addition_padded_backwards-modern.pt` | 400 of 400 | 343 of 343 |
| `trained/addition_padded.pt` | 372 of 400 | 318 of 343 |
| `trained/addition-modern.pt` | 362 of 400 | 316 of 343 |
| `trained/addition_backwards-modern.pt` | 5 of 400 | 4 of 343 |
| `trained/addition_backwards.pt` | 3 of 400 | 3 of 343 |
| `trained/addition.pt` | 2 of 400 | 2 of 343 |
| `trained/addition_padded_backwards.pt` | 2 of 400 | 2 of 343 |

## Per token, within one tokenizer

Loss per token only compares models that cut text the same way. On the old books (pg19):

| model | tokenizer | characters per token | loss per token |
| --- | --- | ---: | ---: |
| `checkpoints/gpt2-chat.pt` | bpe 50257 | 3.816 | 3.4631 |
| `checkpoints/books-6x256.pt` | bpe 4096 | 3.241 | 3.269 |
| `trained/wells.pt` | char 85 | 1.0 | 1.7634 |
| `checkpoints/shakespeare-modern-moe8.pt` | char 65 | 1.0 | 1.9727 |
| `trained/verne.pt` | char 91 | 1.0 | 1.9015 |
| `checkpoints/shakespeare-modern.pt` | char 65 | 1.0 | 1.9884 |
| `trained/ablation-rope.pt` | char 65 | 1.0 | 1.9822 |
| `trained/frankenstein.pt` | char 80 | 1.0 | 1.8476 |
| `trained/ablation-swiglu.pt` | char 65 | 1.0 | 2.0336 |
| `checkpoints/shakespeare.pt` | char 65 | 1.0 | 2.0671 |
| `trained/ablation-rmsnorm.pt` | char 65 | 1.0 | 2.0782 |
| `trained/scaling-L.pt` | char 65 | 1.0 | 2.1334 |
| `checkpoints/shakespeare-bpe.pt` | bpe 1024 | 2.304 | 5.0435 |
| `trained/stories.pt` | bpe 4096 | 2.802 | 6.3057 |
| `trained/jekyll.pt` | char 71 | 1.0 | 2.078 |
| `trained/scaling-M.pt` | char 65 | 1.0 | 2.1507 |
| `trained/scaling-S.pt` | char 65 | 1.0 | 2.2375 |
| `trained/scaling-XS.pt` | char 65 | 1.0 | 2.2725 |
| `trained/python.pt` | char 155 | 1.0 | 2.5531 |
| `trained/jekyll-memorised.pt` | char 71 | 1.0 | 3.5994 |

## Leaks

For every model whose training text is in this repo, every 64-character passage of
that text (sampled every 16 characters) was looked for in each test text, ignoring case
and line breaks (`--check-leaks`). The number is how many passages were found.

| model | trained on | shakespeare | wells | frankenstein | verne | jekyll | pg19 | stories |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `checkpoints/shakespeare-bpe.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `checkpoints/shakespeare-modern-moe8.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `checkpoints/shakespeare-modern.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `checkpoints/shakespeare.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/ablation-rmsnorm.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/ablation-rope.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/ablation-swiglu.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/frankenstein.pt` | `data/frankenstein.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/jekyll-memorised.pt` | `data/jekyll.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/jekyll.pt` | `data/jekyll.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/python.pt` | `data/python.txt` | 0 | 0 | 0 | 0 | 0 | 27 | 0 |
| `trained/scaling-L.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/scaling-M.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/scaling-S.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/scaling-XS.pt` | `data/shakespeare.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/verne.pt` | `data/verne.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `trained/wells.pt` | `data/wells.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
- `checkpoints/books-6x256.pt`: not checked: data/downloads/books-big.txt isn't here.
- `checkpoints/gpt2-chat.pt`: not checked: its training text isn't recorded.
- `trained/stories.pt`: not checked: data/downloads/stories-big.txt isn't here.

The only passages found are lines of dashes (`----...`): `data/python.txt` has comment
rulers and some old books have them too. No sentence of any test text is in any training text checked here.

Two training texts are too big to keep in git, so they were checked when they were made:

- `data/downloads/books-big.txt` (the PG-19 books model): `scripts/download_books.py` leaves
  out every book by the five authors in `data/`, and any book with a 64-character passage
  of the held-out book ends or of the pg19 test text, when it builds the file.
- `data/downloads/stories-big.txt` (the story model) comes from TinyStories' training file,
  and the stories test text from its validation file. TinyStories was not de-duplicated
  between the two, so some near-identical simple stories may be in both; the story
  model's stories score may be a little better than it would be on truly new stories.

GPT-2 (`gpt2-chat`, if it is in the table) learned from 8 million web pages (WebText) before
it was fine-tuned here; nobody can check those, and old books and Shakespeare are on the web.
It is in the table as a yardstick: a real model, 124 million numbers, trained by OpenAI.

Side-by-side samples: [benchmark/samples.md](benchmark/samples.md). All scores in [benchmark/results.json](benchmark/results.json).
