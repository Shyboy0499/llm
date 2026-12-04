# Lesson 2 · A real tokenizer: byte-pair encoding

Lesson 1's model read one character at a time. GPT, Llama, DeepSeek, Qwen and
Kimi read **tokens** instead: chunks like `␣the`, `ing` or `ROMEO`, learned from
text by an algorithm called byte-pair encoding (BPE). (Claude's usage is
counted in the same kind of sub-word token, but Anthropic doesn't publish its
tokenizer.) In this lesson we write BPE from scratch, train it on Shakespeare,
retrain tinygpt with it, and compare the two models.

> **Interactive version:** open [`docs/explainer/tokenizer.html`](../explainer/tokenizer.html)
> in a browser (it works offline). Type anything, drag the merges slider and
> watch tokens fuse; build any word merge by merge.

📄 `tinygpt/bpe.py` (about 130 lines of code; the rest is comments) · ▶ `tokenizer_lab.py`

```bash
python tokenizer_lab.py "To be, or not to be, that is the question: 你好 🙂"
python tokenizer_lab.py --explain " gentleman"   # replay the merges on one word
python tokenizer_lab.py --learn                  # watch BPE learn, live
python tokenizer_lab.py --vocab                  # all 1,024 tokens
python train.py --tokenizer bpe                  # train the model on BPE tokens (~15-20 min on CPU)
python chat.py --ckpt checkpoints/shakespeare-bpe.pt
python peek.py "ROMEO:" --ckpt checkpoints/shakespeare-bpe.pt
```

![One text, three tokenizers](../images/terminal_tokenizer.png)

---

## 1 · Two problems with characters

1. **Sequences are long.** "To be, or not to be, that is the question" is 42
   characters. Attention compares every token with every earlier one, so its
   cost grows with the *square* of the length, and the model's window (128
   tokens here) covers less text.
2. **Anything unseen is unreadable.** The character tokenizer has an id only
   for the 65 characters in Shakespeare. Give it `é`, `你` or `🙂` and it has
   nothing to send the model (see the screenshot above).

## 2 · Start from bytes

Computers store text as **UTF-8 bytes**: English letters are 1 byte each, `é`
is 2 (`c3 a9`), `你` is 3 (`e4 bd a0`), `🙂` is 4 (`f0 9f 99 82`). A byte has
only 256 possible values, so a vocabulary that starts with those 256 tokens
can encode **any text in any language**. Nothing is ever unknown.

The catch: bytes make sequences even longer than characters. Merges fix that.

## 3 · Learning merges

Training BPE is one loop:

```python
for new_id in range(256, vocab_size):
    counts = count every pair of neighbouring tokens in the text
    pair   = the most common pair
    text   = replace every occurrence of pair by new_id    # one new token
```

Here are the first merges it learned from Shakespeare
(`python tokenizer_lab.py --learn -n 12`):

```text
  start: 1,003,855 bytes = 1,003,855 tokens. Each step glues the most common neighbouring pair.

  #1      ␣ + t -> ␣t     ████████████████████████  21,591 times   text: 982,264 tokens (1.02 bytes each)
  #2      h + e -> he     ██████████████████▎       16,418 times   text: 965,846 tokens (1.04 bytes each)
  #3      ␣ + a -> ␣a     █████████████▍            12,054 times   text: 953,792 tokens (1.05 bytes each)
  #4      o + u -> ou     ████████████▊             11,506 times   text: 942,286 tokens (1.07 bytes each)
  #5      ␣ + s -> ␣s     ████████████▏             10,960 times   text: 931,326 tokens (1.08 bytes each)
  #6      ␣ + m -> ␣m     ██████████▋                9,581 times   text: 921,745 tokens (1.09 bytes each)
  #7      i + n -> in     ██████████▋                9,531 times   text: 912,214 tokens (1.10 bytes each)
  #8      ␣ + w -> ␣w     ██████████▌                9,469 times   text: 902,745 tokens (1.11 bytes each)
  #9      r + e -> re     █████████▉                 8,863 times   text: 893,882 tokens (1.12 bytes each)
  #10     h + a -> ha     █████████▊                 8,723 times   text: 885,159 tokens (1.13 bytes each)
  #11   ␣t + he -> ␣the   ████████▊                  7,886 times   text: 877,273 tokens (1.14 bytes each)
  #12     n + d -> nd     ████████▊                  7,832 times   text: 869,441 tokens (1.15 bytes each)
```

Merge 11 glues two earlier merges into `␣the`. Later merges get longer and
rarer: `␣lords`, `␣house`, `LUCIO`. All 768 merges take under a second, because
`learn_merges` counts each distinct word once (`␣the` appears thousands of
times but is processed once) and only re-counts the words a merge changed.

**Words keep their leading space.** Before counting, the text is cut into
chunks with a regular expression (`SPLIT_PATTERN` in `bpe.py`): words with the
space in front, numbers in pieces of up to 3 digits, punctuation runs, line
breaks. Merges never cross a chunk boundary, so BPE learns `␣king` and never
`g.␣` or `e␣t`. This is GPT-2's rule, with GPT-4's handling of numbers and line
breaks.

## 4 · Encoding new text

To encode a word, start from its bytes and keep merging the neighbouring pair
that was **learned earliest**, until no learned pair is left:

![Building " gentleman" merge by merge](../images/terminal_bpe_explain.png)

That's the whole encoder (`BPETokenizer.merge_steps`). It gives exactly the same
result as replaying all 768 merges in order; `tests/test_bpe.py` checks this.
Decoding is simpler still: look up each token's bytes and join them.

One subtlety: a token can end in the middle of a character (`你` is split
across 3 byte tokens). `chat.py` prints the model's output with a
`StreamDecoder`, which holds back incomplete bytes until the character is
whole.

## 5 · How big should the vocabulary be?

![Compression vs vocabulary size](../images/bpe_compression.png)

More merges give shorter sequences, but with diminishing returns, and every
token costs a row in the embedding table and a row in the output layer.
Rare tokens are also seen less often in training, so their rows learn less.
tinygpt uses 1,024 tokens (2.30 characters per token on unseen Shakespeare).
Big models train their tokenizer on many languages and a lot of code, with
100k-200k tokens:

| Model | Vocabulary |
|---|---|
| tinygpt, lesson 2 | 1,024 |
| GPT-2 | 50,257 |
| GPT-4 (`cl100k_base`) | 100,277 |
| Llama 3 | 128,256 |
| DeepSeek-V3 | 129,280 |
| Kimi K2 | 163,840 |
| GPT-4o (`o200k_base`) | ~200,000 |

## 6 · Does it make a better model?

Same model (4 layers, 4 heads, width 128, 128-token window), same 3,000 steps
and batch size, same seed. Only the tokenizer differs. To compare fairly, the
loss is measured **per character** of the same unseen text: the token loss
divided by characters per token.

![Character model vs BPE model](../images/char_vs_bpe.png)

| | characters (lesson 1) | BPE |
|---|---|---|
| validation loss per character | 1.630 | **1.494** |
| what one context window covers | 128 characters | 128 tokens ≈ 295 characters |
| text read per training step | 4,096 characters | ≈ 10,150 characters |
| parameters | 0.83 M | 1.07 M (the extra 0.24 M are the bigger token table and output layer) |

The BPE model wins mostly because every step carries 2.5× more Shakespeare and
its window reaches 2.3× further back. Even at equal amounts of text read, it is
about 0.05 lower (right chart). Its writing shows it: more real words, fewer
invented ones.

**Character model, step 3,000**

```text
As is all dead's daughter subjects from my earth.
Greats with your widows, and gone draw them,
But it his since, since nature have the intent
```

**BPE model, step 3,000**

```text
In skiping me to the false: and I'll leave you,
My lord: if you give you,
For all yours must precious lord, to you,
And that I do return our son,
```

![peek.py on the BPE model](../images/terminal_peek_bpe.png)

## 7 · Quirks you can now explain

**Prompts that end mid-word.** Ask both models what follows `To be, or not to b`:

| | the prompt ends with | top guess | chance of `e` |
|---|---|---|---|
| character model | `t`, `o`, `␣`, `b` | `e` 77% | **77%** |
| BPE model | `␣not`, `␣to`, `␣b` | `id` 7.5% | **0.08%** |

In the BPE model's training text, the token `␣b` was followed by `e` **0 times
out of 2,010**, because `␣be` is a token of its own and always wins. Cut the
prompt at `To be, or not to` instead and the BPE model's top guess is `␣be`
(11.5%). Real products handle this by not ending prompts mid-word, or by
backing up one token and constraining the next one ("token healing").

**Spelling and counting letters.** A model asked how many r's are in
"strawberry" doesn't see letters, only a few tokens. It has to have learned
each token's spelling from context.

**Numbers.** The splitter cuts `12345678` into `123`, `456`, `78` before any
merging, the same rule GPT-4 uses, so a big model does arithmetic on chunks
of up to three digits rather than on digits. (Shakespeare has so few numbers
that our tokenizer never merged any digits: they stay one byte each.)

**Other languages.** Text that was rare when the tokenizer was trained costs
more tokens. Our Shakespeare tokenizer spends 3 tokens on each Chinese
character; tokenizers trained on many languages do much better.

## 8 · In the code

| File | What changed |
|---|---|
| `tinygpt/bpe.py` | new: `SPLIT_PATTERN`, `learn_merges`, `BPETokenizer` |
| `tinygpt/tokenizer.py` | both tokenizers share `encode`, `decode`, `token_str`, `to_dict`; `StreamDecoder` |
| `tinygpt/data.py` | the text is split 90/10 *before* encoding, so both models are tested on the same text |
| `train.py` | `--tokenizer bpe --vocab-size 1024`; reports loss per character |
| `peek.py`, `chat.py` | handle tokens longer than one character |
| `tokenizer_lab.py` | new: the terminal visuals in this lesson |

The model (`tinygpt/model.py`) didn't change at all: it never knew what its
token ids stood for.

## Exercises

1. **No merges.** `python train.py --tokenizer bpe --vocab-size 256 --out checkpoints/bytes.pt`
   trains a pure byte model. How does its loss per character compare?
2. **Bigger vocabulary.** Try `--vocab-size 4096`. Does the loss per character
   keep improving, or does the model start to overfit (blue and orange lines
   in the training log drifting apart)?
3. **Tokenize code.** `python tokenizer_lab.py "def train(model):"`. Then train a
   tokenizer on Python files (`--data your_code.txt --vocab-size 1024`) and
   compare.
4. **Find the longest tokens** with `python tokenizer_lab.py --vocab`. Why those?
5. **Break the splitter.** Delete the `| ?[^\W\d_]+` line from `SPLIT_PATTERN`
   and look at the merges it learns.

Next: [lesson 3, the modern block](03-modern-block.md).
