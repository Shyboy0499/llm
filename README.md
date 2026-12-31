# llm: a transformer you can read, train and run offline

Claude, GPT, DeepSeek and Kimi are all *decoder-only transformers*. This repo
builds one from scratch, small enough to read in an evening and train on a
laptop CPU in about 10 minutes, and makes every step visible.

- **`tinygpt/model.py`**: the whole model in commented PyTorch, GPT-2's design plus the modern switches
- **`train.py`**: train it from scratch and watch the loss fall in your terminal
- **`chat.py`**: talk to it in your terminal, no internet
- **`peek.py`**: X-ray it: tokens, attention heatmaps and probabilities, drawn in the terminal
- **`play.py`**: a game: you against the model, guessing the next character of Shakespeare
- **`tokenizer_lab.py`**: see text cut into tokens the way GPT and Llama do it (lesson 2)
- **`kv_cache_race.py`**: generation with and without a KV cache, racing (lesson 4)
- **`gpt2_lab.py`**: OpenAI's GPT-2 running in this code: watch its answer form layer by layer (lesson 6)
- **`sft.py`**: fine-tune GPT-2 into an assistant that answers questions, on a CPU (lesson 7)
- **`moe_lab.py`**: a mixture-of-experts model, coloured by which expert each token went to (lesson 8)
- **Qwen2.5-Instruct**: a real modern chat assistant (Alibaba, 2024), running offline in this repo's own model code (lesson 9)
- **`chat_app.py`**: a chat window in your browser, offline: answers stream in, 🔍 shows how sure the model was of every token (lesson 10)
- **`teach.py`**: teach Qwen your own stuff with LoRA, from the answers you 👍 and ✏️ in the chat window (lesson 10)
- **`chat_sft.py`**: turn the small story model into a chat model that answers, remembers and stops (lesson 11)
- **`scripts/chat_eval.py`**: measure what goes weird in chat: loops, drifting into stories, answers that never end (lesson 11)
- **`docs/explainer/`**: interactive pages that run the trained models in your browser
- **`docs/GUIDE.md`**: the guide, chapter by chapter, with pictures from the real model
- **`docs/lessons/`**: the next lessons, each one a step toward how the big models work
- **`docs/TRAINING.md`**: how to train your own model, line by line, for complete beginners
- **`docs/FLIGHT.md`**: a 10-hour offline plan (for a flight): 15 hands-on stations, from games to breaking the model on purpose to teaching a modern assistant

Trained models (in `checkpoints/`, trained on Shakespeare) are included, so
everything works right after cloning.

![How tinygpt guesses the next character](docs/images/architecture.svg)

## Quick start

```bash
git clone https://github.com/Shyboy0499/llm.git && cd llm
pip install -r requirements.txt      # the only step that needs internet

python chat.py                       # talk to the included model
python peek.py "ROMEO:"              # look inside it while it reads
python train.py                      # train your own from scratch (~10-15 min on a CPU)
```

Then open `docs/explainer/index.html` in a browser for the interactive version.

Python 3.9+ and PyTorch 2.1+. A GPU (NVIDIA or Apple Silicon) is used
automatically if PyTorch can see one, but isn't needed.

## Taking it offline (a flight, say)

Everything runs without internet once it's installed. Before you lose the
connection, run the pre-flight check:

```bash
python scripts/preflight.py     # fetches GPT-2 (lesson 6) and Qwen2.5 (lesson 9), runs every tool offline, times your laptop
python chat_app.py              # then: the chat window, in your browser (works offline)
```

Then follow [**docs/FLIGHT.md**](docs/FLIGHT.md), a plan for 10 hours on a plane:

- play the model at its own game (`python play.py`);
- train your own and break it on purpose (with what happened when we did);
- train it on your own text;
- turn GPT-2 into an assistant;
- chat with Qwen2.5, a modern assistant, with no internet, in your browser;
- teach it your own stuff.

## What you'll see

**Training** prints the loss, a progress gauge, and samples of the model's
writing as it improves. A loss of 4.17 means "random guessing among 65
characters"; the included model reaches 1.63.

```
  step     0/3000 │ train 4.183 │ val 4.182 │                      like choosing among 65.5 chars │     2s
  step   500/3000 │ train 2.098 │ val 2.146 │ ████████████▊        like choosing among  8.5 chars │   127s
  step  1500/3000 │ train 1.576 │ val 1.761 │ ███████████████▎     like choosing among  5.8 chars │   449s
  step  3000/3000 │ train 1.425 │ val 1.630 │ ████████████████     like choosing among  5.1 chars │   800s
    sample at step 3000:
      As is all dead's daughter subjects from my earth.
      Greats with your widows, and gone draw them,
      But it his since, since nature have the intent
```

**Chatting** works the way chat apps work: your message is laid out like a
line in a play, and the model writes what comes next.

```
ROMEO: Good morrow, fair lady. What news?
RICHARD:
Do God Puliclaret, as for many make that the house,
And more were think him, by the royal of God,
You with have the mide that's and love your king;
```

It has the spelling, rhythm and layout of Shakespeare and none of the sense.
That's what 0.8 million parameters and 1 MB of text buy you. (GPT-3 had
175 billion.)

**Peeking** shows each stage of the model in colour, in the terminal:

<img src="docs/images/terminal_peek.png" alt="peek.py output: tokens, next-character probabilities, attention per head, a heatmap and step-by-step generation" width="640">

**The explainer page** runs the same weights in the browser: type text, click
any character to see what it attends to, click a probability to append that
character, scrub the temperature, and replay training.

<img src="docs/images/attention_heads.png" alt="All 16 attention heads of the trained model" width="720">

*The 16 attention heads of the included model. Layer 1, head 2 learned to look
only at the previous character (the clean diagonal). Layer 2, head 3 locks onto
the line break before a speech (the vertical stripe).*

## The learning path

Read [`docs/GUIDE.md`](docs/GUIDE.md) top to bottom, with the code open beside it:

| | Chapter | Code | Try |
|---|---|---|---|
| 0 | The one idea: predict the next token | | |
| 1 | Tokens: text becomes numbers | `tinygpt/tokenizer.py` | `python peek.py "ROMEO:"` |
| 2 | Embeddings: numbers become meaning | `GPT.tok_emb`, `GPT.pos_emb` | explainer, section 2 |
| 3 | Attention: characters look at each other | `CausalSelfAttention` | `python peek.py "..." --layer 1 --head 2` |
| 4 | The block: talk, then think | `Block`, `MLP` | explainer, section 4 |
| 5 | From scores to text: softmax, temperature | `GPT.generate` | `python peek.py "KING" --steps 15` |
| 6 | Training: loss, backprop, AdamW | `train.py` | `python train.py --preset tiny` |
| 7 | From tinygpt to Claude, DeepSeek and Kimi | | explainer, section 7 |

Then the lessons, each with its own pictures, terminal tools and a model to compare:

| Lesson | What you build | Try |
|---|---|---|
| [2 · A real tokenizer](docs/lessons/02-tokenizer.md) | byte-pair encoding, as in GPT, Llama, DeepSeek | `python tokenizer_lab.py --explain " gentleman"` · [interactive page](docs/explainer/tokenizer.html) |
| [3 · The modern block](docs/lessons/03-modern-block.md) | RMSNorm, SwiGLU, RoPE, grouped-query attention | `python train.py --arch modern` · [interactive page](docs/explainer/modern.html) |
| [4 · The KV cache](docs/lessons/04-kv-cache.md) | generation that doesn't redo work | `python kv_cache_race.py` · [interactive page](docs/explainer/kvcache.html) |
| [5 · Scaling up](docs/lessons/05-scaling.md) | a scaling-law experiment; mixed precision and the switches for GPUs | `python scripts/scaling.py` · [interactive page](docs/explainer/scaling.html) |
| [6 · Running GPT-2](docs/lessons/06-gpt2.md) | OpenAI's 124M-parameter model, in our code, offline | `python gpt2_lab.py lens` |
| [7 · Base model to assistant](docs/lessons/07-sft.md) | supervised fine-tuning: GPT-2 learns to answer | `python sft.py --compare` · [interactive page](docs/explainer/sft.html) |
| [8 · Mixture of experts](docs/lessons/08-moe.md) | a router and 8 experts per block, as in DeepSeek and Kimi | `python moe_lab.py` · [interactive page](docs/explainer/moe.html) |
| [9 · A modern chat model](docs/lessons/09-modern-chat.md) | Qwen2.5-Instruct (0.5B or 1.5B) in our code: ChatML, special tokens, RoPE base, repetition penalty | `python chat.py --ckpt checkpoints/qwen-chat.pt` |
| [10 · Your own chatbot](docs/lessons/10-your-chatbot.md) | a chat window in the browser; LoRA: teach Qwen from your 👍 and ✏️; 400 MB of stories and a model trained on them in the cloud | `python chat_app.py` · `python teach.py` |
| [11 · A small chat model](docs/lessons/11-small-chat-model.md) | why small models go weird in chat; settings that fix the rambling; fine-tuning the story model on 3,700 conversations | `python chat_app.py --ckpt trained/stories-chat.pt` |

## Train on anything

New to the terminal? [docs/TRAINING.md](docs/TRAINING.md) walks through all of this one line at a time.
Nothing to train on? [data/](data/README.md) has ten ready-made texts: books, children's stories, addition sums (written four ways), and Python code.
Don't want to wait? [trained/](trained/README.md) has a model already trained on each, and GPT-2 fine-tuned to answer questions.
Everything in one printable file: [docs/handbook.pdf](docs/handbook.pdf).

```bash
python train.py --preset tiny                              # 1-2 minutes, to see the whole loop
python train.py --data my_text.txt --out checkpoints/mine.pt
python chat.py --ckpt checkpoints/mine.pt --mode continue
python train.py --out checkpoints/mine.pt --resume         # keep training where you left off
```

Presets: `tiny` (0.1M parameters, 1-2 min), `small` (0.8M, the default, ~10-15 min
on CPU), `medium` (10.8M, wants a GPU). Every setting can be overridden,
e.g. `--n-layer 6 --n-embd 192 --max-iters 5000`. Press Ctrl+C at any time
and the model is saved.

After training your own model, regenerate the pictures from it:

```bash
python scripts/make_figures.py      # docs/images/*.png (needs matplotlib)
python scripts/export_explainer.py  # docs/explainer/model.js
```

## Repo map

```
tinygpt/
  tokenizer.py     characters <-> ids
  bpe.py           byte-pair encoding: sub-word tokens (lesson 2)
  model.py         the transformer: attention, MLP, block, GPT, KV cache, generation
  gpt2.py          load OpenAI's GPT-2 weights and tokenizer (lesson 6)
  qwen.py          load Alibaba's Qwen2.5 weights and tokenizer (lesson 9)
  chat_template.py the conversation layouts (lessons 7, 9) and the answers-only loss mask (lesson 7)
  lora.py          LoRA: train a small add-on next to a frozen model (lesson 10)
  data.py          text -> training batches
  checkpoint.py    save / load a trained model
  term.py          terminal drawing: heatmaps, bars, sparklines
train.py           train from scratch or resume
chat.py            talk to a model in the terminal
peek.py            look inside a model in the terminal
play.py            a game: you against the model, guessing the next character
tokenizer_lab.py   watch text become tokens (lesson 2)
kv_cache_race.py   generation with and without a KV cache (lesson 4)
gpt2_lab.py        inside GPT-2: logit lens, facts, sampling strategies (lesson 6)
sft.py             fine-tune GPT-2 on questions and answers (lesson 7)
chat_sft.py        fine-tune a small model on whole conversations (lesson 11)
moe_lab.py         which expert each token goes to (lesson 8)
chat_app.py        the chat window: python chat_app.py, then your browser (lesson 10)
chat_app/          its page, one HTML file
teach.py           teach Qwen from your 👍 / ✏️ chats or a Q:/A: file, with LoRA (lesson 10)
my_chats/          your conversations from chat_app.py (private: not in git)
scripts/           figures, the scaling experiment, data for the interactive pages, downloads,
                   preflight.py (get ready to work offline)
docs/GUIDE.md      the guide (lesson 1)
docs/TRAINING.md   training, step by step, for complete beginners
docs/FLIGHT.md     a 10-hour offline plan
docs/lessons/      lessons 2 onward
docs/explainer/    interactive pages (index.html, tokenizer.html, modern.html, kvcache.html, scaling.html, sft.html, moe.html; offline)
data/              Tiny Shakespeare (public domain, 1.1 MB) and ten more texts to train on (data/README.md)
checkpoints/       the lesson models: shakespeare.pt (lesson 1), -bpe (lesson 2), -modern (lesson 3),
                   -modern-moe8 (lesson 8), and your own training runs; gpt2.pt (lesson 6, downloaded)
                   and gpt2-chat.pt (lesson 7, glued from trained/gpt2-chat/) appear here (not in git),
                   and qwen-chat.pt (lesson 9, downloaded and converted: 1 GB)
trained/           every other model trained for the lessons, ready to use (trained/README.md)
tests/             python -m unittest discover tests
```

## Roadmap

Each step is a lesson that changes the code, from where we are toward how
the big models work:

1. ✅ **A tiny GPT from scratch**: character tokens, attention, training, generation
2. ✅ **A real tokenizer**: write byte-pair encoding (BPE) and see why big models use it ([lesson](docs/lessons/02-tokenizer.md))
3. ✅ **Modernise the block**: RoPE, RMSNorm, SwiGLU and GQA, the Llama / DeepSeek recipe ([lesson](docs/lessons/03-modern-block.md))
4. ✅ **Faster generation**: a KV cache in Python ([lesson](docs/lessons/04-kv-cache.md))
5. ✅ **Scale up**: a scaling-law experiment, the arithmetic of training compute, and training on a GPU (Colab or Apple Silicon) ([lesson](docs/lessons/05-scaling.md))
6. ✅ **Load real weights**: run GPT-2 (124M) in *our* code, fully offline ([lesson](docs/lessons/06-gpt2.md))
7. ✅ **From base model to assistant**: fine-tune on conversations (SFT) ([lesson](docs/lessons/07-sft.md))
8. ✅ **Mixture of experts**: how DeepSeek and Kimi get 600B+ parameters but run only a few percent per token ([lesson](docs/lessons/08-moe.md))
9. ✅ **A modern chat model**: run Qwen2.5-Instruct, trained on 18 trillion tokens, in *our* code, offline ([lesson](docs/lessons/09-modern-chat.md))
10. ✅ **Your own chatbot**: a chat window, LoRA fine-tuning on your own feedback, and 364x more training data ([lesson](docs/lessons/10-your-chatbot.md))

## Credits

Training text: Tiny Shakespeare, from Andrej Karpathy's char-rnn
(public-domain Shakespeare). The model design follows GPT-2. nanoGPT is the
classic reference implementation of this family. The stories (lesson 10) are
TinyStories by Ronen Eldan and Yuanzhi Li (Microsoft Research), under the
CDLA-Sharing-1.0 licence; LoRA is from Hu et al. (Microsoft, 2021). The other
texts and models are credited in [data/](data/README.md) and the lessons.
