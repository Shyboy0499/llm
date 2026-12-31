# A 10-hour flight with a transformer

Ten hours, no Wi-Fi, one laptop. Everything here runs offline: you talk to
models, play against one, look inside them, train your own, break them on
purpose, turn GPT-2 into an assistant and chat with a modern one. You need
about 25 minutes of internet **before** you board.

Each station gives a time and a battery cost. 🔋 means the model only reads or
writes a little. 🔋🔋🔋 means training, with every core busy.

- [Before you board](#before-you-board-with-internet-about-25-minutes)
- [A plan for the 10 hours](#a-plan-for-the-10-hours)
- [The stations](#the-stations), 1 to 15
- [Flight bingo](#flight-bingo)
- [If something goes wrong](#if-something-goes-wrong)

You need a laptop with macOS, Windows or Linux. A phone can't run Python and
PyTorch.

**Want it on paper, or on your phone?** This guide, the training guide and
everything else is in one file: [handbook.pdf](handbook.pdf). Print it, or put
it on your phone to read while the laptop trains.

**Don't want to wait for training?** Every model trained for these lessons is
already in [`trained/`](../trained/README.md): the books, the adding machines, the
code writer, and GPT-2 that answers questions. Each station that trains
something also says which ready-made model to try.

---

## Before you board (with internet, about 25 minutes)

**1. Get the code.**

```bash
git clone https://github.com/Shyboy0499/llm.git
cd llm
```

Already have it? Run `git pull` in the `llm` folder to get the newest files.
No git? Download [the ZIP](https://github.com/Shyboy0499/llm/archive/refs/heads/main.zip),
unzip it, and open a terminal in the folder.

**2. Install.** You need Python 3.9 or newer. On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows (PowerShell or Command Prompt):

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch is a few hundred MB, so use good Wi-Fi. On Linux, `pip install torch`
fetches the GPU build (several GB). For the CPU-only one, first run
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Each new terminal needs the environment switched on again: run
`source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\activate` on
Windows.

**3. Run the pre-flight check.**

```bash
python scripts/preflight.py
```

The check does five things:

- downloads the original GPT-2 (550 MB, station 10) and converts it to this repo's format;
- downloads Qwen2.5, a modern chat assistant (1 GB, stations 14 and 15), and converts it;
- puts the ready-made GPT-2 assistant together from its pieces in `trained/gpt2-chat/` (station 11);
- runs every tool once, offline, the way you will on the plane;
- measures how fast your laptop trains.

It ends like this:

```
Every tool, once, offline
  ✓ chat.py (talk to the Shakespeare model)  (2 s)
  ✓ peek.py (look inside it)  (2 s)
  ✓ play.py (you against the model)  (2 s)
  ...
  ✓ train.py (train from scratch)  (78 GFLOP/s on this computer)

────────────────────────────────────────────────────────────────────────
  Planning: a full `python train.py` (3,000 steps) takes about 13 min here;
  `python train.py --preset tiny` about a minute.
  ...
  Ready for the flight. Everything above works without internet.
```

If it lists something to fix, see [If something goes wrong](#if-something-goes-wrong).
If you're short of disk space, add `--no-gpt2` (skips stations 10 and
fine-tuning in 11) or `--no-qwen` (skips stations 14 and 15): everything else needs
no download. With both downloads you need about 5 GB free. On the
plane, `python scripts/preflight.py --check` re-runs the check without
downloading anything.

**4. Pack some text of your own** for station 6. It must be plain text (UTF-8);
1 MB or more works best. Tiny Shakespeare is 1.1 MB, and a novel is 0.5 to
1 MB. Some ideas:

- a book from [Project Gutenberg](https://www.gutenberg.org) (save the "Plain Text UTF-8" version);
- song lyrics, or your own notes;
- a group chat. In WhatsApp, use "Export chat" → "Without media" to get a .txt.

Save it as `data/mine.txt`. Training happens on your laptop, so nothing is uploaded.

**5. Nothing to do for the assistant.** Station 11's GPT-2 assistant is
already made: it is in the repo, fine-tuned for 500 steps. Fine-tuning your own
copy on the plane is optional; 100 steps take about 10 minutes.

**6. Battery and comfort.**

- Charge to 100%. Many long-haul seats have a power socket or USB port, and training runs best plugged in.
- To make training gentler (slower, cooler, longer battery), limit it to two cores:
  - macOS or Linux: `OMP_NUM_THREADS=2 python train.py`
  - Windows: run `set OMP_NUM_THREADS=2` (or `$env:OMP_NUM_THREADS=2` in PowerShell) first.
- **Ctrl+C** stops training at any time and saves the model. Add `--resume` to carry on later.
- Make the terminal wide (about 100 columns). The pictures are drawn with characters.
- Use a modern terminal: macOS Terminal, iTerm2 or Windows Terminal.

---

## A plan for the 10 hours

Do the stations in any order, and skip whatever bores you. Here is one way to spend the flight:

| time | stations | battery |
|---|---|---|
| after takeoff | [1 Talk to it](#1--talk-to-it), then [2 Beat it at its own game](#2--beat-it-at-its-own-game) | 🔋 |
| 0:45 | [3 X-ray it](#3--x-ray-it) | 🔋 |
| 1:15 | [4 Train your own](#4--train-your-own), started while the meal is served | 🔋🔋🔋 15 min |
| 2:00 | [5 Break it on purpose](#5--break-it-on-purpose) | 🔋🔋 |
| 3:00 | sleep, a film | |
| 6:30 | [6 Train it on your own text](#6--train-it-on-your-own-text) | 🔋🔋🔋 |
| 7:30 | [7 Tokens](#7--see-what-the-model-actually-reads), [8 Modern model](#8--the-modern-model), [9 KV cache](#9--the-kv-cache-race) | 🔋 |
| 8:15 | [10 GPT-2](#10--gpt-2-offline), then [11 Make it an assistant](#11--make-gpt-2-an-assistant) | 🔋🔋🔋 |
| 9:15 | [12 Mixture of experts](#12--mixture-of-experts), [13 Pages](#13--the-interactive-pages) | 🔋 |
| 9:30 | [14 A modern assistant](#14--a-modern-assistant), [15 Your own chatbot](#15--your-own-chatbot), then [bingo](#flight-bingo) | 🔋🔋 |

**Only an hour awake?** Do stations 2, 4 and 5. **Just want to talk to an AI?** Station 15 (or 14, in the terminal).

---

## The stations

### 1 · Talk to it

⏱ 15 min · 🔋

```bash
python chat.py
```

You type as ROMEO, and the model replies as someone else in the play. It
learned spelling, names in capitals and the shape of a play from 1 MB of
text. Nobody gave it a rule.

Then turn the dials. Type these inside the chat:

```
/temp 0.1         always the likeliest character: safe, and it repeats itself
/temp 2           wild: letter soup
/topk 3           only ever pick from its 3 favourite characters
/mode continue    type the start of any text; it carries on
/help             everything else
```

![Temperature: how sure the model is, and what sampling does with it](images/temperature.png)

**What's going on:** it isn't really chatting. It only ever continues text.
Your message is laid out like a line in a play, and the model writes what
comes next. Claude's chat works the same way underneath
([the guide](GUIDE.md), chapter 1).

### 2 · Beat it at its own game

⏱ 20 min · 🔋

```bash
python play.py
```

It shows you Shakespeare that the model never trained on and stops mid-text.
You guess the next character, with up to 5 tries. The model "guesses" in the
order of its probabilities. Fewer guesses wins.

![You against the model](images/terminal_play.png)

Keys:

- **Enter** alone guesses a line break.
- **A space, then Enter** guesses a space.
- **?** gives up the round.

After an empty line comes a speaker's name in CAPITALS: that one is hard for
both of you.

**What you're feeling:** this game is the model's whole training task. Its
loss (1.63) is its average surprise at the right answer. Claude Shannon played
this game with people in 1951. He found that people get English down to about
1 bit per letter, a loss of about 0.7. That beats this small model, and the
big models get closer to it.

More rounds:

```bash
python play.py --rounds 20 --ckpt checkpoints/shakespeare-modern.pt   # a stronger opponent (lesson 3)
python play.py --context 15         # only 15 characters of context, for both of you
python play.py --seed 7             # the same rounds every time: compete with a friend
```

### 3 · X-ray it

⏱ 20 min · 🔋

```bash
python peek.py "ROMEO: But soft, what light"
python peek.py "To be, or not to be" --layer 2 --head 3     # one head's full attention map
python peek.py "First Citizen:" --steps 12                  # watch it write, one choice at a time
python peek.py "KING" --temperature 1.5
```

![peek.py: the tokens, the attention, the odds](images/terminal_peek.png)

The model has 4 layers of 4 attention heads, so 16 heads in all. Each head
learned on its own what to look back at.

**Hunt:** find a head that always looks at the previous character, one that
looks at the last space, and one that looks at the line break before a
speech. The answers are in this picture of all 16 heads:

![All 16 heads](images/attention_heads.png)

### 4 · Train your own

⏱ 15 min · 🔋🔋🔋

```bash
python train.py --out checkpoints/mine.pt
```

The pre-flight check told you how long this takes on your laptop: about
13 minutes on 4 cores.

The loss starts at 4.17, random guessing among 65 characters, and falls to
about 1.6. Every 500 steps it prints a sample of its writing. Watch the
samples go from gibberish, to word shapes, to names and line breaks:

![Loss curve](images/loss_curve.png)

Then chat with your model, or play against it:

```bash
python chat.py --ckpt checkpoints/mine.pt
python play.py --ckpt checkpoints/mine.pt
```

Never trained a model before? [TRAINING.md](TRAINING.md) walks through this
one line at a time, including what every number on the screen means.

In a hurry? `python train.py --preset tiny --out checkpoints/tiny.pt` takes
about 30 seconds, with 0.1M parameters, and reaches a loss of about 2.1.

### 5 · Break it on purpose

⏱ 30–60 min · 🔋🔋

The best way to learn what each setting does is to push it too far. Most rows
below use the tiny preset, about 30 seconds a run, so you can try a lot.
**Guess what will happen before each run.**

The starting point:

```bash
python train.py --preset tiny --out checkpoints/b-base.pt
```

This scores 2.10 on text it hasn't seen (`val`). Lower is better, and random
guessing is 4.17.

For every row, add `--preset tiny --out checkpoints/b-NAME.pt` with a name of
your choice. Then see what it writes with
`python chat.py --ckpt checkpoints/b-NAME.pt --prompt "ROMEO:" -n 150`.

| break it | add | what we got (val) | what it wrote after "ROMEO:" |
|---|---|---|---|
| nothing (the starting point) | | 2.10 | `He but not nof liut is to whour the, sheave wherer andy light` |
| learning rate × 25 | `--lr 0.05` | **2.00**: *better!* | `He but not not like it to with must, sheave where and will hun the far.` |
| learning rate × 250 | `--lr 0.5` | stuck at 3.36 | `ohnt:tflnrtlnefilmutrit toNI,CdSmt  ,onedamopw trhu an yiliintnmel` |
| learning rate × 1500 | `--lr 3` | **72**, then 41 (we stopped it) | `nnnnnnnnnnnlnnnllllnnnllnllllnnnnnllnlnlnnlnllllll` |
| amnesia | `--block-size 4` | 2.39 | `Shes sast to ther you foren wou demt herir` |
| a tiny brain (2,440 parameters) | `--n-embd 8 --n-head 1 --n-layer 1` | 2.57 | `The le me th anous t wery y ICEN:` |

What each row shows:

- **Learning rate.** The learning rate is how big a step each weight takes on each training step.
  - At 0.05, 25 times the usual 0.002, it learned *faster*. Small models put up with a lot.
  - At 0.5, it only learned which letters are common: "like choosing among 29 characters".
  - At 3, every step overshoots, and training prints
    `like choosing among 2e+31 chars (worse than random guessing!)`.
  - Big models are much touchier. Their learning rates are around 0.0003 or smaller, and they still sometimes blow up.
- **Amnesia.** With `--block-size 4`, the model only ever sees the last 4
  characters. It still spells short words but loses track of anything longer.
  The block size is the "context window" that big models measure in hundreds
  of thousands of tokens.
- **A tiny brain.** Width 8 instead of 64 leaves 2,440 parameters. It still
  learns a little: spaces, short words, and capitals at the start of a line.

Two more, on text you make yourself.

**Teach it one sentence:**

```bash
python -c "open('data/cat.txt','w').write('the cat sat on the mat. ' * 2000)"
python train.py --data data/cat.txt --preset tiny --out checkpoints/b-cat.pt
python chat.py --ckpt checkpoints/b-cat.pt --mode continue
```

Its val loss is 0.016, a perfect score. Type "the dog" and it writes
`n the mat. the cat sat on the mat. the cat sat on the mat.` It skips the "d"
and the "g", which it has never seen. It knows one sentence, so every road
leads back to it.

**Make it memorise instead of learn (overfitting):**

```bash
python -c "open('data/small.txt','w').write(open('data/shakespeare.txt').read()[:15000])"
python train.py --data data/small.txt --dropout 0 --max-iters 1500 --eval-interval 250 --out checkpoints/b-small.pt
```

This uses the default model on 15,000 characters, a few pages. The run
takes about 4 minutes.
Watch `train` and `val` split apart:

```
  step     0/1500 │ train 4.058 │ val 4.061
  step   250/1500 │ train 2.033 │ val 2.408
  step   500/1500 │ train 1.033 │ val 2.742
  step   750/1500 │ train 0.286 │ val 3.926
  step  1000/1500 │ train 0.161 │ val 4.519   (worse than random guessing!)
  step  1500/1500 │ train 0.098 │ val 4.975   (worse than random guessing!)
```

It ends up reciting its pages word for word:

```bash
python chat.py --ckpt checkpoints/b-small.pt --mode continue --prompt "First" -n 200
```

```
First Citizen:
Care for us! True, indeed! They ne'er cared for us
yet: suffer us to famish, and their store-houses
crammed with grain; make edicts for usury, to
support usurers; repeal daily any wholesome
```

On text it hasn't seen, though, it does *worse than random guessing*. A
loss of 4.98 is "like choosing among 145 characters", and there are only 58.
It is confidently wrong. This is why every training run keeps some text
back for `val`.

The fix is more data, a smaller model, dropout, or stopping early: stop
when `val` turns back up, not when `train` stops falling.

### 6 · Train it on your own text

⏱ 30–60 min · 🔋🔋🔋

Forgot to bring text? Nine ready-made files are already in `data/`: H. G. Wells,
Frankenstein, Jules Verne, Jekyll and Hyde, 100,000 addition sums written four
ways, and this repo's own Python code. [data/README.md](../data/README.md) has
the command for each one and what it wrote when we trained it. A model already
trained on each one is in [`trained/`](../trained/README.md), so you can compare
yours with ours, or skip the wait:

```bash
python chat.py --ckpt trained/wells.pt --mode continue
python scripts/addition_quiz.py --ckpt trained/addition_padded-modern.pt
```

The best one for a flight: teach it to add. Written the normal way, the model
can't even do 7+5. Written with zeros in front (`007+005=0012`), it gets every
sum right, carries and all.

```bash
python train.py --data data/addition_padded.txt --arch modern --out checkpoints/addition_padded.pt
python scripts/addition_quiz.py --ckpt checkpoints/addition_padded.pt
```

```bash
python train.py --data data/mine.txt --out checkpoints/mine-text.pt
python chat.py --ckpt checkpoints/mine-text.pt --mode continue
python play.py --ckpt checkpoints/mine-text.pt --data data/mine.txt   # the guessing game, on your text
```

The code doesn't change; only the data does. Train it on a group chat and it
learns everyone's names, and how each person types. Train it on a recipe book
and it invents recipes.

**Watch `val`.** If it turns back up while `train` keeps falling, the model is
memorising, as in station 5's last experiment. Press Ctrl+C (it saves), or run
again with a smaller `--max-iters`. With under 1 MB of text, try
`--max-iters 1500`.

### 7 · See what the model actually reads

⏱ 15 min · 🔋

```bash
python tokenizer_lab.py "To be, or not to be"
python tokenizer_lab.py "你好 🙂 naïve"
python tokenizer_lab.py --explain " gentleman"      # watch the merges, one step at a time
python tokenizer_lab.py --learn                     # watch the tokenizer learn from Shakespeare
python chat.py --ckpt checkpoints/shakespeare-bpe.pt
```

![Tokens](images/terminal_tokenizer.png)

Big models read *tokens*, chunks of a word, not letters. That is why they are
bad at counting the r's in "strawberry".

**Try:** your name, a word in your own language, an emoji, a long German word.
Which is the most tokens for the fewest letters? ([Lesson 2](lessons/02-tokenizer.md))

### 8 · The modern model

⏱ 15 min · 🔋 (training one: 15 min, 🔋🔋🔋)

```bash
python chat.py --ckpt checkpoints/shakespeare-modern.pt
python play.py --ckpt checkpoints/shakespeare-modern.pt
python train.py --arch modern --out checkpoints/my-modern.pt     # train one yourself
```

This model is the same size, with the Llama and DeepSeek block: RoPE, RMSNorm
and SwiGLU. It reaches a loss of 1.51 against the original's 1.63, so it
should beat you more often in station 2.
([Lesson 3](lessons/03-modern-block.md))

### 9 · The KV cache race

⏱ 10 min · 🔋

```bash
python kv_cache_race.py
python kv_cache_race.py -n 1000 --window 1024
```

![KV cache race](images/terminal_kv_race.png)

The same text is generated twice, with and without a memory of the work
already done. Every chatbot uses this trick to write long answers quickly.
([Lesson 4](lessons/04-kv-cache.md))

### 10 · GPT-2, offline

⏱ 30 min · 🔋🔋 · needs the pre-flight download

```bash
python gpt2_lab.py lens "The Eiffel Tower is in the city of"    # watch the answer form, layer by layer
python gpt2_lab.py facts                                        # what did 40 GB of web text teach it?
python gpt2_lab.py sample                                       # greedy vs temperature vs top-k vs top-p
python chat.py --ckpt checkpoints/gpt2.pt                       # it continues whatever you start
```

![GPT-2's logit lens](images/terminal_gpt2_lens.png)

This is OpenAI's 124-million-parameter model from 2019, running in the same
code as the Shakespeare model: it is just bigger.

**Try:**

- Find the layer where "Paris" first shows up.
- Find a fact it gets wrong.
- Start a news article, a recipe or a love letter, and see how it continues.

([Lesson 6](lessons/06-gpt2.md))

### 11 · Make GPT-2 an assistant

⏱ 1 hour · 🔋🔋🔋 · talking needs nothing; fine-tuning needs the pre-flight download

GPT-2 only continues text: ask it a question and it writes more questions.
A fine-tuned copy that answers is already in the repo. Ask it something:

```bash
python chat.py --ckpt checkpoints/gpt2-chat.pt
```

Then teach GPT-2 to answer yourself. This part starts from the original GPT-2,
so it needs the pre-flight download, and it saves to a new name so the
ready-made one stays:

```bash
python sft.py --show 1           # what one training example looks like, and which tokens are graded
python sft.py --steps 100 --out checkpoints/my-chat.pt    # about 10 minutes on 4 cores
python sft.py --compare --out checkpoints/my-chat.pt      # the same questions, before and after
python chat.py --ckpt checkpoints/my-chat.pt
```

![Before and after fine-tuning](images/terminal_sft_compare.png)

After 50 steps it already answers and stops, because it learned the
*format*. It didn't learn many new facts, though: it still says granite is an
animal.

**Challenge:** find a question it answers confidently and wrongly. That is a
hallucination, in a model small enough to see why: the answer *sounds* like
an answer. ([Lesson 7](lessons/07-sft.md))

### 12 · Mixture of experts

⏱ 20 min · 🔋

```bash
python moe_lab.py                                   # each token coloured by the expert it went to
python moe_lab.py --layer 1                         # which tokens each expert of block 1 takes
python moe_lab.py --layer 4 --char e                # where the letter e goes, and why
python moe_lab.py "your own sentence here"
```

![Experts](images/terminal_moe.png)

Each block has 8 small networks, the experts, and a router that sends each
token to 2 of them. That is how DeepSeek and Kimi have 600B+ parameters but
use only a few percent for each token.

In the first block the experts sort mostly by letter. By the last block they
sort by context: one expert takes nearly every space, and another takes line
breaks and capitals. ([Lesson 8](lessons/08-moe.md))

### 13 · The interactive pages

⏱ any time · 🔋

Double-click `docs/explainer/index.html`, and it opens in your browser with
the model running inside the page, offline. The others:

- `tokenizer.html`
- `modern.html`
- `kvcache.html`
- `scaling.html`, where you can work out how many years GPT-3 would take on your laptop
- `sft.html`
- `moe.html`

Offline the fonts look plainer, but everything else works.

To read [the guide](GUIDE.md) and [the lessons](lessons/) with their
pictures, open the folder in VS Code and press Cmd+Shift+V (or Ctrl+Shift+V)
on a `.md` file.

### 14 · A modern assistant

⏱ as long as you like · 🔋🔋 while it writes · needs the pre-flight download

Every station so far used a model small enough to train on a laptop. This one
was trained by Alibaba on 18 trillion tokens: Qwen2.5-Instruct, 494 million
numbers, released in 2024. It runs in this repo's own model code, the same
`GPT` class you trained in station 4, with no internet:

```bash
python chat.py --ckpt checkpoints/qwen-chat.pt
python chat.py --ckpt checkpoints/qwen-chat.pt --half    # half the memory; often faster
```

![A conversation with Qwen, offline](images/terminal_qwen_chat.png)

Ask it anything: explain something, write Python, translate, plan your first
day after landing. It remembers the conversation until you type `/reset`.
`/system Always answer in French.` gives it standing instructions.

It writes about 12-23 tokens a second on a 4-core laptop CPU, so a long answer takes
half a minute. `/len 150` keeps answers shorter.

**It is not always right.** It once worked out 17 × 23 as 357 (it's 391). It
translated "Where is the train station?" as "Is the station sheltered?", and
sometimes slips a Chinese word into an English answer. It knows nothing after
2024, and it can't browse or open your files. Check anything that matters.

**Smarter, if you downloaded it before the flight:** the 1.5B model (3 GB,
`python scripts/download_qwen.py --size 1.5b && python scripts/convert_qwen.py --size 1.5b`)
gets the arithmetic and the French right, at about half the speed:

```bash
python chat.py --ckpt checkpoints/qwen-chat-1.5b.pt --half
```

**Challenge:** ask GPT-2 chat (station 11) and Qwen the same five questions.
Same kind of model, same code; the difference is what they read.
([Lesson 9](lessons/09-modern-chat.md))

### 15 · Your own chatbot

⏱ 30 minutes · 🔋 to chat, 🔋🔋🔋 for the 10-15 minutes it learns · needs the pre-flight download

The same Qwen as station 14, in a chat window like the big chat apps, still
with no internet:

```bash
python chat_app.py
```

Your browser opens on `http://127.0.0.1:8765/`: an address that means "this
laptop", which nothing outside the laptop can reach. Type, press Enter, and the
answer streams in. The menu at the top switches model (GPT-2 chat, Shakespeare,
the books, the stories); Ctrl+C in the terminal closes it.

![The chat window, offline](images/app_answer.png)

- **🔍** under an answer colours each token by how sure the model was. Point
  at one to see what else it nearly wrote.
- **👍** marks a good answer, **✏️** lets you write the answer you wanted.
  Both become training data.

Then teach it. Every chat is saved in `my_chats/` (only on your laptop: it's
never uploaded):

```bash
python teach.py --show      # what it would learn from your 👍 and ✏️
python teach.py             # learn them (10-15 minutes), then before-and-after answers
python chat_app.py --ckpt checkpoints/qwen-mine.pt
```

No chats yet? `python teach.py --qa data/teach_example.txt --no-chats` teaches
it a new name, Pip, and facts about this course. Afterwards, ask it "What
should I call you?", which isn't in the file. Or write your own file of `Q:`
and `A:` lines.

**It won't learn everything perfectly**: 17 examples is very few, and some
answers come out half right. [Lesson 10](lessons/10-your-chatbot.md) shows
five ways we tried it and what went wrong each time.

**Also new: a story writer**, trained in the cloud for hours on 400 MB of
children's stories. Choose it in the chat window's menu, or:

```bash
python chat.py --ckpt trained/stories.pt --prompt "Once upon a time, a little dragon"
```

---

## Flight bingo

- [ ] Beat the model over 10 rounds of `play.py`
- [ ] Beat the *modern* model over 10 rounds
- [ ] Find the temperature where it stops making real words
- [ ] Get it to invent a character name that isn't in Shakespeare
- [ ] Find the head that looks at the previous character
- [ ] Make training print "worse than random guessing!"
- [ ] Train a model that only knows one sentence
- [ ] Train on your own text and get something that sounds like you (or your friends)
- [ ] Teach a model to add: 20 of 20 on `scripts/addition_quiz.py`
- [ ] Find a word that's 1 token and a word that's 5 or more
- [ ] Find the layer where GPT-2 first thinks of "Paris"
- [ ] Get the fine-tuned GPT-2 to be confidently wrong
- [ ] Find the expert in block 4 that takes the spaces
- [ ] Catch Qwen getting a sum wrong, then the 1.5B model getting it right
- [ ] Get Qwen to answer only in French (or any language you speak)
- [ ] Find a token Qwen was less than 10% sure of (🔍 in the chat window)
- [ ] Teach Qwen a fact, then get it right with a question worded differently
- [ ] Get the story model to write a whole story with a beginning, a problem and an end
- [ ] Explain "a loss of 1.63" to the person in the next seat

---

## If something goes wrong

| problem | fix |
|---|---|
| `No module named 'torch'` | The environment isn't switched on: `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) |
| `python: command not found` | Try `python3` (macOS) or `py` (Windows) |
| Boxes or `?` instead of bars | Use a modern terminal (Windows Terminal, iTerm2); `NO_COLOR=1` turns colours off |
| Training is too slow, or the laptop is hot | `--preset tiny`, or `OMP_NUM_THREADS=2` (see [battery](#before-you-board-with-internet-about-25-minutes)) |
| `No model at checkpoints/gpt2.pt` | GPT-2 wasn't downloaded before the flight. Station 10 and fine-tuning in station 11 need it; everything else works, including `chat.py --ckpt checkpoints/gpt2-chat.pt` |
| `sft.py` is killed, or out of memory | `python sft.py --batch-size 4` |
| `No model at checkpoints/qwen-chat.pt` | Qwen wasn't downloaded before the flight (`--no-qwen`, or no disk space). Stations 14 and 15 need it; everything else works, including the chat window with the other models |
| Qwen is slow, or the laptop runs out of memory | Add `--half`, close other apps, and use `/len 150` for shorter answers |
| `Port 8765 is busy` | The chat window is already open in another terminal: use that one, or `python chat_app.py --port 8766` |
| The browser didn't open | Open `http://127.0.0.1:8765/` yourself; it works with no internet |
| `teach.py` is killed, or out of memory | Close other apps, add `--half`, or `--batch-size 2` |
| Training was stopped halfway | Run the same command with `--resume` to carry on |
| Not sure what still works | `python scripts/preflight.py --check` (offline, about 2 minutes) |
