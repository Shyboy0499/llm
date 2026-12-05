# How to train your own AI model: step by step, for total beginners

Every command here runs offline, in the `llm` folder on your laptop. (This is
the same guide as the online doc, kept here so you can read it on a plane.)

- [What training is](#what-training-is)
- [Before you start: open the terminal in the right folder](#before-you-start-open-the-terminal-in-the-right-folder)
- [Your first training run](#your-first-training-run)
- [Reading the screen](#reading-the-screen)
- [Stop, resume, and use your model](#stop-resume-and-use-your-model)
- [Train it on your own text](#train-it-on-your-own-text)
- [Turning the knobs](#turning-the-knobs)
- [What train.py does, line by line](#what-trainpy-does-line-by-line)
- [When something goes wrong](#when-something-goes-wrong)

---

## What training is

Training means: show the model some text, let it guess the next character,
then nudge its numbers so the right answer becomes a bit more likely. Repeat
3,000 times, and it goes from gibberish to something that looks like
Shakespeare.

The model is a pile of numbers: 826,368 of them in the default model. They're
called *parameters* or *weights*. At the start they are random, so its guesses
are random too.

One round of guess, check and nudge is called a *step*:

```
  1. grab text ────────► 2. guess ────────► 3. check
  32 snippets,           odds for all 65     loss = how surprised it was
  128 characters each    characters          by the real next character
        ▲                                            │
        │ repeat,                                    ▼
        │ 3,000 times                        4. work out the nudges
        │                                    which way to move each
  5. nudge: the learning ◄────────────────── of the 826,368 numbers
  move every number a little;
  the learning rate says how far
```

Steps 1 to 4 only work out what should change. Step 5 is the only one that
changes the model. The loop never changes, whatever the model's size: Claude
was trained with the same loop, just with far more numbers and far more text.

## Before you start: open the terminal in the right folder

The terminal is a window where you type a command and press Enter, and the
computer runs it. Every step below is one line to type.

**Rules for every command in this guide**

- Type it exactly: spaces and dashes count. `--preset` has two dashes.
- Press Enter after each line.
- Skip anything after a `#`. That part is a note for you, not part of the command.
- While something runs, the cursor has no prompt in front of it. Wait, or press Ctrl+C to stop it.
- The Up arrow key brings back the last command, so you can change it and run it again.

**On a Mac**

1. Press Cmd+Space, type `Terminal` and press Enter. A window with a blinking cursor opens.
2. Type `cd` and a space. Don't press Enter yet.
3. Drag the `llm` folder from Finder onto the Terminal window. Its path appears after `cd`. Now press Enter.
4. Switch on the Python environment: `source .venv/bin/activate`
5. Check that `(.venv)` now shows at the start of the line. You have to do steps 4 and 5 every time you open a new Terminal window.
6. Test it: `python train.py --help`. A list of settings scrolls past. If you see it, you're ready.

**On Windows**

1. Press the Windows key, type `Terminal` and press Enter. On older Windows, type `PowerShell` instead.
2. Type `cd` and a space. Don't press Enter yet.
3. Drag the `llm` folder from File Explorer onto the window, then press Enter.
4. Switch on the Python environment: `.venv\Scripts\activate`
5. Check that `(.venv)` now shows at the start of the line. Repeat steps 4 and 5 in every new window.
6. Test it: `python train.py --help`. If a list of settings appears, you're ready.

Not set up yet? That needs internet once. The "Before you board" part of
[FLIGHT.md](FLIGHT.md) walks through it in three commands. In short:
`git clone https://github.com/Shyboy0499/llm.git`, make the environment, then
`pip install -r requirements.txt`.

## Your first training run

Start with the tiny model. It trains in about 30 seconds, so you see the whole
thing once before the long run.

**Step 1. Train the tiny model.** Type:

```
python train.py --preset tiny --out checkpoints/tiny.pt
```

| part | what it means |
| --- | --- |
| `python` | run a Python program |
| `train.py` | the program: the training script in the `llm` folder |
| `--preset tiny` | use the small settings: 112,512 numbers, 1,000 steps |
| `--out checkpoints/tiny.pt` | where to save the trained model. Any name ending in `.pt` works |

**Step 2. Watch it.** Text appears every few seconds. After about 30 seconds the
last lines look like this. Your numbers will be a little different:

```
  step  1000/1000 │ train 2.034 │ val 2.098 │ █████████████▏  like choosing among   8.2 chars │    27s
    sample at step 1000:
      My lick of eng prast;
      Whoos ave is a here heere searine of you groioncens;
      And feves to the mand low, is ith but the thy ming,
  validation loss  █▂▁▁▁  4.19 -> 2.10
  saved to checkpoints/tiny.pt  (27s)
```

It's not English yet, but it has lines, capitals and word-shaped chunks. Half
a minute ago it was random letters. The next section explains every number.

**Step 3. Talk to it.**

```
python chat.py --ckpt checkpoints/tiny.pt
```

`--ckpt` means "which saved model to load". Type a line and press Enter, and it
writes back. Type `/quit` to leave.

**Step 4. The real run.** Same command, without `--preset tiny`:

```
python train.py --out checkpoints/mine.pt
```

This is the default model: 826,368 numbers and 3,000 steps. It takes about 13
minutes on a 4-core laptop; `python scripts/preflight.py` tells you the time for
yours. It finishes around a loss of 1.6, and its samples look like this:

```
      As is all dead's daughter subjects from my earth.
      Greats with your widows, and gone draw them,
      But it his since, since nature have the intent
```

**Always give `--out`.** Without it, training saves to
`checkpoints/shakespeare.pt` and replaces the model that came with the repo. If
that happens and you got the code with git, `git checkout checkpoints/shakespeare.pt`
brings the original back.

## Reading the screen

The number to watch is `val`: the model's loss on text it never trained on.
Lower is better. It starts at 4.17 and the default model gets it to about 1.63.

![The included model's loss over 3,000 steps](images/loss_curve.png)

The first 500 steps do most of the work; after that each step helps a little
less. The small gap between the lines is normal: a model always knows its own
training text a bit better than new text.

**The top block** describes the run before it starts:

```
  data      data/shakespeare.txt  (1,003,855 train / 111,539 validation characters)
  vocab     65 characters: ⏎␣!$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
  model     2 layers x 2 heads, width 64, context 64 -> 112,512 parameters
  block     layernorm, gelu MLP, learned positions
  training  steps 0->1000, batch 32, peak lr 0.002, device cpu
```

| line | what it means |
| --- | --- |
| `data` | The text it learns from. 90% is for training; the last 10% (*validation*) is hidden from it and only used to test it |
| `vocab` | Every different character in the text: 65 of them. ⏎ is a line break and ␣ a space |
| `model` | Its size. *Layers*: how many blocks are stacked. *Heads*: how many things each layer can look back at at once. *Width*: how many numbers describe each character inside it. *Context*: how many characters back it can see |
| `block` | Design choices inside each layer. These are GPT-2's; `--arch modern` switches to Llama's |
| `training` | 1,000 steps; 32 snippets of text per step (*batch*); how big each nudge is (*lr*, the learning rate); and the chip doing the work (*device*) |

**Each progress line** is a check-up, every 250 steps:

```
  step   250/1000 │ train 2.389 │ val 2.401 │ ███████████▏  like choosing among  11.0 chars │     7s
```

| part | what it means |
| --- | --- |
| `step 250/1000` | 250 of the 1,000 rounds of guess, check and nudge are done |
| `train 2.389` | Its loss on the training text: how surprised it is by text it learns from |
| `val 2.401` | Its loss on the hidden 10%. This is the honest score |
| the bar | Rough progress, from random guessing (empty) to very good (full) |
| `like choosing among 11.0 chars` | The loss as a picture: it is as unsure as if it picked between 11 equally likely characters. A random guess picks among all 65 |
| `7s` | Seconds since training started |

Every 500 steps it also prints a **sample**: a few lines of its own writing, so
you can see what the numbers mean.

**What a loss number looks like in practice:**

| loss | like choosing among | what its writing looks like |
| --- | --- | --- |
| 4.17 | 65 characters | random letters: where every model starts |
| 2.4 | 11 | word-shaped chunks and line breaks |
| 2.1 | 8 | syllables, capitals and speaker names: the tiny model's best |
| 1.63 | 5 | real words and the shape of a play: the default model |
| 0.7 | 2 | Shannon's 1951 estimate for a person reading English |

**The last lines** sum up the run. `4.19 -> 2.10` is where `val` started and
ended. `saved to` says where the model is. `GFLOP/s` is how many billion
calculations a second your laptop managed.

**The one rule.** If `train` and `val` fall together, it is learning. If `val`
turns back up while `train` keeps falling, it is memorising its training text
instead of learning: stop it with Ctrl+C. [Train it on your own
text](#train-it-on-your-own-text) shows what that looks like.

## Stop, resume, and use your model

You can stop training at any moment without losing it. The model is saved at
every check-up (every 250 steps) and again when you stop.

**Stop:** press Ctrl+C. It prints `stopped at step 1234, saving...` and saves.

**Carry on later:** run the same command again and add `--resume`:

```
python train.py --out checkpoints/mine.pt --resume
```

It picks up at the step where it stopped. If the run had already finished,
`--resume` trains it 3,000 steps more. That is how you train a model for longer.

**Use it.** Each of these loads your model with `--ckpt`:

| command | what it does |
| --- | --- |
| `python chat.py --ckpt checkpoints/mine.pt` | talk to it (type `/quit` to leave) |
| `python chat.py --ckpt checkpoints/mine.pt --mode continue` | type the start of any text; it carries on |
| `python play.py --ckpt checkpoints/mine.pt` | play the guessing game against it |
| `python peek.py "ROMEO:" --ckpt checkpoints/mine.pt` | look inside it: tokens, attention, odds |

Training makes two files. `mine.pt` is the model itself, about 10 MB, with what
it needs to resume. `mine.json` is its history: every loss and every sample. It
is plain text, so any text editor opens it.

## Train it on your own text

The code stays the same; only the text changes. Give it a group chat and it
learns everyone's names and how each person types. Give it recipes and it
invents recipes. Nothing leaves your laptop.

**Step 1. Get some text.** It must be plain text. 1 MB or more is best; that is
about a million characters, or one long novel. Ideas:

- A book from Project Gutenberg: open the book's page and choose "Plain Text UTF-8".
- A WhatsApp chat: open the chat, choose "Export chat", then "Without media". Send the `.txt` to your laptop (on some phones it arrives inside a `.zip`: double-click to unzip it).
- Song lyrics, your notes, anything you can copy and paste.

**Step 2. Save it as `data/mine.txt`** inside the `llm` folder.

- *Mac:* open TextEdit and paste the text. Choose Format → Make Plain Text. Choose File → Save, name it `mine.txt`, pick the `llm/data` folder, and set the encoding to Unicode (UTF-8).
- *Windows:* open Notepad and paste. Choose File → Save As, name it `mine.txt`, pick the `llm\data` folder, and set Encoding to UTF-8.

**Step 3. Check the file.** This prints how many characters it has:

```
python -c "print(len(open('data/mine.txt', encoding='utf-8').read()))"
```

A number means the file is fine. An error means the file isn't plain UTF-8 text
or isn't in the `data` folder; see the last section.

**Step 4. Train.**

```
python train.py --data data/mine.txt --out checkpoints/mine-text.pt
```

`--data` tells it which text to learn from. Everything else works as before.

**Step 5. Watch `val`.** With less text, the model can learn it by heart instead
of learning how it works. Here is a real run on just 15,000 characters of
Shakespeare, a few pages:

```
python -c "open('data/small.txt','w').write(open('data/shakespeare.txt').read()[:15000])"
python train.py --data data/small.txt --dropout 0 --max-iters 1500 --out checkpoints/small.pt
```

```
  step     0/1500 │ train 4.058 │ val 4.061
  step   250/1500 │ train 2.033 │ val 2.408     ← val is lowest here: stop here
  step   500/1500 │ train 1.033 │ val 2.742
  step   750/1500 │ train 0.286 │ val 3.926
  step  1000/1500 │ train 0.161 │ val 4.519     (worse than random guessing!)
  step  1250/1500 │ train 0.115 │ val 4.841     (worse than random guessing!)
  step  1500/1500 │ train 0.098 │ val 4.975     (worse than random guessing!)
```

After step 250, `train` keeps falling but `val` climbs past random guessing
(4.06 for this text's 58 characters). By the end the model recites its pages
word for word:

```
First Citizen:
Care for us! True, indeed! They ne'er cared for us
yet: suffer us to famish, and their store-houses
```

It learned those pages, not how to write. When your own run shows `val` turning
up, press Ctrl+C, or run it again with fewer steps (`--max-iters 1000`).

**Step 6. Use it.** Use the `continue` mode: `chat` mode lays your message out
like a line in a play, which only suits Shakespeare.

```
python chat.py --ckpt checkpoints/mine-text.pt --mode continue
```

Type the start of something the way your text looks. For a chat export, that
might be a date and a name, and it writes the message.

## Turning the knobs

Every setting is a `--name value` added to the train command. You can combine as
many as you like:

```
python train.py --preset tiny --lr 0.05 --out checkpoints/fast.pt
```

The last column shows what happened when each setting was pushed, on the tiny
preset (normal score: `val` 2.10 in 27 seconds).

| setting | what it controls | default | what we saw when we changed it |
| --- | --- | --- | --- |
| `--lr` | learning rate: how big each nudge is | 0.001 (tiny: 0.002) | 0.05 learned *faster* (2.00). 0.5 got stuck at 3.36. 3 blew up to 72, worse than random guessing |
| `--max-iters` | how many steps to train | 3,000 (tiny: 1,000) | more steps, lower loss, until `val` turns up (see your own text, step 5) |
| `--block-size` | context: how many characters back it can see | 128 (tiny: 64) | 4 gave amnesia: 2.39, and it lost track of anything longer than a short word |
| `--n-embd` | width: numbers per character inside the model | 128 (tiny: 64) | 8, with 1 layer and 1 head, left 2,440 numbers: 2.57 |
| `--n-layer` | how many blocks are stacked | 4 (tiny: 2) | more layers, smarter but slower |
| `--n-head` | attention heads per layer; must divide `--n-embd` | 4 (tiny: 2) | |
| `--batch-size` | snippets of text per step | 32 | bigger is steadier but slower per step |
| `--dropout` | randomly switches off 10% of the model during training so it can't lean on memorising | 0.1 | 0 let it memorise 15,000 characters (your own text, step 5) |
| `--preset` | a ready-made set of the above | `small` | `tiny` (112,512 numbers, 30 s) · `small` (826,368, 13 min) · `medium` (10.8 million: needs a graphics card) |
| `--arch modern` | Llama's design instead of GPT-2's | `gpt2` | the same size reached 1.51 instead of 1.63 |
| `--data` | the text it learns from | Shakespeare | anything (your own text) |
| `--seed` | the dice: the same seed gives the same run | 1337 | |

To see every setting with a one-line explanation, run `python train.py --help`.
[FLIGHT.md](FLIGHT.md), station 5, shows what each broken model wrote.

## What train.py does, line by line

The whole of training is eight lines, repeated 3,000 times. This is them,
trimmed down from `train.py`, where they sit under the comment
`the actual learning: five lines`:

```python
for step in range(3000):                                        # 1
    lr = learning_rate(step)                                    # 2
    optimizer.zero_grad()                                       # 3
    x, y = get_batch(train_data, block_size=128, batch_size=32) # 4
    logits, loss, _ = model(x, y)                               # 5
    loss.backward()                                             # 6
    clip_grad_norm_(model.parameters(), 1.0)                    # 7
    optimizer.step()                                            # 8
```

1. **`for step in range(3000):`** Repeat everything below 3,000 times. Each pass is one *step*.
2. **`lr = learning_rate(step)`** Decide how big this step's nudges are. It ramps up over the first 100 steps, then slides down to a tenth of its peak by the end: big moves early, fine adjustments late.
3. **`optimizer.zero_grad()`** Wipe out the last step's nudge directions. Each step works them out fresh.
4. **`x, y = get_batch(...)`** Grab 32 random snippets of 128 characters each: that's `x`. `y` is the same snippets moved one character along: the answer sheet. For each character in `x`, `y` holds the character that really comes next.
5. **`logits, loss, _ = model(x, y)`** The model reads `x` and gives each of the 65 characters a score at every position (*logits*), which turn into probabilities. Then it checks itself against `y`. The *loss* is the average of −ln(the probability it gave the right answer): near 0 when it was sure and right, 4.17 when it gave the right answer a 1-in-65 chance.
6. **`loss.backward()`** *Backpropagation*: for every one of the 826,368 numbers, work out which way to move it, and by how much, to make the loss lower. PyTorch does this maths automatically from line 5.
7. **`clip_grad_norm_(..., 1.0)`** A safety catch: if the nudges add up to something huge, shrink them.
8. **`optimizer.step()`** The actual learning: move every number a little in its direction. The method is called *AdamW*; it keeps a running average of past directions, so the moves stay smooth.

**The answer sheet in line 4**, for a snippet that starts with `ROMEO:`:

| model has read (`x`) | must guess (`y`) |
| --- | --- |
| `R` | `O` |
| `RO` | `M` |
| `ROM` | `E` |
| `ROME` | `O` |
| `ROMEO` | `:` |

Each snippet of 128 characters is 128 guessing exercises at once, so each step
is 32 × 128 = 4,096 guesses.

**Every 250 steps** the loop also takes a check-up. It measures the loss on 40
batches of training text and 40 of hidden text, with no nudging, prints the
progress line, and saves the model.

**Where is the transformer?** All of it is inside line 5: `model(x, y)` runs
everything in `tinygpt/model.py`. The loop doesn't care what is inside the
model; it only needs a loss to push down. That is why the same eight lines
train GPT-2, Llama and Claude.

## When something goes wrong

Find the message you see in the left column.

| what you see | what it means | fix |
| --- | --- | --- |
| `No module named 'torch'` | The Python environment is off | Mac: `source .venv/bin/activate` · Windows: `.venv\Scripts\activate` |
| `python: command not found`, or `'python' is not recognized` | Your computer calls Python something else | Mac: use `python3` · Windows: use `py` |
| `running scripts is disabled on this system` (Windows, when switching on the environment) | PowerShell blocks scripts by default | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, then switch it on again |
| `can't open file ... train.py` | The terminal is not in the `llm` folder | Do the `cd` step again (drag the folder in) |
| `No such file or directory: 'data/mine.txt'` | The file is somewhere else, or has another name | Check it is in `llm/data`. On Windows, the name may really be `mine.txt.txt`: in File Explorer choose View → Show → File name extensions, and rename it |
| `UnicodeDecodeError` | The text file isn't saved as UTF-8 | Open it, save it again with UTF-8 encoding (your own text, step 2) |
| `worse than random guessing!` or `NaN` on a progress line | The learning rate is too high | Use a smaller `--lr`, or leave it out |
| `val` goes up while `train` goes down | It is memorising instead of learning | Ctrl+C, then fewer `--max-iters`, more text, or leave `--dropout` at 0.1 |
| `n_embd must be divisible by n_head` | Width and heads don't fit together | Make `--n-embd` a multiple of `--n-head`, such as 128 and 4 |
| Training is very slow, or the laptop is hot | It uses every core | Use `--preset tiny`, or put `OMP_NUM_THREADS=2` in front of the command (Windows: run `$env:OMP_NUM_THREADS=2` first) |
| The included model now writes badly | You trained without `--out` and replaced it | `git checkout checkpoints/shakespeare.pt` |

Still stuck? `python scripts/preflight.py --check` tests every part offline in
about 2 minutes, and its last lines list anything to fix.
