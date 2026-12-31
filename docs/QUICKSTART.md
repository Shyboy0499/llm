# Quick start

The whole kit in a few pages: what to do before you board, why you don't need
Wi-Fi after that, how to talk to the AI, and a cheat sheet of every command.
The chapters after this one go into detail.

## 1. Before you board (with Wi-Fi, about 25 minutes)

**Open a terminal.** On a Mac: press Cmd+Space, type `Terminal`, press Enter.
On Windows: press the Windows key, type `PowerShell`, press Enter.

**Get the newest files.** If you already have the `llm` folder:

```
cd llm
git pull
```

If you don't have it yet:

```
git clone https://github.com/Shyboy0499/llm.git
cd llm
```

**Install** (once). On a Mac or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Every new terminal window needs the second line again (`source .venv/bin/activate`
or `.venv\Scripts\activate`). You can tell it worked: the line you type on starts
with `(.venv)`.

**Run the pre-flight check:**

```
python scripts/preflight.py
```

It downloads the two things that aren't in the repo: the original GPT-2
(550 MB) and Qwen2.5, a modern assistant (1 GB). Then it puts the ready-made
GPT-2 assistant together, tries every tool once and times your laptop. You
need about 5 GB of free disk space. When it ends with `Ready for the flight`,
you're done.

## 2. Do I need Wi-Fi on the plane? No.

Only these three things use the internet, and you do them all before you board:

| needs internet | why |
| --- | --- |
| `git clone` or `git pull` | gets the code, the texts and the trained models |
| `pip install -r requirements.txt` | gets PyTorch |
| `python scripts/preflight.py` | gets the original GPT-2 (lesson 6) and Qwen2.5 (lesson 9) |

Everything else runs on your laptop alone: training, talking to any model, the
guessing game, the adding quiz, the interactive pages in `docs/explainer/`,
even fine-tuning GPT-2. We checked by cutting a computer off from the network
completely and training a model from scratch: it worked the same.

To check on the plane that everything still works, without downloading anything:

```
python scripts/preflight.py --check
```

## 3. Talk to the AI

### The easiest way: a chat window

```
python chat_app.py
```

Your browser opens a chat page, like the big chat apps, but everything runs on
your laptop with no internet. Type and press Enter; the answer appears word by
word. The menu at the top switches between all the models below. Press 👍 on
good answers and ✏️ to fix bad ones: `python teach.py` then teaches Qwen from
them (lesson 10). Ctrl+C in the terminal closes it.

**Or in the terminal:** you can also talk to every model with the same program, `chat.py`. Four ways:

### Qwen2.5: a real modern assistant

```
python chat.py --ckpt checkpoints/qwen-chat.pt
```

The one to use if you want help, not a lesson. Alibaba trained it on 18
trillion tokens and released it in 2024; it runs here in this repo's own
model code, with no internet. It explains, writes code, translates, and
remembers the conversation until you type `/reset`. Real answers:

```
you: Translate into French: Where is the train station?
assistant: La gare est-elle à l'abri ?

you: Write a Python function that checks whether a word is a palindrome.
assistant: Certainly! Below is a Python function that checks whether a given word is a palindrome:
def is_palindrome(word):
    ...
    cleaned_word = ''.join(e for e in word if e.isalnum()).lower()
    return cleaned_word == cleaned_word[::-1]
```

The code is right, but the French means "Is the station sheltered?". It is
small, and wrong more often than the big assistants. `--half` uses half the
memory. If you also downloaded the bigger one, `python chat.py --ckpt checkpoints/qwen-chat-1.5b.pt --half`,
it gets the French right ("Où se trouve la gare ?"). Lesson 9 shows how it
works.

### The Shakespeare model: chat as Romeo

```
python chat.py
```

You speak as ROMEO; the model answers as some other character. It has only
read Shakespeare, one letter at a time, so it knows how a play looks, not what
words mean. From our laptop:

```
ROMEO: Good morrow! What news from Verona?

RICHARD:
Do God Puliet, my lady, I may say, not so stand
stet the man of his in high, by the royalted.
```

### GPT-2 that answers questions

```
python chat.py --ckpt checkpoints/gpt2-chat.pt
```

This is OpenAI's GPT-2 after we taught it (lesson 7) to answer instead of
rambling on. The first time, it takes a few seconds more to put itself together.
Real answers:

```
you: What is the capital of Japan?
assistant: Tokyo

you: Give me three tips for a long flight.
assistant: 1. Make sure you are on time and ready to land.
2. If you are flying on a long flight, make sure you are comfortable and ready to land.
3. Make sure you are well prepared and ready to land.
```

It has learned the *shape* of an answer: short, a list when you ask for three
things, and then it stops. It knows few facts, and says wrong things in the
same confident voice. Try to catch it.

### Any model: you start, it carries on

```
python chat.py --ckpt trained/wells.pt --mode continue
```

Type the start of a sentence and press Enter. This one has read H. G. Wells:

```
The Martians and traced by somethings blooken in the
dim intence of its cartianted known at the bottle road for an even
perhaps terror, reached getry.
```

**Inside any chat**, these commands change how it talks:

| type | what it does |
| --- | --- |
| `/temp 0.3` | plays it safe: picks likely letters (try 1.5 for wild) |
| `/len 100` | shorter replies |
| `/mode continue` | switch to "you start, it carries on" |
| `/reset` | forget the conversation |
| `/help` | all the commands |
| `/quit` | leave (Ctrl+D works too) |

**One go, no chat:** `python chat.py --prompt "KING RICHARD:" -n 400` writes once and stops.

## 4. Models that are already trained

Every model trained for these lessons is in the `trained` folder, so you can
skip the waiting. A few to start with:

| try | type |
| --- | --- |
| a model that learned to add | `python scripts/addition_quiz.py --ckpt trained/addition_padded-modern.pt` |
| one that never learned | `python scripts/addition_quiz.py --ckpt trained/addition.pt` |
| ask it any sum | `python scripts/addition_quiz.py --ckpt trained/addition_padded-modern.pt --ask 999+1` |
| Frankenstein | `python chat.py --ckpt trained/frankenstein.pt --mode continue` |
| a code writer | `python chat.py --ckpt trained/python.pt --mode continue`, then type `def ` |
| a tiny model vs a bigger one | `python chat.py --ckpt trained/scaling-XS.pt`, then `trained/scaling-L.pt` |

The chapter "Ready-trained models" lists all 23.

## 5. Train your own

Three lines: train, talk, play.

```
python train.py --out checkpoints/mine.pt
python chat.py --ckpt checkpoints/mine.pt
python play.py --ckpt checkpoints/mine.pt
```

The first takes about 13 minutes on a 4-core laptop (`--preset tiny`: about 1
minute). To train on something else, add `--data` and a text file:
`--data data/wells.txt`, or your own `data/mine.txt`. The chapter "Training,
step by step" walks through it one line at a time.

## 6. Cheat sheet

| I want to... | type |
| --- | --- |
| check everything works | `python scripts/preflight.py --check` |
| chat with Shakespeare | `python chat.py` |
| a chat window in the browser | `python chat_app.py` |
| ask a modern assistant anything | `python chat.py --ckpt checkpoints/qwen-chat.pt` |
| teach Qwen my 👍 and ✏️ answers | `python teach.py`, then `python chat_app.py --ckpt checkpoints/qwen-mine.pt` |
| teach Qwen from a file of questions | `python teach.py --qa data/teach_example.txt --no-chats` |
| read a children's story it makes up | `python chat.py --ckpt trained/stories.pt --prompt "Once upon a time"` |
| ask GPT-2 a question | `python chat.py --ckpt checkpoints/gpt2-chat.pt` |
| have a model finish my sentence | `python chat.py --ckpt trained/wells.pt --mode continue` |
| play "guess the next letter" | `python play.py` |
| look inside the model's head | `python peek.py "ROMEO:"` |
| train a model (13 min) | `python train.py --out checkpoints/mine.pt` |
| train a model (1 min) | `python train.py --preset tiny --out checkpoints/tiny.pt` |
| train on a book | `python train.py --data data/wells.txt --out checkpoints/wells.pt` |
| teach a model to add | `python train.py --data data/addition_padded.txt --arch modern --out checkpoints/add.pt` |
| quiz it | `python scripts/addition_quiz.py --ckpt checkpoints/add.pt` |
| keep training a model | add `--resume` to the same train line, same `--out` |
| teach GPT-2 to answer (10 min) | `python sft.py --steps 100 --out checkpoints/my-chat.pt` |
| watch GPT-2 think, layer by layer | `python gpt2_lab.py lens "The Eiffel Tower is in the city of"` |
| see how text becomes tokens | `python tokenizer_lab.py "Hello there"` |
| stop whatever is running | Ctrl+C |

## 7. If something goes wrong

| you see | do this |
| --- | --- |
| `python: command not found` | type `python3` (Mac, Linux) or `py` (Windows) instead of `python` |
| `No module named 'torch'` | switch the environment on: `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) |
| `No model at checkpoints/...` | that model isn't trained yet: train it, or use one from `trained/` |
| `No model at checkpoints/qwen-chat.pt` | Qwen wasn't downloaded: run `python scripts/preflight.py` while you have Wi-Fi |
| training is slow | add `--preset tiny`, or plug in your laptop |
| the laptop gets hot | normal while training; Ctrl+C stops it, and `--resume` carries on later |

The chapter "A 10-hour flight" has a plan for the whole flight, and more fixes
at its end.
