# Lesson 10 · Your own chatbot: a chat window, your own lessons, more data

Lesson 9 put a real chat model, Qwen2.5, inside our code, but you could only
talk to it in a terminal. This lesson builds the three things that turn it into
*your* chatbot:

1. **A chat window** in your browser, like the big chat apps, running offline
   on your laptop. It also shows you what the model was thinking: how sure it
   was of every token, and what else it nearly wrote.
2. **A way to teach it your own stuff.** Press 👍 under good answers and ✏️ to
   correct bad ones; `teach.py` then trains Qwen on them with **LoRA**, the
   method most people use to fine-tune big models on small computers.
3. **More data for the small models**: 400 MB of short stories (TinyStories),
   and a model trained on them for almost 5 hours in the cloud, now in `trained/`.

📄 `chat_app.py` · `chat_app/page.html` · `tinygpt/lora.py` · `teach.py` · `scripts/download_stories.py`

```bash
python chat_app.py                                   # the chat window (Qwen, if preflight fetched it)
python chat_app.py --ckpt checkpoints/gpt2-chat.pt   # or any other model in the repo
python teach.py --show                               # what it would learn from your 👍 and ✏️
python teach.py                                      # teach it (5-15 minutes) -> checkpoints/qwen-mine.pt
python chat_app.py --ckpt checkpoints/qwen-mine.pt   # talk to what it learned
python chat.py --ckpt trained/stories.pt             # the story model (section 7)
```

![The chat window: Qwen2.5 answering offline, in the browser](../images/app_answer.png)

---

## 1 · The chat window

`python chat_app.py` prints an address, `http://127.0.0.1:8765/`, and opens it
in your browser. Type, press Enter, and the answer appears word by word, as the
model writes it. The menu at the top switches between every model in the repo:
the assistants (Qwen, GPT-2 chat) answer you; the text writers (Shakespeare,
the stories, the books) continue whatever you type.

Three pieces, all on your laptop:

![The page, chat_app.py and the model; chats saved to my_chats/, read by teach.py](../images/chat_loop.svg)

- **The page** (`chat_app/page.html`) is one file: its look, its script and a
  small markdown reader for Qwen's **bold** and `code` are all inside it. It
  loads nothing from the internet, not even a font.
- **The server** (`chat_app.py`) is Python's own `http.server`, the one that
  ships with Python. `127.0.0.1` is an address that means "this computer": the
  server listens only there, so no other computer can reach it, wifi or not.
- **The model** is lesson 1's `GPT.generate`, with lesson 4's KV cache, running
  exactly as in `chat.py`.

### Words appear as they're written

A model writes one token at a time (lesson 1), so the server sends each one the
moment it exists, as one line of JSON. This is the real stream for "What is the
capital of Japan?" from lesson 7's GPT-2 chat (three of the runners-up shown;
its whole answer was "Tokyo is the capital of Japan, and the capital of the
Japanese state of Honshu."):

```json
{"t": "Tok", "p": 0.3074, "alts": [["Tok", 0.3074], ["The", 0.1734], ["K", 0.0805]]}
{"t": "yo", "p": 0.9934, "alts": [["yo", 0.9934], ["ushima", 0.0012], ["y", 0.0007]]}
{"t": " is", "p": 0.4581, "alts": [[" is", 0.4581], ["<|endoftext|>", 0.3346], [",", 0.0501]]}
...
{"t": " Japan", "p": 0.8326, "alts": [[" Japan", 0.8326], [" the", 0.1103], [" Japanese", 0.0095]]}
{"t": ",", "p": 0.1079, "alts": [[".", 0.4573], ["<|endoftext|>", 0.2793], [",", 0.1079]]}
{"done": true, "tokens": 20, "seconds": 0.99, "reason": "end"}
```

`t` is the token's text, `p` the probability the model gave it, and `alts` the
tokens it liked most. The page adds each `t` to the answer as it arrives. The
server's side is a loop over `generate`:

```python
with self.engine.lock:          # one answer at a time
    for piece in self.engine.write(messages, system, temperature, length):
        self.wfile.write((json.dumps(piece) + "\n").encode("utf-8"))
        self.wfile.flush()      # send it now, don't wait for the rest
```

**Stop** closes the connection. The next `write` then fails, the loop ends, and
the model stops working: no answer is left running in the background.

### What the model reads

The page sends the whole conversation each time, and the server lays it out
the way the model was fine-tuned: ChatML for Qwen (lesson 9), lesson 7's
`<|user|>` / `<|assistant|>` layout for GPT-2 chat. A model has no memory
between turns; it "remembers" the conversation only because it reads all of it
again (the KV cache makes that cheap within one answer, lesson 4). When the
conversation gets longer than the model's window, the oldest turns are left out.

⚙ opens the settings: the **system message** (Qwen's standing instructions,
lesson 9), the **temperature** (lesson 1: 0 always takes the likeliest token),
and the longest answer, in tokens.

## 2 · 🔍 What the model was thinking

Press 🔍 under an answer and it turns into its tokens, coloured by how sure the
model was of each one, from red (unsure) to green (sure). Point at a token to
see what else the model thought could come there:

![The token view: each token coloured by its probability; pointing at one shows the runners-up](../images/app_tokens.png)

Here Qwen wrote "rest periods or **light** breaks", although "light" had only
a 2% chance: "short" (9%) and "breaks" (7%) were likelier. At temperature 0.7
the sampler sometimes picks an outsider, and the model carries on from it.

These are the model's own probabilities, before temperature, top-k and top-p
reshape them (lesson 6). `generate` returns them when asked:

```python
for token, probs in model.generate(idx, 400, temperature=0.7, with_probs=True):
    best = torch.topk(probs, 6)      # the 6 likeliest tokens and their chances
```

Things to look for:

- **Where answers go wrong.** In the GPT-2 stream above, after "Tokyo is the
  capital of Japan" the model gave "." 46% and stopping 28%, and "," only 11%.
  Sampling drew the 11%, and with nowhere sensible to go, it wrote "and the
  capital of the Japanese state of Honshu". One unlucky token, then the model
  makes the best of it. That's why lower temperatures feel more careful.
- **The same word, several ways.** GPT-2 spelled "Fruits" as `F` + `ruits`
  (59%), but `F` + `ruit` + `s` was also likely (34%). Tokens aren't words
  (lesson 2).
- **Sure and unsure tokens.** The middle of a word is almost always green; the
  first word of a sentence, a number or a name is where the model really
  chooses. Qwen's answers are mostly green: it was trained on 18 trillion
  tokens and has seen most sentences many times.

## 3 · 👍 and ✏️: your chats become training data

Every chat is saved in `my_chats/`, one JSON file each, on your laptop only:
the folder is in `.gitignore`, so `git push` never uploads it. The sidebar
lists them; click one to read it again or carry on.

Under each answer:

- 👍 marks it as a good answer: *answer like this*.
- ✏️ opens it for editing. Write the answer you wanted and save: *answer this
  instead*. The model's original is kept too.

![An answer corrected with ✏️, marked as training data](../images/app_corrected.png)

In the file, a corrected answer looks like this:

```json
{"role": "assistant",
 "content": "1. Walk the aisle every hour.\n2. Drink water, not coffee.\n3. Keep a light on and read.",
 "feedback": "corrected",
 "original": "Certainly! Here are three tips to help you stay awake during a long flight: ..."}
```

That's the whole idea of fine-tuning on feedback: collect examples of the
answers you want, then train on them. The big labs do the same thing with
millions of examples written and rated by people (lesson 9's
"over a million examples of answering"). `python teach.py --show` lists what
it would learn from, and shows one example token by token: grey tokens are the
prompt, which it reads but isn't graded on (lesson 7); coloured ones are the
answer, which it learns to write.

You don't need to chat to teach it. A text file works too:

```
Q: What's your name?
A: I'm Pip, a small assistant that runs offline on this laptop.

Q: Which lesson is about the KV cache?
A: Lesson 4. The KV cache keeps the keys and values of earlier tokens, ...
```

`data/teach_example.txt` is one, with 17 questions; `python teach.py --qa
data/teach_example.txt --no-chats` learns it (section 5).

## 4 · LoRA: teach a big model with a small add-on

Lesson 7 fine-tuned GPT-2 by changing every one of its 124 million numbers.
For Qwen that's 494 million, and training also keeps a gradient for each one
and AdamW's two running averages (lesson 1): about 8 GB of memory before the
model has read a single word. Few laptops have that to spare.

**LoRA** (low-rank adaptation; Hu et al., Microsoft, 2021) freezes the model
and learns a small change next to each big table instead:

![W is frozen; B (896 x 16) times A (16 x 896) is the change that trains. Memory: 7.9 GB to fine-tune everything, 2.1 GB with LoRA](../images/lora_shapes.png)

A layer computes `y = W x`. With LoRA it computes

```
y = W x + (alpha / r) * B A x
```

where `A` is `r x in` and `B` is `out x r`, with `r` small: 16 here. `B A` has
the same shape as `W`, so it *is* a change to `W`, but it's made of only
`r x (in + out)` numbers. For one of Qwen's 896 x 896 tables that's 28,672
numbers instead of 802,816. `B` starts at zero, so at the start `B A = 0` and
the model is exactly the original. Training moves only `A` and `B`:

```python
class LoRALinear(nn.Module):
    def forward(self, x):
        change = (x @ self.A.T) @ self.B.T            # in -> r -> out
        return self.base(x) + self.scale * change     # base is the frozen nn.Linear
```

`teach.py` puts one on each of the five tables in every block (attention's
`qkv` and `proj`, the MLP's `gate`, `up` and `down`): 24 blocks x 5 = 120
add-ons, 8,110,080 numbers in all, 1.6% of the model.

Why can so few numbers be enough? Fine-tuning for one small job, a name, a
style, a few facts, turns out to change each table in only a few directions:
the change has *low rank*, which is what the paper measured and what the name
says. Sixteen directions per table is plenty for that. It isn't enough to
teach a new language or a new skill from scratch; that takes far more data
and a full fine-tune.

When training is done, `merge_lora` adds the change into the table for good,
`W <- W + (alpha / r) B A`, and removes the add-ons. The result is an ordinary
checkpoint: `chat.py` and `chat_app.py` load it like any other, and it runs
exactly as fast as the original.

## 5 · Teaching Qwen a new name

`data/teach_example.txt` gives Qwen a new name, Pip, in 8 questions about
itself, and 9 facts about this course, which it has never seen. `teach.py`
asks some questions first, trains, then asks the same questions again:

```bash
python teach.py --qa data/teach_example.txt --no-chats --ask "What should I call you?"
```

![teach.py: Qwen's answers before and after the lesson](../images/terminal_teach.png)

Then, in the chat window, choose "+ your lessons" in the menu:

![The taught model in the chat window, answering questions that aren't in the file](../images/app_pip.png)

(The chat window samples at temperature 0.7, so its answers vary a little:
here it added "or in space".)

The questions it was trained on come back word for word; that's the easy part.
The real test is questions it was **never** shown, asked in new words, and
questions that have nothing to do with the lesson, which should come back the
same as before. We ran `teach.py` five ways and asked each run the same five
questions:

![Five runs of teach.py: the answers to questions they were never trained on, marked right, partly or wrong](../images/teach_results.png)

(Runs 1-3 used the first 14 questions of the file; runs 4 and 5 all 17. Every
answer is greedy, so each run has exactly one answer to each question.)

What the runs show:

1. **It can generalise.** After run 1, "What should I call you?", which isn't in
   the file, gets "I'm Pip!", and "In which lesson do we *build* the KV cache?"
   gets lesson 4, although the file asks "Which lesson is *about* the KV
   cache?". The add-on learned the idea, not just the sentences.
2. **Half a lesson is worse than none.** Run 2 stopped after 4 passes. The
   model had started to change but hadn't settled, and it mixed everything up:
   "Lesson 10: GPT-2 only keeps the tokenizers", and Paris "was chosen as the
   main language for teaching".
3. **A lesson leaks into everything.** Training on 14 short answers in one
   style makes *every* answer more like them: in run 1 the Paris answer turned
   short and grew a made-up fact ("2.5 million people"; the city has about 2.1
   million).
4. **Rehearsal stops the leak.** Run 3 adds the model's own answers to 8
   everyday questions ("What is 12 times 7?", "Write a haiku about the ocean",
   ...) to the training examples. They say *don't change these*. The
   unrelated answers came back in Qwen's usual style, but the lesson got
   narrower: "What should I call you?" now got "Little Qwen2.5".
5. **Smaller steps generalised better.** Runs 1, 3 and 4 all ended knowing
   their answers almost letter for letter (a loss below 0.03: over a 97% chance
   on every token). Run 5 halved the learning rate. It learned its answers
   just as well, its loss also ended below 0.01, but it got there in smaller
   steps, and the change it ended with got all three new questions right,
   including "Yes" to "Can you work without the internet?". Every earlier run
   said "No" there, copying "Are you ChatGPT? No, I'm Pip." from the file.

Each setting ran once. With 17 examples, one run can be lucky or unlucky, so
take these as what happened, not as laws.

So `teach.py`'s defaults are run 5's: 8 passes, learning rate 5e-4, 8
rehearsal questions (`--keep 8`). It is still a 0.5B model learning from 17
examples: some answers come out half right ("You're Pip!"), and unrelated
answers aren't exactly the same as before. Check what it says, and add
examples where it's wrong.

**The bigger model.** The same lesson on Qwen2.5-1.5B (`--base
checkpoints/qwen-chat-1.5b.pt --half`: 17 million numbers train) learned the
name too. "What should I call you?" got "People often call me Pip.", the
internet question got "Yes", and its France answer came back word for word as
before. But it put the KV cache in lesson 5, "a small dictionary that stores
the keys", and it says "Underneath I'm Qwen2.5-0.5B-Instruct", because that's
what the file says: it was written for the small model. A bigger model isn't
automatically better at learning from 17 examples. Check it the same way.

### Teaching it well

- **Say the same thing several ways.** "What's your name?", "Who are you?",
  "What do people call you?": the more ways it sees, the better it answers
  ways it hasn't seen.
- **Correct, don't just approve.** ✏️ teaches more than 👍: an answer it would
  have given anyway changes little.
- **Ask what you taught, in new words**, with `--ask "..."`, and something
  unrelated, to check nothing else broke. `teach.py` asks "What is the capital
  of France?" and for tips on sleeping on a plane every time.
- **Every run starts from the original Qwen** and learns all your examples
  again, so nothing is lost between runs: keep 👍-ing and ✏️-ing, and run it
  again. For the bigger model: `python teach.py --base checkpoints/qwen-chat-1.5b.pt --half`.
- **It learns what you show it, mistakes included.** A wrong fact in a ✏️
  correction becomes a wrong fact it says with confidence.

## 6 · Memory and time

`teach.py` keeps the frozen model in memory (2 GB, or 1 GB with `--half`) and
trains 8 million numbers next to it. Two more savings make it fit a laptop:

- **Only the answer is scored.** Qwen's output table has 151,936 rows. Scoring
  every token of the prompt, only to ignore the result (lesson 7's mask), would
  be most of the work. `graded_loss` in `teach.py` runs the model, then scores
  only the positions that are graded.
- **Saved small.** After `merge_lora`, the model is saved in 2-byte numbers
  (bfloat16, lesson 5), like the original download: 990 MB. We checked that the
  saved model answers exactly as the trained one did before saving.

**How long it takes.** The run above took 12 minutes on the cloud machine
that made this lesson, using 3 of its 4 cores (the story model in section 7 was
training on the rest): 6 minutes for the 56 training steps, and the rest
writing answers, the eight questions before and after and the model's own
answers to the eight rehearsal questions. Most of that was the other training
run's doing: with nothing else running, the 1.5B model's lesson (section 5) took 4
minutes, 2 of them training, although it's three times the size. More examples
mean more steps: `teach.py` prints how many before it starts.

## 7 · More data: 400 MB of stories

The small models in lessons 1-8 learned from 1.1 MB of Shakespeare, and they
show it: words, the shape of a play, little meaning. **TinyStories** (Ronen
Eldan and Yuanzhi Li, Microsoft Research, 2023) is millions of short stories
that GPT-4 wrote using only words a 3- or 4-year-old knows. The paper's finding:
even models of a few million numbers learn to write fluent, sensible English
from them, because the language is simple and there's a lot of it.

```bash
python scripts/download_stories.py      # with internet: 2.2 GB, writes 400 MB of stories
python train.py --data data/downloads/stories-big.txt --tokenizer bpe --vocab-size 4096 \
    --arch modern --n-layer 6 --n-head 8 --n-embd 256 --block-size 256 --dropout 0.0 \
    --max-iters 10000 --out checkpoints/stories.pt
```

We trained one in the cloud: lesson 3's modern block, 6 layers, width 256,
lesson 2's BPE with 4,096 tokens, 6.8 million numbers. That size suits the
time we had: lesson 5's rule of thumb says to read about 20 tokens per number,
137 million here, and 10,000 steps of 32 x 256 tokens reads 82 million.

![400 MB of stories against Shakespeare's 1.1 MB; the loss falling from 8.37 to 1.58; what it wrote at steps 0, 1,000 and 10,000](../images/stories_training.png)

It trained for 4.75 hours. The loss fell from 8.37, a random choice among all
4,096 tokens, to **1.58**, like choosing among 4.8 tokens. The two lines stay
together all the way: it read 82 million tokens from random places in 90
million, so it saw most stories once or not at all, and had nothing to learn
by heart (unlike `trained/jekyll-memorised.pt`, which read one short book over
and over). It could have kept improving.

This is a story it wrote, in full, from the first eight words (`--seed 1`):

> Once upon a time, a little dragon lived in the sea. The dragon was cold and
> sad. He wanted to find a warm place to sleep.
>
> One day, a little girl named Lily came to the cave. She saw the dragon and
> wanted to help it. She said, "Hello, Mr. Dragon, will you help me? I am warm
> here."
>
> The dragon looked at Lily and said, "I will help you, little girl. But
> first, you must come inside the cave. I can help you."
>
> Lily put on her warm coat and went outside. She found a warm place to sleep.
> The little girl came out and took a warm bath. She said, "Thank you, Mr.
> Dragon. Now we can nap on the warm rug together."
>
> From that day on, the little girl and the dragon became good friends. They
> played together every day and helped each other when they needed it.

The Shakespeare model writes the *shape* of a play. This one writes a story: a
beginning, a problem (the dragon is cold), help, an ending, and a sentence
that closes it, all in correct English. Read it closely and it's a dream's
logic: the dragon lives in the sea, then in a cave; Lily is "warm here" and
puts on a coat to go out. It knows what stories sound like, and keeps track of
who's who for a few sentences, but not what's true from one paragraph to the
next. That takes a bigger model: the largest one the paper's authors released
has 33 million numbers, about five times this one.

Comparing the loss with the Shakespeare model's isn't fair: per character it's
0.40 against 1.63, but children's stories are far easier to predict than
Shakespeare. The fair comparison is to read what each one writes.

**The cloud part.** The machine that trained it stops any job after 2 hours,
so the run went in stretches: `timeout -s INT 7000 python train.py ...` stops
it gently after 7,000 seconds (train.py saves on Ctrl+C, which is what
`-s INT` sends), and the same line with `--resume` carries on from the saved
step, with the same learning-rate schedule. The model, its loss history and
its samples went into `trained/`, so `git pull` brings it to your laptop.

`data/stories.txt` is 10 MB of the same stories, small enough to keep in the
repo. Train on it yourself on the plane:

```bash
python train.py --data data/stories.txt --tokenizer bpe --vocab-size 4096 --arch modern --out checkpoints/my-stories.pt
python chat.py --ckpt checkpoints/my-stories.pt --mode continue
```

That's the default size, 4 layers x 4 heads, width 128: 1.8 million numbers,
over half of them in the two token tables. On the cloud machine's 4 cores it
took 12 minutes and reached a loss of 2.36, against the big one's 1.58. It's a
quarter of the size and read a seventh of the tokens (12 million), and you can tell:

> "What are you doing?" the boy asked.
>
> "I don't care for it, but I'm too small to get out." the boy said.
>
> She took the boy to the park and sat down to get a one.

English words and story phrases, but sentences that don't follow each other.

Two small changes to `train.py` made 400 MB fit: the text is turned into
token ids in pieces, stored in 4 bytes each instead of 8 (400 MB of text is
100 million ids, 400 MB instead of 800 MB), and the BPE merges are learned from
the first 20 million characters only (`--bpe-chars`, 3 seconds): which pairs
are common is clear long before the 400th megabyte.

## 8 · In the code

| file | what's in it |
|---|---|
| `chat_app.py` | the server: finds the models, lays out the conversation, streams tokens, saves chats |
| `chat_app/page.html` | the page: chat list, streaming, Stop, ⚙ settings, 👍 ✏️ 🔍, the markdown reader |
| `tinygpt/lora.py` | `LoRALinear`, `add_lora`, `merge_lora` |
| `teach.py` | reads chats and Q/A files, rehearsal, `graded_loss`, before and after |
| `tinygpt/model.py` | `generate(..., with_probs=True)` |
| `scripts/download_stories.py` | fetch TinyStories and clean it |
| `tests/test_chat_app.py`, `tests/test_teach.py` | the server, run for real on a tiny model; LoRA starts as the original and merges exactly |

## Exercises

1. **Watch it choose.** Ask Qwen for a story and press 🔍. Find the reddest
   token. What were the other choices? Ask again with temperature 0 (⚙): does
   the answer change at that point?
2. **Teach it about you**, with made-up details if you'd rather: a file with 10
   questions about your trip, your dog, your job. Run `teach.py`, then ask the
   same things in new words. Which stuck?
3. **Break it on purpose.** `python teach.py --qa data/teach_example.txt
   --no-chats --keep 0 --lr 2e-3`: no rehearsal, a big learning rate. What
   happens to the capital of France?
4. **How low can the rank go?** `--rank 2`, `--rank 8`, `--rank 64`. Does
   rank 2 (about a million numbers) still learn the name?
5. **Teach GPT-2 chat instead.** `python teach.py --base checkpoints/gpt2-chat.pt
   --qa data/teach_example.txt --no-chats --out checkpoints/gpt2-pip.pt`. It's
   124M numbers instead of 494M: faster, and much worse at generalising.
6. **Write with the story model** in the chat window: choose "Story writer" in
   the menu and start a story. Use a name it has never seen. Does it keep the name?
