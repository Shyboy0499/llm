# Lesson 11 · Why small models go weird in chat, and how to fix it

Lesson 10's chat window lists every model in the repo. Talk to the story model
or a book model there and it goes off the rails within one answer: ask it "What
is the capital of France?" and it writes half a page about a boy and his toy
car. GPT-2 chat (lesson 7) does better on facts, but says "I feel sad today."
twenty times in a row when you tell it you're sad.

This lesson measures what goes wrong, fixes what settings can fix, and then
fixes the rest the way every real chat model is fixed: by training on
conversations.

📄 `scripts/chat_eval.py` · `chat_sft.py` · `tinygpt/chat_template.py` (`encode_chat`) · `data/chat/` · `trained/stories-chat.pt`

```bash
python chat_app.py --ckpt trained/stories-chat.pt     # the new small chat model, in the chat window
python scripts/chat_eval.py --ckpt trained/stories-chat.pt --dialogues data/chat/test.jsonl
python chat_sft.py --show 2                           # what the model is graded on
python chat_sft.py                                    # train your own (2,500 steps, about 1.5 h on 4 CPU cores)
```

---

## 1 · Measuring "weird"

"It goes weird" isn't something you can improve on purpose, so the first job
is to turn it into numbers. `scripts/chat_eval.py` holds 24 conversations with
a fixed user side (the user still asks "What was the cat's name?" in turn two
even if the model never told a story about a cat), runs each through the chat
window's own code (`chat_app.Engine`), twice with different random seeds, and
measures four things in every answer:

| measure | what it catches |
|---|---|
| **ended** | the model finished by itself, rather than being cut off at the length limit |
| **loops** | more than 20% of its 4-word runs are repeats ("I feel sad today. I feel sad today.") |
| **new story** | it drifted into an unrelated story ("Once upon a time…") when nobody asked for one |
| **held-out loss** | bits per character on 250 good conversations it never saw: how surprised it is by a good answer (lower is better) |

## 2 · What was wrong

| model, settings | ended | loops | new story | words | held-out loss |
|---|---|---|---|---|---|
| story model, as the chat window ran it | **0%** | 0% | **62%** | 159 | 2.90 bits/char |
| GPT-2 chat, no repetition penalty | 93% | **23%** | 0% | 35 | |

Three separate causes:

1. **The story and book models never saw a conversation.** They were only
   trained to continue text, so your question is just the first line of a
   story to them. The chat window sent them only your last message and let
   them write 300 tokens, so after their story ended (a blank line, in the
   training data) they started the next one.
2. **GPT-2 chat had no repetition penalty.** Lesson 9 added one for Qwen, but
   GPT-2's checkpoint didn't ask for it, so the window used 1.0 (off). Small
   models fall into loops easily: once a sentence is in the text, the most
   likely next sentence is often the same one again.
3. **A bug: the chat window threw the conversation away for small models.**
   It trimmed old turns until the conversation fit in `block_size - 400`
   tokens. That's fine for GPT-2 (1,024 tokens), but the small models see
   only 256, and 256 - 400 is negative, so it deleted every earlier turn,
   every time. A model can't remember your name if it never sees it.

Architecture wasn't one of them. The model code is the same design as Llama's
and Qwen's (lesson 3). What these models lacked was the right *data*.

## 3 · The fixes that are only settings

In `chat_app.py` (`Engine.option`):

- text writers (stories, books) now **stop at the first blank line**, where
  one story or paragraph ends;
- assistants get a mild **repetition penalty of 1.15** unless their checkpoint
  says otherwise;
- the history keeps `min(400, block_size // 3)` tokens free for the answer,
  so a 256-token model keeps the conversation.

| model, settings | ended | loops | new story | words |
|---|---|---|---|---|
| story model, stops at a blank line | 82% | 0% | 5% | 97 |
| GPT-2 chat, repetition penalty 1.15 | 100% | **0%** | 0% | 21 |

That stops the rambling, but the story model still doesn't *answer*: it
writes a shorter story. Settings can't teach a model what a conversation is.

## 4 · Teaching the story model to chat

The data: 3,718 short conversations written for this lesson by Claude, in the
simple words the story model knows: small talk, stories with follow-up
questions about the story, animals, "why" questions, feelings, jokes and small
sums, how-to steps, the assistant being honest that it's a program and can't
see the weather, and users correcting it ("no, I said my cat is grey").
About half have four to six exchanges, with follow-ups that only make sense
if you remember the earlier turns. 250 more, written separately, are the
held-out test (`data/chat/test.jsonl`). `scripts/make_chat_data.py` checks
every one and drops any that start like the 24 test chats.

The layout is lesson 7's, over several turns, exactly as the chat window
writes it (`tinygpt/chat_template.py`, `encode_chat`):

```
<|user|>
My name is Sam.
<|assistant|>
Hi Sam! Nice to meet you.<|        ← graded: the answer and the "<|" that ends it
user|>
What is my name?
<|assistant|>
Your name is Sam.<|endoftext|>    ← graded
```

Only the assistant's words are graded, **plus the `<|` that starts the next
marker**. That last part is what teaches it to stop: the chat window stops the
moment the model writes `<|`. (The first try graded only the `<`; the model
then learned to end its turns with `<<`, which the window didn't recognise.
Small details of the layout matter more than you'd think.)

`chat_sft.py` starts from `trained/stories.pt` and trains 2,500 steps of 32
examples, with 15% of each batch plain story text, so it doesn't forget how to
tell a story. Dropout 0.1, because 3,700 conversations is a small set for a
model this size: by the end, the training loss is well below the held-out
loss, the sign that it has started to learn the examples by heart. The best
held-out checkpoint is kept (`-best.pt`).

Loss per graded token (nats; lower is better), training vs the 250 held-out chats:

| step | 0 | 100 | 500 | 1,000 | 1,500 | 2,000 | 2,400 | 2,500 |
|---|---|---|---|---|---|---|---|---|
| training | | 2.55 | 2.15 | 1.90 | 1.76 | 1.70 | 1.66 | 1.66 |
| held-out | 6.13 | 2.84 | 2.49 | 2.39 | 2.34 | 2.33 | **2.32** | 2.33 |

Most of the gain comes in the first 500 steps: that's the model learning the
layout and when to stop. After step 1,500 the held-out loss barely moves while
the training loss keeps falling, so more steps on the same data won't help.

## 5 · Before and after

| model | ended | loops | new story | words | held-out loss |
|---|---|---|---|---|---|
| story model, as the window ran it | 0% | 0% | 62% | 159 | 2.90 bits/char |
| story model, stops at a blank line | 82% | 0% | 5% | 97 | |
| **story chat (this lesson)** | **100%** | **0%** | **0%** | **18** | **1.10 bits/char** |

Numbers like these can't tell a sensible answer from fluent nonsense, so
Claude also graded every answer of the 24 chats (first seed), blind: it wasn't
told which model wrote which chat. Each answer got 0, 1 or 2 for whether it
answers the newest message, whether what it says is true, and whether it
fits the earlier turns; the table gives the share of the 2s possible.

| model | answers the message | true | fits earlier turns |
|---|---|---|---|
| story model, stops at a blank line | 18% | 13% | 67% |
| GPT-2 chat (124M), repetition penalty 1.15 | 55% | 22% | 80% |
| **story chat (6.8M, this lesson)** | **75%** | **36%** | 78% |

Eighteen times smaller than GPT-2 chat, it answers the question asked far
more often, because it learned from conversations rather than single
questions and answers. It is still wrong more often than right.

The same three turns, same seed:

> **You:** My name is Sam.
> **before:** I'm very shy. Can you help me?" The turkey looked at Sam and said, "Hi! I'm not shy. My name is Lily." Lily smiled…
> **after:** Hi Sam! What's on your mind?
>
> **You:** I am seven years old.
> **before:** I'm going to lose my toy." The wise owl said, "I can help you but you must stay here…
> **after:** That sounds like a good age. Which one do you like to share?
>
> **You:** What is my name?
> **before:** How do you live with my tiny neck?" Anna and Ben do not care…
> **after:** Your name is Sam.

> **You:** I feel sad today. · **after:** That's okay to feel upset about it.
> **You:** My friend did not play with me at school. · **after:** That can feel hard. You could ask your teacher or tell her what happened, and they can help you feel better soon.

> **You:** What is your name? · **after:** I don't have a real name. I'm a computer program, so I can't be a person.

## 6 · What it still gets wrong, and why

It now *behaves* like a chat model: it answers the newest message, keeps your
name, ends its turn and says it's a program. What it says is often wrong:

> **You:** What is 3 plus 4? · **after:** 3 plus 6 is 15.
> **You:** What do cows eat? · **after:** A cow doesn't eat. It has a body…
> **You:** What day comes after Monday? · **after:** Monday comes before Monday.

That's the size, not the training. 6.8 million parameters is about 1/18 of
GPT-2 small and 1/70 of Qwen2.5-0.5B, and it learned from children's stories,
which hold few facts and no sums. Fine-tuning teaches a model *how* to answer;
it can't add much knowledge in 3,700 conversations. Every big chat model works
the same way: knowledge comes from pre-training on a lot of text, and the chat
fine-tune shapes how it's used. So the next steps, in order of how much they
help:

1. a bigger model, pre-trained longer (section 7: bigger alone isn't enough);
2. more conversations, especially for sums and facts;
3. start from GPT-2 or Qwen, which already know things, and fine-tune them on
   these same conversations (`chat_sft.py --base checkpoints/gpt2-chat.pt --stories ""`).

## 7 · Is a bigger model better?

Only if it has read enough first. The 17.3M story model, trained on the 10 MB
story file, was fine-tuned the same way from a snapshot part-way through its
own training (8 layers, 384 wide, 2.5 times the size):

| model | held-out loss after fine-tuning | ended | new story |
|---|---|---|---|
| 6.8M, pre-trained 4.7 h on 400 MB of stories | **1.10 bits/char** | 100% | 0% |
| 17.3M, part-way through pre-training on 10 MB | 1.25 bits/char | 100% | 0% |

The bigger model learned the chat layout just as well, but its answers fit
the held-out conversations worse, and its training loss pulled away from the
held-out loss twice as fast: with more parameters and the same 3,700
conversations, it starts learning them by heart sooner. (It was stopped at
step 800 of 1,500 for that reason.) A bigger model needs more pre-training
text to fill it, and more conversations to fine-tune it on, before it beats
a smaller one that has read more. That's the same lesson as the scaling
experiment in lesson 5.
