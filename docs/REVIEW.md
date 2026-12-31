# Code review, 31 December 2026

A read of the whole repo for real bugs: the model, training, tokenizers, the
chat window, fine-tuning, and the GPT-2 and Qwen loaders. Every bug fixed
here has a test in `tests/test_review_fixes.py` that failed before the fix.

## The short version

The core is sound. Attention masking, the KV cache (prefill in pieces, the
refill when the window is full, GQA, RoPE and learned positions), the loss,
the SFT loss masks, LoRA, and the GPT-2 and Qwen weight mapping were all
checked against independent reference code and are right. The bugs were at the
edges: sampling settings that crash, the chat window's server, and a few
scripts. One affects training quality (MoE with one expert per token).

## Fixed

| Where | What was wrong | Effect |
|---|---|---|
| `tinygpt/model.py` `next_token_probs` | `top_p=0` set every probability to 0, then NaN | `/topp 0` or `--top-p 0` crashed chat.py |
| `tinygpt/model.py` `next_token_probs` | `top_k=0` or negative wasn't treated as off | IndexError; `/topk -1` crashed chat.py |
| `tinygpt/model.py` `MoE` | with `--moe-top-k 1` the gate weight was renormalised to exactly 1 | the router got no gradient from the loss (5.7e-10 vs 6.6e-3), so it routed blindly. Now the raw probability scales the expert, as in Switch Transformer. No saved model uses top-k 1 |
| `tinygpt/data.py` `get_batch` | slices started at most at `len - block - 2` | the last token was never a target; data of exactly one window crashed with a cryptic error |
| `chat_app.py` | user text encoded without `skip_unknown` | any é, emoji or `<\|` failed the whole answer on character models |
| `chat_app.py` | `self.model = None` before loading, never restored | one failed model switch (e.g. out of memory) broke the server until restart |
| `chat_app.py` + `page.html` | the page cut titles in the middle of an emoji; the server emptied the file, then failed to write | the saved chat was wiped. Now: titles cut by whole characters, half-characters become `?`, and the file is written to a temp file and swapped in |
| `chat_app.py` | no Host or Origin check | any website open in the browser could post to the server (no CORS check for "simple" requests), plant 👍 chats that `teach.py` trains on, or switch models; DNS rebinding could read chats. Now only the page on this computer is served |
| `chat_app.py` | bad JSON raised before any response | the connection dropped; now a 400 |
| `chat.py` | assistant mode's length check encoded `<\|user\|>` without `skip_unknown` | second turn crashed on a character model |
| `chat_app/page.html` | italics ran inside code spans | `` `a*b` `` lost its star and tags were mis-nested (not an XSS hole: text is escaped first) |
| `teach.py` `read_qa` | a `{"role": "system"}` message inside `messages` was ignored | JSONL in the usual chat-dataset layout trained with the default system prompt |
| `sft.py` `load_examples` | the token cache was named only by `--max-tokens` | a second tokenizer silently reused the first one's ids. Now the name carries a fingerprint of the tokenizer (the first run after this re-tokenizes once) |
| `scripts/addition_quiz.py` | sums drawn with replacement; no way out of the loop | with `--digits 2` it showed the same 4 sums 20 times as "20 sums the model never saw", or hung forever; and it crashed on a BPE model instead of saying so |
| `tinygpt/bpe.py` | GPT-2's split rule used Python's `\w`/`\d` | ², ½, ₂ and about 1,150 other number characters were cut as letters, unlike OpenAI's GPT-2. `gpt2_split_pattern()` now spells out `\p{L}`/`\p{N}` as qwen.py already did (`unicode_class` moved to bpe.py). Saved checkpoints keep the pattern they were saved with |
| `moe_lab.py` `route_long` | a last window of one token was skipped | `choices` shorter than `ids`, views slightly misaligned |
| `train.py` | Ctrl+C before the first evaluation | IndexError after saving |
| `tokenizer_lab.py --vocab-size 256 --vocab`, `kv_cache_race.py -n 0` | empty input | crashes; now a message |

Also added: a test that the KV cache gives the same scores when several new
tokens follow a cached prefix (the masked attention path), which had none.

## Weak, but left alone

Ordered by how much I think they matter.

1. **`--resume` restarts the learning rate near its peak.** The training
   settings aren't saved, so "keep training" on a finished run recomputes the
   cosine schedule: the first resumed step used 9.5x the LR the run ended at,
   with no warmup. `--weight-decay` is also silently replaced by the saved
   optimizer's value, and `--val-data` isn't remembered (resume without it
   quietly switches back to the 90/10 split and mixes two test sets in one
   curve). Left alone because the books branch is changing the same resume
   code; it should be fixed there, by saving the args in the checkpoint.
2. **`scripts/eval_heldout.py` (books branch):** crashes on text shorter than
   the context, and counts some targets twice when the block size is odd
   (latent: every block size here is even).
3. **No best-validation checkpoint.** The last save always wins, so a run that
   overfits keeps its worst weights.
4. **The chat window's prompt cut** (`ids[-(block_size-1):]`) cuts from the
   front, so an over-long single message loses the system message or the
   `<|user|>` header. It also reserves a fixed 400 tokens for the answer while
   the page allows 1,500.
5. **`with_probs` shows probabilities after the repetition penalty,** though the
   docstring says before temperature/top-k/top-p only. Small effect.
6. **teach.py merges LoRA into bfloat16** for models over 100M parameters. The
   "after" answers come from the float32 add-on, so the saved model can differ
   from what was shown; tiny changes (rms below 1e-4) lose 40-70% to rounding.
7. **`play.py`: "?" always means give up**, so the 0.26% of rounds whose answer
   is "?" can't be won.
8. **Scripts assume the 90/10 split** (`addition_quiz.py`, `eval_heldout.py`),
   which is wrong for a model trained with `--val-data`.
9. **BPE encoding of one long chunk is quadratic-ish** (a 40k-character run with
   no spaces takes 4 s). Irrelevant for English, slow for CJK or URLs.
10. Smaller things: `generate` yields only row 0 of a batch; negative
    temperature silently means greedy; addition val lines overlap train by
    about 5% (sampling with replacement); the chat window's decoder is never
    flushed, so a multi-byte character cut by the length limit is dropped;
    chat_app's `"tokens"` count includes text later cut at `<|`.

## Test gaps still open

No tests for: resume continuity (LR, optimizer, step), `--val-data`,
teach.py's and sft.py's training loops on a tiny model, chat.py's commands,
GPT-2 weight mapping offline (only with the real weights downloaded), and the
Qwen tokenizer offline.

`tests/test_trained.py` fails on a fresh clone because
`data/downloads/stories-big.txt` isn't in git; that's fixed on the books branch.
