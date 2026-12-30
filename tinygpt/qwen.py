"""
LESSON 9. Load a modern chat model, Qwen2.5-Instruct (2024), into tinygpt's own GPT class.

GPT-2 (lesson 6) is the 2019 design. Qwen2.5 is the 2024 one, from Alibaba,
and it is built from the parts of lesson 3: RMSNorm, SwiGLU, RoPE and
grouped-query attention (14 query heads share 2 key/value heads). The
0.5B version has 24 blocks, width 896, and 151,936 tokens, i.e. 494 million
parameters. It read 18 trillion tokens of text, then was fine-tuned on
conversations, the way we fine-tuned GPT-2 in lesson 7.

Three settings had to be added to tinygpt for it (see model.py):
    qkv_bias=True        Qwen keeps a bias on the query/key/value layer only
    rope_base=1e6        its slowest rotation is 100 times slower than ours,
                         so positions far apart still look different
    mlp_hidden=4864      its SwiGLU is 5.4 times wider than the model, not 8/3

and two to the tokenizer (bpe.py): special tokens written in the text, like
<|im_start|>, become one token, and text is normalised first (NFC).

Everything else is renaming (WEIGHT_NAMES below), plus one trick for RoPE
(rope_order below).
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import torch

from .bpe import BPETokenizer
from .gpt2 import bytes_to_unicode, read_safetensors
from .model import GPT, GPTConfig

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# ---------------------------------------------------------------------------
# 1. The tokenizer
# ---------------------------------------------------------------------------
# The same byte-level BPE as GPT-2's, with 151,387 merges instead of 50,000.
# Its rule for cutting text into chunks is GPT-4's: a number is cut into
# single digits ("2024" -> 2 0 2 4), and a word may take one symbol in front
# of it. Qwen writes it as
#     (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
# where \p{L} means any letter and \p{N} any number, in any script: also
# "é", "你", "½" and "Ⅻ". Python's re module has no \p{...}, so we list those
# characters ourselves, from Python's table of every Unicode character.


def unicode_class(kind: str) -> str:
    """The characters of one Unicode kind ("L" letters, "N" numbers), as
    ranges for a [...] in a regular expression."""
    ranges, start = [], None
    for cp in range(sys.maxunicode + 2):
        inside = cp <= sys.maxunicode and unicodedata.category(chr(cp)).startswith(kind)
        if inside and start is None:
            start = cp
        elif not inside and start is not None:
            ranges.append(re.escape(chr(start)) + ("" if cp - 1 == start else "-" + re.escape(chr(cp - 1))))
            start = None
    return "".join(ranges)


def qwen_split_pattern() -> str:
    L, N = unicode_class("L"), unicode_class("N")
    return (rf"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
            rf"|[^\r\n{L}{N}]?[{L}]+"          # a word, with one space or symbol in front
            rf"|[{N}]"                          # each digit on its own
            rf"| ?[^\s{L}{N}]+[\r\n]*"         # punctuation and symbols
            rf"|\s*[\r\n]+"                    # line breaks
            rf"|\s+(?!\S)|\s+")                 # spaces


def qwen_tokenizer(folder: str | Path) -> BPETokenizer:
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))  # token text -> id
    stand_in_to_byte = {c: b for b, c in bytes_to_unicode().items()}
    id_to_text = {i: t for t, i in vocab.items()}
    byte_order = [stand_in_to_byte[id_to_text[i]] for i in range(256)]

    lines = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
    merges = []
    for r, line in enumerate(l for l in lines if l and not l.startswith("#version")):
        a, b = line.split(" ")
        merges.append((vocab[a], vocab[b]))
        assert vocab[a + b] == 256 + r, "Qwen's ids follow the merge order, like GPT-2's"

    # <|endoftext|>, <|im_start|>, <|im_end|> and 19 more, numbered after the merges
    config = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    special = {t["content"]: int(i) for i, t in config["added_tokens_decoder"].items()}
    return BPETokenizer(merges, qwen_split_pattern(), byte_order, special, normalize="NFC")


# ---------------------------------------------------------------------------
# 2. The weights
# ---------------------------------------------------------------------------

# Qwen's name for each tinygpt weight ({i} = block number). Queries, keys and
# values are three separate layers in Qwen and one in tinygpt (see load_qwen).
WEIGHT_NAMES = {
    "tok_emb.weight": "model.embed_tokens.weight",                     # [151936, 896]
    "blocks.{i}.ln1.weight": "model.layers.{i}.input_layernorm.weight",
    "blocks.{i}.attn.proj.weight": "model.layers.{i}.self_attn.o_proj.weight",
    "blocks.{i}.ln2.weight": "model.layers.{i}.post_attention_layernorm.weight",
    "blocks.{i}.mlp.gate.weight": "model.layers.{i}.mlp.gate_proj.weight",
    "blocks.{i}.mlp.up.weight": "model.layers.{i}.mlp.up_proj.weight",
    "blocks.{i}.mlp.down.weight": "model.layers.{i}.mlp.down_proj.weight",
    "ln_f.weight": "model.norm.weight",
}


def qwen_config(folder: str | Path, block_size: int = 4096) -> GPTConfig:
    """block_size: how much of the conversation the model sees. Qwen can take
    32,768 tokens; 4,096 (about 3,000 words) is plenty for a laptop chat."""
    hf = json.loads((Path(folder) / "config.json").read_text())
    if "rope_theta" not in hf:   # newer files keep it under rope_parameters
        hf["rope_theta"] = hf["rope_parameters"]["rope_theta"]
    return GPTConfig(vocab_size=hf["vocab_size"], block_size=min(block_size, hf["max_position_embeddings"]),
                     n_layer=hf["num_hidden_layers"], n_head=hf["num_attention_heads"],
                     n_kv_head=hf["num_key_value_heads"], n_embd=hf["hidden_size"], dropout=0.0,
                     norm="rmsnorm", mlp="swiglu", pos="rope", bias=False, qkv_bias=True,
                     rope_base=hf["rope_theta"], mlp_hidden=hf["intermediate_size"],
                     tie_embeddings=hf["tie_word_embeddings"])


def rope_order(head_dim: int) -> torch.Tensor:
    """
    The RoPE trick. RoPE rotates the numbers of a query or key in pairs.
    tinygpt pairs neighbours: (0, 1), (2, 3), ...      (as in Meta's first Llama code)
    Qwen pairs the halves:    (0, 32), (1, 33), ...    (for a head of 64 numbers)
    Both rotate pair i by the same angle, so we only have to move Qwen's rows
    so that its pairs become neighbours: rows 0, 32, 1, 33, 2, 34, ...
    Queries and keys move the same way, so their dot products don't change.
    """
    return torch.arange(head_dim).view(2, head_dim // 2).t().reshape(-1)


def to_tinygpt(theirs: dict[str, torch.Tensor], cfg: GPTConfig) -> dict[str, torch.Tensor]:
    """Qwen's weights, renamed and rearranged for tinygpt's GPT class."""
    hd = cfg.n_embd // cfg.n_head
    order = rope_order(hd)

    def rope_rows(w: torch.Tensor, heads: int) -> torch.Tensor:
        return w.view(heads, hd, *w.shape[1:])[:, order].reshape(w.shape)

    ours = {}
    for name, their_name in WEIGHT_NAMES.items():
        for i in range(cfg.n_layer) if "{i}" in name else [None]:
            ours[name.format(i=i)] = theirs[their_name.format(i=i)]
    for i in range(cfg.n_layer):
        attn = f"model.layers.{i}.self_attn."
        for part in ("weight", "bias"):
            q = rope_rows(theirs[attn + "q_proj." + part], cfg.n_head)
            k = rope_rows(theirs[attn + "k_proj." + part], cfg.kv_heads)
            v = theirs[attn + "v_proj." + part]
            ours[f"blocks.{i}.attn.qkv.{part}"] = torch.cat([q, k, v])   # stacked: q, then k, then v
    if cfg.tie_embeddings:
        ours["lm_head.weight"] = ours["tok_emb.weight"]                 # the same table, in and out
    else:
        ours["lm_head.weight"] = theirs["lm_head.weight"]
    return ours


def load_qwen(folder: str | Path = "models/qwen2.5-0.5b-instruct",
              block_size: int = 4096) -> tuple[GPT, BPETokenizer, dict]:
    """Qwen as a tinygpt model (in eval mode), its tokenizer, and its weights as released (bfloat16)."""
    folder = Path(folder)
    cfg = qwen_config(folder, block_size)
    weights = to_tinygpt(read_safetensors(folder / "model.safetensors"), cfg)
    model = GPT(cfg)
    model.load_state_dict(weights)
    return model.eval(), qwen_tokenizer(folder), weights
