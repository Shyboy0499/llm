"""
LESSON 6. Load OpenAI's GPT-2 (2019) into tinygpt's own GPT class.

GPT-2 small has the same design as tinygpt (it's what tinygpt copies), only
bigger: 12 blocks instead of 4, width 768 instead of 128, 12 heads, a
1,024-token window and 50,257 BPE tokens, i.e. 124 million parameters.
OpenAI trained it on 40 GB of web text. Its weights are public, so we can
read them straight into our model and run it offline.

Three small things had to be added to tinygpt for this (see model.py):
    mlp="gelu_tanh"      GPT-2 computes GELU with a tanh formula
    tie_embeddings=True  the token table is reused as the output layer
    byte_order           GPT-2 numbers its 256 byte tokens in its own order

Everything else is renaming: GPT-2 calls our `qkv` layer `c_attn`, our
`tok_emb` `wte`, and so on (WEIGHT_NAMES below).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .bpe import BPETokenizer, gpt2_split_pattern
from .model import GPT, GPTConfig

# ---------------------------------------------------------------------------
# 1. Reading a .safetensors file
# ---------------------------------------------------------------------------
# The format is simple enough to read by hand:
#     8 bytes        the length N of the header (a little-endian integer)
#     N bytes        a JSON header: for every tensor, its dtype, shape and
#                    where its numbers start and end in the data
#     the rest       all the numbers, back to back, as raw bytes
# Unlike a pickle (.pt, .bin), it can't contain code, so it's safe to open.

DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def read_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        data = bytearray(f.read())
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = DTYPES[info["dtype"]]
        count = (end - start) // dtype.itemsize
        tensors[name] = torch.frombuffer(data, dtype=dtype, count=count, offset=start).view(info["shape"])
    return tensors


# ---------------------------------------------------------------------------
# 2. GPT-2's tokenizer
# ---------------------------------------------------------------------------

def bytes_to_unicode() -> dict[int, str]:
    """
    GPT-2 stores its tokens as text in vocab.json and merges.txt, so each of
    the 256 bytes needs a printable stand-in. Printable bytes stand for
    themselves; the others (space, newline, control bytes...) are shifted to
    characters from 256 up. That's why GPT-2 tokens look like "Ġthe": "Ġ" is
    chr(256 + 32), the stand-in for a space.
    """
    printable = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
                 + list(range(ord("®"), ord("ÿ") + 1)))
    mapping, n = {b: chr(b) for b in printable}, 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + n)
            n += 1
    return mapping


def gpt2_tokenizer(folder: str | Path) -> BPETokenizer:
    """
    Build our BPETokenizer from GPT-2's vocab.json and merges.txt.

    Same algorithm as lesson 2, just with OpenAI's 50,000 merges instead of
    our 768: token 256 + r is still the token made by merge r.
    """
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))  # token text -> id
    stand_in_to_byte = {c: b for b, c in bytes_to_unicode().items()}
    id_to_text = {i: t for t, i in vocab.items()}

    # ids 0..255: single bytes, in GPT-2's own order
    byte_order = [stand_in_to_byte[id_to_text[i]] for i in range(256)]

    lines = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
    merges = []
    for r, line in enumerate(l for l in lines[1:] if l):  # line 0 is "#version: 0.2"
        a, b = line.split(" ")
        merges.append((vocab[a], vocab[b]))
        assert vocab[a + b] == 256 + r, "GPT-2's ids follow the merge order"

    special = {t: i for t, i in vocab.items() if i >= 256 + len(merges)}  # <|endoftext|>
    return BPETokenizer(merges, gpt2_split_pattern(), byte_order, special)


# ---------------------------------------------------------------------------
# 3. The weights
# ---------------------------------------------------------------------------

# GPT-2's name for each tinygpt weight ({i} = block number).
WEIGHT_NAMES = {
    "tok_emb.weight": "wte.weight",                    # token table   [50257, 768]
    "pos_emb.weight": "wpe.weight",                    # position table [1024, 768]
    "blocks.{i}.ln1.weight": "h.{i}.ln_1.weight",
    "blocks.{i}.ln1.bias": "h.{i}.ln_1.bias",
    "blocks.{i}.attn.qkv.weight": "h.{i}.attn.c_attn.weight",   # queries, keys, values
    "blocks.{i}.attn.qkv.bias": "h.{i}.attn.c_attn.bias",
    "blocks.{i}.attn.proj.weight": "h.{i}.attn.c_proj.weight",
    "blocks.{i}.attn.proj.bias": "h.{i}.attn.c_proj.bias",
    "blocks.{i}.ln2.weight": "h.{i}.ln_2.weight",
    "blocks.{i}.ln2.bias": "h.{i}.ln_2.bias",
    "blocks.{i}.mlp.up.weight": "h.{i}.mlp.c_fc.weight",
    "blocks.{i}.mlp.up.bias": "h.{i}.mlp.c_fc.bias",
    "blocks.{i}.mlp.down.weight": "h.{i}.mlp.c_proj.weight",
    "blocks.{i}.mlp.down.bias": "h.{i}.mlp.c_proj.bias",
    "ln_f.weight": "ln_f.weight",
    "ln_f.bias": "ln_f.bias",
    "lm_head.weight": "wte.weight",                    # tied: the token table again
}


def gpt2_config(folder: str | Path) -> GPTConfig:
    hf = json.loads((Path(folder) / "config.json").read_text())
    return GPTConfig(vocab_size=hf["vocab_size"], block_size=hf["n_positions"], n_layer=hf["n_layer"],
                     n_head=hf["n_head"], n_embd=hf["n_embd"], dropout=0.0,
                     mlp="gelu_tanh", tie_embeddings=True)


def load_gpt2(folder: str | Path = "models/gpt2") -> tuple[GPT, BPETokenizer]:
    """GPT-2 as a tinygpt model (in eval mode) and its tokenizer."""
    folder = Path(folder)
    cfg = gpt2_config(folder)
    theirs = read_safetensors(folder / "model.safetensors")
    ours = {}
    for name, their_name in WEIGHT_NAMES.items():
        for i in range(cfg.n_layer) if "{i}" in name else [None]:
            w = theirs[their_name.format(i=i)]
            # GPT-2's layers store their matrices as [in, out] ("Conv1D");
            # PyTorch's nn.Linear wants [out, in], so those get transposed.
            if their_name.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
                w = w.t()
            ours[name.format(i=i)] = w.contiguous()
    model = GPT(cfg)
    model.load_state_dict(ours)
    return model.eval(), gpt2_tokenizer(folder)
