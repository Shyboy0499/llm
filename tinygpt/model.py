"""
A complete GPT-style transformer, small enough to read in one sitting.

This is the same family of model as GPT, Claude, DeepSeek and Kimi: a
"decoder-only transformer" that reads a sequence of tokens and predicts the
next one. The big models differ in size and in some refinements (see
docs/GUIDE.md, chapter 7), not in the basic shape you see here.

The data flow, top to bottom:

    token ids          [B, T]          B = batch size, T = sequence length
      |  token embedding + position embedding
      v
    vectors            [B, T, C]       C = n_embd (each token is now C numbers)
      |  Block 1:  x = x + Attention(LayerNorm(x))   <- tokens talk to each other
      |            x = x + MLP(LayerNorm(x))         <- each token "thinks" alone
      |  Block 2 ... Block n_layer (same thing, own weights)
      v
    final LayerNorm, then a Linear layer ("lm_head")
      v
    logits             [B, T, vocab]   a score for every possible next token

Read the classes in this order: CausalSelfAttention -> MLP -> Block -> GPT.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65    # how many different tokens exist
    block_size: int = 128   # context length: the most tokens the model can see at once
    n_layer: int = 4        # how many transformer blocks are stacked
    n_head: int = 4         # attention heads per block (they run in parallel)
    n_embd: int = 128       # width: how many numbers describe each token
    dropout: float = 0.1    # randomly zero some activations while training (regularisation)

    def to_dict(self) -> dict:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """
    The one place where tokens exchange information.

    Every token produces three vectors from its own embedding:
        query (q): "what am I looking for?"
        key   (k): "what do I contain?"
        value (v): "what will I hand over if you pick me?"

    Token i compares its query with every key (a dot product = similarity),
    turns those scores into weights that sum to 1 (softmax), and takes the
    weighted average of the values. "Causal" means token i may only look at
    tokens 0..i, never the future: that's what makes next-token prediction
    an honest task.

    With n_head heads, this happens n_head times in parallel on smaller
    slices of the vector, so different heads can learn different habits
    (in the trained model, one head looks almost only at the previous
    character, another at the line break that starts each speech).
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # One matrix makes q, k and v for all heads at once (3 * n_embd outputs).
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        # After the heads are done, mix their outputs back together.
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Lower-triangular matrix of True: row i is allowed to see columns 0..i.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.block_size, cfg.block_size),
                             persistent=False)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        B, T, C = x.shape

        # 1. Make queries, keys and values for every token.
        q, k, v = self.qkv(x).split(C, dim=2)                       # 3 x [B, T, C]
        # 2. Split the C numbers into n_head groups: [B, n_head, T, head_dim]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if not return_attention:
            # Fast path: PyTorch's fused kernel computes exactly steps 3-6
            # below in one go (the same idea as FlashAttention in big models).
            # The written-out version is used whenever we want to *see* the
            # attention pattern, and it's the one worth reading.
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.attn_dropout.p if self.training else 0.0)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            return self.resid_dropout(self.proj(out)), None

        # 3. Score every (query token, key token) pair. Dividing by
        #    sqrt(head_dim) keeps the scores in a range where softmax still
        #    gives useful gradients.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, nh, T, T]

        # 4. Hide the future: a score of -inf becomes a weight of exactly 0.
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))

        # 5. Softmax turns each row of scores into weights that sum to 1.
        #    This [T, T] grid per head is the "attention pattern" that
        #    peek.py and the visual explainer draw.
        weights = F.softmax(scores, dim=-1)
        attention = weights.detach()

        # 6. Each token's output = weighted average of the values it attends to.
        out = self.attn_dropout(weights) @ v                         # [B, nh, T, head_dim]

        # 7. Glue the heads back together and mix them.
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))
        return out, attention


class MLP(nn.Module):
    """
    A small two-layer network applied to every token separately.

    Attention moves information *between* tokens; the MLP then processes what
    each token has gathered. Most of a model's parameters (and much of its
    stored "knowledge") live in these layers. The hidden layer is 4x wider
    than the model, a convention that goes back to the original 2017 paper.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.up = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.down = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.down(F.gelu(self.up(x))))


class Block(nn.Module):
    """
    One transformer block = attention + MLP, each wrapped in a residual
    connection ("x = x + ...").

    Think of x as a running stream of information for each token. Each
    sub-layer reads the stream (after LayerNorm rescales it to a stable
    range) and *adds* its contribution back. Because nothing is overwritten,
    gradients flow easily through many stacked blocks during training.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, return_attention: bool = False):
        attn_out, attention = self.attn(self.ln1(x), return_attention)
        x = x + attn_out              # tokens share information
        x = x + self.mlp(self.ln2(x))  # each token processes what it gathered
        return x, attention


class GPT(nn.Module):
    """The whole model: embeddings -> n_layer blocks -> scores for the next token."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        # A lookup table: token id -> vector of n_embd learned numbers.
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # Attention by itself has no sense of order ("dog bites man" and
        # "man bites dog" would look alike), so each position 0..block_size-1
        # also gets a learned vector that is added to the token's vector.
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # Turns each final vector into one score ("logit") per vocabulary entry.
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # GPT-2 trick: shrink the layers that write into the residual stream,
        # so the stream doesn't grow too large as blocks are stacked.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        # Start from small random numbers. Training will shape them.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                return_attention: bool = False):
        """
        idx:     [B, T] token ids
        targets: [B, T] the correct next token at every position (training only)

        Returns (logits, loss, attention):
            logits    [B, T, vocab]  scores for the next token after each position
            loss      a single number: how wrong the predictions were (or None)
            attention list of [B, n_head, T, T], one per block (or None)
        """
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence of {T} tokens is longer than block_size={self.cfg.block_size}")

        positions = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)   # [B, T, C]
        x = self.drop(x)

        attention_maps = [] if return_attention else None
        for block in self.blocks:
            x, attention = block(x, return_attention)
            if return_attention:
                attention_maps.append(attention)

        x = self.ln_f(x)
        logits = self.lm_head(x)                          # [B, T, vocab]

        loss = None
        if targets is not None:
            # Cross-entropy = -log(probability the model gave to the right token),
            # averaged over every position in the batch. A model that guesses
            # uniformly among 65 characters scores ln(65) = 4.17.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, attention_maps

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int | None = None):
        """
        Write text one token at a time. Yields each new token id as soon as
        it is chosen, so callers can print it immediately.

        This loop is all that "generation" is, for every LLM:
            1. run the model on everything so far
            2. take the scores for the *last* position
            3. turn scores into probabilities, pick one token
            4. append it and repeat
        """
        for _ in range(max_new_tokens):
            # The model can only see the last block_size tokens.
            context = idx[:, -self.cfg.block_size:]
            logits, _, _ = self(context)
            next_id = sample_next(logits[:, -1, :], temperature, top_k)
            idx = torch.cat([idx, next_id], dim=1)
            yield int(next_id[0, 0])


def next_token_probs(logits: torch.Tensor, temperature: float = 1.0,
                     top_k: int | None = None) -> torch.Tensor:
    """
    Scores -> probabilities.

    temperature < 1 sharpens the distribution (safer, more repetitive),
    temperature > 1 flattens it (more surprising, more mistakes).
    top_k keeps only the k most likely tokens and renormalises.
    """
    logits = logits / max(temperature, 1e-6)
    if top_k is not None and top_k < logits.size(-1):
        kth_best = torch.topk(logits, top_k).values[..., -1, None]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    return F.softmax(logits, dim=-1)


def sample_next(logits: torch.Tensor, temperature: float = 1.0,
                top_k: int | None = None) -> torch.Tensor:
    """Pick one token per row: [B, vocab] scores -> [B, 1] ids."""
    if temperature == 0:  # greedy: always take the single most likely token
        return logits.argmax(dim=-1, keepdim=True)
    probs = next_token_probs(logits, temperature, top_k)
    return torch.multinomial(probs, num_samples=1)
