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

The defaults build GPT-2's design (2019). Later lessons add switches:
  lesson 3, the modern block: RMSNorm, SwiGLU, RoPE and grouped-query
            attention, as in Llama, DeepSeek, Qwen and Kimi (GPTConfig.modern)
  lesson 4, the KV cache: generation that doesn't redo work (KVCache)
  lesson 6, GPT-2's own weights: tied embeddings and the tanh GELU, so
            OpenAI's released model loads into this exact code
  lesson 8, mixture of experts: many small MLPs and a router (MoE)
  lesson 9, a modern chat model's own weights: biases on q/k/v only, a
            slower RoPE, a wider SwiGLU and a repetition penalty, so
            Qwen2.5 (2024) loads into this exact code
  lesson 11, the architecture study (docs/ARCHITECTURE_STUDY.md): QK-norm
            (OLMo 2, Qwen3), multi-head latent attention with a tiny KV
            cache (DeepSeek-V2/V3), and a JEPA-style side loss that predicts
            the meaning of the next few tokens (after LLM-JEPA, 2025)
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
    # Lesson 3. The defaults are GPT-2; GPTConfig.modern() switches to the
    # recipe used by Llama, DeepSeek, Qwen and Kimi.
    norm: str = "layernorm"  # "layernorm" or "rmsnorm"
    mlp: str = "gelu"        # "gelu", "swiglu", or "gelu_tanh" (GPT-2's original GELU formula)
    pos: str = "learned"     # "learned" (a table of position vectors) or "rope" (rotations)
    n_kv_head: int = 0       # heads that keep their own keys/values; 0 = all of them.
                             # Fewer = grouped-query attention (GQA), a smaller KV cache
    bias: bool = True        # modern models drop the bias vectors of linear layers
    # Lesson 6. GPT-2 uses one matrix both to read tokens in (tok_emb) and to
    # score them on the way out (lm_head): "tied embeddings".
    tie_embeddings: bool = False
    # Lesson 8. Mixture of experts: replace each MLP by moe_experts smaller
    # MLPs ("experts") and a router that sends every token to moe_top_k of
    # them. 0 = a normal (dense) MLP.
    moe_experts: int = 0
    moe_top_k: int = 2
    moe_shared: int = 0        # 1 = also one expert that every token uses (DeepSeek, Kimi)
    moe_aux: float = 0.01      # weight of the load-balancing loss
    # Lesson 9. Three numbers that Qwen2.5 sets differently from our defaults.
    qkv_bias: bool = False     # a bias on the query/key/value layer even when bias=False
    rope_base: float = 10000.0  # RoPE's slowest rotation; Qwen uses 1,000,000 for long texts
    mlp_hidden: int = 0        # width of the MLP's hidden layer; 0 = the usual rule
    # Lesson 11, the architecture study. All off by default, so every
    # checkpoint saved before them loads and behaves exactly as before.
    qk_norm: bool = False      # RMSNorm each query and key head before the dot product (OLMo 2, Qwen3)
    attn: str = "mha"          # "mha" (q/k/v heads, with GQA via n_kv_head) or "mla" (latent attention)
    mla_latent: int = 64       # MLA: numbers per token in the compressed key/value latent (what is cached)
    mla_rope_dim: int = 16     # MLA: size of the one shared, rotated key per token (also cached)
    jepa_weight: float = 0.0   # >0: add a JEPA side loss that predicts the next span's representation
    jepa_span: int = 8         # how many future tokens that span covers

    @classmethod
    def modern(cls, **kwargs) -> "GPTConfig":
        """The same size of model, built the way 2024-2025 open models are."""
        defaults = dict(norm="rmsnorm", mlp="swiglu", pos="rope", bias=False)
        return cls(**{**defaults, **kwargs})

    @classmethod
    def recommended(cls, **kwargs) -> "GPTConfig":
        """Lesson 11: what the architecture study found worth keeping at this
        size: the modern block plus QK-norm (docs/ARCHITECTURE_STUDY.md).
        It did best with a doubled learning rate (2e-3) and, on a text big
        enough not to repeat, dropout 0."""
        return cls.modern(**{"qk_norm": True, **kwargs})

    @property
    def kv_heads(self) -> int:
        return self.n_kv_head or self.n_head

    def kv_cache_numbers_per_token(self) -> int:
        """How many numbers the KV cache keeps for every token, summed over all
        layers. This is what limits how long a context (or how many users) one
        GPU can hold while generating; x2 for bytes in 16-bit floats."""
        if self.attn == "mla":
            per_layer = self.mla_latent + self.mla_rope_dim
        else:
            per_layer = 2 * self.kv_heads * (self.n_embd // self.n_head)
        return per_layer * self.n_layer

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    """
    LESSON 3. LayerNorm's simpler sibling, used by Llama, DeepSeek, Qwen and Kimi.

    LayerNorm does two things to each vector: subtracts its mean, then divides
    by its spread. RMSNorm skips the mean and only rescales the vector to a
    steady size (root-mean-square = 1), then multiplies by learned gains.
    It works as well in practice, with less computation.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(cfg: GPTConfig) -> nn.Module:
    if cfg.norm == "rmsnorm":
        return RMSNorm(cfg.n_embd)
    return nn.LayerNorm(cfg.n_embd, bias=cfg.bias)


def rope_tables(head_dim: int, max_len: int, base: float = 10000.0):
    """
    LESSON 3. Rotary position embedding (RoPE): the angles for every position.

    The numbers of a query or key vector are read as pairs, i.e. as points in
    2-D. At position p, pair i is rotated by the angle p * f_i, where f_i
    goes from fast (1 radian per position) to slow (1/10000). When a query at
    position p meets a key at position j, their dot product only depends on
    p - j: rotations encode *relative* distance, applied in every layer.
    """
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))  # [head_dim/2]
    angles = torch.outer(torch.arange(max_len).float(), freqs)                   # [max_len, head_dim/2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start: int = 0) -> torch.Tensor:
    """Rotate each pair (x1, x2) of x [B, heads, T, head_dim] by its position's angle."""
    T = x.size(2)
    cos, sin = cos[start: start + T], sin[start: start + T]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated.flatten(-2)


class KVCache:
    """
    LESSON 4. Remembers the keys and values of every token seen so far.

    When the model writes, each new token needs attention over all earlier
    tokens. Their keys and values never change (the past is fixed, and
    causal attention means old tokens never look at new ones), so we keep
    them instead of recomputing the whole sequence for every new token.
    One cache per layer.
    """

    def __init__(self):
        self.k = None   # [B, kv_heads, tokens so far, head_dim]
        self.v = None

    @property
    def length(self) -> int:
        return 0 if self.k is None else self.k.size(2)

    def append(self, k: torch.Tensor, v: torch.Tensor):
        """Add the newest keys/values and return all of them."""
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)
        return self.k, self.v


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
        assert cfg.n_head % cfg.kv_heads == 0, "n_head must be divisible by n_kv_head"
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.kv_heads
        self.head_dim = cfg.n_embd // cfg.n_head
        # One matrix makes q, k and v for all heads at once. With GQA
        # (lesson 3) there are fewer key/value heads than query heads.
        self.qkv = nn.Linear(cfg.n_embd, (cfg.n_head + 2 * self.n_kv_head) * self.head_dim,
                             bias=cfg.bias or cfg.qkv_bias)
        # After the heads are done, mix their outputs back together.
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Lesson 11: QK-norm. Rescale every query and key head to a steady
        # size before they meet, so attention scores can't drift to huge
        # values (which makes softmax pick one token and training spike).
        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else None

    def forward(self, x: torch.Tensor, return_attention: bool = False,
                rope: tuple | None = None, cache: KVCache | None = None):
        B, T, C = x.shape
        nh, nkv, hd = self.n_head, self.n_kv_head, self.head_dim
        start = cache.length if cache is not None else 0   # position of x's first token

        # 1. Make queries, keys and values for every token.
        q, k, v = self.qkv(x).split([nh * hd, nkv * hd, nkv * hd], dim=2)
        # 2. Split the numbers into heads: [B, heads, T, head_dim]
        q = q.view(B, T, nh, hd).transpose(1, 2)
        k = k.view(B, T, nkv, hd).transpose(1, 2)
        v = v.view(B, T, nkv, hd).transpose(1, 2)
        if self.q_norm is not None:   # lesson 11: QK-norm
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:   # lesson 3: rotate queries and keys by their positions
            q = apply_rope(q, *rope, start)
            k = apply_rope(k, *rope, start)
        if cache is not None:  # lesson 4: add to (and use) the keys/values of earlier tokens
            k, v = cache.append(k, v)
        if nkv != nh:          # GQA: each key/value head serves a group of query heads
            k = k.repeat_interleave(nh // nkv, dim=1)
            v = v.repeat_interleave(nh // nkv, dim=1)
        # Who may see whom: True where the query token (row) may look at the
        # key token (column). Row i is the token at position start + i, so it
        # sees keys 0 .. start + i: a lower-triangular grid, shifted by start.
        visible = torch.ones(T, k.size(2), dtype=torch.bool, device=x.device).tril(diagonal=start)

        if not return_attention:
            # Fast path: PyTorch's fused kernel computes exactly steps 3-6
            # below in one go (the same idea as FlashAttention in big models).
            # The written-out version is used whenever we want to *see* the
            # attention pattern, and it's the one worth reading.
            dropout = self.attn_dropout.p if self.training else 0.0
            if start == 0:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=visible, dropout_p=dropout)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            return self.resid_dropout(self.proj(out)), None

        # 3. Score every (query token, key token) pair. Dividing by
        #    sqrt(head_dim) keeps the scores in a range where softmax still
        #    gives useful gradients.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)               # [B, nh, T, T]

        # 4. Hide the future: a score of -inf becomes a weight of exactly 0.
        scores = scores.masked_fill(~visible, float("-inf"))

        # 5. Softmax turns each row of scores into weights that sum to 1.
        #    This [T, T] grid per head is the "attention pattern" that
        #    peek.py and the visual explainer draw.
        weights = F.softmax(scores, dim=-1)
        attention = weights.detach()

        # 6. Each token's output = weighted average of the values it attends to.
        out = self.attn_dropout(weights) @ v                             # [B, nh, T, head_dim]

        # 7. Glue the heads back together and mix them.
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))
        return out, attention


class LatentAttention(nn.Module):
    """
    LESSON 11. Multi-head latent attention (MLA), from DeepSeek-V2 and V3.

    While a model writes, every layer keeps the keys and values of every
    earlier token (the KV cache, lesson 4). For long texts that cache, not
    the weights, is what fills a GPU. GQA (lesson 3) shrinks it by sharing
    keys/values between heads. MLA shrinks it further in another way:

        each token is squeezed into one small "latent" vector c (mla_latent
        numbers), and only c is cached. Every head's key and value are
        rebuilt from c with two up-projections (W_uk, W_uv).

    RoPE doesn't survive that squeeze (a rotation that depends on position
    can't be folded into W_uk), so MLA adds a second, small part to every
    query and key that *is* rotated: one rotated key of mla_rope_dim numbers
    per token, shared by all heads, also cached ("decoupled RoPE").

    Cached per token per layer:  mla_latent + mla_rope_dim numbers
    (normal attention: 2 x n_embd; GQA: 2 x n_kv_head x head_dim).

    This version rebuilds the keys and values from the cache at every step,
    which is the easy-to-read way. DeepSeek also folds W_uk into the query
    ("weight absorption") so it never rebuilds them; the maths is the same.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        assert cfg.pos == "rope", "latent attention carries positions in its rotated part: use pos='rope'"
        assert cfg.mla_rope_dim % 2 == 0, "mla_rope_dim must be even (RoPE rotates pairs)"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.rope_dim = cfg.mla_rope_dim
        self.latent = cfg.mla_latent
        nh, hd, dr, dc = self.n_head, self.head_dim, self.rope_dim, self.latent
        self.q = nn.Linear(cfg.n_embd, nh * (hd + dr), bias=cfg.bias)   # each head: content part + rotated part
        self.down = nn.Linear(cfg.n_embd, dc + dr, bias=cfg.bias)       # token -> latent c, plus the shared rotated key
        self.latent_norm = RMSNorm(dc)
        self.up_k = nn.Linear(dc, nh * hd, bias=False)                  # c -> every head's key
        self.up_v = nn.Linear(dc, nh * hd, bias=False)                  # c -> every head's value
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False,
                rope: tuple | None = None, cache: KVCache | None = None):
        B, T, C = x.shape
        nh, hd, dr, dc = self.n_head, self.head_dim, self.rope_dim, self.latent
        start = cache.length if cache is not None else 0

        q = self.q(x).view(B, T, nh, hd + dr).transpose(1, 2)             # [B, nh, T, hd + dr]
        q_content, q_rot = q.split([hd, dr], dim=-1)
        c, k_rot = self.down(x).split([dc, dr], dim=-1)
        c = self.latent_norm(c).unsqueeze(1)                              # [B, 1, T, dc]   cached
        k_rot = k_rot.unsqueeze(1)                                        # [B, 1, T, dr]   cached
        q_rot = apply_rope(q_rot, *rope, start)
        k_rot = apply_rope(k_rot, *rope, start)
        if cache is not None:     # the cache holds only c and the rotated key: tiny
            c, k_rot = cache.append(c, k_rot)
        S = c.size(2)
        k_content = self.up_k(c).view(B, S, nh, hd).transpose(1, 2)        # rebuild every head's key...
        v = self.up_v(c).view(B, S, nh, hd).transpose(1, 2)                # ...and value from the latent
        q = torch.cat([q_content, q_rot], dim=-1)
        k = torch.cat([k_content, k_rot.expand(B, nh, S, dr)], dim=-1)
        visible = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=start)

        if not return_attention:
            dropout = self.attn_dropout.p if self.training else 0.0
            if start == 0:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=visible, dropout_p=dropout)
            attention = None
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd + dr)
            weights = F.softmax(scores.masked_fill(~visible, float("-inf")), dim=-1)
            attention = weights.detach()
            out = self.attn_dropout(weights) @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out)), attention


class MLP(nn.Module):
    """
    A small two-layer network applied to every token separately.

    Attention moves information *between* tokens; the MLP then processes what
    each token has gathered. Most of a model's parameters (and much of its
    stored "knowledge") live in these layers. The hidden layer is 4x wider
    than the model, a convention that goes back to the original 2017 paper.
    """

    def __init__(self, cfg: GPTConfig, hidden: int | None = None):
        super().__init__()
        hidden = hidden or cfg.mlp_hidden or 4 * cfg.n_embd
        self.up = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.down = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)
        self.approximate = cfg.mlp == "gelu_tanh"

    def forward(self, x):
        # GPT-2 was trained with a tanh approximation of GELU; to run its
        # weights exactly (lesson 6) we use the same formula.
        approximate = "tanh" if self.approximate else "none"
        return self.dropout(self.down(F.gelu(self.up(x), approximate=approximate)))


class SwiGLU(nn.Module):
    """
    LESSON 3. The MLP of Llama, DeepSeek, Qwen and Kimi.

    Two parallel projections instead of one: a "gate" (passed through SiLU,
    a smooth cousin of GELU) multiplies the "up" projection element by
    element, so the network can switch each hidden feature on or off depending
    on the input. Three matrices instead of two, so the hidden layer is made
    8/3 as wide (instead of 4x) to keep the parameter count the same.
    """

    def __init__(self, cfg: GPTConfig, hidden: int | None = None):
        super().__init__()
        hidden = hidden or cfg.mlp_hidden or swiglu_width(cfg.n_embd)
        self.gate = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.up = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.down = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


def swiglu_width(n_embd: int) -> int:
    return 8 * ((8 * n_embd // 3 + 7) // 8)  # 8/3 x width, rounded up to a multiple of 8


class MoE(nn.Module):
    """
    LESSON 8. Mixture of experts, as in DeepSeek-V3, Kimi K2, Qwen3-MoE and Mixtral.

    Instead of one MLP that every token goes through, there are several
    smaller MLPs, the "experts", and a router: a linear layer that scores
    every expert for every token. Each token goes only to its top_k experts,
    and their outputs are mixed with the router's weights.

    Each expert here is 1/top_k as wide as the dense MLP, so a token does
    about the same arithmetic as before, while the model holds
    n_experts/top_k times more MLP parameters. That's the trick behind
    DeepSeek-V3: 671B parameters, of which only 37B are used per token.

    Left alone, a router tends to send everything to a few favourite
    experts. A small extra loss (from the Switch Transformer paper) pushes
    it to spread tokens evenly.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.top_k = cfg.moe_top_k
        make = SwiGLU if cfg.mlp == "swiglu" else MLP
        dense = swiglu_width(cfg.n_embd) if cfg.mlp == "swiglu" else 4 * cfg.n_embd
        hidden = max(8, dense // cfg.moe_top_k)
        self.experts = nn.ModuleList([make(cfg, hidden) for _ in range(cfg.moe_experts)])
        self.shared = make(cfg, hidden) if cfg.moe_shared else None
        self.router = nn.Linear(cfg.n_embd, cfg.moe_experts, bias=False)
        self.aux_loss = None     # set by forward, added to the loss while training
        self.last_choice = None  # [B, T, top_k] the experts each token went to (moe_lab.py)

    def forward(self, x):
        B, T, C = x.shape
        flat = x.reshape(-1, C)                                   # every token in the batch
        probs = F.softmax(self.router(flat), dim=-1)              # [tokens, experts]
        weights, chosen = probs.topk(self.top_k, dim=-1)          # each token's top_k experts
        weights = weights / weights.sum(-1, keepdim=True)         # mix them, summing to 1
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            rows, slot = (chosen == e).nonzero(as_tuple=True)     # the tokens that picked expert e
            if rows.numel():
                out.index_add_(0, rows, weights[rows, slot, None] * expert(flat[rows]))
        if self.shared is not None:                               # DeepSeek-style: one expert for all
            out = out + self.shared(flat)
        # Load balancing: (share of tokens sent to e) x (average router probability
        # of e), summed. It is smallest when both are even across experts.
        n = len(self.experts)
        share = F.one_hot(chosen, n).float().sum(1).mean(0) / self.top_k
        self.aux_loss = n * (share * probs.mean(0)).sum()
        self.last_choice = chosen.view(B, T, self.top_k).detach()
        return out.view(B, T, C)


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
        self.ln1 = make_norm(cfg)
        self.attn = LatentAttention(cfg) if cfg.attn == "mla" else CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        if cfg.moe_experts:
            self.mlp = MoE(cfg)
        else:
            self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else MLP(cfg)

    def forward(self, x, return_attention: bool = False, rope=None, cache=None):
        attn_out, attention = self.attn(self.ln1(x), return_attention, rope, cache)
        x = x + attn_out              # tokens share information
        x = x + self.mlp(self.ln2(x))  # each token processes what it gathered
        return x, attention


class GPT(nn.Module):
    """The whole model: embeddings -> n_layer blocks -> scores for the next token."""

    def __init__(self, cfg: GPTConfig, random_init: bool = True):
        super().__init__()
        self.cfg = cfg
        # A lookup table: token id -> vector of n_embd learned numbers.
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        if cfg.pos == "rope":
            # Lesson 3: no position table. Positions are applied inside
            # attention, by rotating queries and keys (see rope_tables).
            rotated = cfg.mla_rope_dim if cfg.attn == "mla" else cfg.n_embd // cfg.n_head
            cos, sin = rope_tables(rotated, cfg.block_size, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            # Attention by itself has no sense of order ("dog bites man" and
            # "man bites dog" would look alike), so each position 0..block_size-1
            # also gets a learned vector that is added to the token's vector.
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_norm(cfg)
        # Turns each final vector into one score ("logit") per vocabulary entry.
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:  # lesson 6: the same weights in and out
            self.lm_head.weight = self.tok_emb.weight
        # Lesson 11: the JEPA side loss's predictor (see jepa_loss).
        self.jepa_head = None
        if cfg.jepa_weight > 0:
            self.jepa_head = nn.Sequential(nn.Linear(cfg.n_embd, cfg.n_embd, bias=False), nn.SiLU(),
                                           nn.Linear(cfg.n_embd, cfg.n_embd, bias=False))

        if not random_init:  # weights about to be loaded from a file: skip the dice rolls
            return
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

    def jepa_loss(self, h: torch.Tensor) -> torch.Tensor:
        """
        LESSON 11. A JEPA-style side loss (Joint-Embedding Predictive
        Architecture, LeCun's idea; LLM-JEPA, Huang, LeCun & Balestriero 2025).

        Next-token loss asks for the exact next token. JEPA asks for the
        *meaning* of what comes next instead: from the model's final vector
        at position t, a small predictor guesses the average final vector of
        the next jepa_span positions (t+1 .. t+span). It is scored by cosine
        similarity, in representation space, not in words.

        The target is detached (no gradient flows into it), as in BYOL and
        I-JEPA, so the model can't cheat by making every vector the same:
        the targets are shaped by the next-token loss alone.

        h: [B, T, C] final hidden vectors (after the last norm).
        """
        span = self.cfg.jepa_span
        B, T, C = h.shape
        if T <= span:
            return h.new_zeros(())
        target = h.detach()
        sums = target.cumsum(1)                                     # running totals along the text
        sums = torch.cat([sums.new_zeros(B, 1, C), sums], dim=1)    # sums[:, i] = total of positions < i
        future = (sums[:, span + 1:] - sums[:, 1:T - span + 1]) / span   # mean of t+1..t+span, t = 0..T-span-1
        guess = self.jepa_head(h[:, : T - span])
        return (1 - F.cosine_similarity(guess, future, dim=-1)).mean()

    def active_params(self) -> int:
        """Parameters used for one token: with MoE, only top_k experts per block run."""
        total = self.num_params()
        for block in self.blocks:
            if isinstance(block.mlp, MoE):
                per_expert = sum(p.numel() for p in block.mlp.experts[0].parameters())
                total -= per_expert * (len(block.mlp.experts) - block.mlp.top_k)
        return total

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                return_attention: bool = False, caches: list[KVCache] | None = None):
        """
        idx:     [B, T] token ids
        targets: [B, T] the correct next token at every position (training only)
        caches:  one KVCache per block (lesson 4): idx then holds only the
                 *new* tokens, and the caches supply everything before them

        Returns (logits, loss, attention):
            logits    [B, T, vocab]  scores for the next token after each position
            loss      a single number: how wrong the predictions were (or None)
            attention list of [B, n_head, T, T], one per block (or None)
        """
        B, T = idx.shape
        start = caches[0].length if caches else 0
        if start + T > self.cfg.block_size:
            raise ValueError(f"sequence of {start + T} tokens is longer than block_size={self.cfg.block_size}")

        x = self.tok_emb(idx)                                   # [B, T, C]
        rope = None
        if self.cfg.pos == "rope":
            rope = (self.rope_cos, self.rope_sin)
        else:
            x = x + self.pos_emb(torch.arange(start, start + T, device=idx.device))
        x = self.drop(x)

        attention_maps = [] if return_attention else None
        for i, block in enumerate(self.blocks):
            x, attention = block(x, return_attention, rope, caches[i] if caches else None)
            if return_attention:
                attention_maps.append(attention)

        x = self.ln_f(x)
        logits = self.lm_head(x)                                # [B, T, vocab]

        loss = None
        if targets is not None:
            # Cross-entropy = -log(probability the model gave to the right token),
            # averaged over every position in the batch. A model that guesses
            # uniformly among 65 characters scores ln(65) = 4.17.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if self.training and self.cfg.moe_experts:
                # Lesson 8: nudge the routers to use all their experts.
                aux = sum(block.mlp.aux_loss for block in self.blocks) / len(self.blocks)
                loss = loss + self.cfg.moe_aux * aux
            if self.training and self.jepa_head is not None:
                # Lesson 11: plus the JEPA side loss. Reported loss stays pure
                # next-token loss in eval mode, so runs compare fairly.
                self.last_jepa = self.jepa_loss(x)
                loss = loss + self.cfg.jepa_weight * self.last_jepa
        return logits, loss, attention_maps

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int | None = None, use_cache: bool = True,
                 top_p: float | None = None, repetition_penalty: float = 1.0, with_probs: bool = False):
        """
        Write text one token at a time. Yields each new token id as soon as
        it is chosen, so callers can print it immediately. With with_probs,
        yields (id, probabilities): the model's own chance for every token
        in the vocabulary, before temperature, top-k and top-p reshape them
        (the chat window shows them, lesson 10).

        This loop is all that "generation" is, for every LLM:
            1. run the model on everything so far
            2. take the scores for the *last* position
            3. turn scores into probabilities, pick one token
            4. append it and repeat

        With use_cache (lesson 4), step 1 runs only the newest token: the
        keys and values of all earlier tokens are kept in a KVCache.

        repetition_penalty > 1 (lesson 9) makes every token that is already
        in the text a little less likely, so a small model doesn't get stuck
        saying the same thing again and again.
        """
        block = self.cfg.block_size
        caches = None
        for _ in range(max_new_tokens):
            if not use_cache:
                # Recompute everything, every time. The model can only see
                # the last block_size tokens.
                logits, _, _ = self(idx[:, -block:])
            elif caches is None:
                # First step: run the prompt once and fill the caches.
                caches = [KVCache() for _ in self.blocks]
                logits, _, _ = self(idx[:, -block:], caches=caches)
            else:
                # Every later step: only the newest token goes through the model.
                logits, _, _ = self(idx[:, -1:], caches=caches)
            scores = logits[:, -1, :]
            if repetition_penalty != 1.0:
                scores = penalize_repeats(scores, idx, repetition_penalty)
            next_id = sample_next(scores, temperature, top_k, top_p)
            idx = torch.cat([idx, next_id], dim=1)
            if with_probs:
                yield int(next_id[0, 0]), F.softmax(scores.float(), dim=-1)[0]
            else:
                yield int(next_id[0, 0])
            if caches is not None and caches[0].length >= block:
                # The window is full. Positions are baked into the cached keys,
                # so start a fresh cache from the most recent 3/4 of the window
                # (one slower step now and then, instead of every step).
                caches = [KVCache() for _ in self.blocks]
                self(idx[:, -(block * 3 // 4) - 1: -1], caches=caches)


def penalize_repeats(logits: torch.Tensor, idx: torch.Tensor, penalty: float) -> torch.Tensor:
    """
    LESSON 9. Make the tokens already in the text less likely.

    A token's score is divided by the penalty if it is positive and
    multiplied by it if it is negative, so it always moves down. Every token
    that appears anywhere in idx gets this once, however often it appears
    (the rule from the CTRL paper, which Hugging Face uses too).
    """
    seen = logits.gather(-1, idx)
    seen = torch.where(seen > 0, seen / penalty, seen * penalty)
    return logits.scatter(-1, idx, seen)


def next_token_probs(logits: torch.Tensor, temperature: float = 1.0,
                     top_k: int | None = None, top_p: float | None = None) -> torch.Tensor:
    """
    Scores -> probabilities.

    temperature < 1 sharpens the distribution (safer, more repetitive),
    temperature > 1 flattens it (more surprising, more mistakes).
    top_k keeps only the k most likely tokens and renormalises.
    top_p ("nucleus sampling", lesson 6) keeps the fewest most-likely tokens
    whose probabilities add up to p: few candidates when the model is sure,
    many when it isn't.
    """
    logits = logits / max(temperature, 1e-6)
    if top_k is not None and top_k < logits.size(-1):
        kth_best = torch.topk(logits, top_k).values[..., -1, None]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_probs, order = probs.sort(dim=-1, descending=True)
        before = sorted_probs.cumsum(-1) - sorted_probs   # total of the tokens ranked above
        sorted_probs[before >= top_p] = 0.0               # already reached p without them
        probs = torch.zeros_like(probs).scatter(-1, order, sorted_probs)
        probs = probs / probs.sum(-1, keepdim=True)
    return probs


def sample_next(logits: torch.Tensor, temperature: float = 1.0,
                top_k: int | None = None, top_p: float | None = None) -> torch.Tensor:
    """Pick one token per row: [B, vocab] scores -> [B, 1] ids."""
    if temperature == 0:  # greedy: always take the single most likely token
        return logits.argmax(dim=-1, keepdim=True)
    probs = next_token_probs(logits, temperature, top_k, top_p)
    return torch.multinomial(probs, num_samples=1)
