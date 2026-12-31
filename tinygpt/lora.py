"""
LESSON 10. LoRA (low-rank adaptation; Hu et al., Microsoft, 2021): teach a big
model something new by training a tiny add-on instead of the whole model.

Fine-tuning normally changes every number in every layer. For Qwen2.5-0.5B
that's 494 million numbers, and AdamW keeps two more for each one while it
trains: about 8 GB of memory, more than most laptops have.

LoRA freezes the model. Next to a layer's big table W (out x in) it learns two
thin ones, A (r x in) and B (out x r), with r small (16):

    y = W x                         before
    y = W x + (alpha / r) * B A x   with LoRA

B A has the same shape as W, so it is a change to W, but one made of only
r * (in + out) numbers. For a 896 x 896 layer and r = 16 that's 28,672
instead of 802,816: 3.6% of it. B starts at zero, so at step 0 the model is
exactly the original; training moves A and B only.

Why so few numbers can be enough: fine-tuning for one small job turns out to
change W in only a few directions (the change has "low rank"), and r = 16
directions is plenty for a style, a name or a few facts.

When training is done, merge_lora adds the change into W for good
(W <- W + scale * B A), so the result is a normal checkpoint: chat.py and
chat_app.py load it like any other, and it runs exactly as fast.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# The Linear layers inside each block (tinygpt/model.py): attention's qkv and
# proj, and the MLP's gate, up and down. lm_head and the token table are left
# alone: they're huge (151,936 rows) and rarely need to change.
TARGETS = ("qkv", "proj", "gate", "up", "down")


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank change B @ A."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.rank, self.scale = rank, alpha / rank
        # A starts random and B at zero (as in the paper): B @ A = 0, so the
        # model starts exactly where it was. The add-on trains in float32
        # even when the model is kept in bfloat16 (--half), for precision.
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # what nn.Linear does for its own weights
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        change = (self.drop(x).to(self.A.dtype) @ self.A.T) @ self.B.T   # [.., r] then [.., out]
        return self.base(x) + (self.scale * change).to(x.dtype)

    def delta(self) -> torch.Tensor:
        """The change to the base weight, as a full (out x in) table."""
        return self.scale * (self.B @ self.A)


def add_lora(model: nn.Module, rank: int = 16, alpha: float = 32.0, dropout: float = 0.0,
             targets: tuple[str, ...] = TARGETS) -> list[nn.Parameter]:
    """Freeze the whole model, wrap the target layers, return the trainable numbers."""
    for p in model.parameters():
        p.requires_grad_(False)
    for block in model.blocks:
        for parent in (block.attn, block.mlp):
            for name in targets:
                layer = getattr(parent, name, None)
                if isinstance(layer, nn.Linear):
                    setattr(parent, name, LoRALinear(layer, rank, alpha, dropout))
    return [p for p in model.parameters() if p.requires_grad]


def lora_layers(model: nn.Module):
    """(parent module, attribute name, LoRALinear) for every wrapped layer."""
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                yield parent, name, child


@torch.no_grad()
def merge_lora(model: nn.Module) -> nn.Module:
    """W <- W + scale * B A in every wrapped layer, then remove the wrappers.
    The model is an ordinary GPT again, with the lesson baked in."""
    for parent, name, layer in list(lora_layers(model)):
        w = layer.base.weight
        w.copy_((w.float() + layer.delta()).to(w.dtype))
        setattr(parent, name, layer.base)
    return model


def lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Just the add-on's numbers (A and B of every layer): a few MB."""
    return {k: v for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}
