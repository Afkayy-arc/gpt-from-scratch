"""A decoder-only transformer, small enough to read in one sitting.

Pre-norm blocks with RMSNorm, causal self-attention written out by hand (no fused kernels, so it runs on
any backend, DirectML included), a tanh-GELU MLP, learned positions and tied input/output embeddings.
web/gpt.js implements the same forward pass in plain JavaScript.
"""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab: int = 4096
    context: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.heads = c.heads
        self.norm1, self.norm2 = RMSNorm(c.dim), RMSNorm(c.dim)
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.proj = nn.Linear(c.dim, c.dim, bias=False)
        self.up = nn.Linear(c.dim, 4 * c.dim, bias=False)
        self.down = nn.Linear(4 * c.dim, c.dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // self.heads) + mask[:t, :t]
        x = x + self.proj((att.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate="tanh"))


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.tok = nn.Embedding(c.vocab, c.dim)
        self.pos = nn.Embedding(c.context, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.dim)
        # Additive mask: -1e4 instead of -inf keeps softmax finite on every backend.
        self.register_buffer("mask", torch.full((c.context, c.context), -1e4).triu(1), persistent=False)
        self.apply(self._init)
        for b in self.blocks:  # residual writes scaled down so the stream doesn't grow with depth (GPT-2)
            for w in (b.proj.weight, b.down.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for block in self.blocks:
            x = block(x, self.mask)
        logits = self.norm(x) @ self.tok.weight.T  # tied embeddings
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, steps: int, temperature: float = 0.8, top_k: int = 40,
                 stop: int | None = None) -> torch.Tensor:
        for _ in range(steps):
            logits = self(idx[:, -self.config.context:])[0][:, -1] / max(temperature, 1e-5)
            kth = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
            nxt = torch.multinomial(logits.masked_fill(logits < kth, -1e4).softmax(-1), 1)
            idx = torch.cat([idx, nxt], 1)
            if stop is not None and nxt.item() == stop:
                break
        return idx

    def checkpoint(self) -> dict:
        # .cpu(): DirectML tensors otherwise pickle as numpy, which torch.load(weights_only=True) rejects
        return {"config": asdict(self.config), "model": {k: v.cpu() for k, v in self.state_dict().items()}}

    @classmethod
    def from_checkpoint(cls, ck: dict) -> "GPT":
        m = cls(Config(**ck["config"]))
        m.load_state_dict(ck["model"])
        return m
