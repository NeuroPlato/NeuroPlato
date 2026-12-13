"""Building blocks shared by the tokenizer, the read-out and the generation head."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Fourier(nn.Module):
    """Fixed random Fourier features: x (..., din) -> (..., 2 n). The projection is a buffer stored with the weights."""

    def __init__(self, din: int, n: int):
        super().__init__()
        self.register_buffer("B", torch.zeros(din, n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = 2 * math.pi * x @ self.B
        return torch.cat((y.sin(), y.cos()), -1)


class TimeCode(nn.Module):
    """Latency in seconds after stimulus onset -> vector. No table over positions, so any latency can be coded."""

    def __init__(self, out: int, n: int = 16, hidden: int = 128):
        super().__init__()
        self.f = nn.ModuleList([Fourier(1, n), Fourier(1, n)])
        self.mlp = nn.Sequential(nn.Linear(4 * n, hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, t: torch.Tensor) -> torch.Tensor:  # P -> P x out
        t = t.float()[:, None]
        return self.mlp(torch.cat([f(t) for f in self.f], -1))


class QueryAttention(nn.Module):
    """Multi-head attention from a fixed set of learnable queries to a variable set of keys / values.

    Used twice: the sensor attention (queries read any number of sensors) and the read-out (queries read the latent
    sources of one time patch). Every key dimension is standardised over the keys that are present, which removes the
    component shared by all of them before the scores are computed.
    """

    def __init__(self, dq: int, dkey: int, dval: int, heads: int):
        super().__init__()
        self.heads, self.dk = heads, dq // heads
        self.key = nn.Linear(dkey, dq)
        self.value = nn.Linear(dval, dval, bias=False)
        self.out = nn.Linear(dval, dval)

    def weights(self, queries: torch.Tensor, keys: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """queries: M x dq; keys: (B x) N x dkey; present: B x N bool -> attention B x heads x M x N (rows sum to 1)."""
        k = self.key(keys)
        if k.dim() == 2:
            k = k[None].expand(len(present), -1, -1)
        m = present[..., None].to(k.dtype)
        count = m.sum(1, keepdim=True).clamp_min(1)
        mean = (k * m).sum(1, keepdim=True) / count
        sd = (((k - mean) * m).square().sum(1, keepdim=True) / count).add(1e-5).sqrt()
        k = (k - mean) / sd
        q = queries[None].unflatten(-1, (self.heads, self.dk)).transpose(1, 2)  # 1 x h x M x dk
        k = k.unflatten(-1, (self.heads, self.dk)).transpose(1, 2)  # B x h x N x dk
        a = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        return a.masked_fill(~present[:, None, None], float("-inf")).softmax(-1)


class FactorLayer(nn.Module):
    """Pre-norm Transformer layer with one feed-forward block per signal type; the attention is shared by all types."""

    def __init__(self, d: int, heads: int, signal_types: tuple[str, ...]):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for m in signal_types})

    def forward(self, x: torch.Tensor, signal_type: str) -> torch.Tensor:  # N x L x d
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, -1))
        y = v if x.shape[-2] == 1 else F.scaled_dot_product_attention(q, k, v)  # one token: the attention weight is 1
        x = x + self.proj(y.transpose(1, 2).flatten(-2))
        return x + self.ffn[signal_type](self.norm2(x))


class FactorBlock(nn.Module):
    """Attention over time within every latent source, then over the latent sources within every time patch."""

    def __init__(self, d: int, heads: int, signal_types: tuple[str, ...]):
        super().__init__()
        self.time = FactorLayer(d, heads, signal_types)
        self.space = FactorLayer(d, heads, signal_types)

    def forward(self, s: torch.Tensor, signal_type: str) -> torch.Tensor:  # B x K x P x d
        b, k, p, d = s.shape
        s = self.time(s.reshape(b * k, p, d), signal_type).reshape(b, k, p, d)
        s = self.space(s.transpose(1, 2).reshape(b * p, k, d), signal_type).reshape(b, p, k, d).transpose(1, 2)
        return s
