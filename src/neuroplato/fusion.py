"""Cross-view fusion of the XM models (configuration key ``fusion``).

A *view* is one recording of one source. Every view passes through the tokenizer and the shared Transformer as before;
its final token grid (latent sources x time patches, fMRI patch tokens or calcium patch tokens) receives a code of its
signal type and of its slot, the tokens of all views are mixed by a few Transformer layers, and an attention probe
(learnable queries) reads them into one vector of the shared space. The embedding of a set of views is

    z = mean over views of the latency read-out (``LatencyReadout``)  +  probe(fused tokens)

A single recording is the case of one view in slot 0, which is how every embedding of an XM model is computed.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

MOUSE_TYPES = ("spikes", "calcium")  # signal types recorded in mice only


class FusionBlock(nn.Module):
    """Pre-norm self-attention and MLP over the tokens of all views; absent tokens are masked out."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:  # B x N x d, B x 1 x 1 x N (0 / -inf)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.o(y.transpose(1, 2).flatten(-2))
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Probe(nn.Module):
    """Attention pooling: ``probes`` learnable queries read the fused tokens -> one vector of the shared space."""

    def __init__(self, d: int, out: int, heads: int, probes: int):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(1, probes, d))
        self.ln, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.proj = nn.Linear(probes * d, out)

    def forward(self, tokens: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        t = self.ln(tokens)
        x = self.attn(self.q.expand(len(t), -1, -1).to(t.dtype), t, t, key_padding_mask=~keep, need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return self.proj(x.flatten(1))


class Fusion(nn.Module):
    def __init__(self, d: int, out: int, cfg: dict):
        super().__init__()
        self.types = list(cfg["types"])
        self.mouse_groups = set(cfg.get("mouse_groups", ()))
        self.type_emb = nn.Parameter(torch.zeros(len(self.types), d))
        self.slot_emb = nn.Parameter(torch.zeros(cfg["views"], d))
        self.blocks = nn.ModuleList([FusionBlock(d, cfg["heads"]) for _ in range(cfg["layers"])])
        self.norm = nn.LayerNorm(d)
        self.probe = Probe(d, out, cfg["heads"], cfg["probes"])

    @property
    def max_views(self) -> int:
        return self.slot_emb.shape[0]

    def view_type(self, signal_type: str, group: str) -> str:
        """Type code of a view: the signal type, except that all mouse recordings share the code ``mouse``."""
        mouse = group in self.mouse_groups or signal_type in MOUSE_TYPES
        return "mouse" if mouse else signal_type

    def forward(
        self, views: list[tuple[torch.Tensor, torch.Tensor, str]], present: torch.Tensor | None = None
    ) -> torch.Tensor:
        """views: [(tokens B x N_v x d, keep B x N_v bool, type)] in slots 0, 1, ...; present: optional B x V bool -> B x out."""
        if len(views) > self.max_views:
            raise ValueError(f"at most {self.max_views} views can be fused, got {len(views)}")
        toks, keeps = [], []
        for v, (g, keep, ty) in enumerate(views):
            toks.append(g + (self.type_emb[self.types.index(ty)] + self.slot_emb[v]).to(g.dtype))
            keeps.append(keep if present is None else keep & present[:, v : v + 1])
        x, keep = torch.cat(toks, 1), torch.cat(keeps, 1)
        keep = keep | ~keep.any(1, keepdim=True)
        bias = torch.zeros(keep.shape, dtype=torch.float32, device=x.device).masked_fill(~keep, float("-inf"))[
            :, None, None
        ]
        for blk in self.blocks:
            x = blk(x, bias)
        return self.probe(self.norm(x), keep).float()
