"""Heads on the shared space: the latency-conditioned read-out (brain -> embedding), the image tower (image -> embedding)
and the generation head (embedding -> recording)."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import TimeCode
from .tokenizer import Readout


class LatencyReadout(nn.Module):
    """Read-out vectors of the tokenizer -> one embedding of the shared space.

    The weight of a time patch is generated from its latency (``rank`` temporal basis functions), so patches without
    data are left out and no table over patch positions exists. fMRI, which has no time axis, uses a learned table.
    """

    def __init__(self, patches: int, din: int, out: int, rank: int):
        super().__init__()
        self.ln = nn.LayerNorm(din)
        self.alpha = TimeCode(rank)
        self.alpha_f = nn.Parameter(torch.zeros(patches, rank))
        self.lin = nn.Linear(rank * din, out)

    def forward(self, r: Readout) -> torch.Tensor:
        x = self.ln(r.tokens)
        b = len(x)
        if r.latency is None:
            a = self.alpha_f[None].expand(b, -1, -1)
        else:
            a = self.alpha(r.latency)[None].expand(b, -1, -1)
            if r.patch_present is not None:
                a = a * r.patch_present[..., None]
        y = torch.einsum("bpr,bpd->brd", a.to(x.dtype), x) / math.sqrt(x.shape[1])
        return self.lin(y.flatten(1))


class _Branch(nn.Module):
    def __init__(self, cin: int, w: int, bottleneck: int, heads: int, groups: list[str]):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, w))
        blk = lambda i, o, k: nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.GroupNorm(32, o), nn.GELU())
        self.res = nn.Sequential(blk(w, bottleneck, 1), blk(bottleneck, bottleneck, 3), blk(bottleneck, w, 1))
        self.pool_q = nn.ParameterDict({g: nn.Parameter(torch.zeros(heads, w // heads)) for g in groups})

    def forward(self, g: torch.Tensor, group: str) -> torch.Tensor:  # B x H x W x C -> B x w
        x = self.inp(g).permute(0, 3, 1, 2)
        x = x + self.res(x)
        q = self.pool_q[group]
        B, C = x.shape[:2]
        h = q.shape[0]
        xs = x.flatten(2).reshape(B, h, C // h, -1)  # B x heads x d x positions
        logits = torch.einsum("bhdp,hd->bhp", xs.float(), q.float()) / (C // h) ** 0.5
        return torch.einsum("bhdp,bhp->bhd", xs, logits.softmax(-1).to(xs.dtype)).reshape(B, C)


class ImageTower(nn.Module):
    """Patch features of a frozen vision Transformer (four layers of OpenCLIP ViT-H/14) -> embedding of the shared space.

    Every layer has its own branch (projection, residual convolution on the patch grid, attention pooling); the pooling
    queries exist once per data-set group, the rest of the tower is shared. ``anchor`` maps the embedding back to the
    global image embedding of the frozen encoder.
    """

    def __init__(self, layers: list[int], dim: int, groups: list[str], heads: int, feat: int = 1280, width: int = 1024, bottleneck: int = 256, anchor_dim: int = 1024):
        super().__init__()
        self.layers, self.groups = list(layers), list(groups)
        self.branches = nn.ModuleDict({str(l): _Branch(feat, width, bottleneck, heads, groups) for l in self.layers})
        self.out = nn.Linear(width * len(self.layers), dim)
        self.anchor = nn.Linear(dim, anchor_dim)

    def forward(self, grids: dict[int, torch.Tensor], group: str) -> torch.Tensor:
        """grids: layer -> B x H x W x 1280 patch features (see ``neuroplato.vision``); group: data-set group of the gallery."""
        if group not in self.groups:
            raise KeyError(f"no pooling queries for group {group!r}; available: {self.groups}")
        return self.out(torch.cat([self.branches[str(l)](grids[l].float(), group) for l in self.layers], -1))


class GenerationHead(nn.Module):
    """An embedding of the shared space + the description of the target sensors -> the target's response.

    One token per time patch is computed from the embedding and the patch's latency, duration and signal type and is
    mapped to ``rank`` basis waveforms; every sensor reads them through a code computed from its metadata embedding:
    ``response[b, c, patch] = sum_j code[c, j] * basis[b, patch, j]``. No parameter is tied to an individual, so the
    same head predicts any sensor layout. The input may be an image embedding (encoding) or a brain embedding
    (conversion between recordings); a flag tells the head which.
    """

    def __init__(self, din: int, de: int, d: int, rank: int, depth: int, patches: int, samples: dict[str, int], rate: dict[str, float]):
        super().__init__()
        self.rank, self.patches = rank, patches
        self.samples, self.rate, self.types = dict(samples), dict(rate), list(samples)
        self.inp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.tcode, self.dcode = TimeCode(d), TimeCode(d)
        self.sig_type = nn.Embedding(len(self.types), d)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.ModuleDict({m: nn.Linear(d, rank * n) for m, n in samples.items()})
        self.tgate = nn.Linear(d, d)
        self.code = nn.Sequential(nn.Linear(de, 2 * rank), nn.GELU(), nn.Linear(2 * rank, rank))
        self.src = nn.Embedding(2, d)  # kind of the input: 0 image embedding, 1 brain embedding

    def basis(self, z: torch.Tensor, signal_type: str, from_brain: bool) -> torch.Tensor:
        """z: B x din -> basis waveforms B x P x rank x samples_per_patch."""
        n = self.samples[signal_type]
        if signal_type == "fmri":
            lat, dur = torch.zeros(1, device=z.device), torch.full((1,), 4000.0, device=z.device)
        else:
            lat = (torch.arange(self.patches, device=z.device, dtype=torch.float32) + 0.5) * (n / self.rate[signal_type])
            dur = torch.full_like(lat, 1000.0 * n / self.rate[signal_type])
        h = self.inp(z) + self.src.weight[int(from_brain)]
        tc = self.tcode(lat) + self.dcode(dur.log10()) + self.sig_type.weight[self.types.index(signal_type)]
        h = h[:, None] * (1 + self.tgate(tc))[None] + tc[None]  # B x P x d
        for blk in self.blocks:
            h = h + blk(h)
        return self.out[signal_type](self.norm(h)).unflatten(-1, (self.rank, n))

    def forward(self, z: torch.Tensor, sensor_emb: torch.Tensor, signal_type: str, samples: int, from_brain: bool = False) -> torch.Tensor:
        """z: B x din, sensor_emb: C x de (``NeuralTokenizer.embed_sensors`` of the target) -> B x C x samples."""
        w = self.basis(z, signal_type, from_brain)
        y = torch.einsum("cj,bpjn->bcpn", self.code(sensor_emb).to(w.dtype) / self.rank**0.5, w).flatten(2)
        return F.pad(y, (0, max(0, samples - y.shape[-1])))[..., :samples]
