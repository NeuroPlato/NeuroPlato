"""Calcium-imaging entry of the joint v2 model (configuration key ``tokenizer.calcium``; signal type ``calcium``).

A calcium recording enters as trials x neurons x 10 bins of 100 ms (one standardised response per neuron copied into the
bins of its response window, or a response per bin). Neurons are not attended one by one: they are grouped by cortical
position into up to 128 patches (balanced k-d split of the x-y positions; two depth slabs when the recording spans at
least 100 um in depth). Every neuron contributes its response times a weight vector computed from its own description
(the sensor embedding of the tokenizer) and its position inside the patch; the patch token is the sum over its neurons
divided by the square root of their number, plus codes of the patch position, extent and size, of the response window
and of static / per-bin input. The patch tokens pass through the shared Transformer blocks, and P x R read-out queries
give the same output format as every other signal type.

A second, linear path (``lin``) adds a direct read-in of the per-bin responses to the read-out vectors.

Per-neuron rows: in training, each neuron of the training recordings also had a free weight row (a hashed table). They
belong to individual recordings and are distributed per source (``unit_tables/<source>.safetensors``). A source without
a table (any new recording) uses the weights computed from the neuron descriptions only, and its linear path is off
(the model was trained that way for neurons it had not seen).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class CalciumPatch(nn.Module):
    def __init__(self, de: int, d: int, n_queries: int, time_block: int = 1, nf: int = 8):
        super().__init__()
        self.d, self.time_block, self.nf = d, time_block, nf
        self.unit_weight = nn.Sequential(
            nn.LayerNorm(de + 4), nn.Linear(de + 4, 512), nn.GELU(), nn.Linear(512, time_block * d)
        )
        self.norm = nn.LayerNorm(d)
        self.position = nn.Sequential(nn.Linear(6 * nf + 4, 256), nn.GELU(), nn.Linear(256, d))
        self.duration = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, d))
        self.meta_static = nn.Parameter(torch.zeros(2, d))  # 0: one value per neuron, 1: a value per bin
        self.meta_layer = nn.Parameter(torch.zeros(2, d))  # patch centre above / below 300 um
        self.query_offset = nn.Parameter(torch.zeros(n_queries, d))

    def fourier(self, c: torch.Tensor) -> torch.Tensor:  # N x 3 -> N x 6 nf
        f = (2.0 ** torch.arange(self.nf, device=c.device, dtype=c.dtype)) * math.pi / 2
        a = c[..., None] * f
        return torch.cat((a.sin(), a.cos()), -1).flatten(-2)


class CalciumLinear(nn.Module):
    def __init__(self, de: int, rank: int, out: int):
        super().__init__()
        self.unit_weight = nn.Sequential(nn.LayerNorm(de), nn.Linear(de, 512), nn.GELU(), nn.Linear(512, rank))
        self.out = nn.Linear(rank, out)


class CalciumEntry(nn.Module):
    """Parameters and patch layout of the calcium entry; the forward pass is ``NeuralTokenizer._forward_calcium``."""

    def __init__(self, cfg: dict, de: int, d: int, readout_dim: int, n_queries: int):
        super().__init__()
        self.cfg = dict(cfg)
        self.patches = int(cfg.get("patches", 128))
        self.slab_um = float(cfg.get("depth_slab_um", 100.0))
        self.scale_um = float(cfg.get("position_scale_um", 300.0))
        self.patch = CalciumPatch(de, d, n_queries, int(cfg.get("time_block", 1)))
        self.lin = CalciumLinear(de, int(cfg.get("lin_rank", 512)), readout_dim)
        self._layouts: dict = {}

    def layout(self, xyz: torch.Tensor) -> dict:
        """Neuron positions (C x 3, in units of ``position_scale_um``: x, y centred, depth below the surface) -> patch indices."""
        key = (xyz.shape[0], round(float(xyz.double().sum()), 4), round(float(xyz.double().square().sum()), 4))
        if key in self._layouts:
            return {k: v.to(xyz.device) if torch.is_tensor(v) else v for k, v in self._layouts[key].items()}
        q = xyz.detach().double().cpu().numpy() * self.scale_um
        C = len(q)
        n_p = min(self.patches, C)
        pid = np.zeros(C, np.int64)
        z = q[:, 2]
        slabs = [np.arange(C)]
        if z.max() - z.min() >= self.slab_um:  # two depth slabs, cut at mid-depth
            cut = (z.max() + z.min()) / 2
            slabs = [np.flatnonzero(z < cut), np.flatnonzero(z >= cut)]
        nl = [max(1, int(round(n_p * len(s) / C))) for s in slabs]
        nl[-1] = max(1, n_p - sum(nl[:-1]))
        nxt = [0]

        def split(ix, k):  # balanced k-d split of the x-y positions into k leaves
            if k == 1 or len(ix) <= 1:
                pid[ix] = nxt[0]
                nxt[0] += 1
                return
            ax = int(np.argmax(np.ptp(q[ix, :2], 0)))
            kl = k // 2
            o = ix[np.argsort(q[ix, ax], kind="stable")]
            m = int(round(len(ix) * kl / k))
            split(o[:m], kl)
            split(o[m:], k - kl)

        for s, k in zip(slabs, nl):
            split(s, k)
        N = nxt[0]
        cnt = np.bincount(pid, minlength=N)
        M = int(cnt.max())
        perm = np.full((N, M), C, np.int64)  # index C = an empty slot
        fill = np.zeros(N, np.int64)
        for i in np.argsort(pid, kind="stable"):
            perm[pid[i], fill[pid[i]]] = i
            fill[pid[i]] += 1
        cen = np.stack([q[pid == n].mean(0) for n in range(N)])
        ext = np.stack([q[pid == n].std(0) if cnt[n] > 1 else np.zeros(3) for n in range(N)])
        rel = (q - cen[pid]) / np.maximum(ext[pid], 5.0)  # position inside the patch, in patch extents
        half = np.maximum(np.ptp(q[:, :2], 0) / 2, 50.0)
        cn = np.concatenate(
            ((cen[:, :2] - (q[:, :2].max(0) + q[:, :2].min(0)) / 2) / half, (cen[:, 2:] - 300.0) / 150.0), 1
        )
        t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
        out = dict(
            N=N,
            M=M,
            perm=t(perm, torch.long),
            cnt=t(cnt),
            cn=t(cn),
            ext=t(ext / 100.0),
            rel=t(np.clip(rel, -4, 4)),
            deep=t(cen[:, 2] >= 300.0, torch.long),
            depth=t(np.clip((q[:, 2:] - 300.0) / 150.0, -3, 3)),
        )
        self._layouts[key] = out
        return {k: v.to(xyz.device) if torch.is_tensor(v) else v for k, v in out.items()}
