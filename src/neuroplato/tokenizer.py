"""The neural tokenizer and shared Transformer of NeuroPlato.

One set of weights reads every recording type. A recording enters as ``signal`` (trials x sensors x samples) together
with a description of its sensors; no parameter is tied to an individual.

Time series (EEG, MEG, multi-unit activity, LFP)
    1. every sensor is cut into P = 10 temporal patches; a linear patch embedding per signal type and a shared MLP
       give one vector per sensor and patch, to which a code of the patch latency is added;
    2. sensor attention: K = 64 learnable queries read all sensors that are present. The key of a sensor is the
       embedding of its metadata (position, orientation, array position, kind, response summaries) plus a term from
       its own data, so layouts with any number of sensors map to the same K latent sources;
    3. shared Transformer blocks over K sources x P patches (attention over time, then over sources);
    4. read-out: R = 4 queries per patch read the K sources -> P x R vectors.

fMRI
    One response amplitude per voxel and no time axis. Voxels are assigned to the nearest of 256 patch centres in MNI
    space; every voxel contributes its amplitude times a kernel computed from its own description and its position
    relative to the centre. The 256 patch tokens then pass through the same Transformer blocks and are read by
    P x R queries, which gives the same output format as a time series. The v2 models replace the nearest-centre
    assignment by a local cross-attention (``fmri_cross_attention``): every voxel is a key of its nearest centres.

Calcium imaging (v2 models with ``calcium`` in the configuration): see ``neuroplato.calcium_entry``.
"""
from __future__ import annotations

from dataclasses import dataclass

import math

import torch
from torch import nn
from torch.nn import functional as F

from .calcium_entry import CalciumEntry
from .layers import FactorBlock, Fourier, QueryAttention, TimeCode

CALCIUM = "calcium"


@dataclass
class Readout:
    """Output of the tokenizer for a batch of trials."""

    tokens: torch.Tensor  # B x P x (R * d): read-out vectors per time patch (fMRI: per read-out group)
    latency: torch.Tensor | None  # P: centre of every patch in seconds after onset; None for fMRI
    patch_present: torch.Tensor | None  # B x P bool: patch holds data; None for fMRI
    grid: torch.Tensor | None = None  # B x N x d: final tokens of the shared Transformer (read by the v2 fusion)
    grid_keep: torch.Tensor | None = None  # B x N bool: tokens that hold data


class SensorEmbedding(nn.Module):
    """Metadata of one sensor / electrode -> key vector.

    Inputs (per sensor): ``xyz`` position (3), ``ori`` orientation (3), ``grid`` position inside its array (2),
    ``kind`` integer category (0 EEG, 1 MEG, 2 V1, 3 V4, 4 IT), and optionally ``erp`` (summary of its mean evoked
    response, label-free), ``tune`` (summary of its tuning, EEG / MEG sensors) and, in the v2 models, ``fp`` (functional
    fingerprint of a single neuron or unit). The optional terms may be left out.
    """

    def __init__(self, de: int, kinds: int, erp: int, tune: int, n: int = 32, fp: int = 0):
        super().__init__()
        self.f_xyz = nn.ModuleList([Fourier(3, n), Fourier(3, n)])
        self.f_grid = Fourier(2, n // 2)
        self.kind = nn.Embedding(kinds, de)
        self.mlp = nn.Sequential(nn.Linear(4 * n + 3 + n, de), nn.GELU(), nn.Linear(de, de))
        self.erp = nn.Sequential(nn.Linear(erp, de), nn.GELU(), nn.Linear(de, de)) if erp else None
        self.tune = nn.Sequential(nn.Linear(tune, 2 * de), nn.GELU(), nn.Linear(2 * de, de)) if tune else None
        self.fp = nn.Sequential(nn.Linear(fp, de), nn.GELU(), nn.Linear(de, de)) if fp else None
        self.out = nn.Sequential(nn.LayerNorm(de), nn.Linear(de, de))

    def forward(self, s: dict[str, torch.Tensor]) -> torch.Tensor:  # -> C x de
        f = torch.cat([m(s["xyz"]) for m in self.f_xyz] + [s["ori"], self.f_grid(s["grid"])], -1)
        h = self.mlp(f) + self.kind(s["kind"])
        if self.fp is not None and "fp" in s:
            h = h + self.fp(s["fp"].to(h.dtype))
        if self.erp is not None and "erp" in s:
            h = h + self.erp(s["erp"].to(h.dtype))
        if self.tune is not None and "tune" in s:
            h = h + self.tune(s["tune"].to(h.dtype))
        return self.out(h)


class VoxelEmbedding(nn.Module):
    """Description of one fMRI voxel -> key vector.

    Inputs (per voxel): ``xyz`` MNI position (scaled), ``streams`` and ``prf`` one-hot region labels (8 each), and
    ``fc`` a functional fingerprint computed from unlabelled responses of the same participant.
    """

    def __init__(self, de: int, fc: int, n: int = 32, streams: int = 8, prf: int = 8):
        super().__init__()
        self.f_xyz = nn.ModuleList([Fourier(3, n) for _ in range(3)])
        self.mlp = nn.Sequential(nn.Linear(6 * n + streams + prf + fc, de), nn.GELU(), nn.Linear(de, de), nn.GELU(), nn.Linear(de, de))
        self.out = nn.Sequential(nn.LayerNorm(de), nn.Linear(de, de))

    def forward(self, v: dict[str, torch.Tensor]) -> torch.Tensor:  # -> V x de
        return self.out(self.mlp(torch.cat([m(v["xyz"]) for m in self.f_xyz] + [v["streams"], v["prf"], v["fc"]], -1)))


class VoxelCrossAttention(nn.Module):
    """v2 fMRI entry: queries at the patch centres attend to the voxels around them (each voxel is a key of its
    ``neighbours`` nearest centres); the logit of a voxel falls with its squared distance from the centre."""

    def __init__(self, de: int, neighbours: int, heads: int, dk: int = 32):
        super().__init__()
        self.neighbours, self.heads, self.dk = neighbours, heads, dk
        self.query = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Linear(128, heads * dk))
        self.key = nn.Sequential(nn.Linear(de + 64, 128), nn.GELU(), nn.Linear(128, heads * dk))
        self.log_width = nn.Parameter(torch.zeros(heads))


class SensorAttention(nn.Module):
    """K learnable queries read the sensors of one recording type: C sensors x P patches -> K latent sources x P patches."""

    def __init__(self, sources: int, de: int, dt: int, d: int, heads: int):
        super().__init__()
        self.attention = QueryAttention(de, de, dt, heads)
        self.queries = nn.Parameter(torch.zeros(sources, de))
        self.mean_gain = nn.Parameter(torch.zeros(sources, dt))
        self.source_id = nn.Parameter(torch.zeros(sources, d))

    def forward(self, x: torch.Tensor, keys: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """x: B x C x P x dt, keys: B x C x de, present: B x C -> B x K x P x dt (before the lift to the model width)."""
        att = self.attention
        w = att.weights(self.queries, keys, present)  # B x h x K x C
        v = att.value(x)
        s = torch.einsum("bhkc,bcphv->bkphv", w.to(v.dtype), v.unflatten(-1, (att.heads, -1))).flatten(-2)
        m = present[..., None, None].to(x.dtype)
        s = s + self.mean_gain[None, :, None] * ((v * m).sum(1) / m.sum(1).clamp_min(1))[:, None]
        return att.out(s)


class ReadoutAttention(nn.Module):
    """Learnable queries read the K latent sources of a patch."""

    def __init__(self, n_queries: int, d: int, heads: int):
        super().__init__()
        self.attention = QueryAttention(d, d, d, heads)
        self.queries = nn.Parameter(torch.zeros(n_queries, d))

    def forward(self, s: torch.Tensor, present: torch.Tensor) -> torch.Tensor:  # N x K x d, N x K -> N x Q x d
        att = self.attention
        a = att.weights(self.queries, s, present)
        v = att.value(s).unflatten(-1, (att.heads, -1))
        return att.out(torch.einsum("bhrk,bkhv->brhv", a.to(v.dtype), v).flatten(-2))


class NeuralTokenizer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        dt, de, d, heads = cfg["patch_dim"], cfg["sensor_dim"], cfg["dim"], cfg["heads"]
        self.P, self.K, self.R, self.d = cfg["patches"], cfg["sources"], cfg["readout_queries"], d
        self.patch_len: dict[str, int] = cfg["patch_len"]  # samples per temporal patch
        self.rate: dict[str, float] = cfg["sampling_rate"]  # samples per second of the prepared epochs
        self.input_reference: dict[str, float] = cfg.get("input_reference", {})
        series = tuple(m for m in self.patch_len if m != CALCIUM)
        types = series + ("fmri",) + ((CALCIUM,) if "calcium" in cfg else ())
        self.patch_embed = nn.ModuleDict({m: nn.Linear(self.patch_len[m], dt) for m in series})
        self.temporal_mlp = nn.Sequential(nn.GELU(), nn.Linear(dt, dt), nn.GELU(), nn.Linear(dt, dt))
        self.time_code_patch = TimeCode(dt)
        self.time_code_token = TimeCode(d)
        self.sensor_embed = SensorEmbedding(de, cfg["sensor_kinds"], cfg["sensor_erp"], cfg["sensor_tune"], fp=cfg.get("sensor_fingerprint", 0))
        self.data_key = nn.Linear(dt, de)
        self.sensor_attention = nn.ModuleDict({m: SensorAttention(self.K, de, dt, d, heads) for m in series})
        self.lift = nn.Sequential(nn.LayerNorm(dt), nn.Linear(dt, d))
        self.blocks = nn.ModuleList([FactorBlock(d, heads, types) for _ in range(cfg["layers"])])
        self.norm = nn.LayerNorm(d)
        self.readout = nn.ModuleDict({m: ReadoutAttention(self.R, d, heads) for m in series})
        self.readout["fmri"] = ReadoutAttention(self.P * self.R, d, heads)
        # fMRI entry
        self.voxel_embed = VoxelEmbedding(de, cfg["voxel_fingerprint"])
        self.register_buffer("patch_centres", torch.zeros(cfg["fmri_patches"], 3))
        self.register_buffer("patch_radius", torch.zeros(()))
        self.patch_rel = Fourier(3, 32)
        self.patch_kernel = nn.Sequential(nn.Linear(de + 64, 256), nn.GELU(), nn.Linear(256, dt))
        self.patch_lift = nn.Linear(dt, d)
        self.centre_fourier = nn.ModuleList([Fourier(3, 32) for _ in range(3)])
        self.centre_pos = nn.Sequential(nn.Linear(192, d), nn.GELU(), nn.Linear(d, d))
        self.fmri_id = nn.Parameter(torch.zeros(d))
        xa = cfg.get("fmri_cross_attention")
        self.voxel_xatt = VoxelCrossAttention(de, xa["neighbours"], xa["heads"]) if xa else None
        # calcium entry (v2)
        self.calcium = None
        if "calcium" in cfg:
            self.calcium = CalciumEntry(cfg["calcium"], de, d, self.R * d, self.P * self.R)
            self.readout[CALCIUM] = ReadoutAttention(self.R, d, heads)

    # ------------------------------------------------------------------ metadata
    def embed_sensors(self, signal_type: str, sensors: dict[str, torch.Tensor]) -> torch.Tensor:
        """The model's embedding of every sensor / voxel of a source (C x sensor_dim); also the target description
        the generation head reads."""
        return self.voxel_embed(sensors) if signal_type == "fmri" else self.sensor_embed(sensors)

    def latency(self, signal_type: str, device=None) -> torch.Tensor:
        """Centre of every temporal patch in seconds after stimulus onset."""
        n = self.patch_len[signal_type]
        return (torch.arange(self.P, device=device, dtype=torch.float32) + 0.5) * (n / self.rate[signal_type])

    # ------------------------------------------------------------------ forward
    def forward(self, signal: torch.Tensor, valid: torch.Tensor, signal_type: str, sensors: dict[str, torch.Tensor],
                unit_table: dict[str, torch.Tensor] | None = None) -> Readout:
        """signal, valid: B x C x T (fMRI: B x V x 1); valid marks the samples that exist.
        unit_table: per-neuron rows of a calcium source that was part of training (``Source.unit_table``)."""
        if signal_type == "fmri":
            return self._forward_fmri(signal, valid, sensors)
        if signal_type == CALCIUM:
            if self.calcium is None:
                raise ValueError("this model has no calcium entry (use a v2 model with calcium, e.g. NeuroPlato/neuroplato-v2-spike-calcium)")
            return self._forward_calcium(signal, valid, sensors, unit_table)
        b, c, t = signal.shape
        n, P = self.patch_len[signal_type], self.P
        lat = self.latency(signal_type, signal.device)
        patch_present = F.pad(valid.any(1), (0, max(0, n * P - t)))[..., : n * P].reshape(b, P, n).any(-1)
        x = torch.where(valid, signal, 0.0)
        if signal_type in self.input_reference:  # input already in noise units: fixed reference instead of the trial's RMS
            x = x / self.input_reference[signal_type]
        else:
            x = x * (valid.sum((1, 2), keepdim=True).clamp_min(1) / x.square().sum((1, 2), keepdim=True).clamp_min(1e-8)).sqrt()
        x = F.pad(x, (0, max(0, n * P - t)))[..., : n * P].reshape(b, c, P, n)
        present = valid.any(-1)  # B x C
        x = self.temporal_mlp(self.patch_embed[signal_type](x)) + self.time_code_patch(lat).to(x.dtype)  # B x C x P x dt
        keys = self.sensor_embed(sensors)[None] + self.data_key(x.mean(2))  # B x C x de
        stage = self.sensor_attention[signal_type]
        s = self.lift(stage(x, keys, present)) + stage.source_id[:, None] + self.time_code_token(lat)[None]  # B x K x P x d
        for blk in self.blocks:
            s = blk(s, signal_type)
        s = self.norm(s)
        sp = s.transpose(1, 2).reshape(b * P, self.K, self.d)
        r = self.readout[signal_type](sp, torch.ones(b * P, self.K, dtype=torch.bool, device=s.device))
        keep = patch_present[:, None, :].expand(-1, self.K, -1).reshape(b, -1)
        return Readout(r.reshape(b, P, self.R * self.d), lat, patch_present, s.flatten(1, 2), keep)

    def _forward_fmri(self, signal: torch.Tensor, valid: torch.Tensor, voxels: dict[str, torch.Tensor]) -> Readout:
        b = len(signal)
        x = torch.where(valid, signal, 0.0)
        x = x * (valid.sum((1, 2), keepdim=True).clamp_min(1) / x.square().sum((1, 2), keepdim=True).clamp_min(1e-8)).sqrt()
        present = valid.any(-1)  # B x V
        xyz = voxels["xyz"].float()
        if self.voxel_xatt is not None:
            tok, patch_ok = self._voxel_tokens_xatt(x, present, voxels, xyz)
            return self._fmri_trunk(tok, patch_ok)
        idx = torch.cdist(xyz, self.patch_centres).argmin(1)  # the patch of every voxel
        rel = (xyz - self.patch_centres[idx]) / self.patch_radius
        kernel = self.patch_kernel(torch.cat((self.voxel_embed(voxels), self.patch_rel(rel)), -1))  # V x dt, signed
        xv = x[..., 0] * present.to(x.dtype)
        M = len(self.patch_centres)
        tok = torch.zeros(b, M, kernel.shape[-1], dtype=kernel.dtype, device=x.device).index_add_(1, idx, xv[..., None] * kernel[None])
        count = torch.zeros(b, M, dtype=kernel.dtype, device=x.device).index_add_(1, idx, present.to(kernel.dtype))
        tok = tok / count.clamp_min(1.0).sqrt()[..., None]
        return self._fmri_trunk(tok, count > 0)

    def _fmri_trunk(self, tok: torch.Tensor, patch_ok: torch.Tensor) -> Readout:
        b = len(tok)
        pos = self.centre_pos(torch.cat([f(self.patch_centres) for f in self.centre_fourier], -1))  # M x d
        s = (self.patch_lift(tok.to(pos.dtype)) + pos[None])[:, :, None] + self.fmri_id  # B x M x 1 x d
        for blk in self.blocks:
            s = blk(s, "fmri")
        s = self.norm(s)
        r = self.readout["fmri"](s[:, :, 0], patch_ok)  # B x (P R) x d
        grid = s.flatten(1, 2)
        return Readout(r.reshape(b, self.P, self.R * self.d), None, None, grid, torch.ones(grid.shape[:2], dtype=torch.bool, device=grid.device))

    def _voxel_tokens_xatt(self, x: torch.Tensor, present: torch.Tensor, voxels: dict[str, torch.Tensor], xyz: torch.Tensor):
        """Patch tokens of the v2 fMRI entry (B x M x dt) and the patches that hold voxels (B x M). Loops over the
        neighbours, so that the memory stays at B x V x dt."""
        xa = self.voxel_xatt
        b, k, h = len(x), xa.neighbours, xa.heads
        dk, idk = torch.cdist(xyz, self.patch_centres).topk(k, dim=1, largest=False)  # V x K
        ve = self.voxel_embed(voxels)  # V x de
        cpe = torch.cat([f(self.patch_centres) for f in self.centre_fourier], -1)  # M x 192
        qm = xa.query(cpe).unflatten(-1, (h, -1))  # M x H x dk
        M = len(self.patch_centres)
        feats = [torch.cat((ve, self.patch_rel((xyz - self.patch_centres[idk[:, j]]) / self.patch_radius)), -1) for j in range(k)]
        lg = torch.stack([(xa.key(f).unflatten(-1, (h, -1)) * qm[idk[:, j]]).sum(-1) for j, f in enumerate(feats)], 1).float() / math.sqrt(xa.dk)
        lg = lg - xa.log_width.float().exp()[None, None] * (dk.float() / self.patch_radius).square()[..., None]  # V x K x H
        mx = torch.full((M, h), -1e30, device=x.device, dtype=lg.dtype).scatter_reduce(0, idk.flatten()[:, None].expand(-1, h), lg.flatten(0, 1), "amax")
        e = (lg - mx[idk]).exp()  # V x K x H
        cf = present.float()
        den = torch.zeros(b, M, h, device=x.device)
        for j in range(k):
            den = den.index_add(1, idk[:, j], cf[..., None] * e[None, :, j])
        cnt = torch.zeros(b, M, device=x.device).index_add(1, idk[:, 0], cf)  # voxels whose nearest centre is m
        xv = x[..., 0] * present.to(x.dtype)
        tok = None
        for j in range(k):
            kern = self.patch_kernel(feats[j]).unflatten(-1, (h, -1))  # V x H x dt/H, signed
            w = (e[None, :, j] / den[:, idk[:, j]].clamp_min(1e-12)).to(kern.dtype)  # B x V x H
            prod = ((xv[..., None].to(kern.dtype) * w)[..., None] * kern[None]).flatten(-2)  # B x V x dt
            if tok is None:
                tok = torch.zeros(b, M, prod.shape[-1], dtype=prod.dtype, device=x.device)
            tok = tok.index_add(1, idk[:, j], prod)
        tok = tok * cnt.clamp_min(1.0).sqrt()[..., None].to(tok.dtype)
        return tok, den.sum(-1) > 0

    def _forward_calcium(self, signal: torch.Tensor, valid: torch.Tensor, sensors: dict[str, torch.Tensor],
                         table: dict[str, torch.Tensor] | None) -> Readout:
        """signal, valid: B x neurons x 10 bins of 100 ms. Whether the input is static (one value per neuron, copied over
        its bins) and the response window are read from the whole batch, as in training; pass trials of one recording
        set-up together."""
        ce, P, R, d = self.calcium, self.P, self.R, self.d
        cp = ce.patch
        b, c, t = signal.shape
        sr = self.rate[CALCIUM]
        if t != self.patch_len[CALCIUM] * P:
            raise ValueError(f"calcium input is trials x neurons x {self.patch_len[CALCIUM] * P} bins of {1000 / sr:g} ms, got {t} samples")
        x = torch.where(valid, signal, 0.0)
        x = x * (valid.sum((1, 2), keepdim=True).clamp_min(1) / x.square().sum((1, 2), keepdim=True).clamp_min(1e-8)).sqrt()
        vb = valid.any(1)  # B x T bins with data
        first = vb.float().argmax(1)
        x0 = x.gather(2, first.view(b, 1, 1).expand(b, c, 1))
        static = bool(((x - x0).abs() * valid).amax() <= 1e-6)
        if static:
            nv = vb.float().sum(1).clamp_min(1)
            xt = ((x * valid).sum(2, keepdim=True) / valid.sum(2, keepdim=True).clamp_min(1))[..., None]  # B x C x 1 x 1
            cen = ((torch.arange(t, device=x.device, dtype=torch.float32) + 0.5)[None] * vb).sum(1) / nv / sr
            lat, dur, tau = cen.mean()[None], (nv.mean() * 1000.0 / sr)[None], 1
        else:
            tau = cp.time_block
            xt = (x * valid).reshape(b, c, t // tau, tau)
            lat = (torch.arange(t // tau, device=x.device, dtype=torch.float32) + 0.5) * tau / sr
            dur = torch.full_like(lat, 1000.0 * tau / sr)
        T = xt.shape[2]
        chan = valid.any(-1)  # B x C
        L = ce.layout(sensors["xyz"])
        e = self.sensor_embed(sensors).float()  # C x de
        W = cp.unit_weight(torch.cat((e, L["rel"].to(e.dtype), L["depth"].to(e.dtype)), -1))
        if table is not None and "patch_free" in table:
            W = W + table["patch_free"].to(W)
        W = W.view(-1, cp.time_block, cp.d)[:, :tau]
        W = torch.cat((W, W.new_zeros(1, tau, cp.d)))[L["perm"]]  # N x M x tau x d
        xm = torch.cat((xt * chan[..., None, None].to(xt.dtype), xt.new_zeros(b, 1, T, tau)), 1)[:, L["perm"]]  # B x N x M x T x tau
        cnt = torch.cat((chan, chan.new_zeros(b, 1)), 1)[:, L["perm"]].sum(-1).clamp_min(1).to(xm.dtype)  # B x N
        z = torch.einsum("bnmtk,nmkd->bntd", xm, W.to(xm.dtype)) / cnt.sqrt()[..., None, None]
        pf = torch.cat((cp.fourier(L["cn"]), L["ext"], L["cnt"].log()[:, None] / 5.0), 1)
        tc = self.time_code_token(lat).to(z.dtype) + cp.duration((dur / 1000.0).log()[:, None]).to(z.dtype)  # T x d
        meta = cp.meta_static[int(not static)] + cp.meta_layer[L["deep"]][:, None]  # N x 1 x d
        s = cp.norm(z) + cp.position(pf).to(z.dtype)[None, :, None] + tc[None, None] + meta.to(z.dtype)[None]  # B x N x T x d
        for blk in self.blocks:
            s = blk(s, CALCIUM)
        s = self.norm(s)
        ro = self.readout[CALCIUM]
        att = ro.attention
        q = ro.queries.repeat(P, 1) + cp.query_offset.to(ro.queries.dtype)  # P R queries
        g = P * R // T  # static: all P R read the one block
        rs = []
        for j in range(T):
            sp = s[:, :, j]
            a = att.weights(q[j * g : (j + 1) * g], sp, torch.ones(b, sp.shape[1], dtype=torch.bool, device=s.device))
            v = att.value(sp).unflatten(-1, (att.heads, -1))
            rs.append(torch.einsum("bhrk,bkhv->brhv", a.to(v.dtype), v).flatten(-2))
        tokens = att.out(torch.cat(rs, 1)).reshape(b, P, R * d)
        if table is not None and "lin_free" in table:  # linear read-in: neurons seen in training only
            lw = ce.lin.unit_weight(e)
            lw = (lw + table["lin_free"].to(lw)) * table["lin_seen"].to(lw)[:, None]
            xb = x * valid.to(x.dtype)  # B x C x P (one bin per patch)
            xb = xb * chan[..., None].to(xb.dtype)
            n = chan.sum(1).clamp_min(1).to(xb.dtype).sqrt()[:, None, None]
            tokens = tokens + ce.lin.out(torch.einsum("bcp,cr->bpr", xb, lw.to(xb.dtype)) / n)
        else:  # unseen neurons: the linear path contributes its bias only
            tokens = tokens + ce.lin.out.bias
        grid = s.flatten(1, 2)
        present = torch.ones(b, P, dtype=torch.bool, device=s.device)
        return Readout(tokens, self.latency(CALCIUM, s.device), present, grid, torch.ones(grid.shape[:2], dtype=torch.bool, device=s.device))

