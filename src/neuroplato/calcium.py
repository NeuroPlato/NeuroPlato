"""Mouse calcium-imaging decoder for Sensorium 2022: population responses to a static image -> image embedding.

This is the decoder behind the Sensorium 2022 number of the arXiv v1 paper (2612.24909, Fig. 5): top-1 identification
of the 100 test images among themselves, responses averaged over the repetitions of each image, mean over the four
mice the decoder was trained on (92.2 %). It is a separate model from ``NeuroPlato`` (``neuroplato-base``):

* it was initialised from an earlier version of the base model and then fine-tuned, all weights, on the Sensorium 2022
  training images of these mice (one seed, checkpoint chosen on the official validation images);
* its embedding space is the 4 x 4 feature map of an earlier image tower projected on 1,024 principal axes, so its
  embeddings cannot be compared with those of ``neuroplato-base``; the image side ships with it (``MouseImageTower``).

How one image presentation is read
    1. responses are standardised per neuron with the statistics of the training presentations, averaged over the
       repetitions of the image, clipped to +-8 and scaled to unit root mean square over the neurons;
    2. patch entry: the neurons of a recording are grouped into spatial patches (a balanced k-d split of the cortical
       positions, two depth slabs). A patch token is the sum over its neurons of response x neuron weight (``dim``
       values), divided by the square root of the number of neurons, layer-normalised, plus a code of the patch's
       position, size, depth and of the response window (50-550 ms);
    3. Transformer blocks over the patch tokens; ``read_queries`` learnable queries read them; a linear path (response
       x neuron vector of rank ``lin_rank``) is added to the read-out of the time patches that hold data;
    4. the latency-conditioned head maps the read-out to the embedding.

The weights of a neuron (steps 2 and 3) were produced by the model from the neuron's description (cortical position
and a tuning fingerprint) plus a learned per-neuron correction. They are stored per recording ("mouse card"), in the
neuron order of the official data release, so this decoder reads the recordings it ships with:
* ``role == "train"``: the four mice whose training images the decoder was fine-tuned on;
* ``role == "held_out"``: one further mouse whose responses were never used to train the decoder. Its neuron weights
  come from the descriptions alone (no per-neuron correction), but the tuning fingerprint of each neuron is computed
  from that mouse's own training image-response pairs, so this is a few-shot setting without weight update, not a
  zero-shot one.

    from neuroplato.calcium import MouseCalciumDecoder
    model = MouseCalciumDecoder.from_pretrained()
    x = model.standardize("21067-10-18", responses)            # presentations x neurons (raw deconvolved responses)
    z = model.embed("21067-10-18", x)                          # -> presentations x 1024
    g = model.embed_image(grids)                               # neuroplato.vision.ImageFeatures of the images
"""
from __future__ import annotations

import json
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from . import hub
from .layers import FactorBlock, QueryAttention

DEFAULT_REPO = "NeuroPlato/neuroplato-mouse-sensorium2022"
SIGNAL = "calcium"


class MouseCard(nn.Module):
    """What the decoder knows about one recording (all buffers, nothing is trained here).

    mean, std        C          per-neuron statistics of the training presentations (standardisation)
    unit_weight      C x dim    weight of every neuron in the patch entry
    unit_vector      C x rank   weight of every neuron in the linear path
    patch_index      N x M      neurons of every patch (C = padding)
    patch_count      N          neurons per patch
    patch_bias       N x dim    code of the patch position, size, depth and response window
    lin_present      P          time patches of the read-out that hold data
    unit_ids         C          official unit ids (to check the neuron order of a data file)
    """

    def __init__(self, units: int, patches: int, max_units: int, dim: int, lin_rank: int, time_patches: int, **_):
        super().__init__()
        self.register_buffer("mean", torch.zeros(units))
        self.register_buffer("std", torch.ones(units))
        self.register_buffer("unit_weight", torch.zeros(units, dim))
        self.register_buffer("unit_vector", torch.zeros(units, lin_rank))
        self.register_buffer("patch_index", torch.full((patches, max_units), units, dtype=torch.long))
        self.register_buffer("patch_count", torch.ones(patches))
        self.register_buffer("patch_bias", torch.zeros(patches, dim))
        self.register_buffer("lin_present", torch.zeros(time_patches, dtype=torch.bool))
        self.register_buffer("unit_ids", torch.zeros(units, dtype=torch.long))


class _MapBranch(nn.Module):
    """One layer of the frozen vision encoder -> feature map (projection + residual convolution on the patch grid)."""

    def __init__(self, cin: int, w: int, bottleneck: int):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, w))
        blk = lambda i, o, k: nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.GroupNorm(32, o), nn.GELU())
        self.res = nn.Sequential(blk(w, bottleneck, 1), blk(bottleneck, bottleneck, 3), blk(bottleneck, w, 1))

    def forward(self, g: torch.Tensor) -> torch.Tensor:  # B x H x W x C -> B x w x H x W
        x = self.inp(g).permute(0, 3, 1, 2)
        return x + self.res(x)


class MouseImageTower(nn.Module):
    """Patch features of OpenCLIP ViT-H/14 (``neuroplato.vision.ImageFeatures``) -> the decoder's target space: the
    tower's feature map averaged to ``grid`` x ``grid`` positions, centred and projected on its first principal axes."""

    def __init__(self, layers: list[int], width: int, bottleneck: int, dim: int, grid: int, pca: int, feat: int = 1280):
        super().__init__()
        self.layers, self.grid = list(layers), grid
        self.branches = nn.ModuleDict({str(l): _MapBranch(feat, width, bottleneck) for l in self.layers})
        self.out = nn.Linear(width * len(self.layers), dim)
        self.register_buffer("pca_mean", torch.zeros(grid * grid * dim))
        self.register_buffer("pca_axes", torch.zeros(grid * grid * dim, pca))

    def forward(self, grids: dict[int, torch.Tensor]) -> torch.Tensor:
        maps = [F.adaptive_avg_pool2d(self.branches[str(l)](grids[l].float()), self.grid) for l in self.layers]
        zg = self.out(torch.cat(maps, 1).permute(0, 2, 3, 1)).reshape(len(maps[0]), -1)  # B x (grid * grid * dim)
        return (zg - self.pca_mean) @ self.pca_axes


class MouseCalciumDecoder(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        d, h = config["dim"], config["heads"]
        self.P, self.R = config["time_patches"], config["readout_queries"]
        self.clip = float(config["clip"])
        self.patch_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([FactorBlock(d, h, (SIGNAL,)) for _ in range(config["layers"])])
        self.norm = nn.LayerNorm(d)
        self.read = QueryAttention(d, d, d, h)
        self.read_queries = nn.Parameter(torch.zeros(self.P * self.R, d))
        self.lin_out = nn.Linear(config["lin_rank"], self.R * d)
        din = self.R * d
        self.head_norm = nn.LayerNorm(din)
        self.register_buffer("head_alpha", torch.zeros(self.P, config["head_rank"]))  # latency weights of the time patches
        self.head = nn.Linear(config["head_rank"] * din, config["embedding_dim"])
        self.mice = nn.ModuleDict(
            {k: MouseCard(dim=d, lin_rank=config["lin_rank"], time_patches=self.P, **v) for k, v in config["mice"].items()}
        )
        it = config["image_tower"]
        self.image_tower = MouseImageTower(it["layers"], it["width"], it["bottleneck"], it["dim"], it["grid"], config["embedding_dim"])

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, repo: str | os.PathLike | None = None, device: str | torch.device = "cpu", revision: str | None = None):
        """Weights from a Hub repository (default ``NeuroPlato/neuroplato-mouse-sensorium2022``) or a local folder
        holding ``config.json`` and ``model.safetensors``."""
        from safetensors.torch import load_file

        repo = repo if repo is not None else os.environ.get("NEUROPLATO_MOUSE_REPO", DEFAULT_REPO)
        config = json.loads(hub.fetch("config.json", repo, revision).read_text())
        model = cls(config)
        model.load_state_dict(load_file(str(hub.fetch("model.safetensors", repo, revision))), strict=True)
        return model.to(device).eval()

    @property
    def device(self) -> torch.device:
        return self.head_alpha.device

    def recordings(self, role: str | None = None) -> list[str]:
        """Keys of the recordings ("<mouse>-<session>-<scan>", as in the official file names), optionally of one role."""
        return [k for k, v in self.config["mice"].items() if role is None or v["role"] == role]

    # ------------------------------------------------------------------ brain side
    @torch.no_grad()
    def standardize(self, mouse: str, responses: torch.Tensor, groups: list[list[int]] | None = None) -> torch.Tensor:
        """responses: presentations x neurons (raw, in the official neuron order) -> standardised inputs.

        groups: optional list of presentation indices per image; then every group's standardised responses are averaged
        (the decoder's evaluation condition: all repetitions of a test image) -> images x neurons."""
        card = self.mice[mouse]
        x = torch.as_tensor(responses, dtype=torch.float32, device=card.mean.device)
        if x.shape[-1] != len(card.mean):
            raise ValueError(f"{mouse}: {x.shape[-1]} neurons given, the card has {len(card.mean)}")
        x = (torch.nan_to_num(x) - card.mean) / card.std
        if groups is not None:
            x = torch.stack([x[g].mean(0) for g in groups])
        return x.clamp(-self.clip, self.clip)

    @torch.no_grad()
    def embed(self, mouse: str, x: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        """x: B x neurons, output of ``standardize`` -> B x embedding_dim."""
        return torch.cat([self._embed(mouse, x[i : i + batch_size]) for i in range(0, len(x), batch_size)])

    def _embed(self, mouse: str, x: torch.Tensor) -> torch.Tensor:
        card = self.mice[mouse]
        x = x.to(self.device, torch.float32)
        b, c = x.shape
        x = x * (c / x.square().sum(1, keepdim=True).clamp_min(1e-8)).sqrt()  # unit RMS over the neurons
        # patch entry
        xp = torch.cat((x, x.new_zeros(b, 1)), 1)[:, card.patch_index]  # B x N x M
        wp = torch.cat((card.unit_weight, card.unit_weight.new_zeros(1, card.unit_weight.shape[1])))[card.patch_index]
        z = torch.einsum("bnm,nmd->bnd", xp, wp) / card.patch_count.sqrt()[:, None]
        s = (self.patch_norm(z) + card.patch_bias)[:, :, None]  # B x N x 1 (time token) x d
        for blk in self.blocks:
            s = blk(s, SIGNAL)
        s = self.norm(s)[:, :, 0]  # B x N x d
        # read-out
        n = s.shape[1]
        a = self.read.weights(self.read_queries, s, torch.ones(b, n, dtype=torch.bool, device=s.device))
        v = self.read.value(s).unflatten(-1, (self.read.heads, -1))
        r = self.read.out(torch.einsum("bhqn,bnhv->bqhv", a.to(v.dtype), v).flatten(-2))  # B x (P R) x d
        r = r.reshape(b, self.P, -1)
        lin = self.lin_out(x @ card.unit_vector / math.sqrt(c))  # B x R d
        r = r + torch.where(card.lin_present[None, :, None], lin[:, None], self.lin_out.bias)
        # latency-conditioned head (fixed latencies: one response window)
        y = torch.einsum("pr,bpd->brd", self.head_alpha, self.head_norm(r)) / math.sqrt(self.P)
        return self.head(y.flatten(1))

    # ------------------------------------------------------------------ image side
    @torch.no_grad()
    def embed_image(self, grids: dict[int, torch.Tensor], batch_size: int = 64) -> torch.Tensor:
        """grids: layer -> B x H x W x 1280 patch features of ``neuroplato.vision.ImageFeatures`` -> B x embedding_dim."""
        n = len(next(iter(grids.values())))
        out = []
        for i in range(0, n, batch_size):
            out.append(self.image_tower({l: g[i : i + batch_size].to(self.device) for l, g in grids.items()}))
        return torch.cat(out)


def identify(brain: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    """Cosine similarity of every brain embedding with every image embedding -> index of the best image per row."""
    return (F.normalize(brain.float(), dim=-1) @ F.normalize(images.float(), dim=-1).T).argmax(1)
