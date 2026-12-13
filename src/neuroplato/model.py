"""NeuroPlato: one model for decoding, encoding and conversion of visual brain responses (inference)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import hub
from .heads import GenerationHead, ImageTower, LatencyReadout
from .source import Source
from .tokenizer import NeuralTokenizer, Readout


class NeuroPlato(nn.Module):
    """The released model.

    Three maps share one embedding space of ``config["embedding_dim"]`` dimensions:

    ``embed_brain``    a recording (trials x sensors x samples, any supported signal type) -> embedding
    ``embed_image``    an image (patch features of the frozen vision encoder) -> embedding
    ``predict_response``  an embedding -> the response of any described set of sensors (generation head)

    Decoding compares brain embeddings with image embeddings, encoding predicts a recording from an image embedding,
    conversion predicts one recording from the brain embedding of another.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        t, E = config["tokenizer"], config["embedding_dim"]
        self.tokenizer = NeuralTokenizer(t)
        self.head = LatencyReadout(t["patches"], t["readout_queries"] * t["dim"], E, config["readout"]["rank"])
        self.subject_out = nn.Linear(config["subject_path"]["dim"], t["patches"] * t["readout_queries"] * t["dim"], bias=False)
        it = config["image_tower"]
        self.image_tower = ImageTower(it["layers"], E, it["groups"], it["heads"])
        g = config["generation_head"]
        self.generation_head = GenerationHead(E, t["sensor_dim"], g["dim"], g["rank"], g["depth"], t["patches"], g["samples"], t["sampling_rate"])
        self.register_buffer("logit_scale", torch.zeros(()))
        self._repo: str | None = None
        self._revision: str | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, repo: str | os.PathLike | None = None, device: str | torch.device = "cpu", revision: str | None = None) -> "NeuroPlato":
        """Load the weights from an explicit Hub repository or local folder (see README)."""
        from safetensors.torch import load_file

        config = json.loads(hub.fetch("config.json", repo, revision).read_text())
        model = cls(config)
        state = load_file(str(hub.fetch("model.safetensors", repo, revision)))
        model.load_state_dict(state, strict=True)
        model._repo, model._revision = hub.resolve(repo), revision
        return model.to(device).eval()

    @property
    def device(self) -> torch.device:
        return self.logit_scale.device

    def num_parameters(self) -> dict[str, int]:
        n = lambda m: sum(p.numel() for p in m.parameters())
        return {"tokenizer + shared Transformer": n(self.tokenizer), "read-out": n(self.head), "image tower": n(self.image_tower),
                "generation head": n(self.generation_head), "subject path (shared part)": n(self.subject_out)}

    def source(self, name: str) -> Source:
        """A source card of the repository, e.g. ``things-meg/sub-01`` (with the participant's path where one exists)."""
        src = Source.from_npz(hub.fetch(f"sources/{name}.npz", self._repo, self._revision), name)
        sp = f"subject_paths/{name}.safetensors"
        if src.signal_type == "fmri" and hub.exists(sp, self._repo, self._revision):
            from safetensors.torch import load_file

            src.subject_path = load_file(str(hub.fetch(sp, self._repo, self._revision)))["weight"]
        return src.to(self.device)

    def sources(self) -> list[str]:
        return json.loads(hub.fetch("sources/index.json", self._repo, self._revision).read_text())["sources"]

    # ------------------------------------------------------------------ brain -> embedding
    def _check(self, signal: torch.Tensor, source: Source) -> None:
        if signal.dim() != 3:
            raise ValueError(f"signal must be trials x sensors x samples (fMRI: trials x voxels x 1), got {tuple(signal.shape)}")
        if signal.shape[1] != source.n_sensors:
            raise ValueError(f"{source.name}: the card describes {source.n_sensors} sensors, the signal has {signal.shape[1]}")
        if source.signal_type == "fmri" and signal.shape[2] != 1:
            raise ValueError("fMRI input is one response amplitude per voxel: trials x voxels x 1")

    def _tokens(self, signal: torch.Tensor, valid: torch.Tensor, source: Source) -> Readout:
        if source.alignment is not None:
            signal = torch.einsum("cd,bdt->bct", source.alignment.to(signal.dtype), torch.where(valid, signal, 0.0))
        r = self.tokenizer(signal, valid, source.signal_type, source.sensors)
        if source.subject_path is not None:  # fMRI participants that were part of training: their own linear path
            x = torch.where(valid, signal, 0.0)[..., 0]
            x = x * (valid[..., 0].sum(1, keepdim=True).clamp_min(1) / x.square().sum(1, keepdim=True).clamp_min(1e-8)).sqrt()
            r.tokens = r.tokens + self.subject_out(x @ source.subject_path.T).reshape(r.tokens.shape)
        return r

    @torch.no_grad()
    def embed_brain(self, signal, source: Source, valid=None, batch_size: int = 64, normalize: bool = False) -> torch.Tensor:
        """Recording -> embedding, one row per trial.

        signal  trials x sensors x samples, prepared as described in docs/DATA.md (fMRI: trials x voxels x 1)
        valid   optional bool tensor of the same shape; False marks missing samples, sensors or time (default: all present)
        """
        signal = torch.as_tensor(signal)
        self._check(signal, source)
        source = source.to(self.device)
        out = []
        for i in range(0, len(signal), batch_size):
            x = signal[i : i + batch_size].to(self.device, torch.float32)
            v = torch.ones_like(x, dtype=torch.bool) if valid is None else torch.as_tensor(valid[i : i + batch_size]).to(self.device)
            out.append(self.head(self._tokens(x, v, source)))
        z = torch.cat(out)
        return F.normalize(z, dim=-1) if normalize else z

    # ------------------------------------------------------------------ image -> embedding
    @torch.no_grad()
    def embed_image(self, grids: dict[int, torch.Tensor], group: str, batch_size: int = 64, normalize: bool = False) -> torch.Tensor:
        """Patch features of the frozen vision encoder (``neuroplato.vision.ImageFeatures``) -> embedding.

        group  data-set group whose pooling queries are used, normally ``source.group`` of the recording that the
               embedding will be compared with.
        """
        n = len(next(iter(grids.values())))
        out = [self.image_tower({l: g[i : i + batch_size].to(self.device) for l, g in grids.items()}, group) for i in range(0, n, batch_size)]
        z = torch.cat(out)
        return F.normalize(z, dim=-1) if normalize else z

    # ------------------------------------------------------------------ embedding -> recording
    def default_samples(self, signal_type: str) -> int:
        t = self.config["tokenizer"]
        return 1 if signal_type == "fmri" else t["patch_len"][signal_type] * t["patches"]

    @torch.no_grad()
    def predict_response(self, z: torch.Tensor, target: Source, from_brain: bool, samples: int | None = None, batch_size: int = 32) -> torch.Tensor:
        """Embedding -> predicted response of the target source, images x sensors x samples.

        z           image embeddings (``from_brain=False``: encoding) or brain embeddings (``from_brain=True``:
                    conversion; pass the mean of the normalised single-trial embeddings of an image, see ``pool``)
        The prediction is in the model's own units per sensor (trial-normalised signal); compare it with measurements
        by correlation across images, as in the paper.
        """
        samples = samples or self.default_samples(target.signal_type)
        target = target.to(self.device)
        e = self.tokenizer.embed_sensors(target.signal_type, target.sensors)
        z = torch.as_tensor(z).to(self.device, torch.float32)
        return torch.cat([self.generation_head(z[i : i + batch_size], e, target.signal_type, samples, from_brain) for i in range(0, len(z), batch_size)])

    def encode(self, image_z: torch.Tensor, target: Source, samples: int | None = None) -> torch.Tensor:
        """Encoding: image embeddings (``embed_image``) -> predicted response of the target source."""
        return self.predict_response(image_z, target, from_brain=False, samples=samples)

    def convert(self, signal, source: Source, target: Source, labels=None, valid=None, samples: int | None = None) -> torch.Tensor:
        """Conversion: a recording of one source -> the predicted response of another source to the same images.

        labels  optional image index per trial; trials of the same image are pooled first (one prediction per image,
                rows in the order of the sorted unique labels). Without labels every trial is converted on its own.
        """
        z = self.embed_brain(signal, source, valid)
        z = F.normalize(z, dim=-1) if labels is None else pool(z, labels)[0]
        return self.predict_response(z, target, from_brain=True, samples=samples)


def pool(z: torch.Tensor, labels) -> tuple[torch.Tensor, torch.Tensor]:
    """Average the normalised single-trial embeddings of every image. Returns (images x dim, sorted unique labels)."""
    labels = torch.as_tensor(labels, device=z.device)
    u, inv = torch.unique(labels, return_inverse=True)
    acc = torch.zeros(len(u), z.shape[1], device=z.device).index_add_(0, inv, F.normalize(z.float(), dim=-1))
    cnt = torch.zeros(len(u), device=z.device).index_add_(0, inv, torch.ones(len(inv), device=z.device))
    return acc / cnt[:, None], u


def retrieve(query_z: torch.Tensor, gallery_z: torch.Tensor, k: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine similarity of every query with every candidate -> (top-k candidate indices, their similarities)."""
    sim = F.normalize(query_z.float(), dim=-1) @ F.normalize(gallery_z.float(), dim=-1).T
    top = sim.topk(min(k, sim.shape[1]), dim=-1)
    return top.indices, top.values


def rank_of(query_z: torch.Tensor, gallery_z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Rank (0 = first) of the correct candidate of every query."""
    sim = F.normalize(query_z.float(), dim=-1) @ F.normalize(gallery_z.float(), dim=-1).T
    target = torch.as_tensor(target, device=sim.device)
    return (sim > sim[torch.arange(len(sim), device=sim.device), target][:, None]).sum(1)
