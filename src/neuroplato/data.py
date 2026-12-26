"""Example recordings distributed with the weights, and small helpers to score predictions.

An example holds, for one individual of one public data set: the source card, single test presentations of a number of
test images, the measured mean response to every test image, and the image-tower embeddings of all test images (the
candidates of retrieval). The photographs themselves are not distributed; see docs/DATA.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import hub
from .source import Source


@dataclass
class Example:
    name: str
    source: Source
    image_ids: list[str]  # identifier of every test image of the data set (the candidates)
    concepts: list[str]  # object concept of every test image
    gallery_z: torch.Tensor  # N x dim: image-tower embedding of every test image
    trials: torch.Tensor  # n x sensors x samples: single presentations (float32)
    trial_image: torch.Tensor  # n: index of the image shown (into image_ids)
    trial_rep: torch.Tensor  # n: repetition number of the presentation
    measured: torch.Tensor  # N x sensors x bins: mean response to every test image, in the time bins used for scoring
    bin: int  # samples per scoring bin
    info: dict
    valid: torch.Tensor | None = None  # n x sensors x 1 (bool): False where a sensor has no data in a presentation

    @property
    def mask(self) -> torch.Tensor | None:
        """`valid` in the shape of `trials` (None when every sample is present); pass it to ``embed_brain(..., valid=)``."""
        return None if self.valid is None else self.valid.expand_as(self.trials)

    def mean_response(self, image: int, repetitions: int | None = None) -> torch.Tensor:
        """Mean over the presentations of one image (sensors x samples), missing sensors left out."""
        keep = self.trial_image == image
        if repetitions is not None:
            keep &= self.trial_rep < repetitions
        if self.valid is None:
            return self.trials[keep].mean(0)
        v = self.valid[keep].float()
        return (self.trials[keep] * v).sum(0) / v.sum(0).clamp_min(1)

    @property
    def query_images(self) -> torch.Tensor:
        """Indices of the test images that have presentations in this example."""
        return torch.unique(self.trial_image)

    def __repr__(self) -> str:
        n, c, t = self.trials.shape
        return (f"Example({self.name!r}: {n} presentations of {len(self.query_images)} images, {c} "
                f"{'voxels' if self.source.signal_type == 'fmri' else 'sensors'} x {t} samples; {len(self.image_ids)} candidate images)")


def list_examples(repo=None, revision=None) -> dict:
    """Index of the example recordings: name -> description (data set, individual, licence, citation, size)."""
    return json.loads(hub.fetch("examples/index.json", repo, revision).read_text())["examples"]


def load_example(name: str, repo=None, revision=None, size=None) -> Example:
    """Download (once) and read one example, e.g. ``load_example("things-meg/sub-01")``.

    revision, size  the values given to ``NeuroPlato.from_pretrained``: ``gallery_z`` holds embeddings of the image
                    tower, so it has to come from the same model as the brain embeddings that are compared with it
    """
    path = Path(name) if str(name).endswith(".npz") else hub.fetch(f"examples/{name}.npz", repo, revision)
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    src = Source.from_arrays(d, name)
    if size:  # the recordings are shared by all sizes, the candidate embeddings are not
        from safetensors.numpy import load_file

        d["gallery_z"] = load_file(str(hub.fetch(f"{size}/galleries.safetensors", repo, revision)))[src.name]
    t = lambda k, dt=torch.float32: torch.from_numpy(np.asarray(d[k])).to(dt)
    info = {k[5:]: (v.item() if np.ndim(v) == 0 else v) for k, v in d.items() if k.startswith("info_")}
    valid = torch.from_numpy(np.asarray(d["valid"]))[..., None] if "valid" in d else None
    return Example(src.name, src, [str(x) for x in d["image_ids"]], [str(x) for x in d["concepts"]], t("gallery_z"), t("trials"),
                   t("trial_image", torch.long), t("trial_rep", torch.long), t("measured"), int(d["bin"]), info, valid)


def bin_time(x: torch.Tensor, n: int) -> torch.Tensor:
    """Average consecutive groups of n samples: ... x T -> ... x T // n (the scoring resolution of the paper)."""
    t = x.shape[-1] // n * n
    return x[..., :t].unflatten(-1, (-1, n)).mean(-1)


def pearson(pred: torch.Tensor, meas: torch.Tensor) -> torch.Tensor:
    """Correlation across images (dim 0) for every sensor x time bin: N x C x B -> C x B."""
    p, m = pred - pred.mean(0), meas - meas.mean(0)
    return (p * m).sum(0) / (p.norm(dim=0) * m.norm(dim=0)).clamp_min(1e-8)
