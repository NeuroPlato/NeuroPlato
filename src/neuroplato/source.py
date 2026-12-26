"""A *source* is one recording set-up of one individual: its signal type, the description of its sensors or voxels,
and the few fixed quantities the model needs to read it (no trained weights of the shared model)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

SIGNAL_TYPES = ("eeg", "meg", "mua", "lfp", "fmri", "spikes", "calcium")  # a model reads the types listed in its config.json
_SENSOR_FIELDS = {"xyz", "ori", "grid", "kind", "erp", "tune", "fp", "streams", "prf", "fc"}


@dataclass
class Source:
    """Description of one source.

    name          e.g. ``things-meg/sub-01``
    signal_type   ``eeg`` | ``meg`` | ``mua`` | ``lfp`` | ``fmri`` | ``spikes`` (sorted units) | ``calcium``
    group         data-set group; selects the pooling queries of the image tower for galleries of this data set
    sensors       per-sensor tensors. Time series: ``xyz`` (C x 3), ``ori`` (C x 3), ``grid`` (C x 2), ``kind`` (C),
                  optional ``erp`` (C x 12), ``tune`` (C x 340) and ``fp`` (C x 66, XM: functional fingerprint of a
                  neuron or unit). Spikes: units with ``xyz`` = (probe, 0, depth), standardised within the recording,
                  and ``kind`` = area class (0 VISp, 1 other visual cortex, 2 LGN, 3 LP, 4 other). Calcium: neurons with ``xyz`` in units of 300 um (x, y centred, depth below the
                  surface). fMRI: ``xyz`` (V x 3), ``streams`` (V x 8),
                  ``prf`` (V x 8), ``fc`` (V x 270).
    alignment     optional C x C whitening matrix applied to every trial before the tokenizer (Euclidean alignment,
                  estimated from unlabelled trials of the individual; used for MEG).
    subject_path  optional V x 1024 linear path of an fMRI participant that was part of training.
    unit_table    optional per-neuron rows of a calcium recording that was part of training (XM, ``unit_tables/``).
    """

    name: str
    signal_type: str
    group: str
    sensors: dict[str, torch.Tensor]
    alignment: torch.Tensor | None = None
    subject_path: torch.Tensor | None = None
    info: dict = field(default_factory=dict)
    unit_table: dict[str, torch.Tensor] | None = None

    @property
    def n_sensors(self) -> int:
        return len(self.sensors["xyz"])

    def to(self, device) -> "Source":
        mv = lambda t: None if t is None else t.to(device)
        table = None if self.unit_table is None else {k: v.to(device) for k, v in self.unit_table.items()}
        return Source(self.name, self.signal_type, self.group, {k: v.to(device) for k, v in self.sensors.items()}, mv(self.alignment),
                      mv(self.subject_path), dict(self.info), table)

    def __repr__(self) -> str:
        extra = [k for k in ("erp", "tune", "fp", "fc") if k in self.sensors]
        unit = {"fmri": "voxels", "calcium": "neurons", "spikes": "units"}.get(self.signal_type, "sensors")
        return (f"Source({self.name!r}, {self.signal_type}, {self.n_sensors} {unit}"
                f"{', metadata: ' + '+'.join(extra) if extra else ''}{', alignment' if self.alignment is not None else ''}"
                f"{', subject path' if self.subject_path is not None else ''}{', unit table' if self.unit_table is not None else ''})")

    # ------------------------------------------------------------------ files
    @classmethod
    def from_npz(cls, path: str | Path, name: str | None = None) -> "Source":
        """Read a source card (``.npz`` written by :meth:`save`; plain arrays, no pickled objects)."""
        with np.load(path, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        return cls.from_arrays(d, name or Path(path).stem)

    @classmethod
    def from_arrays(cls, d: dict, name: str) -> "Source":
        sensors = {}
        for k, v in d.items():
            if k.startswith("sens_") and k[5:] in _SENSOR_FIELDS:
                t = torch.from_numpy(np.asarray(v))
                sensors[k[5:]] = t.long() if k[5:] == "kind" else t.float()
        signal_type = str(d["signal_type"])
        if signal_type not in SIGNAL_TYPES:
            raise ValueError(f"{name}: unknown signal type {signal_type!r}")
        ali = torch.from_numpy(np.asarray(d["alignment"])).float() if "alignment" in d else None
        sp = torch.from_numpy(np.asarray(d["subject_path"])).float() if "subject_path" in d else None
        info = {k[5:]: (v.item() if np.ndim(v) == 0 else v) for k, v in d.items() if k.startswith("info_")}
        return cls(str(d["name"]) if "name" in d else name, signal_type, str(d["group"]), sensors, ali, sp, info)

    def arrays(self) -> dict:
        d = {"name": np.asarray(self.name), "signal_type": np.asarray(self.signal_type), "group": np.asarray(self.group)}
        d.update({"sens_" + k: v.cpu().numpy() for k, v in self.sensors.items()})
        if self.alignment is not None:
            d["alignment"] = self.alignment.cpu().numpy()
        d.update({"info_" + k: np.asarray(v) for k, v in self.info.items()})
        return d

    def save(self, path: str | Path) -> None:
        np.savez(path, **self.arrays())


def euclidean_alignment(trials: torch.Tensor, shrink: float = 1e-3) -> torch.Tensor:
    """Whitening matrix R^(-1/2) of the mean trial covariance, from unlabelled trials (n x C x T) of one individual.

    This is how the ``alignment`` of a new MEG individual is obtained; no stimulus labels are involved.
    """
    x = trials.double()
    x = x - x.mean(-1, keepdim=True)
    r = torch.einsum("nct,ndt->cd", x, x) / (x.shape[0] * x.shape[-1])
    r = r + shrink * torch.trace(r) / len(r) * torch.eye(len(r), dtype=r.dtype)
    ev, u = torch.linalg.eigh(r)
    return ((u * ev.clamp_min(1e-12).rsqrt()) @ u.T).float()
