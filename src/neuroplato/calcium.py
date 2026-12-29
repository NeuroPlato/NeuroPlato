"""Static-image calcium recordings (one response per neuron and presentation) -> the input of ``NeuroPlato.embed_brain``.

The source card of a recording holds what this needs: ``info["response_mean"]`` and ``info["response_std"]`` (one value per
neuron, from the training presentations) and ``info["window_ms"]`` (start and duration of the response window after image onset).

    model = NeuroPlato.from_pretrained("NeuroPlato/neuroplato-mouse-finetuned", size="Sens22")
    source = model.source("sens22/mouse-23964")
    signal, valid = static_input(responses, source, groups)      # presentations x neurons -> images x neurons x 10 bins
    z = model.embed_brain(signal, source, valid=valid)           # images x 1024
"""
from __future__ import annotations

import torch

from .source import Source

BINS, BIN_MS, CLIP = 10, 100.0, 8.0


def static_input(responses, source: Source, groups: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """responses: presentations x neurons, as released (deconvolved activity, in the neuron order of the card).

    groups: optional list with the presentation indices of every image; their standardised responses are averaged.
    Returns (signal, valid), rows x neurons x 10 bins of 100 ms: the standardised response, clipped to +-8, is written into
    the bins whose centre lies in the response window; ``valid`` marks those bins.
    """
    if source.signal_type != "calcium" or "response_mean" not in source.info:
        raise ValueError(f"{source.name}: not the card of a static-image calcium recording")
    mean, std = (torch.as_tensor(source.info[k], dtype=torch.float32) for k in ("response_mean", "response_std"))
    x = torch.as_tensor(responses, dtype=torch.float32).cpu()
    if x.dim() != 2 or x.shape[1] != len(mean):
        raise ValueError(f"{source.name}: expected presentations x {len(mean)} neurons, got {tuple(x.shape)}")
    x = (torch.nan_to_num(x) - mean) / std
    if groups is not None:
        x = torch.stack([x[torch.as_tensor(g)].mean(0) for g in groups])
    start, duration = (float(v) for v in source.info["window_ms"])
    centre = (torch.arange(BINS) + 0.5) * BIN_MS
    inside = (centre >= start) & (centre < start + duration)
    signal = x.clamp(-CLIP, CLIP)[..., None] * inside
    return signal, inside.expand_as(signal).clone()
