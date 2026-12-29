"""Two-photon calcium recordings -> the input of ``NeuroPlato.embed_brain``: ``static_input`` for static images (one response per
neuron and presentation), ``video_input`` for video (deconvolved activity cut into segments of 1 s).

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
    if source.signal_type != "calcium" or "window_ms" not in source.info:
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


def video_input(segments, source: Source, groups: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """segments: video segments x neurons x 10, the mean deconvolved activity in every 100-ms bin of a 1-s segment.

    groups: optional list with the indices of the repetitions of every segment; their standardised responses are averaged.
    Returns (signal, valid) of the same layout: standardised with one mean and s.d. per neuron, clipped to +-8.
    """
    if source.signal_type != "calcium" or "response_mean" not in source.info:
        raise ValueError(f"{source.name}: not the card of a calcium recording with response statistics")
    x = torch.as_tensor(segments, dtype=torch.float32).cpu()
    mean, std = (torch.as_tensor(source.info[k], dtype=torch.float32)[:, None] for k in ("response_mean", "response_std"))
    if x.dim() != 3 or x.shape[1:] != (len(mean), BINS):
        raise ValueError(f"{source.name}: expected segments x {len(mean)} neurons x {BINS} bins, got {tuple(x.shape)}")
    x = (torch.nan_to_num(x) - mean) / std
    if groups is not None:
        x = torch.stack([x[torch.as_tensor(g)].mean(0) for g in groups])
    return x.clamp(-CLIP, CLIP), torch.ones_like(x, dtype=torch.bool)
