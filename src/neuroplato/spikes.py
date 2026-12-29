"""Spike counts of sorted units -> the input of ``NeuroPlato.embed_brain``.

The source card of a recording holds ``info["response_mean"]`` and ``info["response_std"]``: the mean and s.d. of the square root
of the counts, one value per unit, from the training presentations.

    model = NeuroPlato.from_pretrained("NeuroPlato/neuroplato-mouse-finetuned", size="AllenVC/fold0")
    source = model.source("allen-vc/fold0/session-715093703")
    signal = count_input(counts, source, groups)      # presentations x units x bins -> images x units x 20 bins of 10 ms
    z = model.embed_brain(signal, source)             # images x 1024
"""
from __future__ import annotations

import torch

from .source import Source

BINS, CLIP = 20, 8.0  # 20 bins of 10 ms from image onset


def count_input(counts, source: Source, groups: list | None = None) -> torch.Tensor:
    """counts: presentations x units x at least 20 bins of 10 ms from image onset, in the unit order of the card.

    groups: optional list with the presentation indices of every image; their standardised responses are averaged.
    Returns rows x units x 20: the square root of the count, standardised per unit and clipped to +-8.
    """
    if source.signal_type != "spikes" or "response_mean" not in source.info:
        raise ValueError(f"{source.name}: not the card of a spike recording with response statistics")
    mean, std = (torch.as_tensor(source.info[k], dtype=torch.float32)[:, None] for k in ("response_mean", "response_std"))
    x = torch.as_tensor(counts).cpu().float()
    if x.dim() != 3 or x.shape[1] != len(mean) or x.shape[2] < BINS:
        raise ValueError(f"{source.name}: expected presentations x {len(mean)} units x at least {BINS} bins, got {tuple(x.shape)}")
    x = (x[..., :BINS].sqrt() - mean) / std
    if groups is not None:
        x = torch.stack([x[torch.as_tensor(g)].mean(0) for g in groups])
    return x.clamp(-CLIP, CLIP)
