"""The released code against outputs of the research code base.

The weights repository holds, for individuals of each supported signal type, a few test presentations with the embeddings,
image-tower outputs and generated responses that the research code produced for them (`reference/`). These tests
need the weights: set NEUROPLATO_REPO=NeuroPlato/neuroplato-base (about 1 GB download; the v2 repositories work the same
way) or a local copy; they are skipped otherwise.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

import neuroplato as npl
from neuroplato import hub

TOLERANCE = 1e-3  # largest absolute difference relative to the largest reference value


def configured():
    """Reference tests download about 1 GB, so they run only when a bundle is chosen explicitly."""
    return bool(os.environ.get("NEUROPLATO_REPO")) or Path("weights/config.json").is_file()


@pytest.fixture(scope="session")
def model():
    if not configured():
        pytest.skip("set NEUROPLATO_REPO (e.g. NeuroPlato/neuroplato-base) or put the bundle in ./weights/")
    return npl.NeuroPlato.from_pretrained()


def names():
    if not configured() or not hub.exists("reference/index.json"):
        return []
    index = hub.fetch("reference/index.json")
    cases = json.loads(index.read_text())["reference"]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Reference index must contain distinct test cases")
    return cases


def close(a, b):
    a, b = torch.as_tensor(a).float(), torch.as_tensor(np.asarray(b)).float()
    return float((a - b).abs().max() / b.abs().max())


def test_weights_load(model):
    n = model.num_parameters()
    assert sum(n.values()) == model.config["parameters"]
    if hub.exists("sources/index.json", model._repo):  # v1: the 21 THINGS / TVSD individuals
        assert len(model.sources()) >= (1 if model.config.get("architecture") == "xm" else 21)


@pytest.mark.parametrize("name", names())
def test_against_research_code(model, name):
    with np.load(hub.fetch(f"reference/{name}.npz", model._repo), allow_pickle=False) as archive:
        ref = dict(archive)
    src = model.source(name)
    signal = torch.from_numpy(ref["signal"])
    valid = None
    if "valid" in ref:  # per sensor (v1) or per sample (v2, e.g. the response window of calcium recordings)
        valid = torch.from_numpy(ref["valid"])
        valid = valid if valid.dim() == signal.dim() else valid[..., None].expand_as(signal)

    z = model.embed_brain(signal, src, valid=valid)
    assert close(z, ref["embedding"]) < TOLERANCE

    grids = {layer: torch.from_numpy(ref[f"grid_{layer}"].astype(np.float32)) for layer in model.config["image_tower"]["layers"]}
    zi = model.embed_image(grids, src.group)
    assert close(zi, ref["image_embedding"]) < TOLERANCE

    if "encoded" not in ref:
        return
    samples = signal.shape[-1]
    assert close(model.encode(zi, src, samples=samples), ref["encoded"]) < 5 * TOLERANCE
    zn = torch.nn.functional.normalize(torch.from_numpy(ref["embedding"]), dim=-1)
    assert close(model.predict_response(zn, src, from_brain=True, samples=samples), ref["converted_from_own_embedding"]) < TOLERANCE
