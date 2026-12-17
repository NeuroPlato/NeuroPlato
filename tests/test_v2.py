"""v2 architecture (cross-view fusion, fMRI cross-attention entry, calcium entry) on a tiny random model: no weights needed."""

import pytest
import torch

from neuroplato import NeuroPlato, Source

TYPES = ["eeg", "meg", "mua", "lfp", "fmri", "mouse"]


def tiny_config(calcium=True, fusion=True):
    tok = dict(
        patches=10,
        sources=4,
        readout_queries=2,
        dim=32,
        patch_dim=16,
        sensor_dim=16,
        heads=2,
        layers=1,
        patch_len={"eeg": 25},
        sampling_rate={"eeg": 250.0},
        input_reference={},
        sensor_kinds=5,
        sensor_erp=0,
        sensor_tune=0,
        sensor_fingerprint=6,
        voxel_fingerprint=4,
        fmri_patches=8,
        fmri_cross_attention=dict(neighbours=3, heads=2),
    )
    samples = {"eeg": 25, "fmri": 1}
    if calcium:
        tok["patch_len"]["calcium"] = 1
        tok["sampling_rate"]["calcium"] = 10.0
        tok["calcium"] = dict(
            signal_type="calcium", patches=8, depth_slab_um=100.0, position_scale_um=300.0, time_block=1, lin_rank=8
        )
        samples["calcium"] = 1
    cfg = dict(
        model="tiny",
        version="0.2.0",
        architecture="xm",
        embedding_dim=24,
        tokenizer=tok,
        readout=dict(rank=2),
        subject_path=dict(dim=8),
        image_tower=dict(layers=[8], groups=["eeg", "fmri", "sn22"], heads=2),
        generation_head=dict(dim=16, rank=4, depth=1, samples=samples),
    )
    if fusion:
        cfg["fusion"] = dict(layers=1, heads=2, probes=2, views=3, types=TYPES, mouse_groups=["sn22"])
    return cfg


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = NeuroPlato(tiny_config())
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.1)
        for n, b in m.named_buffers():
            if n.endswith(".B"):
                b.normal_(0, 1)
        m.tokenizer.patch_centres.normal_(0, 1)
        m.tokenizer.patch_radius.fill_(1.0)
    return m.eval()


def eeg_source(c=7):
    g = torch.Generator().manual_seed(1)
    s = dict(
        xyz=torch.randn(c, 3, generator=g),
        ori=torch.zeros(c, 3),
        grid=torch.zeros(c, 2),
        kind=torch.zeros(c, dtype=torch.long),
    )
    return Source("toy/eeg", "eeg", "eeg", s)


def fmri_source(v=40):
    g = torch.Generator().manual_seed(2)
    s = dict(
        xyz=torch.randn(v, 3, generator=g),
        streams=torch.zeros(v, 8),
        prf=torch.zeros(v, 8),
        fc=torch.randn(v, 4, generator=g),
    )
    return Source("toy/fmri", "fmri", "fmri", s)


def calcium_source(c=60):
    g = torch.Generator().manual_seed(3)
    xyz = torch.cat((torch.randn(c, 2, generator=g), 1 + 0.5 * torch.rand(c, 1, generator=g)), 1)  # 300..450 um deep
    s = dict(
        xyz=xyz,
        ori=torch.zeros(c, 3),
        grid=torch.full((c, 2), 0.5),
        kind=torch.full((c,), 2, dtype=torch.long),
        fp=torch.randn(c, 6, generator=g),
    )
    return Source("toy/calcium", "calcium", "sn22", s)


def static_calcium(n, c, bins=(1, 2, 3, 4, 5)):
    """One value per neuron copied into the bins of its response window (as the prepared Sensorium 2022 data)."""
    v = torch.randn(n, c, 1)
    valid = torch.zeros(n, c, 10, dtype=torch.bool)
    valid[..., list(bins)] = True
    return torch.where(valid, v.expand(n, c, 10), 0.0), valid


def test_v2_shapes_all_signal_types(model):
    z = model.embed_brain(torch.randn(5, 7, 250), eeg_source())
    assert z.shape == (5, 24) and torch.isfinite(z).all()
    z = model.embed_brain(torch.randn(4, 40, 1), fmri_source())
    assert z.shape == (4, 24) and torch.isfinite(z).all()
    x, v = static_calcium(3, 60)
    z = model.embed_brain(x, calcium_source(), valid=v)
    assert z.shape == (3, 24) and torch.isfinite(z).all()
    y = model.predict_response(z, calcium_source(), from_brain=True)
    assert y.shape == (3, 60, 10)


def test_calcium_layout_covers_every_neuron_once(model):
    xyz = calcium_source().sensors["xyz"]
    L = model.tokenizer.calcium.layout(xyz)
    perm = L["perm"].flatten()
    used = perm[perm < len(xyz)]
    assert sorted(used.tolist()) == list(range(len(xyz)))
    assert L["N"] <= 8 and int(L["cnt"].sum()) == len(xyz)


def test_calcium_trials_do_not_depend_on_batch(model):
    x, v = static_calcium(6, 60)
    src = calcium_source()
    together = model.embed_brain(x, src, valid=v)
    alone = torch.cat([model.embed_brain(x[i : i + 1], src, valid=v[i : i + 1]) for i in range(6)])
    assert torch.allclose(together, alone, atol=1e-5)


def test_unit_table_of_unseen_neurons_changes_nothing(model):
    x, v = static_calcium(3, 60)
    src = calcium_source()
    base = model.embed_brain(x, src, valid=v)
    src.unit_table = dict(
        patch_free=torch.zeros(60, 32), lin_free=torch.randn(60, 8), lin_seen=torch.zeros(60, dtype=torch.uint8)
    )
    assert torch.allclose(model.embed_brain(x, src, valid=v), base, atol=1e-6)
    src.unit_table = dict(
        patch_free=0.1 * torch.randn(60, 32), lin_free=torch.randn(60, 8), lin_seen=torch.ones(60, dtype=torch.uint8)
    )
    assert not torch.allclose(model.embed_brain(x, src, valid=v), base, atol=1e-4)


def test_one_view_fusion_is_the_single_embedding(model):
    x = torch.randn(4, 7, 250)
    src = eeg_source()
    assert torch.allclose(model.embed_views([x], [src]), model.embed_brain(x, src), atol=1e-5)
    two = model.embed_views([x, torch.randn(4, 40, 1)], [src, fmri_source()])
    assert two.shape == (4, 24) and torch.isfinite(two).all()


def test_short_epoch_tokens_are_left_out(model):
    """Patches without data are masked in the fusion as in the latency read-out: zero-padding them changes nothing."""
    src = eeg_source()
    x = torch.randn(2, 7, 150)  # 6 of 10 patches
    pad = torch.cat((x, torch.zeros(2, 7, 100)), -1)
    valid = torch.cat((torch.ones(2, 7, 150, dtype=torch.bool), torch.zeros(2, 7, 100, dtype=torch.bool)), -1)
    assert torch.allclose(model.embed_brain(x, src), model.embed_brain(pad, src, valid=valid), atol=1e-5)


def test_v1_style_model_has_no_fusion_and_no_calcium():
    m = NeuroPlato(tiny_config(calcium=False, fusion=False)).eval()
    assert m.fusion is None and m.tokenizer.calcium is None
    x, v = static_calcium(2, 60)
    with pytest.raises(ValueError, match="calcium"):
        m.embed_brain(x, calcium_source(), valid=v)
    with pytest.raises(ValueError, match="fusion"):
        m.embed_views([torch.randn(2, 7, 250)], [eeg_source()])
