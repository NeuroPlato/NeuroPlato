"""Mouse calcium decoder: shapes, standardisation and the patch entry, without weights."""
import torch

from neuroplato.calcium import MouseCalciumDecoder, identify

CFG = dict(dim=32, heads=4, layers=2, time_patches=10, readout_queries=4, lin_rank=16, head_rank=8, embedding_dim=24, clip=8.0,
           image_tower=dict(layers=[8, 11, 16, 24], width=64, bottleneck=32, dim=8, grid=4),
           mice={"1-2-3": dict(role="train", units=50, patches=7, max_units=8)})


def _model():
    torch.manual_seed(0)
    m = MouseCalciumDecoder(CFG).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.1)
    c = m.mice["1-2-3"]
    for t in (c.unit_weight, c.unit_vector, c.patch_bias, m.head_alpha, m.image_tower.pca_axes):
        t.normal_()
    idx = torch.full((7, 8), 50)
    for i in range(50):
        idx[i % 7, i // 7] = i
    c.patch_index.copy_(idx)
    c.patch_count.copy_((idx < 50).sum(1).float())
    c.lin_present[:5] = True
    c.mean.fill_(1.0)
    c.std.fill_(2.0)
    return m


def test_standardize_averages_groups_then_clips():
    m = _model()
    r = torch.ones(3, 50)
    r[0, 0] = 101.0
    x = m.standardize("1-2-3", r, [[0, 1], [2]])
    assert x.shape == (2, 50) and x[0, 0] == 8.0 and x[1].abs().max() == 0


def test_embed_is_scale_invariant_and_shaped():
    m = _model()
    x = torch.randn(3, 50)
    z = m.embed("1-2-3", x)
    assert z.shape == (3, 24)
    assert torch.allclose(z, m.embed("1-2-3", 5 * x), atol=1e-4)  # unit RMS over the neurons


def test_image_side_and_identify():
    m = _model()
    grids = {8: torch.randn(2, 8, 8, 1280), 11: torch.randn(2, 16, 16, 1280), 16: torch.randn(2, 8, 8, 1280), 24: torch.randn(2, 8, 8, 1280)}
    g = m.embed_image(grids)
    assert g.shape == (2, 24)
    assert identify(g, g).tolist() == [0, 1]
