"""Tests that need no weights."""
import numpy as np
import torch

from neuroplato import euclidean_alignment, pool, rank_of, retrieve
from neuroplato.data import bin_time, pearson


def test_pool_averages_normalised_embeddings():
    z = torch.tensor([[2.0, 0.0], [0.0, 3.0], [0.0, 5.0]])
    q, labels = pool(z, [7, 7, 3])
    assert labels.tolist() == [3, 7]
    assert torch.allclose(q, torch.tensor([[0.0, 1.0], [0.5, 0.5]]))


def test_retrieve_and_rank():
    g = torch.eye(4)
    q = torch.tensor([[0.1, 0.9, 0.0, 0.0], [0.6, 0.0, 0.5, 0.0]])
    idx, sim = retrieve(q, g, k=2)
    assert idx[:, 0].tolist() == [1, 0] and sim.shape == (2, 2)
    assert rank_of(q, g, torch.tensor([1, 2])).tolist() == [0, 1]


def test_euclidean_alignment_whitens():
    torch.manual_seed(0)
    mix = torch.eye(6) + 0.3 * torch.randn(6, 6)  # well conditioned, so the shrinkage term stays negligible
    x = torch.einsum("cd,ndt->nct", mix, torch.randn(200, 6, 50))
    r = euclidean_alignment(x)
    y = torch.einsum("cd,ndt->nct", r, x)
    y = y - y.mean(-1, keepdim=True)
    cov = torch.einsum("nct,ndt->cd", y, y) / (y.shape[0] * y.shape[-1])
    assert torch.allclose(cov, torch.eye(6), atol=2e-2)


def test_bin_time_and_pearson():
    x = torch.arange(12.0).reshape(1, 1, 12)
    assert bin_time(x, 5).tolist() == [[[2.0, 7.0]]]
    a = torch.randn(30, 3, 4)
    assert torch.allclose(pearson(a, 2 * a + 1), torch.ones(3, 4), atol=1e-5)


def test_bundle_resolution(monkeypatch, tmp_path):
    from neuroplato import hub

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NEUROPLATO_REPO", raising=False)
    assert hub.resolve() == hub.DEFAULT_REPO == "NeuroPlato/neuroplato-base"
    folder = tmp_path / "weights"
    folder.mkdir()
    cfg = folder / "config.json"
    cfg.write_text("{}")
    assert hub.fetch("config.json").resolve() == cfg
    monkeypatch.setenv("NEUROPLATO_REPO", "example/project")
    assert hub.resolve() == "example/project"
    assert hub.resolve(folder) == str(folder)


def test_missing_local_file_stays_local(tmp_path):
    import pytest
    from neuroplato import hub

    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        hub.fetch("model.safetensors", tmp_path)


def test_example_gallery_follows_the_model_size(tmp_path):
    from safetensors.numpy import save_file

    from neuroplato.data import load_example

    name = "things-eeg2/sub-01"
    (tmp_path / "examples/things-eeg2").mkdir(parents=True)
    (tmp_path / "S").mkdir()
    np.savez(tmp_path / f"examples/{name}.npz", name=name, signal_type="eeg", group="eeg", sens_xyz=np.zeros((3, 3)), image_ids=["a", "b"], concepts=["a", "b"],
             gallery_z=np.zeros((2, 4)), trials=np.zeros((2, 3, 5)), trial_image=[0, 1], trial_rep=[0, 0], measured=np.zeros((2, 3, 1)), bin=5)
    save_file({name: np.ones((2, 4), np.float32)}, tmp_path / "S/galleries.safetensors")
    assert load_example(name, tmp_path).gallery_z.sum() == 0
    assert load_example(name, tmp_path, size="S").gallery_z.sum() == 8
