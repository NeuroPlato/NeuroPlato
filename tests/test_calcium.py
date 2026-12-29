"""Static-image calcium input: standardisation, repetition averaging and the response window, without weights."""
import numpy as np
import pytest
import torch

from neuroplato import Source
from neuroplato.calcium import static_input


def card(window, c=30):
    info = dict(response_mean=np.full(c, 2.0, np.float32), response_std=np.full(c, 4.0, np.float32), window_ms=np.asarray(window, np.float32))
    return Source("toy/calcium", "calcium", "sn22", {"xyz": torch.randn(c, 3), "kind": torch.full((c,), 2)}, info=info)


@pytest.mark.parametrize("window,bins", [((50, 500), [0, 1, 2, 3, 4]), ((150, 67), [1])])  # Sensorium 2022, Du et al. 2025 (FX20)
def test_response_window(window, bins):
    x = torch.rand(4, 30) * 10
    signal, valid = static_input(x, card(window))
    assert signal.shape == valid.shape == (4, 30, 10) and valid.dtype == torch.bool
    assert valid[0, 0].nonzero().flatten().tolist() == bins
    assert torch.allclose(signal[..., bins[0]], (x - 2) / 4) and signal[~valid].abs().max() == 0


def test_repetitions_are_averaged_before_clipping():
    x = torch.full((3, 30), 2.0)
    x[0] = 2.0 + 4 * 12  # 12 standard deviations
    signal, _ = static_input(x, card((50, 500)), groups=[[0, 1], [0], [2]])
    assert torch.allclose(signal[:, 0, 0], torch.tensor([6.0, 8.0, 0.0]))


def test_wrong_input_is_refused():
    with pytest.raises(ValueError, match="neurons"):
        static_input(torch.zeros(2, 29), card((50, 500)))
    with pytest.raises(ValueError, match="calcium"):
        static_input(torch.zeros(2, 30), Source("toy/eeg", "eeg", "eeg", {"xyz": torch.randn(30, 3)}))


def test_card_round_trip(tmp_path):
    c = card((50, 500))
    c.save(tmp_path / "card.npz")
    back = Source.from_npz(tmp_path / "card.npz", c.name)
    x = torch.rand(2, 30)
    assert torch.equal(static_input(x, back)[0], static_input(x, c)[0])
