"""Display-only, template dSPM for EEG and MEG. No model inputs or scores are modified."""
from __future__ import annotations

import base64
import hashlib
import json
from functools import lru_cache
from html import escape
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
SIGNALS = ("eeg", "meg")


@lru_cache(maxsize=2)
def _operator(signal):
    # Responses to unit impulses at each channel, computed with MNE on fsaverage.
    # Rows are consecutive XYZ triplets at the visible ico-5 source locations.
    with np.load(HERE / "dspm.npz", allow_pickle=False) as archive:
        return archive[signal], str(archive[signal + "_layout"])


def _magnitude(kernel, x):
    """Batched vector inverse, then norm, in image × time × source order."""
    n, channels, bins = x.shape
    vectors = kernel @ x.transpose(1, 0, 2).reshape(channels, -1)
    vectors = vectors.reshape(-1, 3, n, bins)
    return np.linalg.norm(vectors, axis=1).transpose(1, 2, 0)


@lru_cache(maxsize=12)
def _baseline(signal: str, reference: torch.Tensor):
    """Cache only the means for an immutable set of examples, in bounded batches."""
    kernel, _ = _operator(signal)
    x = reference.detach().cpu().numpy()
    centre = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    total = np.zeros((x.shape[-1], len(kernel) // 3), np.float64)
    for start in range(0, len(x), 8):
        total += _magnitude(kernel, x[start:start + 8] - centre).sum(axis=0, dtype=np.float64)
    return centre, (total / len(x)).astype(np.float32)


def contrast(ex, response, reference):
    """Image contrast in dSPM magnitude, relative to the same bin at each source."""
    signal = ex.source.signal_type
    kernel, layout = _operator(signal)
    xyz = ex.source.sensors["xyz"].detach().cpu().numpy().astype("<f4")
    if hashlib.sha256(xyz.tobytes()).hexdigest() != layout:
        raise ValueError("The dSPM template requires the example montage in its original channel order.")
    centre, baseline = _baseline(signal, reference)
    x = response.detach().cpu().numpy() - centre
    return _magnitude(kernel, x[None])[0] - baseline


def panel(ex, maps, rate, r=None):
    """Send only the selected image's signed, quantized source contrasts to the browser."""
    signal = ex.source.signal_type
    values = np.stack([contrast(ex, x, ref) for _, x, ref in maps])
    limit = max(float(np.percentile(values, 99.5)), 1e-8)
    duration = ex.bin * 1000 / rate[signal]
    frames = values.shape[1]
    count = len(maps[0][2])
    fields = []
    for (label, _, _), values_i in zip(maps, values):
        step = max(float(np.abs(values_i).max()) / 127, 1e-10)
        packed = np.rint(values_i / step).astype("i1")
        data = base64.b64encode(packed.tobytes()).decode("ascii")
        fields.append(
            f'<figure><figcaption>{escape(label)}</figcaption>'
            f'<canvas width="600" height="800" data-step="{step}" data-map="{data}" '
            f'aria-label="{escape(label)}. Lateral cortex, left above right."></canvas></figure>'
        )
    # Pearson r is the original sensor-space score, never a correlation of the display maps.
    scores = "" if r is None else ",".join(f"{x:.3f}" for x in r.mean(0).tolist())
    return f"""
    <section class="np-source" data-ms="{duration}" data-limit="{limit}" data-r="{scores}">
      <header><strong>{signal.upper()} · dSPM source estimate</strong><output></output></header>
      <div class="np-views">{''.join(fields)}</div>
      <div class="np-time">
        <button class="np-play" type="button" aria-label="Play time course">Play</button>
        <span>0</span><input type="range" aria-label="Time after image onset"
          min="0" max="{frames - 1}" step="1" value="{min(7, frames - 1)}">
        <span>{frames * duration:,.0f} ms</span>
      </div>
      <div class="np-key"><span>≤ mean</span><i></i><span class="np-max">+{limit:.3f} dSPM</span>
        <label>Brightness <select aria-label="Shared brightness">
          <option value="1">1×</option><option value="2">2×</option><option value="4">4×</option>
        </select></label><span class="np-score"></span></div>
      <footer>Left hemisphere above right · fsaverage · HCP-MMP1.0<br>
        Black marks values at or below the {count}-image mean. Spatial resolution is limited.</footer>
    </section>"""


def viewer():
    """A local canvas viewer. Dragging and playback never call the model or server."""
    import gradio as gr

    atlas = json.loads((HERE / "lateral.json").read_text())
    for key in ("shade", "lines"):
        data = (HERE / f"lateral_{key}.png").read_bytes()
        atlas[key] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    script = f"const atlas = {json.dumps(atlas)};\n" + (HERE / "render.js").read_text()
    return gr.HTML(
        value="", visible=False, apply_default_css=False,
        js_on_load=script + "\n" + (HERE / "viewer.js").read_text(),
        css_template=(HERE / "viewer.css").read_text(),
    )
