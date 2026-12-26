"""Display-only, template minimum-norm source estimates for EEG and MEG. No model inputs or scores are modified."""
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


@lru_cache(maxsize=4)
def _operator(signal, recording=None):
    # Minimum norm without noise normalization, computed with MNE on fsaverage, for the
    # normalized values the model works with. The EEG operator undoes the session whitening,
    # interpolates noisy electrodes and applies the average reference. MEG channels are
    # returned to sensor units with the scale of each example recording.
    # Rows are the ico-4 subset of the ico-5 inverse, projected on the outward cortical normal; the medial wall is zero.
    with np.load(HERE / "source.npz", allow_pickle=False) as archive:
        kernel, layout = archive[signal], str(archive[signal + "_layout"])
        if signal == "meg":
            names = [str(n) for n in archive["meg_recordings"]]
            scale = archive["meg_scale"]
            kernel = kernel * (scale[names.index(recording)] if recording in names else scale.mean(0))
        return kernel, layout


@lru_cache(maxsize=12)
def _mean(reference: torch.Tensor):
    """Mean over an immutable set of images at each channel and time."""
    return reference.detach().cpu().numpy().mean(axis=0, dtype=np.float64).astype(np.float32)


def _contrast(ex, response, reference):
    """Signed source amplitude along the cortical normal, after removing the mean over images: time × source."""
    signal = ex.source.signal_type
    kernel, layout = _operator(signal, ex.source.name)
    xyz = ex.source.sensors["xyz"].detach().cpu().numpy().astype("<f4")
    if hashlib.sha256(xyz.tobytes()).hexdigest() != layout:
        raise ValueError("The source template requires the example montage in its original channel order.")
    return (kernel @ (response.detach().cpu().numpy() - _mean(reference))).T


@lru_cache(maxsize=1)
def _geometry():
    mesh = json.loads((HERE / "mesh.json").read_text())
    visible = np.concatenate([
        np.frombuffer(base64.b64decode(side["area"]), "u1")[:mesh["k"]] != 8
        for side in mesh["parts"]
    ])
    lateral = np.frombuffer(base64.b64decode(mesh["lateral"]), "<u2")
    return visible, lateral


def contrast(ex, response, reference):
    """Signed amplitudes at the lateral samples, for offline figures and correlations."""
    return _contrast(ex, response, reference)[:, _geometry()[1]]


def _pack(field):
    step = max(float(np.abs(field).max()) / 127, 1e-10)
    packed = np.rint(field / step).astype("i1")
    return [step, base64.b64encode(packed.tobytes()).decode("ascii")]


def _source_scores(contrasts, lateral):
    p, m = [v[:, lateral].astype(np.float64) for v in contrasts]

    def pearson(a, b):
        x = a - a.mean(axis=-1, keepdims=True)
        y = b - b.mean(axis=-1, keepdims=True)
        denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
        return np.sum(x * y, axis=-1) / np.maximum(denom, 1e-30)

    return [float(pearson(p.ravel(), m.ravel())), *pearson(p, m).tolist()]


def panel(ex, maps, rate, r=None):
    """Send quantized cortical fields only. Scores always use unquantized contrasts."""
    signal = ex.source.signal_type
    active, lateral = _geometry()
    series = np.stack([_contrast(ex, x, ref) for _, x, ref in maps])
    pair = len(maps) == 2
    count = len(maps[0][2])
    duration = ex.bin * 1000 / rate[signal]
    frames = series.shape[1]

    def limit(v):
        return max(float(np.percentile(np.abs(v[..., active]), 99)), 1e-7)

    payload = dict(fields=[_pack(v) for v in series], limit=limit(series), residual=0, sensor=[], source=[])
    if pair:
        payload["residual"] = limit(series[1] - series[0])
        payload["source"] = _source_scores(series, lateral[active[lateral]])
        if r is not None:
            payload["sensor"] = r.mean(0).tolist()

    def buttons(names, attr):
        return "".join(
            f'<button type="button" data-{attr}="{i}" aria-pressed="{str(i == 0).lower()}">{s}</button>'
            for i, s in enumerate(names)
        )

    fields = "".join(
        f'<figure><figcaption>{escape(label)}</figcaption><canvas width="600" height="800" '
        f'aria-label="{escape(label)}. Arrow keys rotate, plus and minus zoom, Home resets."></canvas></figure>'
        for label, _, _ in maps
    )
    views = buttons(["Pair", "Swipe", "Difference"], "layer") if pair else ""
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    return f"""
    <section class="np-source" data-ms="{duration}" data-count="{count}" data-all="{len(ex.measured)}"
      data-series='{encoded}'>
      <header><strong>{signal.upper()} · source estimate</strong><output></output></header>
      <div class="np-toolbar">
        <div class="np-modes" role="group" aria-label="Comparison">{views}</div>
      </div>
      <div class="np-angles"></div>
      <div class="np-views">{fields}</div>
      <div class="np-pick" aria-live="polite"></div>
      <div class="np-time">
        <button class="np-play" type="button" aria-label="Play time course">Play</button>
        <span>0</span><input type="range" aria-label="Time after image onset"
          min="0" max="{frames - 1}" step="1" value="{min(5, frames - 1)}">
        <span>{frames * duration:,.0f} ms</span>
      </div>
      <input hidden class="np-wipe" type="range" aria-label="Swipe divider" min="0" max="100" value="50">
      <div class="np-key"><span class="np-min"></span><i>0</i><span class="np-max"></span>
        <label>Brightness <select aria-label="Shared brightness">
          <option value="1">1×</option><option value="2">2×</option><option value="4">4×</option>
        </select></label></div>
      <div class="np-score"></div>
      <footer><div class="np-detail"></div>
        Left above right · fsaverage · HCP-MMP1.0 · limited spatial resolution<br>
        The first bin is centred at 10 ms. No prestimulus baseline is available or subtracted.</footer>
    </section>"""


def viewer():
    """Use a local WebGL2 renderer with a fixed lateral canvas fallback."""
    import gradio as gr

    atlas = json.loads((HERE / "lateral.json").read_text())
    for key in ("shade", "lines"):
        data = (HERE / f"lateral_{key}.png").read_bytes()
        atlas[key] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    script = f"const atlas = {json.dumps(atlas)};\nconst mesh = {(HERE / 'mesh.json').read_text()};\n"
    return gr.HTML(
        value="", visible=False, apply_default_css=False,
        js_on_load=script + "\n".join((HERE / name).read_text() for name in ("render.js", "brain3d.js", "viewer.js")),
        css_template="\n".join((HERE / name).read_text() for name in ("controls.css", "viewer.css")),
    )
