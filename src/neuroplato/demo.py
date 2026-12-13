"""Interactive demo: decoding, encoding and conversion on the example recordings, computed live by the released model.

    neuroplato demo                 # or: python demo/app.py

Everything that is drawn comes from the model running on this machine (CPU is enough). The pictures are public-domain
pictures of the same object concepts (THINGSplus, CC0); they stand in for the photographs of the experiments, which are
not redistributed.
"""
from __future__ import annotations

import functools
import threading

import numpy as np
import torch
from torch.nn import functional as F

from . import hub
from .data import Example, bin_time, list_examples, load_example, pearson
from .model import NeuroPlato

COLOUR = {"eeg": "#2a78d6", "meg": "#eb6834", "mua": "#1baf7a", "lfp": "#9460c9", "fmri": "#3a3a38"}
LABEL = {"eeg": "EEG", "meg": "MEG", "mua": "MUA", "lfp": "LFP", "fmri": "fMRI"}
AREA = {2: "V1", 3: "V4", 4: "IT"}
INK, GRID, FONT = "#1c1c1a", "#e7e6e1", "Inter, Helvetica, Arial, sans-serif"
DIVERGING = [[0, "#2a78d6"], [0.5, "#f7f6f2"], [1, "#eb6834"]]
WORDMARK = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="-10.5 -0.5 713 111" role="img" aria-label="NeuroPlato"><defs><linearGradient id="gA" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="610" y2="0"><stop offset="0" stop-color="#2a78d6"/><stop offset="0.45" stop-color="#9460c9"/><stop offset="0.76" stop-color="#dd4f8c"/><stop offset="1" stop-color="#eb6834"/></linearGradient></defs><g fill="none" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"><path d="M0,100 V10 L52,100 V10 M76,70 H136 A30,30 0 1 0 129,89.3 M160,40 V73 A27,27 0 0 0 214,73 M214,40 V100 M244,100 V40 M244,70 A30,30 0 0 1 289,44 M300,70 a30,30 0 1 0 60,0 a30,30 0 1 0 -60,0" stroke="url(#gA)"/><path d="M386,100 V10 H411 A25,25 0 0 1 411,60 H386 M462,10 V100 M490,70 a30,30 0 1 0 60,0 a30,30 0 1 0 -60,0 M550,40 V100 M588,20 V82 A18,18 0 0 0 606,100 M572,40 H604" stroke="url(#gA)"/><path d="M647.00,44.02 A30,30 0 0 1 677.00,44.02" stroke="#2a78d6" stroke-width="15" stroke-linecap="butt"/><path d="M682.07,47.71 A30,30 0 0 1 691.34,76.24" stroke="#eb6834" stroke-width="15" stroke-linecap="butt"/><path d="M689.41,82.20 A30,30 0 0 1 665.14,99.84" stroke="#1baf7a" stroke-width="15" stroke-linecap="butt"/><path d="M658.86,99.84 A30,30 0 0 1 634.59,82.20" stroke="#9460c9" stroke-width="15" stroke-linecap="butt"/><path d="M632.66,76.24 A30,30 0 0 1 641.93,47.71" stroke="#3a3a38" stroke-width="15" stroke-linecap="butt"/><circle cx="662" cy="70" r="9.3" fill="#1c1c1a" stroke="none"/></g></svg>'''
CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
#np-head {text-align: center; padding: 10px 0 2px;}
#np-head svg {height: 46px; display: inline-block;}
#np-head p {color: #5c5c57; font-size: 15px; margin: 6px 0 0;}
.np-note {color: #6b6b66; font-size: 13px;}
.np-verdict {font-size: 16px;}
.np-cards {display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px;}
.np-card {border: 2px solid transparent; border-radius: 10px; padding: 5px; background: #fafaf8;}
.np-card.np-hit {border-color: #1c1c1a; background: #fff;}
.np-card img {width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 6px; display: block;}
.np-name {font-size: 13px; font-weight: 600; margin-top: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.np-bar {height: 5px; background: #e7e6e1; border-radius: 3px; margin: 4px 0 2px;}
.np-bar span {display: block; height: 100%; border-radius: 3px;}
.np-sim {font-size: 12px; color: #6b6b66;}
"""


class Engine:
    """The model plus caches of what has been computed for each example."""

    def __init__(self, repo=None, device="cpu"):
        self.repo = repo
        self.model = NeuroPlato.from_pretrained(repo, device=device)
        self.index = list_examples(repo)
        self.pictures = hub.fetch_dir("examples/pictures", repo)
        self._z: dict[tuple[str, int], torch.Tensor] = {}
        self._curve: dict[str, tuple] = {}
        self._lock = threading.Lock()  # one forward pass at a time: the CPU threads are shared

    @functools.lru_cache(maxsize=None)
    def example(self, name: str) -> Example:
        return load_example(name, self.repo)

    def z_image(self, name: str, image: int) -> torch.Tensor:
        """Normalised embeddings of the presentations of one image, in the order of presentation (computed once)."""
        key = (name, int(image))
        if key not in self._z:
            with self._lock:
                if key not in self._z:
                    ex = self.example(name)
                    idx = torch.where(ex.trial_image == int(image))[0]
                    idx = idx[ex.trial_rep[idx].argsort()]
                    valid = None if ex.valid is None else ex.mask[idx]
                    self._z[key] = self.model.embed_brain(ex.trials[idx], ex.source, valid=valid, normalize=True).cpu()
        return self._z[key]

    @functools.lru_cache(maxsize=None)
    def gallery(self, name: str) -> torch.Tensor:
        return F.normalize(self.example(name).gallery_z, dim=-1)

    def query(self, name: str, image: int, reps: int) -> torch.Tensor:
        """Mean of the first `reps` single-presentation embeddings of one image."""
        return self.z_image(name, image)[: int(reps)].mean(0)

    def accuracy_curve(self, name: str, progress=None) -> tuple[list[int], list[float], list[float]]:
        """Top-1 and top-5 accuracy over the query images against the number of presentations averaged."""
        if name in self._curve:
            return self._curve[name]
        ex, g = self.example(name), self.gallery(name)
        images = [int(i) for i in ex.query_images]
        for n, i in enumerate(images):
            if progress is not None:
                progress(n / len(images), desc=f"Embedding the presentations of image {n + 1} of {len(images)}")
            self.z_image(name, i)
        rmax = int(ex.trial_rep.max()) + 1
        steps = sorted({r for r in (1, 2, 3, 4, 6, 8, 12, 16, 20, 30, 40, 60, 80) if r < rmax} | {rmax})
        top1, top5 = [], []
        for r in steps:
            q = torch.stack([self.query(name, i, r) for i in images])
            sim = F.normalize(q, dim=-1) @ g.T
            rank = (sim > sim[torch.arange(len(q)), torch.tensor(images)][:, None]).sum(1)
            top1.append(100 * float((rank == 0).float().mean()))
            top5.append(100 * float((rank < 5).float().mean()))
        self._curve[name] = (steps, top1, top5)
        return self._curve[name]

    @functools.lru_cache(maxsize=None)
    def encoded(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicted response to every test image (in scoring bins) and its correlation with the measurement."""
        ex = self.example(name)
        pred = bin_time(self.model.encode(ex.gallery_z, ex.source).cpu(), ex.bin)
        return pred, pearson(pred, ex.measured)

    @functools.lru_cache(maxsize=64)
    def converted(self, source: str, target: str, reps: int):
        """Target response predicted from the source recording, for the images both examples have."""
        s, t = self.example(source), self.example(target)
        col = {x: n for n, x in enumerate(t.image_ids)}
        imgs = [int(i) for i in s.query_images if s.image_ids[int(i)] in col]
        if len(imgs) < 4:
            return None
        q = torch.stack([self.query(source, i, reps) for i in imgs])
        pred = bin_time(self.model.predict_response(q, t.source.to(self.model.device), from_brain=True).cpu(), t.bin)
        cols = [col[s.image_ids[i]] for i in imgs]
        return imgs, cols, pred, pearson(pred, t.measured[cols])

    def picture(self, concept: str) -> str:
        return str(self.pictures / f"{concept}.jpg")

    @functools.lru_cache(maxsize=None)
    def data_uri(self, concept: str) -> str:
        import base64

        return "data:image/jpeg;base64," + base64.b64encode((self.pictures / f"{concept}.jpg").read_bytes()).decode()


# ---------------------------------------------------------------------------------------------------------- drawing
def _layout(fig, height, title=None, **kw):
    fig.update_layout(height=height, margin=dict(l=64, r=18, t=52 if title else 26, b=46), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family=FONT, size=13, color=INK), title=dict(text=title, font=dict(size=14), x=0.0, xref="paper", y=0.97) if title else None, **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#c9c8c2")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#c9c8c2")
    return fig


def _standardise(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Deviation of every sensor x time bin from its mean over the reference images, in units of its spread."""
    return (x - ref.mean(0)) / ref.std(0).clamp_min(1e-8)


def _ms(ex: Example, rate: dict) -> np.ndarray:
    n = ex.measured.shape[-1]
    return (np.arange(n) + 0.5) * ex.bin * 1000.0 / rate[ex.source.signal_type]


def response_figure(ex: Example, maps: list[tuple[str, torch.Tensor]], rate: dict, height=330):
    """Side-by-side maps of one response each (sensors x time bins, or voxels in space for fMRI)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    st = ex.source.signal_type
    lim = float(max(m.abs().quantile(0.99) for _, m in maps)) or 1.0
    if st == "fmri":
        xyz = ex.source.sensors["xyz"].cpu().numpy()
        fig = make_subplots(rows=1, cols=len(maps), specs=[[{"type": "scene"}] * len(maps)], subplot_titles=[t for t, _ in maps], horizontal_spacing=0.02)
        for j, (_, m) in enumerate(maps):
            fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", hoverinfo="skip",
                                       marker=dict(size=2.2, color=m[:, 0].numpy(), colorscale=DIVERGING, cmin=-lim, cmax=lim, showscale=j == len(maps) - 1,
                                                   colorbar=dict(title="s.d.", thickness=10, len=0.7))), row=1, col=j + 1)
        cam = dict(eye=dict(x=0.0, y=-1.9, z=0.9))
        fig.update_scenes(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, aspectmode="data", camera=cam)
        return _layout(fig, height + 60, showlegend=False)
    t = _ms(ex, rate)
    fig = make_subplots(rows=1, cols=len(maps), subplot_titles=[x for x, _ in maps], shared_yaxes=True, horizontal_spacing=0.03)
    for j, (_, m) in enumerate(maps):
        fig.add_trace(go.Heatmap(z=m.numpy(), x=t, colorscale=DIVERGING, zmin=-lim, zmax=lim, showscale=j == len(maps) - 1,
                                 colorbar=dict(title="s.d.", thickness=10, len=0.8), hovertemplate="%{x:.0f} ms · sensor %{y}<br>%{z:.2f}<extra></extra>"), row=1, col=j + 1)
        fig.update_xaxes(title_text="Time after image onset (ms)", row=1, col=j + 1)
    fig.update_yaxes(autorange="reversed")
    if st in ("mua", "lfp"):  # electrodes are ordered by area: label the areas instead of electrode numbers
        kind = ex.source.sensors["kind"].cpu().numpy()
        edges = [int(i) for i in np.flatnonzero(np.diff(kind)) + 1]
        starts, ends = [0] + edges, edges + [len(kind)]
        fig.update_yaxes(tickvals=[(a + b) / 2 for a, b in zip(starts, ends)], ticktext=[AREA.get(int(kind[a]), "") for a in starts], row=1, col=1)
        for e in edges:
            fig.add_hline(y=e - 0.5, line=dict(color=INK, width=0.8))
    else:
        fig.update_yaxes(title_text="Sensor", row=1, col=1)
    return _layout(fig, height)


def accuracy_figure(r: torch.Tensor, ex: Example, rate: dict, title: str, height=250):
    """Correlation across images: over time (mean over sensors) for time series, as a histogram over voxels for fMRI."""
    import plotly.graph_objects as go

    c = COLOUR[ex.source.signal_type]
    fig = go.Figure()
    if ex.source.signal_type == "fmri":
        fig.add_trace(go.Histogram(x=r[:, 0].numpy(), nbinsx=60, marker_color=c, hovertemplate="r = %{x:.2f}<br>%{y} voxels<extra></extra>"))
        fig.update_xaxes(title_text="Pearson r across images, per voxel")
        fig.update_yaxes(title_text="Voxels")
    else:
        fig.add_trace(go.Scatter(x=_ms(ex, rate), y=r.mean(0).numpy(), mode="lines", line=dict(color=c, width=2.5), fill="tozeroy",
                                 fillcolor=c + "22", hovertemplate="%{x:.0f} ms<br>mean r = %{y:.3f}<extra></extra>"))
        fig.update_xaxes(title_text="Time after image onset (ms)")
        fig.update_yaxes(title_text="Mean r across images")
    return _layout(fig, height, title, showlegend=False)


def curve_figure(steps, top1, top5, reps: int, st: str, n: int, height=250):
    import plotly.graph_objects as go

    c = COLOUR[st]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=steps, y=top5, mode="lines+markers", name="Top-5", line=dict(color=c, width=2, dash="dot"), marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=steps, y=top1, mode="lines+markers", name="Top-1", line=dict(color=c, width=2.5), marker=dict(size=7)))
    fig.add_hline(y=100 / n, line=dict(color="#9a9993", width=1, dash="dash"), annotation_text="chance", annotation_position="top left")
    fig.add_vline(x=reps, line=dict(color=INK, width=1))
    fig.update_xaxes(title_text="Presentations averaged per image", type="log" if steps[-1] > 12 else "linear", tickvals=[x for x in steps if x in (1, 2, 4, 8, 12, 20, 40, 80)] if steps[-1] > 12 else steps)
    fig.update_yaxes(title_text=f"Correct among {n} (%)", range=[0, 104])
    return _layout(fig, height, "Accuracy over all query images of this example", legend=dict(orientation="h", y=1.0, x=1, xanchor="right", yanchor="bottom"))


# ---------------------------------------------------------------------------------------------------------- interface
def build(repo=None, device="cpu"):
    import gradio as gr

    eng = Engine(repo, device)
    rate = dict(eng.model.config["tokenizer"]["sampling_rate"], fmri=1.0)
    names = list(eng.index)
    pretty = lambda n: f"{eng.index[n]['dataset']} · {n.split('/')[1]}"
    choices = [(pretty(n), n) for n in names]
    params = sum(eng.model.num_parameters().values()) / 1e6

    def gallery_items(ex: Example, images) -> list[tuple[str, str]]:
        return [(eng.picture(ex.concepts[int(i)]), ex.concepts[int(i)].replace("_", " ")) for i in images]

    # ---- decoding
    def decode_setup(name):
        ex = eng.example(name)
        rmax = int(ex.trial_rep.max()) + 1
        return gr.Gallery(value=gallery_items(ex, ex.query_images), selected_index=0), gr.Slider(minimum=1, maximum=rmax, value=min(rmax, 4), step=1), 0

    def decode_run(name, pos, reps):
        ex = eng.example(name)
        st, n = ex.source.signal_type, len(ex.image_ids)
        image = int(ex.query_images[int(pos or 0)])
        reps = int(reps)
        sim = F.normalize(eng.query(name, image, reps), dim=-1) @ eng.gallery(name).T
        top = sim.topk(5)
        rank = int((sim > sim[image]).sum())
        vmax = max(float(top.values[0]), 1e-6)
        hits = "<div class='np-cards'>" + "".join(
            f"<div class='np-card{' np-hit' if j == image else ''}'><img src='{eng.data_uri(ex.concepts[j])}' alt=''><div class='np-name'>{k + 1}. {ex.concepts[j].replace('_', ' ')}</div>"
            f"<div class='np-bar'><span style='width:{100 * max(v, 0) / vmax:.0f}%;background:{COLOUR[st]}'></span></div><div class='np-sim'>cosine {v:.2f}</div></div>"
            for k, (j, v) in enumerate(zip(top.indices.tolist(), top.values.tolist()))) + "</div>"
        keep = (ex.trial_image == image) & (ex.trial_rep < reps)
        mean = ex.mean_response(image, reps)
        b = 1 if st == "fmri" else ex.bin
        shown = bin_time(mean, b)
        shown = shown / shown.std().clamp_min(1e-8)
        rec = response_figure(ex, [(f"{LABEL[st]} · mean of {int(keep.sum())} presentation{'s' if keep.sum() > 1 else ''}", shown)], rate, height=300)
        verdict = (f"<div class='np-verdict'><b>{'Correct' if rank == 0 else f'Rank {rank + 1}'}</b> among {n} candidate images · shown: "
                   f"<b>{ex.concepts[image].replace('_', ' ')}</b> · decoded: <b>{ex.concepts[top.indices[0]].replace('_', ' ')}</b></div>")
        return hits, verdict, rec

    def decode_curve(name, reps, progress=gr.Progress()):
        ex = eng.example(name)
        steps, t1, t5 = eng.accuracy_curve(name, progress)
        return curve_figure(steps, t1, t5, int(reps), ex.source.signal_type, len(ex.image_ids))

    # ---- encoding
    def encode_setup(name):
        ex = eng.example(name)
        return gr.Gallery(value=gallery_items(ex, range(len(ex.image_ids))), selected_index=0), 0

    def encode_run(name, pos):
        ex = eng.example(name)
        pred, r = eng.encoded(name)
        i = int(pos or 0)
        p, m = _standardise(pred[i], pred), _standardise(ex.measured[i], ex.measured)
        pc = float(torch.corrcoef(torch.stack([p.flatten(), m.flatten()]))[0, 1])
        fig = response_figure(ex, [("Predicted from the image", p), ("Measured (mean over presentations)", m)], rate)
        unit = "voxels" if ex.source.signal_type == "fmri" else "sensors × time bins"
        txt = (f"<div class='np-verdict'><b>{ex.concepts[i].replace('_', ' ')}</b> · pattern correlation between prediction and measurement for this image: "
               f"<b>r = {pc:.2f}</b></div><div class='np-note'>Maps show the image-specific response: deviation from the mean over the {len(ex.image_ids)} test images, "
               f"per {'voxel' if ex.source.signal_type == 'fmri' else 'sensor and time bin'}. Across images: mean r = {float(r.mean()):.3f} over {r.numel():,} {unit}; "
               f"no parameter was fitted to this individual's test data.</div>")
        return fig, txt, accuracy_figure(r, ex, rate, "Encoding accuracy for this individual")

    # ---- conversion
    def convert_setup(source, target):
        s = eng.example(source)
        rmax = int(s.trial_rep.max()) + 1
        have = set(eng.example(target).image_ids)
        shared = [int(i) for i in s.query_images if s.image_ids[int(i)] in have] if source != target else []
        return gr.Gallery(value=gallery_items(s, shared), selected_index=0 if shared else None), gr.Slider(minimum=1, maximum=rmax, value=rmax, step=1), 0

    def convert_run(source, target, pos, reps):
        import plotly.graph_objects as go

        s, t = eng.example(source), eng.example(target)
        out = None if source == target else eng.converted(source, target, int(reps))
        if source == target or out is None:
            msg = "Choose two different recordings." if source == target else f"{pretty(source)} and {pretty(target)} have no test images in common, so a conversion cannot be compared with a measurement. THINGS-MEG, THINGS-fMRI and TVSD share their test images."
            return _layout(go.Figure(), 120), f"<div class='np-verdict'>{msg}</div>", _layout(go.Figure(), 120)
        imgs, cols, pred, r = out
        i = min(int(pos or 0), len(imgs) - 1)
        ref = t.measured[cols]
        p, m = _standardise(pred[i], pred), _standardise(ref[i], ref)
        pc = float(torch.corrcoef(torch.stack([p.flatten(), m.flatten()]))[0, 1])
        a, b = LABEL[s.source.signal_type], LABEL[t.source.signal_type]
        fig = response_figure(t, [(f"{b} predicted from the {a} recording", p), (f"{b} measured", m)], rate)
        txt = (f"<div class='np-verdict'><b>{s.concepts[imgs[i]].replace('_', ' ')}</b> · {pretty(source)} → {pretty(target)} · pattern correlation for this image: <b>r = {pc:.2f}</b></div>"
               f"<div class='np-note'>The {a} recording ({int(reps)} presentation{'s' if int(reps) > 1 else ''} per image) is embedded, and the generation head predicts the response of the target's "
               f"sensors from that embedding. No image enters, and no paired data of the two individuals was used. Across the {len(imgs)} shared images: mean r = {float(r.mean()):.3f}.</div>")
        return fig, txt, accuracy_figure(r, t, rate, f"Conversion accuracy across the {len(imgs)} shared images")

    with gr.Blocks(title="NeuroPlato demo") as app:
        gr.HTML(f"<div id='np-head'>{WORDMARK}"
                f"<p>One model for decoding, encoding and conversion of visual brain responses · {params:.1f}M parameters · running on {device}</p></div>")
        with gr.Tabs():
            with gr.Tab("Decode · brain → image"):
                gr.Markdown("Pick a recording and an image. The model embeds the single presentations of that image, averages them and looks for the nearest among all test images of the data set.")
                with gr.Row():
                    with gr.Column(scale=5):
                        d_name = gr.Dropdown(choices, value=names[0], label="Recording")
                        d_reps = gr.Slider(1, 4, value=4, step=1, label="Presentations averaged")
                        d_gal = gr.Gallery(label="Image shown (public-domain picture of the same concept)", columns=6, height=250, allow_preview=False, object_fit="cover")
                        d_curve = gr.Plot(show_label=False)
                    with gr.Column(scale=6):
                        d_verdict = gr.HTML()
                        gr.HTML("<div class='np-note'>Decoded: the five nearest of all candidates. The frame marks the image that was shown.</div>")
                        d_hits = gr.HTML()
                        d_rec = gr.Plot(show_label=False)
                d_pos = gr.State(0)
            with gr.Tab("Encode · image → brain") as e_tab:
                gr.Markdown("Pick an individual and an image. The model predicts the response of every sensor or voxel of that individual from the image embedding; the measurement is shown beside it.")
                with gr.Row():
                    with gr.Column(scale=4):
                        e_name = gr.Dropdown(choices, value=next((n for n in names if "meg" in n), names[0]), label="Individual to predict")
                        e_gal = gr.Gallery(label="Test images (public-domain picture of the same concept)", columns=5, height=520, allow_preview=False, object_fit="cover")
                    with gr.Column(scale=7):
                        e_txt = gr.HTML()
                        e_fig = gr.Plot(show_label=False)
                        e_acc = gr.Plot(show_label=False)
                e_pos = gr.State(0)
            with gr.Tab("Convert · brain → brain") as c_tab:
                gr.Markdown("Pick a source recording and a target individual. The model predicts what the target's sensors would have recorded, from the source recording alone.")
                with gr.Row():
                    with gr.Column(scale=4):
                        c_src = gr.Dropdown(choices, value=next((n for n in names if "meg" in n), names[0]), label="Source recording")
                        c_tgt = gr.Dropdown(choices, value=next((n for n in names if "mua" in n), names[-1]), label="Target individual")
                        c_reps = gr.Slider(1, 4, value=4, step=1, label="Presentations of the source averaged")
                        c_gal = gr.Gallery(label="Images that both recordings have", columns=5, height=330, allow_preview=False, object_fit="cover")
                    with gr.Column(scale=7):
                        c_txt = gr.HTML()
                        c_fig = gr.Plot(show_label=False)
                        c_acc = gr.Plot(show_label=False)
                c_pos = gr.State(0)
        gr.HTML("<p class='np-note' style='text-align:center'>Recordings: THINGS-EEG2 (CC BY 4.0), THINGS-data MEG and fMRI (CC0), TVSD (CC BY 4.0). "
                "Pictures: THINGSplus (CC0), same object concept as the experimental photograph, not the photograph itself.</p>")

        def on_pick(evt):  # index of the clicked picture
            return evt.index

        on_pick.__annotations__ = {"evt": gr.SelectData}  # set here: annotations of this module are strings (postponed evaluation)

        d_out = [d_hits, d_verdict, d_rec]
        d_name.change(decode_setup, d_name, [d_gal, d_reps, d_pos]).then(decode_run, [d_name, d_pos, d_reps], d_out).then(decode_curve, [d_name, d_reps], d_curve)
        d_gal.select(on_pick, None, d_pos).then(decode_run, [d_name, d_pos, d_reps], d_out)
        d_reps.release(decode_run, [d_name, d_pos, d_reps], d_out).then(decode_curve, [d_name, d_reps], d_curve)
        e_out = [e_fig, e_txt, e_acc]
        e_name.change(encode_setup, e_name, [e_gal, e_pos]).then(encode_run, [e_name, e_pos], e_out)
        e_gal.select(on_pick, None, e_pos).then(encode_run, [e_name, e_pos], e_out)
        c_out = [c_fig, c_txt, c_acc]
        for w in (c_src, c_tgt):
            w.change(convert_setup, [c_src, c_tgt], [c_gal, c_reps, c_pos]).then(convert_run, [c_src, c_tgt, c_pos, c_reps], c_out)
        c_gal.select(on_pick, None, c_pos).then(convert_run, [c_src, c_tgt, c_pos, c_reps], c_out)
        c_reps.release(convert_run, [c_src, c_tgt, c_pos, c_reps], c_out)
        # the first tab is computed when the page opens, the others when they are first opened
        app.load(decode_setup, d_name, [d_gal, d_reps, d_pos]).then(decode_run, [d_name, d_pos, d_reps], d_out).then(decode_curve, [d_name, d_reps], d_curve)
        e_tab.select(encode_setup, e_name, [e_gal, e_pos]).then(encode_run, [e_name, e_pos], e_out)
        c_tab.select(convert_setup, [c_src, c_tgt], [c_gal, c_reps, c_pos]).then(convert_run, [c_src, c_tgt, c_pos, c_reps], c_out)
    app.np_allowed = [str(eng.pictures)]
    return app


def launch(repo=None, device="cpu", port: int | None = None, browser: bool = True, **kw):
    import gradio as gr

    app = build(repo, device)
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="stone", font=["Helvetica", "Arial", "sans-serif"])
    kw.setdefault("server_name", "127.0.0.1")
    return app.launch(server_port=port, inbrowser=browser, share=False, theme=theme, css=CSS, allowed_paths=app.np_allowed, **kw)
