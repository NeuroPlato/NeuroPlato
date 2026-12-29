"""Reproduce the Allen Visual Coding and Sensorium 2023 retrieval results of the paper from the public recordings.

    AllenVC  Neuropixels spikes, natural scenes: 24 sessions, six image folds with one model each, 19-20 test images per fold
    Sens23   two-photon calcium imaging, video: eight mice, 48-312 test segments of 1 s

The recordings scored here were part of fine-tuning; their test images and segments were not. The script reads the original
files, embeds the responses averaged over repetitions and one presentation at a time, embeds the images, and identifies each
image or segment among all test images or segments of the recording (cosine similarity). The mean over recordings (and folds)
is the number of the paper.

Data (see docs/DATA.md for the terms):
    AllenVC  the AllenSDK cache (ecephys_cache_dir): session_<id>/session_<id>.nwb and natural_scene_templates/ (needs h5py)
    Sens23   the unpacked folders dynamic<mouse>-*, in any subfolder of the data folder

    pip install ".[vision]" h5py
    python examples/06_mouse_datasets.py AllenVC --data /path/to/ecephys_cache_dir [--folds 0] [--only 715093703] [--device cuda]
    python examples/06_mouse_datasets.py Sens23 --data /path/to/Sensorium2023 [--only 29156] [--device cuda]

--only and --folds restrict the run to some recordings and folds; the paper's number is the mean over all of them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import neuroplato as npl
from neuroplato.calcium import video_input
from neuroplato.spikes import count_input
from neuroplato.vision import ImageFeatures

REPO = "NeuroPlato/neuroplato-mouse-finetuned"
PAPER = {"AllenVC": (52.9, 27.7), "Sens23": (41.7, 34.2)}  # top-1 (%): repetitions averaged, single presentation


def load_allen(folder: Path, source):
    """Test presentations x units x 20 bins of 10 ms, image index of every presentation, test images."""
    import h5py

    session = source.name.split("session-")[1]
    with h5py.File(folder / f"session_{session}" / f"session_{session}.nwb", "r") as f:
        g = f["intervals/natural_scenes_presentations"]
        frame, start = g["frame"][:].astype(int), g["start_time"][:]
        keep = np.isin(frame, source.info["test_images"])
        ids, label = np.unique(frame[keep], return_inverse=True)
        edges = start[keep][:, None] + np.arange(21) * 0.01
        row = {int(u): i for i, u in enumerate(f["units/id"][:])}
        end = f["units/spike_times_index"][:].astype(int)
        counts = np.empty((len(edges), source.n_sensors, 20), np.float32)
        for c, unit in enumerate(source.info["unit_ids"]):
            i = row[int(unit)]
            spikes = f["units/spike_times"][(end[i - 1] if i else 0) : end[i]]
            counts[:, c] = np.diff(np.searchsorted(spikes, edges), axis=1)
    scenes = folder / "natural_scene_templates"
    return counts, label, [Image.open(scenes / f"natural_scene_{i}.tiff").convert("L") for i in ids]


def letterbox(frame) -> Image.Image:
    """A 36 x 64 video frame on a grey 224 x 224 canvas: the whole screen, as the model saw it."""
    canvas = np.full((224, 224), 128, np.uint8)
    canvas[49:175] = np.asarray(Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).resize((224, 126), Image.BILINEAR))
    return Image.fromarray(canvas)


def load_sens23(folder: Path, source):
    """Test segments x neurons x 10 bins of 100 ms, segment index of every presentation, one frame per segment."""
    mouse = source.name.split("mouse-")[1]
    d = next((p for p in sorted(folder.rglob(f"dynamic{mouse}-*")) if p.is_dir()), None)
    if d is None:
        raise FileNotFoundError(f"dynamic{mouse}-* not found in {folder}")
    ids = d / "meta/neurons/unit_ids.npy"
    ids = np.load(ids) if ids.exists() else np.arange(source.n_sensors)
    if hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() != str(source.info["unit_ids_sha256"]):
        raise ValueError(f"{d.name}: the neurons are not those of the source card (unit ids differ)")
    trial, start, label = (source.info[k].astype(int) for k in ("test_trial", "test_start", "test_segment"))
    x = np.empty((len(trial), source.n_sensors, 10), np.float32)
    images = {}
    for t in np.unique(trial):
        response = np.load(d / f"data/responses/{t}.npy", mmap_mode="r")
        video = np.load(d / f"data/videos/{t}.npy", mmap_mode="r")
        for j in np.flatnonzero(trial == t):
            s = start[j]  # 30 frames of 1/30 s; the image is the 11th frame (333 ms)
            x[j] = np.asarray(response[:, s : s + 30], np.float32).reshape(-1, 10, 3).mean(-1)
            if label[j] not in images:
                images[label[j]] = letterbox(np.asarray(video[:, :, s + 10]))
    return x.astype(np.float16).astype(np.float32), label, [images[i] for i in range(len(images))]


@torch.no_grad()
def score(model, source, x, label, images, features, paper):
    groups = [np.flatnonzero(label == i) for i in range(len(images))]
    prepare = (lambda g=None: (count_input(x, source, g), None)) if source.signal_type == "spikes" else (lambda g=None: video_input(x, source, g))
    with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=paper):
        gallery = model.embed_image(features(images), source.group, normalize=True).float()
        z = []
        for g in (groups, None):
            signal, valid = prepare(g)
            z.append(model.embed_brain(signal, source, valid=valid, normalize=True).float())
    hit = lambda q, target: 100 * float(((q @ gallery.T).argmax(1).cpu() == torch.as_tensor(target)).float().mean())
    return hit(z[0], np.arange(len(images))), hit(z[1], label)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dataset", choices=sorted(PAPER))
    p.add_argument("--data", required=True, type=Path, help="folder with the files named above")
    p.add_argument("--folds", type=int, nargs="+", default=range(6), help="AllenVC: image folds to run (default: all six)")
    p.add_argument("--only", nargs="+", default=None, help="session or mouse ids to run (default: all)")
    p.add_argument("--repo", default=REPO, help="Hub repository or local folder of the weights")
    p.add_argument("--encoder", default=None, help="local copy of the vision encoder folder (default: download)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=("paper", "float32"), default=None, help="default: paper on a GPU, float32 on a CPU")
    p.add_argument("--out", default="", help="optional JSON file for the results")
    a = p.parse_args()
    paper = (a.precision or ("paper" if a.device.startswith("cuda") else "float32")) == "paper"
    if paper and not a.device.startswith("cuda"):
        raise SystemExit("--precision paper needs a CUDA device")

    features = ImageFeatures(device=a.device, encoder=a.encoder, dtype=torch.float16 if paper else torch.float32)
    models = {f"AllenVC/fold{k}": f"allen-vc/fold{k}/" for k in a.folds} if a.dataset == "AllenVC" else {"Sens23": "sens23/"}
    load = load_allen if a.dataset == "AllenVC" else load_sens23
    results = {}
    for size, prefix in models.items():
        model = npl.NeuroPlato.from_pretrained(a.repo, device=a.device, size=size)
        names = [n for n in model.sources() if n.startswith(prefix) and (a.only is None or n.split("-")[-1] in a.only)]
        for name in names:
            source = model.source(name)
            x, label, images = load(a.data.expanduser(), source)
            top1, single = score(model, source, x, label, images, features, paper)
            results[name] = dict(candidates=len(images), presentations=len(x), top1=top1, top1_single=single)
            print(f"{name}: 1 of {len(images)}, repetitions averaged {top1:.1f}%, single presentation {single:.1f}%", flush=True)
    if not results:
        raise SystemExit("no recording selected")
    mean = [np.mean([r[k] for r in results.values()]) for k in ("top1", "top1_single")]
    print(f"mean of {len(results)}: top-1 {mean[0]:.1f}% averaged, {mean[1]:.1f}% single presentation")
    print("paper, all recordings: top-1 {:.1f}% averaged, {:.1f}% single presentation".format(*PAPER[a.dataset]))
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
