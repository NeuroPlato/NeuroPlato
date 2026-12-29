"""Reproduce the full fine-tuning results of the paper for a held-out mouse (Fig. 5e) from the public recordings.

    Sens22   Sensorium 2022 (Willeke et al. 2022), mouse 23964, 100 test images
    Du25     Du et al. 2025, mouse FX20, 500 test images

The mouse was left out of joint pretraining; the model was then fine-tuned on that mouse's own training images. The script
standardises the test responses, embeds them averaged over the repetitions of each image and one presentation at a time,
embeds the test images, and identifies each image among all of them (cosine similarity).

Data (see docs/DATA.md for the terms):
    Sens22   static23964-4-22-GrayImageNet-94c6ff995dac583098847cfecd43e7b6.zip (or the unpacked folder)
             from https://gin.g-node.org/cajal/Sensorium2022
    Du25     FX20_nat60k_2023_09_29.npz and nat60k_text16.mat from https://doi.org/10.25378/janelia.28797638.v2
             (needs scipy)

    pip install ".[vision]"
    python examples/05_mouse_finetuned.py Sens22 --data /path/to/Sensorium2022 [--device cuda]
    python examples/05_mouse_finetuned.py Du25 --data /path/to/du2025 [--device cuda]

--precision paper (the default on a GPU) evaluates as the paper did: vision encoder in float16, model under bfloat16 autocast.
The vision encoder (OpenCLIP ViT-H/14, about 2.5 GB) is downloaded on first use; --encoder points to a local copy.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

import neuroplato as npl
from neuroplato.calcium import static_input
from neuroplato.vision import ImageFeatures

REPO = "NeuroPlato/neuroplato-mouse-finetuned"
SOURCE = {"Sens22": "sens22/mouse-23964", "Du25": "du25/mouse-FX20"}
PAPER = {"Sens22": (97.0, 67.4), "Du25": (92.8, 61.9)}  # top-1 (%): repetitions averaged, single trial


def load_sens22(folder: Path):
    """Test presentations x neurons, image index of every presentation, test images (8-bit grey), unit ids."""
    hits = sorted(folder.glob("static23964-4-22-GrayImageNet-*"))
    if not hits:
        raise FileNotFoundError(f"static23964-4-22-GrayImageNet-*.zip not found in {folder}")
    path = next((p for p in hits if p.is_dir()), hits[0])
    if path.is_dir():
        load = lambda n: np.load(path / n, allow_pickle=False)
    else:
        z = zipfile.ZipFile(path)
        root = z.namelist()[0].split("/")[0]
        load = lambda n: np.load(io.BytesIO(z.read(f"{root}/{n}")), allow_pickle=False)
    test = np.flatnonzero(load("meta/trials/tiers.npy").astype(str) == "test")
    ids, label = np.unique(load("meta/trials/frame_image_id.npy").astype(np.int64)[test], return_inverse=True)
    x = np.stack([load(f"data/responses/{t}.npy") for t in test])
    first = [test[label == i][0] for i in range(len(ids))]
    images = [np.clip(np.round(load(f"data/images/{t}.npy")[0]), 0, 255).astype(np.uint8) for t in first]
    return x, label, images, load("meta/neurons/unit_ids.npy").astype(np.int64)


def load_du25(folder: Path):
    from scipy.io import loadmat

    with np.load(folder / "FX20_nat60k_2023_09_29.npz", allow_pickle=True) as z:
        s, k = z["ss_all"], z["istim_ss"].astype(int)  # 500 images x 10 repetitions x neurons, index of every image
    stimuli = loadmat(folder / "nat60k_text16.mat", variable_names=["img"])["img"]  # 66 x 264 x 68,000
    label = np.repeat(np.arange(len(k)), [len(v) for v in s])
    return np.concatenate(list(s)), label, [stimuli[:, :, i] for i in k], None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dataset", choices=sorted(SOURCE))
    p.add_argument("--data", required=True, type=Path, help="folder with the files named above")
    p.add_argument("--repo", default=REPO, help="Hub repository or local folder of the weights")
    p.add_argument("--encoder", default=None, help="local copy of the vision encoder folder (default: download)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=("paper", "float32"), default=None, help="default: paper on a GPU, float32 on a CPU")
    p.add_argument("--out", default="", help="optional JSON file for the results")
    a = p.parse_args()
    gpu = a.device.startswith("cuda")
    paper = (a.precision or ("paper" if gpu else "float32")) == "paper"
    if paper and not gpu:
        raise SystemExit("--precision paper needs a CUDA device")

    x, label, images, unit_ids = (load_sens22 if a.dataset == "Sens22" else load_du25)(a.data.expanduser())
    model = npl.NeuroPlato.from_pretrained(a.repo, device=a.device, size=a.dataset)
    source = model.source(SOURCE[a.dataset])
    if unit_ids is not None and hashlib.sha256(unit_ids.astype("<i8").tobytes()).hexdigest() != str(source.info["unit_ids_sha256"]):
        raise ValueError("the neurons of this file are not those of the source card (unit ids differ)")
    x = x.astype(np.float16).astype(np.float32)  # the copy the model was trained and evaluated on is float16

    from PIL import Image

    grids = ImageFeatures(device=a.device, encoder=a.encoder, dtype=torch.float16 if paper else torch.float32)([Image.fromarray(i) for i in images])
    n = len(images)
    groups = [np.flatnonzero(label == i) for i in range(n)]
    with torch.autocast("cuda" if gpu else "cpu", dtype=torch.bfloat16, enabled=paper):
        gallery = model.embed_image(grids, source.group, normalize=True).float()
        signal, valid = static_input(x, source, groups)
        averaged = model.embed_brain(signal, source, valid=valid, normalize=True).float()
        signal, valid = static_input(x, source)
        single = model.embed_brain(signal, source, valid=valid, normalize=True).float()

    def top(z, target, k):
        best = (z @ gallery.T).topk(k, 1).indices.cpu()
        return 100 * float((best == torch.as_tensor(target)[:, None]).any(1).float().mean())

    r = dict(dataset=a.dataset, images=n, presentations=len(x), precision="paper" if paper else "float32",
             top1=top(averaged, np.arange(n), 1), top5=top(averaged, np.arange(n), 5), top1_single=top(single, label, 1), top5_single=top(single, label, 5))
    print(f"{a.dataset}, {n} images: repetitions averaged top-1 {r['top1']:.1f}%, top-5 {r['top5']:.1f}%; "
          f"single trial top-1 {r['top1_single']:.1f}%, top-5 {r['top5_single']:.1f}%")
    print("paper: top-1 {:.1f}% averaged, {:.1f}% single trial".format(*PAPER[a.dataset]))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))



if __name__ == "__main__":
    main()
