"""Reproduce the Sensorium 2022 decoding result of the paper (arXiv 2612.24909v1, Fig. 5) from the official data.

For every recording of the decoder: standardise the responses with the decoder's training statistics, average the
repetitions of each of the 100 test images, embed them, embed the 100 test images, and identify each image among the
100 (top-1, cosine similarity). The number in arXiv v1 is the mean over the four training mice (92.2 %).

Data: the five "pretraining" recordings of Sensorium 2022 (Willeke et al. 2022) with released test responses,
static<mouse>-<session>-<scan>-GrayImageNet-94c6ff995dac583098847cfecd43e7b6.zip, from https://gin.g-node.org/cajal/Sensorium2022
(see docs/DATA.md for the licence). Pass the folder that holds the zip files (or the unpacked folders).

    pip install ".[vision]"
    python examples/05_mouse_sensorium2022.py --data /path/to/Sensorium2022 [--device cuda]

--precision paper (the default on a GPU) evaluates as the paper did: vision encoder in float16, decoder and image tower
under bfloat16 autocast (92.25 %). --precision float32 changes a few close calls (92.0 %).

The vision encoder (OpenCLIP ViT-H/14, about 2.5 GB) is downloaded on first use; --encoder points to a local copy.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from neuroplato.calcium import MouseCalciumDecoder, identify
from neuroplato.vision import ImageFeatures


class Recording:
    """One recording of the official release, from its zip file or its unpacked folder."""

    def __init__(self, folder: Path, key: str):
        hits = sorted(folder.glob(f"static{key}-GrayImageNet-*.zip")) + sorted(p for p in folder.glob(f"static{key}-GrayImageNet-*") if p.is_dir())
        if not hits:
            raise FileNotFoundError(f"static{key}-GrayImageNet-*.zip not found in {folder}")
        self.path = hits[0]
        if self.path.suffix == ".zip":
            self.zip = zipfile.ZipFile(self.path)
            self.root = self.zip.namelist()[0].split("/")[0]
        else:
            self.zip, self.root = None, None

    def load(self, name: str) -> np.ndarray:
        if self.zip is not None:
            return np.load(io.BytesIO(self.zip.read(f"{self.root}/{name}")), allow_pickle=False)
        return np.load(self.path / name, allow_pickle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, help="folder with the Sensorium 2022 zip files (or unpacked folders)")
    p.add_argument("--repo", default=None, help="Hub repository or local folder of the decoder weights")
    p.add_argument("--encoder", default=None, help="local copy of the vision encoder folder (default: download)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--recordings", default="", help="comma-separated keys, e.g. 21067-10-18 (default: all)")
    p.add_argument("--no-fp16-copy", action="store_true",
                   help="use the responses as released; by default they are rounded to float16 first, as in the copy the decoder was trained and evaluated on")
    p.add_argument("--precision", choices=("paper", "float32"), default=None,
                   help="paper: float16 vision encoder + bfloat16 autocast, as in the paper (default on CUDA); float32: everything in float32 (default on CPU)")
    p.add_argument("--out", default="", help="optional JSON file for the results")
    a = p.parse_args()

    t0 = time.time()
    paper = (a.precision or ("paper" if str(a.device).startswith("cuda") else "float32")) == "paper"
    if paper and not str(a.device).startswith("cuda"):
        raise SystemExit("--precision paper needs a CUDA device")
    model = MouseCalciumDecoder.from_pretrained(a.repo, device=a.device)
    features = ImageFeatures(device=a.device, encoder=a.encoder, dtype=torch.float16 if paper else torch.float32)

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=paper)
    keys = [k for k in a.recordings.split(",") if k] or model.recordings()
    results = {}
    for key in keys:
        rec, card = Recording(Path(a.data).expanduser(), key), model.mice[key]
        tiers = rec.load("meta/trials/tiers.npy").astype(str)
        image_id = rec.load("meta/trials/frame_image_id.npy").astype(np.int64)
        unit_ids = rec.load("meta/neurons/unit_ids.npy").astype(np.int64)
        if not np.array_equal(unit_ids, card.unit_ids.cpu().numpy()):
            raise ValueError(f"{key}: the neurons of {rec.path.name} are not those of the decoder (unit ids differ)")
        x = np.stack([rec.load(f"data/responses/{t}.npy") for t in range(len(tiers))]).astype(np.float32)
        if not a.no_fp16_copy:
            x = x.astype(np.float16).astype(np.float32)
        # check: the decoder's standardisation statistics are those of this file's training presentations
        tr = x[tiers == "train"]
        dmu = np.abs(tr.mean(0) - card.mean.cpu().numpy()).max() / max(1e-6, float(np.abs(tr.mean(0)).max()))
        dsd = np.abs(tr.std(0) + 1e-3 - card.std.cpu().numpy()).max() / max(1e-6, float(np.abs(tr.std(0)).max()))
        # test images: all repetitions of each image, averaged after standardisation
        test = np.flatnonzero(tiers == "test")
        ids = sorted(set(image_id[test].tolist()))
        groups = [test[image_id[test] == i].tolist() for i in ids]
        with autocast():
            brain = model.embed(key, model.standardize(key, torch.from_numpy(x), groups))
        # the test images (one copy per image id), as 8-bit grey images
        from PIL import Image

        imgs = [Image.fromarray(np.clip(np.round(rec.load(f"data/images/{g[0]}.npy")[0]), 0, 255).astype(np.uint8)) for g in groups]
        grids = features(imgs)
        if paper:  # the encoder's patch features were stored in float16
            grids = {l: g.half().float() for l, g in grids.items()}
        with autocast():
            gallery = model.embed_image(grids)
        hit = (identify(brain, gallery).cpu() == torch.arange(len(ids))).float()
        role = model.config["mice"][key]["role"]
        results[key] = dict(role=role, top1=float(hit.mean()), images=len(ids), repetitions=[len(g) for g in groups],
                            stats_deviation=dict(mean=float(dmu), std=float(dsd)))
        print(f"{key:12s} {role:9s} top-1 {100 * hit.mean():5.1f} %  ({len(ids)} images, {min(map(len, groups))}-{max(map(len, groups))} "
              f"repetitions; training statistics vs card: rel. dev. mean {dmu:.1e}, std {dsd:.1e})  [{time.time() - t0:.0f} s]", flush=True)
    train = [r["top1"] for r in results.values() if r["role"] == "train"]
    if train:
        print(f"mean over the {len(train)} training mice: {100 * np.mean(train):.2f} %  (arXiv v1: 92.2 %; precision {'paper' if paper else 'float32'})")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(results=results, mean_train=float(np.mean(train)) if train else None), indent=1))


if __name__ == "__main__":
    main()
