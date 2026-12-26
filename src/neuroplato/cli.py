"""Command line: ``neuroplato info | examples | decode | encode | convert | demo``.

Every command runs on the example recordings that are distributed with the weights; see ``neuroplato <command> -h``.
"""
from __future__ import annotations

import argparse
import time

import torch

from . import __version__, hub
from .data import bin_time, list_examples, load_example, pearson
from .model import NeuroPlato, pool, rank_of


def _load(a) -> NeuroPlato:
    t = time.time()
    model = NeuroPlato.from_pretrained(a.repo, device=a.device, revision=a.revision, size=a.size)
    n = sum(model.num_parameters().values())
    print(f"NeuroPlato {model.config['model']} · {n / 1e6:.1f}M parameters · {a.device} · loaded in {time.time() - t:.1f} s")
    return model


def cmd_info(a) -> None:
    model = _load(a)
    for k, v in model.num_parameters().items():
        print(f"  {k:<32}{v / 1e6:>7.2f}M")
    names = model.sources()
    print(f"{len(names)} source cards in {hub.resolve(a.repo)}:")
    by: dict[str, list[str]] = {}
    for n in names:
        by.setdefault(n.split("/")[0], []).append(n.split("/")[1])
    for k, v in by.items():
        print(f"  {k:<14}{' '.join(v)}")


def cmd_examples(a) -> None:
    for name, e in list_examples(a.repo, a.revision).items():
        print(f"{name:<22}{e['signal']:<6}{e['presentations']:>5} presentations of {e['images']:>3} images · {e['size_mb']:>5.1f} MB · {e['licence']}")


def cmd_decode(a) -> None:
    model = _load(a)
    ex = load_example(a.example, a.repo, a.revision, a.size)
    print(ex)
    keep = ex.trial_rep < a.repetitions if a.repetitions else torch.ones_like(ex.trial_rep, dtype=torch.bool)
    t = time.time()
    z = model.embed_brain(ex.trials[keep], ex.source, valid=None if ex.valid is None else ex.mask[keep])
    q, images = pool(z, ex.trial_image[keep])
    rank = rank_of(q, ex.gallery_z.to(q.device), images)
    reps = int(keep.sum()) / len(images)
    print(f"image retrieval among {len(ex.image_ids)} candidates, {reps:.0f} presentation{'s' if reps != 1 else ''} per image, {len(images)} query images")
    print(f"  top-1 {100 * (rank == 0).float().mean():.1f} %   top-5 {100 * (rank < 5).float().mean():.1f} %   (chance {100 / len(ex.image_ids):.1f} %)   {time.time() - t:.1f} s")
    for i in range(min(a.show, len(images))):
        sim = torch.nn.functional.normalize(q[i], dim=-1) @ torch.nn.functional.normalize(ex.gallery_z.to(q.device), dim=-1).T
        top = sim.topk(3).indices.tolist()
        mark = "✓" if top[0] == int(images[i]) else "✗"
        print(f"  {mark} shown: {ex.concepts[int(images[i])]:<18} decoded: {', '.join(ex.concepts[j] for j in top)}")


def cmd_encode(a) -> None:
    model = _load(a)
    ex = load_example(a.example, a.repo, a.revision, a.size)
    print(ex)
    t = time.time()
    pred = model.encode(ex.gallery_z, ex.source).cpu()
    r = pearson(bin_time(pred, ex.bin), ex.measured)
    unit = "voxels" if ex.source.signal_type == "fmri" else "sensors x time bins"
    print(f"encoding: image -> predicted response {tuple(pred.shape)} for {len(ex.image_ids)} test images, {time.time() - t:.1f} s")
    print(f"  correlation with the measured mean response across images: mean r = {r.mean():.3f}, median r = {r.median():.3f} over {r.numel()} {unit}")


def cmd_convert(a) -> None:
    model = _load(a)
    src, tgt = load_example(a.example, a.repo, a.revision, a.size), load_example(a.target, a.repo, a.revision, a.size)
    print(src)
    print(tgt)
    common = sorted(set(src.image_ids[int(i)] for i in src.query_images) & set(tgt.image_ids))
    if len(common) < 4:
        raise SystemExit(f"{src.name} and {tgt.name} share {len(common)} test images; conversion can only be scored on shared images.")
    t = time.time()
    pred = model.convert(src.trials, src.source, tgt.source, labels=src.trial_image, valid=src.mask).cpu()  # rows: sorted unique images of the source
    row = {src.image_ids[int(i)]: n for n, i in enumerate(src.query_images)}
    col = {x: n for n, x in enumerate(tgt.image_ids)}
    p = bin_time(pred[[row[x] for x in common]], tgt.bin)
    m = tgt.measured[[col[x] for x in common]]
    r = pearson(p, m)
    print(f"conversion {src.name} -> {tgt.name}: {len(common)} shared images, prediction {tuple(pred.shape)}, {time.time() - t:.1f} s")
    print(f"  correlation with the measured response of the target across images: mean r = {r.mean():.3f}, median r = {r.median():.3f}")


def cmd_demo(a) -> None:
    try:
        import gradio  # noqa: F401
        import plotly  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"The demo needs the optional packages: python -m pip install '.[demo]'  ({e})")
    from .demo import launch

    launch(a.repo, a.device, port=a.port, browser=not a.no_browser)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="neuroplato", description=f"NeuroPlato {__version__}: decoding, encoding and conversion of visual brain responses with one model.")
    p.add_argument("--repo", default=None, help="Hugging Face repository or local folder with the weights (default: NEUROPLATO_REPO or ./weights)")
    p.add_argument("--revision", default=None, help="tag of the Hugging Face repository, e.g. v1 for the first release (default: the current one)")
    p.add_argument("--size", default=None, help="folder of a smaller model size in the repository, e.g. S or M (default: the model at its root)")
    p.add_argument("--device", default="cpu")
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("info", help="model summary and the list of source cards").set_defaults(f=cmd_info)
    s.add_parser("examples", help="list the example recordings").set_defaults(f=cmd_examples)
    d = s.add_parser("decode", help="retrieve the seen image from an example recording")
    d.add_argument("example", nargs="?", default="things-eeg2/sub-01")
    d.add_argument("--repetitions", type=int, default=0, help="use only the first N presentations of every image (0: all in the example)")
    d.add_argument("--show", type=int, default=5, help="print the decoded concepts of the first N query images")
    d.set_defaults(f=cmd_decode)
    e = s.add_parser("encode", help="predict the response to the test images and compare with the measurement")
    e.add_argument("example", nargs="?", default="things-meg/sub-01")
    e.set_defaults(f=cmd_encode)
    c = s.add_parser("convert", help="predict the recording of one example from the recording of another")
    c.add_argument("example", nargs="?", default="things-meg/sub-01")
    c.add_argument("target", nargs="?", default="tvsd-mua/monkey-F")
    c.set_defaults(f=cmd_convert)
    g = s.add_parser("demo", help="start the interactive demo in the browser")
    g.add_argument("--port", type=int, default=7860)
    g.add_argument("--no-browser", action="store_true")
    g.set_defaults(f=cmd_demo)
    a = p.parse_args(argv)
    if getattr(a, "repetitions", 0) < 0:
        p.error("--repetitions must be nonnegative")
    try:
        a.f(a)
    except (hub.MissingBundleError, FileNotFoundError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
