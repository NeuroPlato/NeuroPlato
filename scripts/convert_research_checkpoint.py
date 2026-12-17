"""Research checkpoint of a v2 (cross-view, "XM") run -> the files that ``NeuroPlato.from_pretrained`` reads.

This is the converter that produced ``NeuroPlato/neuroplato-v2-spike`` and ``NeuroPlato/neuroplato-v2-spike-calcium``. It needs
the ``model.pt`` of the research code base (not public) and is kept here to document how every released tensor relates to the
trained model. CPU, light: tensors are renamed and written once.

    OUT/config.json, OUT/model.safetensors   the parts used at inference, renamed to this package
    OUT/subject_paths_all/<key>.safetensors  per-participant linear paths of the fMRI participants that were part of training
    OUT/CONVERT.json                         what was kept, what was dropped and why

Dropped: the unused backbone path, training-only parts (masked cross-view prediction, temperature offsets), the per-type
copies of the sensor attention that the fMRI and calcium entries do not use, and the hashed per-neuron tables of the calcium
entry (262,144 rows each). Those tables belong to individual training recordings; their rows are distributed per source
(``unit_tables/<source>.safetensors``), looked up with the research code's own hash of every neuron.

    python scripts/convert_research_checkpoint.py path/to/model.pt OUT [--name RUN]
"""

import argparse
import collections
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--name", default=None, help="training run name (default: the checkpoint folder)")
opt = ap.parse_args()
run, out = opt.name or Path(opt.checkpoint).parent.name, Path(opt.out)
out.mkdir(parents=True, exist_ok=True)
ck = torch.load(opt.checkpoint, map_location="cpu", mmap=True, weights_only=False)
a = ck["args"]
SERIES = ["eeg", "meg", "mua", "lfp"]
CAL = "cal" if any(k.startswith("u_patch.cal.") for k in ck["tok"]) else None
REN = {"cal": "calcium"}  # research signal-type names -> package names
rn = lambda m: REN.get(m, m)
assert (
    a["no_backbone"]
    and a["head"] == "lat"
    and a["spatial"] == "softmax"
    and a["read_mod"]
    and a["spatial_mod"]
    and not a["front_mod"]
    and a["time_enc"] == "ms"
)
assert (
    a["mod_ffn"] == a["tok_layers"]
    and a["fmri_patches"]
    and not a["fmri_hybrid"]
    and a["fmri_norm"] == "trial"
    and a["gen_time"] == "film"
    and not a["gen_subj"]
)
assert (
    a["patch"] == "linear"
    and a["tok_norm"] == "ln"
    and not a["qk_norm"]
    and not a["mod_norm"]
    and a["zt_pool"] == "attn_ds"
    and not a["zt_cls"]
    and not a["in_detrend"]
)
assert (
    a.get("xm_fuse")
    and a.get("fmri_xatt")
    and not a.get("fmri_soft")
    and a.get("gen_cond", "mean") == "mean"
    and not a.get("gen_diff")
    and not a.get("gen_code_mod")
)
assert (
    not a.get("ret_head")
    and not a.get("rec_heads")
    and not a.get("lin_skip")
    and not a.get("anchor")
    and not a.get("time_tok")
    and a.get("unroll", 1) == 1
)
new, dropped = {}, collections.Counter()


def put(k, v):
    assert k not in new, k
    new[k] = v.detach().clone().float().contiguous() if v.is_floating_point() else v.detach().clone().contiguous()


AT = {"k": "key", "v": "value", "o": "out"}
UPATCH = {
    "hyp": "unit_weight",
    "ln": "norm",
    "pe": "position",
    "dur": "duration",
    "meta_st": "meta_static",
    "meta_ly": "meta_layer",
    "rq": "query_offset",
}
ULIN = {"h": "unit_weight", "o": "out"}
types_ffn = set()
for k, v in ck["tok"].items():
    p = k.split(".")
    if p[0] == "patch":
        if p[1] == CAL:
            dropped["patch.cal (the calcium entry is the patch front: no per-sample patch embedding)"] += v.numel()
        else:
            put("tokenizer.patch_embed." + ".".join(p[1:]), v)
    elif p[0] == "temporal":
        put("tokenizer.temporal_mlp." + ".".join(p[1:]), v)
    elif p[0] == "tcode_dt":
        put("tokenizer.time_code_patch." + ".".join(p[1:]), v)
    elif p[0] == "tcode_d":
        put("tokenizer.time_code_token." + ".".join(p[1:]), v)
    elif p[0] == "sensor":
        put("tokenizer.sensor_embed." + ".".join(p[1:]), v)
    elif p[0] in ("data_key", "lift", "norm"):
        put("tokenizer." + k, v)
    elif p[0] == "sp_att":
        if p[1] in SERIES:
            put(f"tokenizer.sensor_attention.{p[1]}.attention.{AT[p[2]]}.{p[3]}", v)
        else:
            dropped["sp_att." + p[1] + " (fMRI: patch entry; calcium: patch front)"] += v.numel()
    elif p[0] in ("sp_q", "sp_common", "sp_srcid"):
        if p[1] in SERIES:
            put(
                f"tokenizer.sensor_attention.{p[1]}."
                + {"sp_q": "queries", "sp_common": "mean_gain", "sp_srcid": "source_id"}[p[0]],
                v,
            )
        else:
            dropped[p[0] + "." + p[1]] += v.numel()
    elif p[0] == "rd_att":
        put(f"tokenizer.readout.{rn(p[1])}.attention.{AT[p[2]]}.{p[3]}", v)
    elif p[0] == "rd_q":
        put(f"tokenizer.readout.{rn(p[1])}.queries", v)
    elif p[0] == "blocks":
        pre = f"tokenizer.blocks.{p[1]}.{p[2]}."
        if p[3] == "l":
            r = ".".join(p[4:])
            m = {
                "self_attn.in_proj_weight": "qkv.weight",
                "self_attn.in_proj_bias": "qkv.bias",
                "self_attn.out_proj.weight": "proj.weight",
                "self_attn.out_proj.bias": "proj.bias",
                "linear1.weight": "ffn.eeg.0.weight",
                "linear1.bias": "ffn.eeg.0.bias",
                "linear2.weight": "ffn.eeg.2.weight",
                "linear2.bias": "ffn.eeg.2.bias",
                "norm1.weight": "norm1.weight",
                "norm1.bias": "norm1.bias",
                "norm2.weight": "norm2.weight",
                "norm2.bias": "norm2.bias",
            }
            put(pre + m[r], v)
        elif p[3] == "ff":
            types_ffn.add(p[4])
            put(pre + f"ffn.{rn(p[4])}.{ {'0': '0', '1': '2'}[p[5]] }.{p[6]}", v)
        else:
            raise KeyError(k)
    elif p[0] == "f_vox":
        put("tokenizer.voxel_embed." + ".".join(p[1:]), v)
    elif k == "f_centres":
        put("tokenizer.patch_centres", v)
    elif k == "f_prad":
        put("tokenizer.patch_radius", v)
    elif p[0] == "f_rel":
        put("tokenizer.patch_rel." + ".".join(p[1:]), v)
    elif p[0] == "f_kern":
        put("tokenizer.patch_kernel." + ".".join(p[1:]), v)
    elif p[0] == "f_plift":
        put("tokenizer.patch_lift." + ".".join(p[1:]), v)
    elif p[0] == "f_cfour":
        put("tokenizer.centre_fourier." + ".".join(p[1:]), v)
    elif p[0] == "f_cpos":
        put("tokenizer.centre_pos." + ".".join(p[1:]), v)
    elif k == "f_id":
        put("tokenizer.fmri_id", v)
    elif p[0] == "f_xq":
        put("tokenizer.voxel_xatt.query." + ".".join(p[1:]), v)
    elif p[0] == "f_xkey":
        put("tokenizer.voxel_xatt.key." + ".".join(p[1:]), v)
    elif k == "f_xslog":
        put("tokenizer.voxel_xatt.log_width", v)
    elif p[0] == "u_patch":
        assert p[1] == CAL, k
        if p[2] in ("t", "seen1", "seen2"):
            dropped[
                "u_patch.cal." + p[2] + " (hashed per-neuron table: exported per training recording, unit_tables/)"
            ] += v.numel()
        else:
            put(f"tokenizer.calcium.patch.{UPATCH[p[2]]}" + ("." + ".".join(p[3:]) if len(p) > 3 else ""), v)
    elif p[0] == "u_lin":
        assert p[1] == CAL, k
        if p[2] in ("t", "seen1", "seen2"):
            dropped[
                "u_lin.cal." + p[2] + " (hashed per-neuron table: exported per training recording, unit_tables/)"
            ] += v.numel()
        else:
            put(f"tokenizer.calcium.lin.{ULIN[p[2]]}." + ".".join(p[3:]), v)
    elif p[0] in (
        "patch_pos",
        "q_space",
        "common",
        "src_id",
        "time_id",
        "q_read",
        "f_qread",
        "spatial",
        "read",
        "out",
        "summary",
        "out_norm",
        "f_patch",
    ):
        dropped[p[0]] += (
            v.numel()
        )  # shared copies replaced by the per-type ones, position tables replaced by the time code, tokens for the unused backbone
    else:
        raise KeyError(k)
assert types_ffn == set(["meg", "mua", "lfp", "fmri"] + ([CAL] if CAL else [])), types_ffn
# read-out head + cross-view fusion (zxm.XHead, saved as zb_direct)
for k, v in ck["zb_direct"].items():
    p = k.split(".")
    if p[0] == "lat":
        put("head." + ".".join(p[1:]), v)
    elif p[0] in ("type_emb", "slot_emb", "blocks", "norm", "probe"):
        put("fusion." + k, v)
    elif p[0] in ("pos", "mask_tok", "mpred"):
        dropped["zb_direct." + p[0] + " (masked cross-view prediction: training objective only)"] += v.numel()
    else:
        raise KeyError(k)
put("subject_out.weight", ck["fsub_out"]["weight"])
for k, v in ck["zt"].items():
    put("image_tower." + k, v)
for k, v in ck["gen"].items():
    p = k.split(".")
    put("generation_head." + (".".join([p[0], rn(p[1])] + p[2:]) if p[0] == "out" else k), v)
put("logit_scale", ck["scale"].float())
dropped["model (backbone not in the forward path: --no-backbone)"] = sum(v.numel() for v in ck["model"].values())
dropped["zb_head (backbone path)"] = sum(v.numel() for v in ck["zb_head"].values())
if "mscale" in ck:
    dropped["mscale (per-group offsets of the training temperature)"] = ck["mscale"].numel()
groups = sorted({k.split(".pool_q.")[1] for k in ck["zt"] if ".pool_q." in k})
layers = [int(x) for x in a["zlayers"].split(",")]
de, dt, d = a["tok_de"], ck["tok"]["patch.eeg.weight"].shape[0], a["tok_dim"]
gen_types = ["eeg", "meg", "mua", "lfp", "fmri"] + (
    [CAL] if CAL else []
)  # ztok.GEN_N order (cal appended by mouse5_cal)
assert ck["gen"]["sig_type.weight"].shape[0] == len(gen_types)
samples = dict(eeg=25, meg=20, mua=20, lfp=15, fmri=1, cal=1)
score = dict(eeg=5, meg=4, mua=10, lfp=5, fmri=1, cal=1)
rate = dict(eeg=250.0, meg=200.0, mua=1000.0, lfp=500.0, cal=10.0)
plen = {m: ck["tok"][f"patch.{m}.weight"].shape[1] for m in SERIES}
if CAL:
    plen["cal"] = 1
xb = [k for k in ck["zb_direct"] if k.startswith("blocks.") and k.endswith(".qkv.weight")]
model_name = {"XM7L_fxat_s0": "neuroplato-v2-spike", "XM7LC_fxat_s0": "neuroplato-v2-spike-calcium"}.get(
    run, "neuroplato-" + run
)
tokcfg = dict(
    patches=10,
    sources=a["sources"],
    readout_queries=a["readout"],
    dim=d,
    patch_dim=dt,
    sensor_dim=de,
    heads=8,
    layers=a["tok_layers"],
    patch_len={rn(m): n for m, n in plen.items()},
    sampling_rate={rn(m): r for m, r in rate.items() if m in plen},
    input_reference=({"eeg": a["in_nref"]} if a["in_nref"] > 0 else {}),
    sensor_kinds=ck["tok"]["sensor.kind.weight"].shape[0],
    sensor_erp=ck["tok"]["sensor.erp.0.weight"].shape[1],
    sensor_tune=ck["tok"]["sensor.tune.0.weight"].shape[1],
    sensor_fingerprint=ck["tok"]["sensor.fp.0.weight"].shape[1],
    voxel_fingerprint=ck["tok"]["f_vox.mlp.0.weight"].shape[1] - 6 * 32 - 16,
    fmri_patches=ck["tok"]["f_centres"].shape[0],
    fmri_cross_attention=dict(neighbours=int(a["fmri_xatt"]), heads=int(a["fmri_xatt_heads"])),
)
if CAL:
    tokcfg["calcium"] = dict(
        signal_type="calcium",
        patches=128,
        depth_slab_um=100.0,
        position_scale_um=300.0,
        time_block=1,
        lin_rank=512,
        free_rows_note="per-neuron rows of the training recordings: unit_tables/<source>.safetensors",
    )
cfg = dict(
    model=model_name,
    version="0.2.0",
    architecture="xm",
    embedding_dim=a["dim"],
    tokenizer=tokcfg,
    readout=dict(rank=a["lat_rank"]),
    subject_path=dict(dim=a["fmri_subj"]),
    fusion=dict(
        layers=len(xb),
        heads=int(a["xm_heads"]),
        probes=int(a["xm_probes"]),
        views=int(a["xm_views"]),
        types=["eeg", "meg", "mua", "lfp", "fmri", "mouse"],
        mouse_groups=["tcnp", "alns32", "alns", "sn22", "du25"],
    ),
    image_tower=dict(
        layers=layers,
        groups=groups,
        heads=a["zt_pool_heads"],
        encoder="OpenCLIP ViT-H/14 (laion2B-s32B-b79K), image encoder of h94/IP-Adapter",
        feature_dim=1280,
    ),
    generation_head=dict(
        dim=a["gen_dim"],
        rank=a["gen_rank"],
        depth=3,
        samples={rn(m): samples[m] for m in gen_types},
        score_bin={rn(m): score[m] for m in gen_types},
    ),
    training_run=dict(
        name=run, seed=a["seed"], steps=a["steps"], ddp_ranks={"XM7L_fxat_s0": 2, "XM7LC_fxat_s0": 4}.get(run)
    ),
)
assert len(xb) == a["xm_layers"]
for m in gen_types:
    assert ck["gen"][f"out.{m}.weight"].shape[0] == a["gen_rank"] * samples[m], m
n = lambda pre: sum(v.numel() for k, v in new.items() if k.startswith(pre))
BUF = lambda k: (
    k.endswith(".B") or k in ("tokenizer.patch_centres", "tokenizer.patch_radius", "logit_scale")
)  # buffers, not parameters (v1 count)
cfg["parameters"] = sum(v.numel() for k, v in new.items() if not BUF(k))
(out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
save_file(new, str(out / "model.safetensors"), metadata=dict(format="pt", model=model_name, run=run))
sp = out / "subject_paths_all"
sp.mkdir(exist_ok=True)
for k, v in ck["fsub"].items():
    save_file({"weight": v.detach().clone().float().contiguous()}, str(sp / (k.rsplit(".", 1)[0] + ".safetensors")))
rep = dict(
    run=run,
    parameters={
        p: n(p) for p in ("tokenizer.", "head.", "fusion.", "subject_out.", "image_tower.", "generation_head.")
    },
    total=cfg["parameters"],
    subject_paths={k.rsplit(".", 1)[0]: v.numel() for k, v in ck["fsub"].items()},
    dropped=dict(dropped),
    original_tok=sum(v.numel() for v in ck["tok"].values()),
)
(out / "CONVERT.json").write_text(json.dumps(rep, indent=1) + "\n")
print(json.dumps(rep, indent=1))
