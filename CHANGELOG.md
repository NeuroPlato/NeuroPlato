# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Size XL (587.1 million released parameters) in `NeuroPlato/neuroplato-base`: `from_pretrained(size="XL")` and `neuroplato --size XL`. It decodes mouse spikes but does not predict them (no spike output layer).
- Decoders fine-tuned on one held-out mouse each of MTSD, Sensorium 2022 and Du et al. 2025 (`NeuroPlato/neuroplato-mouse-finetuned`, sizes `MTSD`, `Sens22` and `Du25`); `examples/05_mouse_finetuned.py` reproduces the Sensorium 2022 and Du et al. 2025 results of Fig. 5e in arXiv v2 from the public recordings; model card `docs/MODEL_CARD_MOUSE.md`.
- Decoders fine-tuned on Allen Visual Coding (sizes `AllenVC/fold0` to `AllenVC/fold5`) and Sensorium 2023 (`Sens23`) in the same repository; `examples/06_mouse_datasets.py` reproduces their results of Fig. 5d from the original files.
- Input functions for mouse recordings: `neuroplato.calcium.static_input` (static images), `neuroplato.calcium.video_input` (video segments) and `neuroplato.spikes.count_input` (spike counts).
- Models without a generation head load as decoders.

### Removed
- `MouseCalciumDecoder` and `examples/05_mouse_sensorium2022.py`. The Sensorium 2022 decoder of arXiv v1 stays available under tag `v1` of the code and, with `revision="v1"`, of the weights (`NeuroPlato/neuroplato-mouse-finetuned`, formerly `NeuroPlato/neuroplato-mouse-sensorium2022`).

### Changed
- The NeuroPlato-XM weights moved from `NeuroPlato/neuroplato-xm` to tag `v1-xm` of `NeuroPlato/neuroplato-base`: `from_pretrained("NeuroPlato/neuroplato-base", revision="v1-xm")`.
- Logo, results rings, local demo and screenshots use one colour per signal for all seven signals, as in the paper.

## [0.2.0] - 2026-12-26

Tag `v2`. The first release is tag `v1`, in this repository and in the weights repository.

### Changed
- `NeuroPlato/neuroplato-base` now holds the models for all seven signals in three sizes, with their examples and reference outputs. The first release stays available with `revision="v1"`; code of tag `v1` needs the weights of that tag.
- `load_example` and `list_examples` take `revision` and `size`; the command line takes `--revision`.
- README figures, animation and demo screenshots show the current models. Model card `docs/MODEL_CARD.md`; card of the first release `docs/MODEL_CARD_V1.md`.

### Added
- Local demo: EEG and MEG are shown as minimum-norm source estimates in sensor units (session whitening or channel scaling undone, noisy electrodes interpolated, medial wall masked). The maps show the signed amplitude of the image contrast along the cortical normal on a red–blue scale.
- Models in three sizes, L, M and S (model card `docs/MODEL_CARD.md`); `from_pretrained(..., size="S")` and `neuroplato --size S` load a smaller size from its folder.
- Signal type `spikes` for sorted units (10-ms bins, own tokenizer entry) and the spike output of the generation head.
- `scripts/convert_research_checkpoint.py` lists every tensor of the research checkpoint with its released name or the reason it is left out (`KEYS.json`).
- NeuroPlato-XM (`NeuroPlato/neuroplato-xm`, model card `docs/MODEL_CARD_XM.md`): the cross-view architecture (`"architecture": "xm"` in `config.json`), loaded by the same `NeuroPlato.from_pretrained(repo)`: 12-layer shared Transformer, cross-view fusion head (`neuroplato.fusion`; every embedding is the latency read-out plus an attention probe over the final token grid), fMRI cross-attention patch entry, functional fingerprint `fp` of single neurons and units in the sensor embedding, and the mouse calcium-imaging entry (signal type `calcium`, `neuroplato.calcium_entry`) with per-recording neuron tables (`unit_tables/`). The v1 path is unchanged and still matches the reference outputs of the first release.
- `NeuroPlato.embed_views`: one fused embedding from up to four recordings of the same images (NeuroPlato-XM).
- `scripts/convert_research_checkpoint.py`, the converter from a research checkpoint to the released files, and weight-free tests of the XM path (`tests/test_v2.py`).
- Mouse calcium decoder for Sensorium 2022 (`neuroplato.calcium`, weights `NeuroPlato/neuroplato-mouse-sensorium2022`) and `examples/05_mouse_sensorium2022.py`, which reproduces the 92.2 % of Fig. 5 in arXiv v1 from the official data; model card `docs/MODEL_CARD_MOUSE.md`.
- `ImageFeatures(encoder=...)` loads a local copy of the vision encoder.
- Continuous integration (ruff and weight-free tests on Python 3.10–3.12), issue and pull request templates.
- `CITATION.cff`, contributing guide, code of conduct and this changelog.
- README covers the full study: seven signal types in three species, with mouse calcium imaging and Neuropixels results and image and video reconstructions.
- README restructured: authors on top, highlights with overview figure, results rings (`scripts/plot_results.py`), decoding, encoding and scaling figures, model zoo and release status.
- Social preview card (`assets/social-preview.png`, 1280×640) for the repository settings.
- `torch.hub` entry point (`hubconf.py`), PyPI publishing workflow (Trusted Publishing) and a pre-commit configuration.

## [0.1.0] - unreleased

### Added
- Inference package `neuroplato` with the `neuroplato` command line: decode, encode and convert for human EEG, MEG and fMRI and macaque MUA and LFP.
- Python API (`NeuroPlato.from_pretrained`, `embed_brain`, `retrieve`) and four examples.
- Local Gradio demo with dSPM source estimates of EEG and MEG on a template cortex, and an offline replay that needs no weights.
- Model card and data guide with dataset terms and attribution.
