# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- NeuroPlato-XM (`NeuroPlato/neuroplato-xm`, model card `docs/MODEL_CARD_XM.md`): the cross-view architecture (`"architecture": "xm"` in `config.json`), loaded by the same `NeuroPlato.from_pretrained(repo)`: 12-layer shared Transformer, cross-view fusion head (`neuroplato.fusion`; every embedding is the latency read-out plus an attention probe over the final token grid), fMRI cross-attention patch entry, functional fingerprint `fp` of single neurons and units in the sensor embedding, and the mouse calcium-imaging entry (signal type `calcium`, `neuroplato.calcium_entry`) with per-recording neuron tables (`unit_tables/`). The v1 path is unchanged and still matches the `neuroplato-base` reference outputs.
- `NeuroPlato.embed_views`: one fused embedding from up to four recordings of the same images (NeuroPlato-XM).
- `scripts/convert_research_checkpoint.py`, the converter from a research checkpoint to the released files, and weight-free tests of the XM path (`tests/test_v2.py`).
- Mouse calcium decoder for Sensorium 2022 (`neuroplato.calcium`, weights `NeuroPlato/neuroplato-mouse-sensorium2022`) and `examples/05_mouse_sensorium2022.py`, which reproduces the 92.2 % of Fig. 5 from the official data; model card `docs/MODEL_CARD_MOUSE.md`.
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
