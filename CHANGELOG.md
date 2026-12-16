# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Continuous integration (ruff and weight-free tests on Python 3.10–3.12), issue and pull request templates.
- `CITATION.cff`, contributing guide, code of conduct and this changelog.
- README badges, highlights, news, planned checkpoints, baseline comparison table and figure (`scripts/plot_results.py`).
- Social preview card (`assets/social-preview.png`, 1280×640) for the repository settings.
- `torch.hub` entry point (`hubconf.py`), PyPI publishing workflow (Trusted Publishing), Dependabot for GitHub Actions and a pre-commit configuration.

## [0.1.0] - unreleased

### Added
- Inference package `neuroplato` with the `neuroplato` command line: decode, encode and convert for human EEG, MEG and fMRI and macaque MUA and LFP.
- Python API (`NeuroPlato.from_pretrained`, `embed_brain`, `retrieve`) and four examples.
- Local Gradio demo with dSPM source estimates of EEG and MEG on a template cortex, and an offline replay that needs no weights.
- Model card and data guide with dataset terms and attribution.
