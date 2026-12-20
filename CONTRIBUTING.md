# Contributing to NeuroPlato

Thanks for your interest. Bug reports, questions about using NeuroPlato with your own recordings and pull requests are welcome.

## Before you open an issue

- Check the [README](README.md), the [model card](docs/MODEL_CARD.md) and the [data guide](docs/DATA.md).
- Use the issue templates. Include the output of `neuroplato info` and a minimal reproduction.
- Do not attach neural recordings, stimulus images or other data you are not allowed to share.

## Development setup

```bash
python -m pip install -e ".[dev]"
pre-commit install        # optional: run ruff and basic file checks before each commit
ruff check .
python -m pytest -q
```

Unit tests run without model weights. The reference tests run only when a validation bundle is configured (`NEUROPLATO_REPO` or `./weights/`) and are skipped otherwise.

## Pull requests

- Keep each pull request focused, and describe what changed and why.
- Add or update tests for behaviour changes.
- Keep `ruff check .` and the tests passing; CI runs both on Python 3.10–3.12.
- Never commit weights, recordings, source cards, cached features or experimental stimulus images. `.gitignore` excludes the usual formats.
- When quoting results from the paper, keep their conditions (dataset, single trial or repetition-averaged, number of candidates).

By contributing, you agree that your contributions are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
