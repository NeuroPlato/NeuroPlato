"""Where the weights, source cards and example recordings come from: a Hugging Face repository or a local folder with
the same layout.

    config.json
    model.safetensors
    sources/<data set>/<individual>.npz        source cards
    subject_paths/<data set>/<individual>.safetensors
    unit_tables/<data set>/<individual>.safetensors   NeuroPlato-XM: per-neuron rows of the training recordings
    examples/<data set>/<individual>.npz       example recordings (see docs/DATA.md for the licences)
    examples/index.json
"""
from __future__ import annotations

import os
from pathlib import Path


DEFAULT_REPO = "NeuroPlato/neuroplato-base"  # weights of the arXiv v1 paper (2612.24909)
DEFAULT_REVISION = "v1"  # the revision of DEFAULT_REPO that this version of the code uses


class MissingBundleError(RuntimeError):
    """The caller has not configured a local or Hub bundle."""


def resolve(repo: str | os.PathLike | None = None) -> str:
    value = str(repo) if repo is not None else os.environ.get("NEUROPLATO_REPO")
    if value:
        return value
    if Path("weights/config.json").is_file():
        return "weights"
    return DEFAULT_REPO


def _pin(repo: str, revision: str | None) -> str | None:
    return DEFAULT_REVISION if revision is None and repo == DEFAULT_REPO else revision


def fetch(filename: str, repo: str | os.PathLike | None = None, revision: str | None = None) -> Path:
    """Path of one file of the repository (downloaded once into the Hugging Face cache) or of the local folder."""
    repo = resolve(repo)
    local = Path(repo).expanduser()
    if local.is_dir():
        p = local / filename
        if not p.is_file():
            raise FileNotFoundError(f"{filename} not found in {local}")
        return p
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        return Path(hf_hub_download(repo, filename, revision=_pin(repo, revision)))
    except (RepositoryNotFoundError, GatedRepoError) as e:
        raise RuntimeError(
            f"Cannot read {repo!r} on the Hugging Face Hub. Check the repository name, or log in with `hf auth login` "
            "(or set HF_TOKEN) if it is private. To use a local copy instead, pass its folder or set "
            "NEUROPLATO_REPO=/path/to/folder."
        ) from e


def exists(filename: str, repo: str | os.PathLike | None = None, revision: str | None = None) -> bool:
    repo = resolve(repo)
    local = Path(repo).expanduser()
    if local.is_dir():
        return (local / filename).is_file()
    from huggingface_hub import file_exists

    return bool(file_exists(repo, filename, revision=_pin(repo, revision)))


def fetch_dir(prefix: str, repo: str | os.PathLike | None = None, revision: str | None = None) -> Path:
    """Local path of one folder of the repository (all its files are downloaded once), e.g. ``examples/pictures``."""
    repo = resolve(repo)
    local = Path(repo).expanduser()
    if local.is_dir():
        return local / prefix
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=_pin(repo, revision), allow_patterns=[prefix.rstrip("/") + "/*"])) / prefix
