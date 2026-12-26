"""Where the weights, source cards and example recordings come from: a Hugging Face repository or a local folder with
the same layout.

    config.json
    model.safetensors
    sources/<data set>/<individual>.npz        source cards
    subject_paths/<data set>/<individual>.safetensors
    unit_tables/<data set>/<individual>.safetensors   per-neuron rows of the calcium recordings used in training
    XL/, M/, S/                                other sizes: their own config.json, model.safetensors, subject_paths/, unit_tables/
    S/galleries.safetensors                    candidate embeddings of the example recordings for this size
    examples/<data set>/<individual>.npz       example recordings (see docs/DATA.md for the licences)
    examples/index.json
"""
from __future__ import annotations

import os
from pathlib import Path


DEFAULT_REPO = "NeuroPlato/neuroplato-base"  # sizes L (root), XL, M and S; the first release is kept as revision "v1"


class MissingBundleError(RuntimeError):
    """The caller has not configured a local or Hub bundle."""


def resolve(repo: str | os.PathLike | None = None) -> str:
    value = str(repo) if repo is not None else os.environ.get("NEUROPLATO_REPO")
    if value:
        return value
    if Path("weights/config.json").is_file():
        return "weights"
    return DEFAULT_REPO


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
        return Path(hf_hub_download(repo, filename, revision=revision))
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

    return bool(file_exists(repo, filename, revision=revision))


def fetch_dir(prefix: str, repo: str | os.PathLike | None = None, revision: str | None = None) -> Path:
    """Local path of one folder of the repository (all its files are downloaded once), e.g. ``examples/pictures``."""
    repo = resolve(repo)
    local = Path(repo).expanduser()
    if local.is_dir():
        return local / prefix
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision, allow_patterns=[prefix.rstrip("/") + "/*"])) / prefix
