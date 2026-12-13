"""Where the weights, source cards and example recordings come from: a Hugging Face repository or a local folder with
the same layout.

    config.json
    model.safetensors
    sources/<data set>/<individual>.npz        source cards
    subject_paths/<data set>/<individual>.safetensors
    examples/<data set>/<individual>.npz       example recordings (see docs/DATA.md for the licences)
    examples/index.json
"""
from __future__ import annotations

import os
from pathlib import Path


class MissingBundleError(RuntimeError):
    """The caller has not configured a local or Hub bundle."""


def resolve(repo: str | os.PathLike | None = None) -> str:
    # No default Hub download until a checkpoint has been selected for release.
    value = str(repo) if repo is not None else os.environ.get("NEUROPLATO_REPO")
    if value:
        return value
    if Path("weights/config.json").is_file():
        return "weights"
    raise MissingBundleError(
        "No model bundle configured. Set NEUROPLATO_REPO to a local bundle or an accessible "
        "Hub repository, or put the bundle in ./weights/. For a replay without weights, "
        "open demo/replay.html in the code repository."
    )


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
            f"Cannot read {repo!r} on the Hugging Face Hub. While the repository is private you need access to it and a "
            "login on this machine: run `hf auth login` (or set HF_TOKEN). To use a local copy instead, pass its folder "
            "or set NEUROPLATO_REPO=/path/to/folder."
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
