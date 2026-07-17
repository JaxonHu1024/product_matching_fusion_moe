"""Storage helpers for local and immutable public Hugging Face assets.

Supported sources are regular local files and Hugging Face references in the
form ``hf://<namespace>/<name>@<40-character-commit>/<filename>``. Checkpoints
are loaded as tensor-only state dictionaries to avoid executing code embedded
in untrusted pickle payloads.
"""

import os
import re
from pathlib import Path, PurePosixPath
from typing import Optional, Tuple

__all__ = [
    "is_hf_uri",
    "resolve_path",
    "load_checkpoint",
    "save_checkpoint",
]

HF_PREFIX = "hf://"
_HF_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_HF_COMMIT_RE = re.compile(r"[0-9a-fA-F]{40}")


def is_hf_uri(src: str) -> bool:
    """Return ``True`` if ``src`` points at a Hugging Face Hub file."""
    return isinstance(src, str) and src.startswith(HF_PREFIX)


def _parse_hf_uri(uri: str) -> Tuple[str, str, str]:
    """Split and validate an immutable Hugging Face file URI."""
    if not is_hf_uri(uri):
        raise ValueError(f"Invalid Hugging Face URI: {uri!r}")

    body = uri[len(HF_PREFIX):]
    parts = body.split("/")
    if len(parts) < 3:
        raise ValueError(
            "Invalid Hugging Face URI; expected "
            "hf://<namespace>/<name>@<40-character-commit>/<filename>"
        )

    namespace, repo_reference = parts[:2]
    filename_parts = parts[2:]
    repo_name, separator, revision = repo_reference.partition("@")
    filename = "/".join(filename_parts)
    file_path = PurePosixPath(filename)

    if not _HF_NAME_RE.fullmatch(namespace) or not _HF_NAME_RE.fullmatch(repo_name):
        raise ValueError(f"Invalid Hugging Face repository in URI: {uri!r}")
    if not separator or not _HF_COMMIT_RE.fullmatch(revision):
        raise ValueError(
            "Hugging Face URIs must pin an immutable 40-character commit revision"
        )
    if (
        not filename
        or file_path.is_absolute()
        or any(part in {"", ".", ".."} for part in filename_parts)
    ):
        raise ValueError(f"Invalid Hugging Face filename in URI: {uri!r}")

    repo_id = f"{namespace}/{repo_name}"
    return repo_id, filename, revision


def resolve_path(src: str, local_dir: Optional[str] = None) -> str:
    """Resolve ``src`` to a local file path.

    * A local path is returned unchanged.
    * An ``hf://`` URI is downloaded via :func:`huggingface_hub.hf_hub_download`
      and the resulting local cache path is returned.

    Args:
        src: A local path or a pinned ``hf://`` URI.
        local_dir: Optional directory to download HF files into.
    """
    if src is None:
        raise ValueError("resolve_path() received src=None")
    if not is_hf_uri(src):
        return src

    from huggingface_hub import hf_hub_download

    repo_id, filename, revision = _parse_hf_uri(src)
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        local_dir=local_dir,
        token=False,
    )


def load_checkpoint(src: str, map_location="cpu"):
    """Load a tensor-only state dictionary from a local path or pinned URI."""
    import torch

    path = resolve_path(src)
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint is not a regular file: {path}")
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a tensor state dictionary")
    return checkpoint


def save_checkpoint(obj, path: str):
    """Save a torch checkpoint to a local path (creating parent dirs)."""
    import torch

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    torch.save(obj, path)
    return path
