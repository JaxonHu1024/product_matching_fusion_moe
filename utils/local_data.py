"""Utilities for loading dataset manifests and images from the local filesystem.

Dataset manifests are CSV or TSV files. Image columns must contain either an
absolute local path or a path relative to the configured image root. Network
URIs, inline payloads, and paths that escape a configured image root are not
accepted.
"""

import csv
import os
from pathlib import Path
import re
from typing import List, Optional, Tuple, Union
from urllib.parse import urlsplit


PathLike = Union[str, os.PathLike]
_WINDOWS_ABSOLUTE_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")


class LocalDataError(ValueError):
    """Raised when a dataset manifest or image reference is not local and valid."""


def _as_local_path(value: PathLike, field_name: str) -> Path:
    if value is None:
        raise LocalDataError(f"{field_name} is required")

    path_text = os.fspath(value).strip()
    if not path_text:
        raise LocalDataError(f"{field_name} must not be empty")

    if (
        urlsplit(path_text).scheme
        and not (os.name == "nt" and _WINDOWS_ABSOLUTE_PATH_RE.match(path_text))
    ):
        raise LocalDataError(f"{field_name} must be a local filesystem path")

    return Path(path_text).expanduser()


def resolve_local_file(value: PathLike, field_name: str) -> Path:
    """Return an existing regular local file without accepting URI schemes."""
    path = _as_local_path(value, field_name)
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise LocalDataError(f"{field_name} is not an existing regular file") from exc

    if not resolved.is_file():
        raise LocalDataError(f"{field_name} must be a regular file")
    return resolved


def resolve_local_directory(value: PathLike, field_name: str) -> Path:
    """Return an existing local directory without accepting URI schemes."""
    path = _as_local_path(value, field_name)
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise LocalDataError(f"{field_name} is not an existing directory") from exc

    if not resolved.is_dir():
        raise LocalDataError(f"{field_name} must be a directory")
    return resolved


def infer_delimiter(manifest_path: PathLike, delimiter: Optional[str] = None) -> str:
    """Return a CSV delimiter, defaulting from the local manifest extension."""
    if delimiter is not None:
        if delimiter not in {",", "\t"}:
            raise LocalDataError("delimiter must be ',' or '\\t'")
        return delimiter

    suffix = Path(manifest_path).suffix.lower()
    if suffix == ".csv":
        return ","
    if suffix == ".tsv":
        return "\t"
    raise LocalDataError("dataset manifest must use a .csv or .tsv extension")


def read_local_manifest(
    manifest_path: PathLike,
    *,
    delimiter: Optional[str] = None,
    minimum_columns: int = 1,
) -> Tuple[Path, List[str], List[List[str]]]:
    """Read a local CSV/TSV manifest and validate its basic tabular shape."""
    manifest = resolve_local_file(manifest_path, "dataset manifest")
    resolved_delimiter = infer_delimiter(manifest, delimiter)

    with manifest.open("r", encoding="utf-8-sig", newline="") as manifest_file:
        reader = csv.reader(manifest_file, delimiter=resolved_delimiter)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise LocalDataError("dataset manifest must include a header row") from exc

        if len(header) < minimum_columns:
            raise LocalDataError(
                f"dataset manifest must include at least {minimum_columns} columns"
            )

        rows = []
        for row_number, row in enumerate(reader, start=2):
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) < minimum_columns:
                raise LocalDataError(
                    f"dataset manifest row {row_number} has fewer than "
                    f"{minimum_columns} columns"
                )
            rows.append(row)

    if not rows:
        raise LocalDataError("dataset manifest must include at least one data row")
    return manifest, header, rows


def resolve_image_path(
    image_reference: PathLike,
    *,
    manifest_path: PathLike,
    image_root: Optional[PathLike] = None,
) -> Path:
    """Resolve one local image reference from a dataset manifest.

    Absolute image references are allowed. Relative references are rooted at
    ``image_root`` when supplied, otherwise at the manifest's directory. A
    relative reference may not escape its root directory.
    """
    reference = _as_local_path(image_reference, "image reference")
    manifest = resolve_local_file(manifest_path, "dataset manifest")
    relative_root = None

    if reference.is_absolute():
        candidate = reference
    else:
        relative_root = (
            resolve_local_directory(image_root, "image root")
            if image_root is not None
            else manifest.parent
        )
        candidate = relative_root / reference
        try:
            candidate.resolve(strict=False).relative_to(relative_root)
        except ValueError as exc:
            raise LocalDataError(
                "relative image reference must stay inside the image root"
            ) from exc

    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise LocalDataError("image reference must resolve to an existing regular file") from exc

    if not resolved.is_file():
        raise LocalDataError("referenced image path must be a regular file")
    if relative_root is not None:
        try:
            resolved.relative_to(relative_root)
        except ValueError as exc:
            raise LocalDataError(
                "relative image reference must stay inside the image root"
            ) from exc
    return resolved


def row_error(row_number: int, field_name: str, error: Exception) -> LocalDataError:
    """Return a safe error that identifies a bad manifest field without its value."""
    del error
    return LocalDataError(
        f"invalid dataset manifest row {row_number}, field {field_name}"
    )
