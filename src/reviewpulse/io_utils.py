"""Deterministic hashing and atomic file writing helpers."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_lines(lines: Iterable[str]) -> str:
    """Hash newline-terminated lines; order matters, so callers sort first."""
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """Hash of the canonical JSON form (sorted keys, no spaces, ASCII, no NaN)."""
    text = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tmp_path(path: Path) -> Path:
    # same directory (so the final step is atomic), unique per writer
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def write_text_lf(path: str | Path, text: str) -> None:
    """Write UTF-8 text with LF line endings on every OS, so file hashes match git."""
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def pretty_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def write_json_atomic(obj: Any, path: Path) -> None:
    """Write JSON, replacing an existing file in one step."""
    tmp = tmp_path(path)
    write_text_lf(tmp, pretty_json(obj))
    os.replace(tmp, path)


def publish_exclusive(tmp: Path, path: Path) -> None:
    """Move a finished temp file to `path`; FileExistsError if someone was first.

    A hard link is created atomically and never overwrites, on POSIX and on NTFS.
    """
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def write_json_exclusive(obj: Any, path: Path) -> None:
    """Write JSON that may be created only once, even with concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    write_text_lf(tmp, pretty_json(obj))
    publish_exclusive(tmp, path)
