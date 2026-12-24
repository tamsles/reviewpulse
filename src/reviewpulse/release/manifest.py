"""Release ids and the manifest contract (spec 04, REL-01)."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema

from reviewpulse import ReviewPulseError, paths
from reviewpulse.io_utils import sha256_json

SCHEMA_FILE = Path(__file__).parents[1] / "schemas" / "release-manifest.v2.schema.json"
MANIFEST_FILE = "manifest.json"
SEEN_FILE = "seen_items.json"
SCHEMA_VERSION = "2"
RELEASE_ID_RE = re.compile(r"rel-[a-f0-9]{12}")


class ReleaseIdError(ReviewPulseError):
    """Raised for a malformed release id (also prevents path traversal)."""


class ManifestError(ReviewPulseError):
    """Raised when a manifest does not follow the contract."""


@cache
def _schema() -> dict[str, Any]:
    return json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))


def validate_manifest(manifest: Any) -> None:
    """Used before publishing and again on loading, so both agree on the format."""
    version = manifest.get("schema_version") if isinstance(manifest, dict) else None
    if version != SCHEMA_VERSION:
        raise ManifestError(f"unsupported release format {version!r} (expected {SCHEMA_VERSION})")
    try:
        jsonschema.validate(manifest, _schema())
    except jsonschema.ValidationError as exc:
        raise ManifestError(exc.message) from exc


def compute_release_id(manifest: dict[str, Any]) -> str:
    return "rel-" + sha256_json(manifest)[:12]


def releases_dir() -> Path:
    return paths.resolve("releases")


def check_release_id(release_id: str) -> str:
    if not isinstance(release_id, str) or not RELEASE_ID_RE.fullmatch(release_id):
        raise ReleaseIdError(f"invalid release id {release_id!r} (expected rel-<12 hex>)")
    return release_id
