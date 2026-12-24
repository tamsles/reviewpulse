"""Verified release loading, shared by the gate and the service (spec 04, REL-02).

Any failure raises BundleInvalid(reason). Checks, in order:
manifest -> release_id -> files and sha256 -> user key fingerprint -> models -> smoke
inference. Reasons: MANIFEST_INVALID, RELEASE_ID_MISMATCH, FILE_MISSING, HASH_MISMATCH,
USER_KEY_UNAVAILABLE, MAPPING_MISMATCH, SMOKE_FAILED.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reviewpulse import ReviewPulseError
from reviewpulse.io_utils import sha256_file
from reviewpulse.keys import UserKeyer, UserKeyError
from reviewpulse.models.bpr import MODEL_FILE, BPRModel
from reviewpulse.models.pop import POP_FILE, PopModel
from reviewpulse.ranking import ItemSpace, RankResult, rank
from reviewpulse.release.manifest import (
    MANIFEST_FILE,
    SEEN_FILE,
    ManifestError,
    ReleaseIdError,
    check_release_id,
    compute_release_id,
    releases_dir,
    validate_manifest,
)

SMOKE_UNKNOWN_USER_KEY = "reviewpulse-smoke-unknown-user"  # never a 64-hex HMAC key


class BundleInvalid(ReviewPulseError):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


@dataclass
class LoadedRelease:
    release_id: str
    manifest: dict[str, Any]
    model: PopModel | BPRModel
    fallback: PopModel
    space: ItemSpace
    seen: dict[str, list[str]]
    keyer: UserKeyer

    def recommend_key(self, user_key: str, k: int) -> RankResult:
        seen = self.seen.get(user_key, ())
        return rank(self.model, user_key, seen, self.space, self.fallback, k)


def _check_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
        validate_manifest(manifest)
        actual_id = compute_release_id(manifest)
    except FileNotFoundError as exc:
        raise BundleInvalid("FILE_MISSING", f"{path.name} has no {MANIFEST_FILE}") from exc
    except (OSError, ValueError, ManifestError) as exc:
        raise BundleInvalid("MANIFEST_INVALID", str(exc)) from exc
    if actual_id != path.name:
        raise BundleInvalid("RELEASE_ID_MISMATCH", f"content of {path.name} gives {actual_id}")
    return manifest


def _check_files(path: Path, files: dict[str, str]) -> None:
    for name, sha in files.items():
        if not (path / name).is_file():
            raise BundleInvalid("FILE_MISSING", f"{name} not found")
        if sha256_file(path / name) != sha:
            raise BundleInvalid("HASH_MISMATCH", f"{name} sha256 differs")


def _matching_keyer(key_id: str) -> UserKeyer:
    try:
        keyer = UserKeyer.from_env()
    except UserKeyError as exc:
        raise BundleInvalid("USER_KEY_UNAVAILABLE", str(exc)) from exc
    if keyer.key_id != key_id:
        raise BundleInvalid("USER_KEY_UNAVAILABLE", "RP_USER_KEY fingerprint does not match")
    return keyer


def _smoke(release: LoadedRelease) -> None:
    """Recommend for an unknown user and for a known user who has candidates left."""
    model = release.model
    known_users = model.user_index if isinstance(model, BPRModel) else release.seen
    n_items = len(release.space)
    # users who have seen every item correctly get an empty list, so they prove nothing
    known = next((u for u in known_users if len(release.seen.get(u, ())) < n_items), None)
    probes = [(SMOKE_UNKNOWN_USER_KEY, True)] + ([(known, False)] if known else [])
    for user_key, expect_fallback in probes:
        try:
            result = release.recommend_key(user_key, 1)
        except ReviewPulseError as exc:
            raise BundleInvalid("SMOKE_FAILED", str(exc)) from exc
        if not result.item_ids:
            raise BundleInvalid("SMOKE_FAILED", "smoke recommendation returned no items")
        if result.fallback != expect_fallback:
            raise BundleInvalid("SMOKE_FAILED", "fallback flag is wrong in smoke test")


def load_release(release_id: str) -> LoadedRelease:
    """Load and verify RP_HOME/releases/<release_id>; needs neither MLflow nor windows."""
    try:
        path = releases_dir() / check_release_id(release_id)
    except ReleaseIdError as exc:
        raise BundleInvalid("FILE_MISSING", str(exc)) from exc
    if not path.is_dir():
        raise BundleInvalid("FILE_MISSING", f"release directory {release_id} not found")
    manifest = _check_manifest(path)
    _check_files(path, manifest["files"])
    keyer = _matching_keyer(manifest["key_id"])
    try:
        fallback = PopModel.load(path / POP_FILE)
        space = ItemSpace.from_items(fallback.scores)
        seen = json.loads((path / SEEN_FILE).read_text(encoding="utf-8"))
        if not isinstance(seen, dict):
            raise TypeError(f"{SEEN_FILE} must be an object")
        if manifest["model_kind"] == "BPR":
            model = BPRModel.load(path / MODEL_FILE, space.items)
        else:
            # a Pop champion "knows" users with history; others are flagged as fallback
            model = PopModel(fallback.scores, known_users=seen)
    except (ReviewPulseError, KeyError, TypeError, ValueError) as exc:
        raise BundleInvalid("MAPPING_MISMATCH", str(exc)) from exc
    release = LoadedRelease(release_id, manifest, model, fallback, space, seen, keyer)
    _smoke(release)
    return release
