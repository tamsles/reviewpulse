"""`reviewpulse package --run-id`: build an immutable release bundle (spec 04, REL-01).

Everything the service needs is packaged together (C-04): Pop scores (which also define
the eligible items), seen items up to train_end and, for BPR, the matrices. Users only
appear as HMAC user keys (C-09).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from reviewpulse import ReviewPulseError, tracking
from reviewpulse.data.split import read_manifest, read_window, validation_split_sha256
from reviewpulse.io_utils import pretty_json, sha256_file, sha256_json, write_text_lf
from reviewpulse.keys import UserKeyer
from reviewpulse.models.bpr import MODEL_FILE, BPRModel
from reviewpulse.models.pop import POP_FILE, PopModel
from reviewpulse.release.loader import load_release
from reviewpulse.release.manifest import (
    MANIFEST_FILE,
    SCHEMA_VERSION,
    SEEN_FILE,
    compute_release_id,
    releases_dir,
    validate_manifest,
)
from reviewpulse.tracking import VAL_PREFIX


class PackageError(ReviewPulseError):
    """Raised when a run cannot be packaged into a consistent release."""


def seen_items_payload(train: pd.DataFrame, keyer: UserKeyer) -> dict[str, list[str]]:
    """user_key -> sorted items reviewed before train_end (any rating)."""
    by_user = train.groupby("user_id")["item_id"]
    return {keyer(user): sorted(set(items)) for user, items in by_user}


def _validation(params: dict[str, str], metrics: dict[str, float]) -> dict[str, Any]:
    """The run's validation result and the digests that make it comparable."""
    names = ["ndcg_at_10", "recall_at_10", "coverage_at_10"]
    if params["model_kind"] == "BPR":
        names.append("pop_ndcg_at_10")
    try:
        return {
            **{n: metrics[VAL_PREFIX + n] for n in names},
            "valid_user_count": int(metrics[VAL_PREFIX + "valid_user_count"]),
            **{k: params[k] for k in ("split_sha256", "protocol_sha256", "ground_truth_sha256")},
        }
    except KeyError as exc:
        raise PackageError(f"run has no validation result: {exc.args[0]} is missing") from exc


def package(run_id: str, split_dir: Path, allow_dirty: bool = False) -> str:
    """Package an MLflow run into releases/<release_id>/ and return the release id."""
    keyer = UserKeyer.from_env()
    git_dirty = tracking.git_info()["git_dirty"] != "false"
    if git_dirty and not allow_dirty:
        raise PackageError("working tree is dirty; commit first or pass --allow-dirty")
    split_manifest = read_manifest(split_dir)
    train = read_window(split_dir, "train")
    pop = PopModel.fit(train)

    releases = releases_dir()
    releases.mkdir(parents=True, exist_ok=True)
    staging = releases / f".staging-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory() as tmp:
        params, metrics, artifacts = tracking.fetch_run(run_id, tmp)
        kind = params.get("model_kind")
        if kind not in ("Pop", "BPR"):
            raise PackageError(f"run {run_id} has unknown model_kind {kind!r}")
        expected = {
            "split_sha256": validation_split_sha256(split_manifest),
            "protocol_sha256": sha256_json(split_manifest["evaluation"]),
            "user_key_id": keyer.key_id,
        }
        for key, value in expected.items():
            if params.get(key) != value:
                raise PackageError(f"run param {key} does not match the current data or key")
        if PopModel.load(artifacts / POP_FILE).scores != pop.scores:
            raise PackageError("Pop scores in the run differ from the current train window")
        if kind == "BPR":
            BPRModel.load_run(artifacts, sorted(pop.scores))  # proves Q row order and shapes

        try:
            staging.mkdir()
            pop.save(staging)
            seen = json.dumps(seen_items_payload(train, keyer), sort_keys=True)
            write_text_lf(staging / SEEN_FILE, seen + "\n")
            if kind == "BPR":
                shutil.copyfile(artifacts / MODEL_FILE, staging / MODEL_FILE)
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "model_kind": kind,
                "build": {
                    "git_commit": params.get("git_commit", "unknown"),
                    # a clean tree now does not clean a run that was trained dirty
                    "git_dirty": git_dirty or params.get("git_dirty") != "false",
                },
                "key_id": keyer.key_id,
                "validation": _validation(params, metrics),
                "files": {f.name: sha256_file(f) for f in staging.iterdir()},
            }
            validate_manifest(manifest)
            write_text_lf(staging / MANIFEST_FILE, pretty_json(manifest))
            release_id = compute_release_id(manifest)
            if (releases / release_id).exists():
                load_release(release_id)  # same id: reuse it only if it is complete
            else:
                staging.rename(releases / release_id)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return release_id
