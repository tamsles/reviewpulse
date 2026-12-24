"""Quality gate (spec 04, GATE-01).

`gate(release_id)` takes no score arguments: every number comes from the validation
block of a release manifest (C-05). Checks run in order and the first failure rejects.
The gate only reads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import yaml

from reviewpulse import ReviewPulseError, paths
from reviewpulse.registry.state import Champion, read_champion
from reviewpulse.release.loader import BundleInvalid, load_release
from reviewpulse.release.manifest import check_release_id

QUALITY_CONFIG = "configs/quality.yaml"
THRESHOLDS = ("min_abs_ndcg", "min_improvement", "max_regression")
COMPARABLE = ("split_sha256", "protocol_sha256", "ground_truth_sha256")
METRIC = "ndcg_at_10"


class QualityConfigError(ReviewPulseError):
    """Raised for an invalid or incomplete quality.yaml."""


@dataclass(frozen=True)
class GateDecision:
    status: str  # PASSED | REJECTED
    reason: str | None  # "CODE: explanation" when rejected
    champion_version: int  # the champion version this decision was made against


def load_quality() -> dict[str, float]:
    path = paths.resolve(QUALITY_CONFIG)
    try:
        rec = yaml.safe_load(path.read_text(encoding="utf-8"))["quality"]["recommendation"]
    except (OSError, KeyError, TypeError) as exc:
        raise QualityConfigError(f"cannot read quality config {path}: {exc}") from exc
    if rec.get("primary_metric") != f"rec/val/{METRIC}" or rec.get("direction") != "maximize":
        raise QualityConfigError(f"primary_metric must be rec/val/{METRIC} (maximize)")
    for flag in ("pop_exempt_from_beating_pop", "reject_on_split_mismatch", "reject_dirty_build"):
        if rec.get(flag) is not True:
            raise QualityConfigError(f"quality.recommendation.{flag} must be true")
    thresholds = {}
    for name in THRESHOLDS:
        value = rec.get(name)  # 0 is a valid threshold, a missing one is not
        is_number = isinstance(value, int | float) and not isinstance(value, bool)
        if not is_number or not math.isfinite(value) or value < 0:
            raise QualityConfigError(f"{name} must be a finite number >= 0, got {value!r}")
        thresholds[name] = float(value)
    return thresholds


def _rejection(release_id: str, champion: Champion, limits: dict[str, float]) -> str | None:
    """The first reason to reject the release, or None."""
    try:
        manifest = load_release(release_id).manifest
    except BundleInvalid as exc:
        return f"BUNDLE_INVALID: {exc}"
    if manifest["build"]["git_dirty"]:
        return "DIRTY_BUILD: trained or packaged from a dirty or unknown working tree"

    candidate = manifest["validation"]
    ndcg, floor = candidate[METRIC], limits["min_abs_ndcg"]
    if ndcg < floor:
        return f"BELOW_MIN: {METRIC}={ndcg:.6f} < min_abs_ndcg={floor}"

    if manifest["model_kind"] != "Pop":  # Pop is the baseline itself
        pop, margin = candidate["pop_ndcg_at_10"], limits["min_improvement"]
        if not ndcg > pop + margin:
            return (
                f"NOT_BETTER_THAN_POP: {METRIC}={ndcg:.6f} <= pop {pop:.6f}"
                f" + min_improvement {margin}"
            )

    if champion.release_id is None:
        return None
    try:
        current = load_release(champion.release_id).manifest["validation"]
    except BundleInvalid as exc:
        return f"BUNDLE_INVALID: current champion cannot load: {exc}"
    for key in COMPARABLE:
        if current[key] != candidate[key]:
            return f"SPLIT_MISMATCH: {key} differs from the champion"
    allowed = limits["max_regression"]
    if ndcg < current[METRIC] - allowed:
        return (
            f"REGRESSION: {METRIC}={ndcg:.6f} < champion {current[METRIC]:.6f}"
            f" - max_regression {allowed}"
        )
    return None


def gate(release_id: str) -> GateDecision:
    check_release_id(release_id)
    limits = load_quality()
    champion = read_champion()
    reason = _rejection(release_id, champion, limits)
    return GateDecision("REJECTED" if reason else "PASSED", reason, champion.version_counter)
