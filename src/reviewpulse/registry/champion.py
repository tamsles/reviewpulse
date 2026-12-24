"""Champion switches with compare-and-swap on version_counter (spec 04, PROM-01..03).

- promote / rollback are dry-run unless execute=True (C-10).
- Only a successful switch is recorded; dry runs, rejections and conflicts write nothing.
- The version counter only ever grows, so after A -> B -> A a caller holding an old
  version number is still rejected even though release_id is A again (C-06).
"""

from __future__ import annotations

from dataclasses import dataclass

from reviewpulse.registry.gate import gate
from reviewpulse.registry.state import create_registry, open_registry, read_champion, was_released
from reviewpulse.release.loader import BundleInvalid, load_release
from reviewpulse.release.manifest import check_release_id


@dataclass(frozen=True)
class PromotionResult:
    status: str  # DRY_RUN | REJECTED | CONFLICT | PROMOTED | ROLLED_BACK
    version_counter: int  # champion version after this call
    reason: str | None = None


class VersionConflict(Exception):
    def __init__(self, actual: int):
        super().__init__(f"champion version is {actual}")
        self.actual = actual


def _cas(release_id: str, expected_version: int) -> int:
    """Append one switch if the champion is still at expected_version; return its version."""
    create_registry()
    with open_registry("rw") as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT version_counter FROM release_history ORDER BY version_counter DESC LIMIT 1"
            ).fetchone()
            actual = row[0] if row else 0
            if actual != expected_version:
                raise VersionConflict(actual)
            new_version = expected_version + 1
            conn.execute(
                "INSERT INTO release_history (version_counter, release_id) VALUES (?, ?)",
                (new_version, release_id),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    # decided inside the transaction: reading again now could return a later switch
    return new_version


def _switch(release_id: str, expected_version: int, success: str) -> PromotionResult:
    try:
        return PromotionResult(success, _cas(release_id, expected_version))
    except VersionConflict as exc:
        return _conflict(expected_version, exc.actual)


def _conflict(expected_version: int, actual: int) -> PromotionResult:
    reason = f"expected_version {expected_version} != champion version {actual}"
    return PromotionResult("CONFLICT", actual, reason)


def promote(release_id: str, expected_version: int, execute: bool = False) -> PromotionResult:
    decision = gate(release_id)
    if decision.status != "PASSED":
        return PromotionResult("REJECTED", decision.champion_version, decision.reason)
    if not execute:
        return PromotionResult("DRY_RUN", decision.champion_version)
    if decision.champion_version != expected_version:
        # the gate compared against a different champion than the caller expects
        return _conflict(expected_version, decision.champion_version)
    return _switch(release_id, expected_version, "PROMOTED")


def rollback(release_id: str, expected_version: int, execute: bool = False) -> PromotionResult:
    """Point back to a release that was champion before. The gate is not re-run."""
    check_release_id(release_id)
    current = read_champion().version_counter
    if not was_released(release_id):
        return PromotionResult("REJECTED", current, "NEVER_PROMOTED: target was never champion")
    try:
        load_release(release_id)
    except BundleInvalid as exc:
        return PromotionResult("REJECTED", current, f"BUNDLE_INVALID: {exc}")
    if not execute:
        return PromotionResult("DRY_RUN", current)
    return _switch(release_id, expected_version, "ROLLED_BACK")
