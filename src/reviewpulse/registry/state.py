"""Champion registry: one SQLite table with the history of successful switches (PROM-01).

The latest row is the champion. A missing file or an empty table means "nothing
released yet". Anything else that cannot be read is an error, never an empty champion.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reviewpulse import ReviewPulseError, paths
from reviewpulse.io_utils import publish_exclusive, tmp_path

COLUMNS = ["version_counter", "release_id"]
SCHEMA_SQL = """CREATE TABLE release_history (
    version_counter INTEGER PRIMARY KEY,
    release_id TEXT NOT NULL
)"""


class RegistryError(ReviewPulseError):
    """Raised when the registry exists but cannot be trusted."""


@dataclass(frozen=True)
class Champion:
    release_id: str | None
    version_counter: int


def registry_path() -> Path:
    return paths.resolve("state/registry.db")


def create_registry() -> None:
    """Create an empty registry unless there is one; readers never see a half-made file."""
    path = registry_path()
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    conn = sqlite3.connect(tmp)
    conn.execute(SCHEMA_SQL)
    conn.close()
    try:
        publish_exclusive(tmp, path)
    except FileExistsError:
        pass  # another process created it first


@contextmanager
def open_registry(mode: str = "ro") -> Iterator[sqlite3.Connection]:
    """Open an existing registry after checking its structure (mode: ro or rw)."""
    path = registry_path()
    try:
        # isolation_level=None: transactions are written out explicitly
        conn = sqlite3.connect(
            f"{path.as_uri()}?mode={mode}", uri=True, timeout=30, isolation_level=None
        )
        try:
            info = conn.execute("PRAGMA table_info(release_history)").fetchall()
            if [column[1] for column in info] != COLUMNS:
                raise RegistryError(
                    f"{path} has no valid release_history table (old format or damaged); "
                    "use a new RP_HOME, or the version that wrote it"
                )
            yield conn
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise RegistryError(f"cannot use registry {path}: {exc}") from exc


def history(limit: int) -> list[dict[str, Any]]:
    """The most recent successful promotions and rollbacks, newest first."""
    if not registry_path().exists():
        return []
    with open_registry() as conn:
        rows = conn.execute(
            "SELECT version_counter, release_id FROM release_history"
            " ORDER BY version_counter DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(zip(COLUMNS, row, strict=True)) for row in rows]


def read_champion() -> Champion:
    latest = history(1)
    return Champion(**latest[0]) if latest else Champion(None, 0)


def was_released(release_id: str) -> bool:
    if not registry_path().exists():
        return False
    with open_registry() as conn:
        query = "SELECT 1 FROM release_history WHERE release_id = ? LIMIT 1"
        return conn.execute(query, (release_id,)).fetchone() is not None
