"""Request events in SQLite (spec 05, MON-01).

One event per /v1/recommend request, including 4xx/5xx, with only the fields the
summary uses. Nothing about the user or the request body is stored (C-09). A failed
write is logged and never affects the response.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reviewpulse import ReviewPulseError, paths

log = logging.getLogger("reviewpulse.events")

EVENTS_DB = "state/events.db"
COLUMNS = (
    "time_utc",
    "loaded_release_id",
    "source",
    "http_status",
    "latency_ms",
    "fallback_used",
    "returned_item_count",
)
SCHEMA_SQL = """CREATE TABLE IF NOT EXISTS events (
    time_utc TEXT NOT NULL,
    loaded_release_id TEXT,
    source TEXT NOT NULL,
    http_status INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    fallback_used INTEGER,
    returned_item_count INTEGER
)"""


def _format_time(t: datetime) -> str:
    """UTC with millisecond precision, e.g. 2026-11-23T07:28:51.123Z; sorts as text."""
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class EventStore:
    def __init__(self, path: Path):
        self.path = path

    def write(self, fields: dict[str, Any]) -> bool:
        event = {"time_utc": _format_time(datetime.now(UTC)), **fields}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=5)) as conn, conn:
                conn.execute(SCHEMA_SQL)
                conn.execute(
                    f"INSERT INTO events ({', '.join(COLUMNS)})"
                    f" VALUES ({', '.join('?' * len(COLUMNS))})",
                    [event[c] for c in COLUMNS],
                )
            return True
        except Exception as exc:  # never let monitoring break serving
            log.warning("event write failed: %s", type(exc).__name__)
            return False


def read_events(since: str | None = None) -> list[dict[str, Any]]:
    """Events in write order, optionally from `since` (ISO time, inclusive; default UTC)."""
    lower_bound = ""
    if since:
        try:
            t = datetime.fromisoformat(since)
        except ValueError as exc:
            raise ReviewPulseError(f"invalid ISO time {since!r}") from exc
        lower_bound = _format_time(t if t.tzinfo else t.replace(tzinfo=UTC))
    path = paths.resolve(EVENTS_DB)
    if not path.exists():
        return []
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            f"SELECT {', '.join(COLUMNS)} FROM events WHERE time_utc >= ? ORDER BY rowid",
            (lower_bound,),
        ).fetchall()
    events = [dict(zip(COLUMNS, row, strict=True)) for row in rows]
    for event in events:
        if event["fallback_used"] is not None:  # SQLite has no boolean type
            event["fallback_used"] = bool(event["fallback_used"])
    return events
