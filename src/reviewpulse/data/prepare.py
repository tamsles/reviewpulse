"""Raw reviews -> clean, labelled interactions -> time windows (spec 01, DATA-03/04)."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from reviewpulse import paths
from reviewpulse.data.contracts import (
    REQUIRED_RAW_FIELDS,
    DataContractError,
    SourceConfig,
    validate_raw_records,
)
from reviewpulse.data.split import SplitConfig, split

DEDUP_KEY = ["user_id", "item_id", "event_time_utc", "rating"]


def read_raw_records(path: str | Path, source: SourceConfig) -> Iterator[dict[str, Any]]:
    """Read jsonl / jsonl.gz, keeping only the mapped required fields."""
    path = Path(path)
    keep = [source.field_mapping[f] for f in REQUIRED_RAW_FIELDS]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataContractError(f"line {lineno}: invalid JSON") from exc
            if not isinstance(rec, dict):
                raise DataContractError(f"line {lineno}: not a JSON object")
            yield {k: rec[k] for k in keep if k in rec}


def normalize(records: Iterable[dict[str, Any]], source: SourceConfig) -> pd.DataFrame:
    """Validate, deduplicate, sort and label. The result does not depend on input order."""
    df = validate_raw_records(records, source)
    df = df.drop_duplicates(subset=DEDUP_KEY, keep="first")
    df = df.sort_values(DEDUP_KEY, kind="mergesort").reset_index(drop=True)
    df["is_positive"] = df["rating"] >= source.positive_rating_threshold
    return df


def prepare(source: SourceConfig, cfg: SplitConfig) -> dict[str, Any]:
    """Build the three window files from the raw reviews; return the split manifest."""
    records = read_raw_records(paths.resolve(source.raw_path), source)
    return split(normalize(records, source), cfg)
