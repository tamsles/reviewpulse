"""Global temporal split into train / valid / test windows (spec 01, SPLIT-01..03).

A split directory holds three parquet files and manifest.json, written last. The
manifest binds each window to the sha256 of its file, plus the boundaries and the
evaluation protocol, so everything downstream needs only the directory. All reads
go through read_window(), which opens one window and verifies the bytes it parses.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from reviewpulse import paths
from reviewpulse.data.contracts import DataContractError
from reviewpulse.io_utils import sha256_file, sha256_json, tmp_path, write_json_atomic

MANIFEST_FILE = "manifest.json"
BOUNDARIES = ("train_end", "valid_end", "test_end")
WINDOWS = ("train", "valid", "test")
WINDOW_SCHEMA = pa.schema(
    [
        ("user_id", pa.string()),
        ("item_id", pa.string()),
        ("event_time_utc", pa.timestamp("ms", tz="UTC")),
        ("is_positive", pa.bool_()),
    ]
)


@dataclass(frozen=True)
class SplitConfig:
    train_end: pd.Timestamp
    valid_end: pd.Timestamp
    test_end: pd.Timestamp
    evaluation: dict[str, Any] = field(default_factory=dict)
    split_dir: str = "data/split"


def _parse_boundary(name: str, value: Any) -> pd.Timestamp:
    if value is None:
        raise DataContractError(f"temporal_split.{name} is required")
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        raise DataContractError(f"temporal_split.{name} must include time and 'Z' offset")
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"temporal_split.{name} is not a timestamp: {value!r}") from exc
    if ts.tzinfo is None or ts.utcoffset() != dt.timedelta(0):
        raise DataContractError(f"temporal_split.{name} must be an explicit UTC time ('...Z')")
    return ts.tz_convert("UTC")


def parse_split_config(raw: dict[str, Any]) -> SplitConfig:
    ts = raw.get("temporal_split") if isinstance(raw, dict) else None
    if not isinstance(ts, dict):
        raise DataContractError("missing 'temporal_split' section")
    if ts.get("timezone") != "UTC":
        raise DataContractError("temporal_split.timezone must be 'UTC'")
    if ts.get("chronological") is not True:
        raise DataContractError("temporal_split.chronological must be true")
    t0, t1, t2 = (_parse_boundary(n, ts.get(n)) for n in BOUNDARIES)
    if not t0 < t1 < t2:
        raise DataContractError("boundaries must satisfy train_end < valid_end < test_end")
    return SplitConfig(
        train_end=t0,
        valid_end=t1,
        test_end=t2,
        evaluation=dict(raw.get("evaluation") or {}),
        split_dir=str((raw.get("io") or {}).get("split_dir", "data/split")),
    )


def load_split_config(path: str | Path) -> SplitConfig:
    with Path(path).open(encoding="utf-8") as f:
        return parse_split_config(yaml.safe_load(f) or {})


def _config_fields(cfg: SplitConfig) -> dict[str, Any]:
    """The part of the manifest that comes from split.yaml."""
    bounds = {n: getattr(cfg, n).isoformat().replace("+00:00", "Z") for n in BOUNDARIES}
    return {**bounds, "evaluation": cfg.evaluation}


def _assign_windows(df: pd.DataFrame, cfg: SplitConfig) -> dict[str, pd.DataFrame]:
    """Half-open windows: train < train_end <= valid < valid_end <= test < test_end."""
    t = df["event_time_utc"]
    return {
        "train": df[t < cfg.train_end],
        "valid": df[(t >= cfg.train_end) & (t < cfg.valid_end)],
        "test": df[(t >= cfg.valid_end) & (t < cfg.test_end)],
    }


def _write_window(df: pd.DataFrame, path: Path) -> str:
    """Write one window atomically and return the sha256 of the file."""
    # the bytes depend only on the data and the pyarrow version
    table = pa.Table.from_pandas(df[WINDOW_SCHEMA.names], schema=WINDOW_SCHEMA)
    tmp = tmp_path(path)
    pq.write_table(table.replace_schema_metadata(None), tmp, compression="zstd")
    sha = sha256_file(tmp)
    os.replace(tmp, path)
    return sha


def split(df: pd.DataFrame, cfg: SplitConfig) -> dict[str, Any]:
    """Write the three windows, then the manifest that makes them readable."""
    windows = _assign_windows(df, cfg)
    if windows["train"].empty:
        raise DataContractError("train window is empty; check train_end")
    out = paths.resolve(cfg.split_dir)
    if (out / MANIFEST_FILE).exists():
        read_manifest(out)  # never overwrite windows written in another format
    out.mkdir(parents=True, exist_ok=True)
    shas = {name: _write_window(windows[name], out / f"{name}.parquet") for name in WINDOWS}
    manifest = {**_config_fields(cfg), "window_sha256": shas}
    write_json_atomic(manifest, out / MANIFEST_FILE)
    return manifest


def read_manifest(split_dir: Path) -> dict[str, Any]:
    path = split_dir / MANIFEST_FILE
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataContractError(f"split manifest not found: {path} (run data prepare)") from exc
    except ValueError as exc:
        raise DataContractError(f"split manifest is not valid JSON: {path}") from exc
    if set(manifest) != {*BOUNDARIES, "evaluation", "window_sha256"}:
        raise DataContractError(
            f"{path} has an old or unknown format; run `reviewpulse data prepare` "
            "in a new RP_HOME instead of mixing formats"
        )
    return manifest


def configured_split_dir(cfg: SplitConfig) -> Path:
    """The split directory of `cfg`, refused if it was built from other settings."""
    split_dir = paths.resolve(cfg.split_dir)
    manifest = read_manifest(split_dir)
    for key, value in _config_fields(cfg).items():
        if manifest[key] != value:
            raise DataContractError(
                f"{key} differs between split.yaml and {split_dir}; "
                "re-run `reviewpulse data prepare`"
            )
    return split_dir


def read_window(split_dir: Path, name: Literal["train", "valid", "test"]) -> pd.DataFrame:
    """Read one window; the parsed bytes are the ones checked against the manifest."""
    expected = read_manifest(split_dir)["window_sha256"][name]
    try:
        data = (split_dir / f"{name}.parquet").read_bytes()
    except OSError as exc:
        raise DataContractError(f"cannot read the {name} window: {exc}") from exc
    if hashlib.sha256(data).hexdigest() != expected:
        raise DataContractError(f"{name} window does not match its manifest")
    return pd.read_parquet(io.BytesIO(data))


def validation_split_sha256(manifest: dict[str, Any]) -> str:
    """Identity of what a validation result depends on: train, valid and their bounds."""
    return sha256_json(
        {
            "train_end": manifest["train_end"],
            "valid_end": manifest["valid_end"],
            "window_sha256": {n: manifest["window_sha256"][n] for n in ("train", "valid")},
        }
    )
