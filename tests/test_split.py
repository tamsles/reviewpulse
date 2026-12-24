"""Time windows, their manifest and verified reads (TE-T01, TE-T03, task T3)."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import SPLIT_YAML, make_home, prepare_into, read_fixture_rows
from reviewpulse import cli
from reviewpulse.data.contracts import DataContractError
from reviewpulse.data.split import (
    WINDOWS,
    configured_split_dir,
    load_split_config,
    parse_split_config,
    read_window,
    validation_split_sha256,
)

# epoch ms
TRAIN_END_MS = 1672531200000  # 2023-01-01T00:00:00Z
VALID_END_MS = 1680307200000  # 2023-04-01T00:00:00Z
TEST_END_MS = 1688169600000  # 2023-07-01T00:00:00Z
DAY_MS = 86_400_000


@pytest.fixture
def split_dict() -> dict:
    return yaml.safe_load(SPLIT_YAML.read_text(encoding="utf-8"))


def _prepare(make_source, rows, base, name="raw.jsonl"):
    return prepare_into(make_source(rows, name=name), base)


def _row(user, item, rating, ts):
    return {"user_id": user, "parent_asin": item, "rating": rating, "timestamp": ts, "text": "x"}


def _flip_first_label(split_dir: Path, name: str) -> None:
    """Rewrite one window with a single label changed; the manifest stays as it was."""
    path = split_dir / f"{name}.parquet"
    df = pd.read_parquet(path)
    df.loc[0, "is_positive"] = not df.loc[0, "is_positive"]
    df.to_parquet(path, index=False)


# --- happy path -------------------------------------------------------------


def test_split_fixture_windows(make_source, tmp_path):
    m = _prepare(make_source, read_fixture_rows(), tmp_path)
    assert set(m) == {"train_end", "valid_end", "test_end", "evaluation", "window_sha256"}
    assert m["train_end"] == "2023-01-01T00:00:00Z"
    assert set(m["window_sha256"]) == set(WINDOWS)
    assert {p.name for p in (tmp_path / "split").iterdir()} == {
        "train.parquet",
        "valid.parquet",
        "test.parquet",
        "manifest.json",
    }
    frames = {n: read_window(tmp_path / "split", n) for n in WINDOWS}
    assert {n: len(f) for n, f in frames.items()} == {"train": 6, "valid": 3, "test": 4}
    for f in frames.values():
        assert list(f.columns) == ["user_id", "item_id", "event_time_utc", "is_positive"]
        assert str(f["event_time_utc"].dtype) == "datetime64[ms, UTC]"
    # low ratings stay: they are history, not noise
    assert (~frames["train"]["is_positive"]).sum() == 2


def test_split_boundaries_are_half_open(make_source, tmp_path):
    edges = {"at-train-end": TRAIN_END_MS, "at-valid-end": VALID_END_MS, "at-test-end": TEST_END_MS}
    rows = read_fixture_rows() + [
        _row(user, "synthetic-item-a", 5.0, ts) for user, ts in edges.items()
    ]
    rows.append(_row("before-train-end", "synthetic-item-a", 5.0, TRAIN_END_MS - 1))
    _prepare(make_source, rows, tmp_path)
    users = {n: set(read_window(tmp_path / "split", n)["user_id"]) for n in WINDOWS}
    where = {u: [n for n in WINDOWS if u in users[n]] for u in [*edges, "before-train-end"]}
    assert where == {
        "at-train-end": ["valid"],
        "at-valid-end": ["test"],
        "at-test-end": [],  # later records are dropped
        "before-train-end": ["train"],
    }


def test_split_is_reproducible_and_order_independent(make_source, tmp_path):
    m1 = _prepare(make_source, read_fixture_rows(), tmp_path / "a")
    m2 = _prepare(make_source, read_fixture_rows()[::-1], tmp_path / "b", name="r.jsonl")
    assert m1 == m2


def test_cli_prepare_writes_windows_under_rp_home(tmp_path, monkeypatch, capsys):
    home = make_home(tmp_path / "home")
    monkeypatch.setenv("RP_HOME", str(home))
    assert cli.main(["data", "prepare"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads((home / "data" / "split" / "manifest.json").read_text())


# --- TE-T01: future injection does not change the train window --------------


@pytest.mark.parametrize("future_ts", [TEST_END_MS + DAY_MS, TEST_END_MS - DAY_MS])
def test_te_t01_future_review_does_not_change_train(make_source, tmp_path, future_ts):
    base = read_fixture_rows()
    m1 = _prepare(make_source, base, tmp_path / "a")
    # the injected review touches an existing train user and item on purpose
    injected = base + [_row("synthetic-u1", "synthetic-item-d", 5.0, future_ts)]
    m2 = _prepare(make_source, injected, tmp_path / "b", name="inj.jsonl")
    sha1, sha2 = m1["window_sha256"], m2["window_sha256"]
    assert sha1["train"] == sha2["train"] and sha1["valid"] == sha2["valid"]
    assert validation_split_sha256(m1) == validation_split_sha256(m2)
    # after test_end the review is dropped; inside the test window it only changes test
    assert (sha1["test"] == sha2["test"]) == (future_ts >= TEST_END_MS)


def test_validation_identity_covers_train_valid_and_their_bounds(make_source, tmp_path):
    m = _prepare(make_source, read_fixture_rows(), tmp_path)
    base = validation_split_sha256(m)
    for change in ({"train_end": "x"}, {"valid_end": "x"}):
        assert validation_split_sha256({**m, **change}) != base
    for name in ("train", "valid"):
        shas = {**m["window_sha256"], name: "0" * 64}
        assert validation_split_sha256({**m, "window_sha256": shas}) != base


# --- reads are verified and only touch the requested window -----------------


@pytest.mark.parametrize("name", WINDOWS)
def test_flipped_label_is_refused(make_source, tmp_path, name):
    _prepare(make_source, read_fixture_rows(), tmp_path)
    _flip_first_label(tmp_path / "split", name)
    with pytest.raises(DataContractError, match="does not match its manifest"):
        read_window(tmp_path / "split", name)
    for other in set(WINDOWS) - {name}:
        read_window(tmp_path / "split", other)


def test_missing_window_and_missing_manifest_are_refused(make_source, tmp_path):
    with pytest.raises(DataContractError, match="split manifest not found"):
        read_window(tmp_path / "nothing", "train")
    _prepare(make_source, read_fixture_rows(), tmp_path)
    (tmp_path / "split" / "valid.parquet").unlink()
    with pytest.raises(DataContractError, match="cannot read the valid window"):
        read_window(tmp_path / "split", "valid")


def test_old_format_is_neither_read_nor_overwritten(make_source, tmp_path):
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    old = '{"split_sha256": "%s", "train_end": "2023-01-01T00:00:00Z"}' % ("0" * 64)
    (split_dir / "manifest.json").write_text(old)
    (split_dir / "train.parquet").write_bytes(b"old window")
    with pytest.raises(DataContractError, match="old or unknown format"):
        read_window(split_dir, "train")
    with pytest.raises(DataContractError, match="old or unknown format"):
        _prepare(make_source, read_fixture_rows(), tmp_path)
    assert (split_dir / "manifest.json").read_text() == old
    assert (split_dir / "train.parquet").read_bytes() == b"old window"


def test_config_must_match_the_prepared_windows(make_source, tmp_path, split_dict):
    _prepare(make_source, read_fixture_rows(), tmp_path)
    split_dict["io"] = {"split_dir": str(tmp_path / "split")}
    assert configured_split_dir(parse_split_config(split_dict)) == tmp_path / "split"
    for section, key, value in [
        ("temporal_split", "train_end", "2022-12-01T00:00:00Z"),
        ("evaluation", "cold_start_report", "none"),
    ]:
        changed = copy.deepcopy(split_dict)
        changed[section][key] = value
        with pytest.raises(DataContractError, match="re-run"):
            configured_split_dir(parse_split_config(changed))


# --- failure paths ----------------------------------------------------------


@pytest.mark.parametrize(
    "patch",
    [
        {"train_end": "2023-04-01T00:00:00Z", "valid_end": "2023-01-01T00:00:00Z"},
        {"valid_end": "2023-07-01T00:00:00Z"},  # valid_end == test_end
        {"train_end": "2023-01-01T00:00:00"},  # no timezone
        {"train_end": "2023-01-01T00:00:00+09:00"},  # not UTC
        {"train_end": None},
        {"timezone": "Asia/Tokyo"},
        {"chronological": False},
    ],
)
def test_split_config_rejects_bad_boundaries(split_dict, patch):
    d = copy.deepcopy(split_dict)
    d["temporal_split"].update(patch)
    with pytest.raises(DataContractError):
        parse_split_config(d)


def test_empty_train_window_is_refused_before_writing(make_source, tmp_path):
    early = pd.Timestamp("2000-01-01", tz="UTC")
    with pytest.raises(DataContractError, match="train window is empty"):
        prepare_into(make_source(read_fixture_rows()), tmp_path, train_end=early)
    assert not (tmp_path / "split").exists()


def test_real_split_config_parses():
    cfg = load_split_config(Path(__file__).parents[1] / "configs" / "split.yaml")
    assert cfg.split_dir == "data/split"
