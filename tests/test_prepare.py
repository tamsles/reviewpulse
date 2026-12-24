"""Raw contract, deduplication and labels (DATA-T01..04)."""

import json
import random

import pandas as pd
import pytest

from conftest import make_home, prepare_into, read_fixture_rows, write_jsonl
from reviewpulse import cli
from reviewpulse.data.contracts import DataContractError, parse_source_config
from reviewpulse.data.prepare import normalize, read_raw_records

# --- happy path -------------------------------------------------------------


def _normalize(make_source, rows, name="raw.jsonl", **overrides) -> pd.DataFrame:
    source = make_source(rows, name=name, **overrides)
    return normalize(read_raw_records(source.raw_path, source), source)


def test_normalize_fixture(make_source):
    df = _normalize(make_source, read_fixture_rows())
    assert len(df) == 13
    assert str(df["event_time_utc"].dt.tz) == "UTC"
    assert df["is_positive"].tolist() == (df["rating"] >= 4.0).tolist()
    assert not df["is_positive"].all()  # low ratings are kept


def test_strips_ids_and_keeps_repeat_reviews(make_source):
    rows = read_fixture_rows()
    rows[0]["user_id"] = "  synthetic-u1  "
    df = _normalize(make_source, rows)
    assert "  synthetic-u1  " not in set(df.user_id)
    # u1 reviewed item a twice at different times: both rows are kept
    assert ((df.user_id == "synthetic-u1") & (df.item_id == "synthetic-item-a")).sum() == 2


def test_blank_lines_are_skipped_and_gzip_is_read(make_source, tmp_path):
    import gzip

    source = make_source(read_fixture_rows())
    text = (tmp_path / "raw.jsonl").read_text()
    with gzip.open(tmp_path / "raw.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write("\n" + text.replace("\n", "\n\n"))
    assert len(list(read_raw_records(tmp_path / "raw.jsonl.gz", source))) == 13


@pytest.mark.parametrize("line", ["{not json", "[1, 2]"])
def test_broken_line_is_refused(make_source, tmp_path, line):
    source = make_source(read_fixture_rows())
    path = tmp_path / "raw.jsonl"
    path.write_text(path.read_text() + line + "\n")
    with pytest.raises(DataContractError, match="line 14"):
        prepare_into(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_no_records_is_refused(make_source):
    with pytest.raises(DataContractError, match="no records"):
        _normalize(make_source, [])


# --- DATA-T01: duplicates ---------------------------------------------------


def test_data_t01_exact_duplicates_removed_deterministically(make_source):
    rows = read_fixture_rows()
    rows = rows + [dict(rows[3], text="different text, same key"), dict(rows[3])]
    df1 = _normalize(make_source, rows, name="a.jsonl")
    df2 = _normalize(make_source, list(reversed(rows)), name="b.jsonl")
    assert len(df1) == 13
    pd.testing.assert_frame_equal(df1, df2)


def test_data_t01_same_key_different_rating_is_not_duplicate(make_source):
    rows = read_fixture_rows()
    rows.append(dict(rows[0], rating=4.0))
    assert len(_normalize(make_source, rows)) == 14


# --- DATA-T02: invalid rating / time rejected ------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("rating", 6.0),
        ("rating", 0.5),
        ("rating", float("nan")),
        ("rating", "5"),
        ("rating", None),
        ("timestamp", "yesterday"),
        ("timestamp", None),
        ("timestamp", 1.5),
        ("timestamp", 10**30),
        ("user_id", "   "),
        ("parent_asin", ""),
    ],
)
def test_data_t02_invalid_record_rejected_and_no_output(make_source, tmp_path, field, value):
    rows = read_fixture_rows()
    rows[5][field] = value
    with pytest.raises(DataContractError):
        prepare_into(make_source(rows), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_data_t02_missing_required_column_rejected(make_source, tmp_path):
    rows = read_fixture_rows()
    del rows[2]["rating"]
    with pytest.raises(DataContractError, match="missing field"):
        prepare_into(make_source(rows), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_data_t02_wrong_unit_detected_by_range_check(make_source, tmp_path):
    # ms data declared as seconds -> far-future dates -> rejected
    with pytest.raises(DataContractError):
        prepare_into(make_source(read_fixture_rows(), timestamp_unit="s"), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_data_t02_cli_returns_nonzero_on_bad_data(tmp_path, monkeypatch):
    home = make_home(tmp_path / "home")
    rows = read_fixture_rows()
    rows[0]["rating"] = 9
    write_jsonl(home / "raw.jsonl", rows)
    monkeypatch.setenv("RP_HOME", str(home))
    assert cli.main(["data", "prepare"]) == 1
    assert not (home / "data").exists()


# --- DATA-T03: timestamp unit must be declared ------------------------------


@pytest.mark.parametrize("unit", [None, "missing", "us", "auto"])
def test_data_t03_timestamp_unit_required(source_dict, unit):
    if unit == "missing":
        del source_dict["source"]["timestamp_unit"]
    else:
        source_dict["source"]["timestamp_unit"] = unit
    with pytest.raises(DataContractError, match="timestamp_unit"):
        parse_source_config(source_dict)


# --- DATA-T04: reproducible, row-order independent windows -----------------


def test_data_t04_windows_reproducible_and_order_independent(make_source, tmp_path):
    rows = read_fixture_rows()
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    assert shuffled != rows
    m1 = prepare_into(make_source(rows, name="a.jsonl"), tmp_path / "o1")
    m2 = prepare_into(make_source(rows, name="b.jsonl"), tmp_path / "o2")
    m3 = prepare_into(make_source(shuffled, name="c.jsonl"), tmp_path / "o3")
    assert m1 == m2 == m3


def test_data_t04_window_hash_changes_when_a_label_changes(make_source, tmp_path):
    rows = read_fixture_rows()
    m1 = prepare_into(make_source(rows, name="a.jsonl"), tmp_path / "o1")
    rows[0]["rating"] = 3.0  # 5.0 -> 3.0: positive -> not positive, in the train window
    m2 = prepare_into(make_source(rows, name="b.jsonl"), tmp_path / "o2")
    assert m1["window_sha256"]["train"] != m2["window_sha256"]["train"]
    assert json.dumps(m1["window_sha256"]["test"]) == json.dumps(m2["window_sha256"]["test"])
