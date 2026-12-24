"""T12: request events and monitor summary (MON-T01..04)."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from reviewpulse import ReviewPulseError
from reviewpulse.keys import UserKeyer
from reviewpulse.monitoring.events import COLUMNS, EventStore, read_events
from reviewpulse.monitoring.summary import INSUFFICIENT, summarize
from reviewpulse.registry.champion import promote
from reviewpulse.release.package import package
from reviewpulse.serving.app import create_app

GOOD = {"user_id": "synthetic-u1", "top_k": 3}


@pytest.fixture
def champion(home_env):
    rid = package(home_env["pop_run"], home_env["split_dir"])
    assert promote(rid, 0, execute=True).status == "PROMOTED"
    return {**home_env, "release_id": rid}


def _events_db(home):
    return home / "state" / "events.db"


# --- MON-T01: exactly one event per request (200 / 422 / 503) -------------------------------


def test_mon_t01_one_event_per_request(champion, home_env):
    with TestClient(create_app()) as c:
        assert c.post("/v1/recommend", json=GOOD).status_code == 200
        assert c.post("/v1/recommend", json={"user_id": " ", "top_k": 3}).status_code == 422
        c.get("/health")
        c.get("/ready")  # non-recommend endpoints do not create events
    # a 503: same home, champion bundle broken
    (champion["home"] / "releases" / champion["release_id"] / "pop.json").write_text("{}")
    with TestClient(create_app()) as c:
        assert c.post("/v1/recommend", json=GOOD).status_code == 503

    events = read_events()
    assert [e["http_status"] for e in events] == [200, 422, 503]
    assert all(tuple(e) == COLUMNS and e["latency_ms"] >= 0 for e in events)
    ok, bad, down = events
    assert (ok["returned_item_count"], ok["fallback_used"]) == (2, False)
    for failed in (bad, down):  # no result, which is not the same as an empty one
        assert (failed["returned_item_count"], failed["fallback_used"]) == (None, None)
    assert bad["loaded_release_id"] == ok["loaded_release_id"] == champion["release_id"]
    assert down["loaded_release_id"] is None


def test_successful_empty_result_counts_zero_items(champion):
    with TestClient(create_app()) as c:
        rel = c.app.state.service.release
        rel.seen[rel.keyer("synthetic-u1")] = list(rel.space.items)
        assert c.post("/v1/recommend", json=GOOD).json()["empty_reason"] == "NO_CANDIDATES"
    assert read_events()[0]["returned_item_count"] == 0


def test_synthetic_demo_source_header(champion):
    with TestClient(create_app()) as c:
        c.post("/v1/recommend", json=GOOD, headers={"X-RP-Source": "synthetic_demo"})
        c.post("/v1/recommend", json=GOOD, headers={"X-RP-Source": "something-else"})
    assert [e["source"] for e in read_events()] == ["synthetic_demo", "api"]


# --- MON-T02: no raw user ids in the event store ----------------------------------------------


def test_mon_t02_no_user_identifier_is_stored(champion):
    users = ["synthetic-u1", "synthetic-u2", "never-seen-user-xyz"]
    with TestClient(create_app()) as c:
        for u in users:
            c.post("/v1/recommend", json={"user_id": u, "top_k": 3})
        c.post("/v1/recommend", json={"user_id": "synthetic-u1", "top_k": 99})  # 422
    data = _events_db(champion["home"]).read_bytes()
    keyer = UserKeyer.from_env()
    for u in users:
        assert u.encode() not in data
        assert keyer(u).encode() not in data


# --- MON-T03: event release id equals /ready ----------------------------------------------------


def test_mon_t03_event_release_matches_ready(champion):
    with TestClient(create_app()) as c:
        ready = c.get("/ready").json()["loaded_release_id"]
        c.post("/v1/recommend", json=GOOD)
    assert ready == champion["release_id"]
    assert read_events()[0]["loaded_release_id"] == ready


# --- MON-T04: event write failure does not break recommendations --------------------------------


def test_mon_t04_event_failure_does_not_affect_response(champion, tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    store = EventStore(blocker / "events.db")  # parent is a file: every write fails
    with TestClient(create_app(events=store)) as c:
        r1 = c.post("/v1/recommend", json=GOOD)
        r2 = c.post("/v1/recommend", json={"user_id": " ", "top_k": 3})
    assert r1.status_code == 200 and r1.json()["items"]
    assert r2.status_code == 422


def test_write_reports_failure_without_raising(tmp_path, monkeypatch):
    store = EventStore(tmp_path / "events.db")
    assert store.write(_ev()) is True

    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(sqlite3, "connect", locked)
    assert store.write(_ev()) is False


def test_old_event_table_is_readable_but_never_written(home_env):
    """Seven of the old columns carry over; old files are not changed by new requests."""
    path = _events_db(home_env["home"])
    path.parent.mkdir(parents=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE events (event_id TEXT PRIMARY KEY, request_id TEXT NOT NULL,"
        " time_utc TEXT NOT NULL, loaded_release_id TEXT, source TEXT NOT NULL, top_k INTEGER,"
        " returned_item_count INTEGER, fallback_used INTEGER, latency_ms REAL NOT NULL,"
        " http_status INTEGER NOT NULL)"
    )
    conn.execute(
        "INSERT INTO events VALUES"
        " ('e', 'r', '2026-11-23T00:00:00.000Z', 'rel-old', 'api', 3, 2, 1, 5.0, 200)"
    )
    conn.commit()
    conn.close()
    before = path.read_bytes()
    assert EventStore(path).write(_ev()) is False
    assert path.read_bytes() == before
    (event,) = read_events()
    assert (event["loaded_release_id"], event["fallback_used"]) == ("rel-old", True)


def test_since_is_an_inclusive_utc_bound(home_env, monkeypatch):
    import reviewpulse.monitoring.events as events_mod

    store = EventStore(_events_db(home_env["home"]))
    for ms in ("50.999", "51.000", "51.123"):
        stamp = f"2026-11-23T07:28:{ms}Z"
        monkeypatch.setattr(events_mod, "_format_time", lambda t, stamp=stamp: stamp)
        store.write(_ev())
    monkeypatch.undo()
    monkeypatch.setenv("RP_HOME", str(home_env["home"]))
    assert len(read_events()) == 3
    assert len(read_events(since="2026-11-23T07:28:51Z")) == 2
    assert len(read_events(since="2026-11-23T16:28:51.123+09:00")) == 1
    assert len(read_events(since="2026-11-23")) == 3
    with pytest.raises(ReviewPulseError, match="invalid ISO time"):
        read_events(since="yesterday")


# --- summary --------------------------------------------------------------------------------------


def _ev(release="rel-a", source="api", status=200, latency=10.0, fallback=False, returned=3):
    return {
        "loaded_release_id": release,
        "source": source,
        "http_status": status,
        "latency_ms": latency,
        "fallback_used": fallback if status == 200 else None,
        "returned_item_count": returned if status == 200 else None,
    }


def test_summary_groups_rates_and_percentiles():
    events = [
        _ev(latency=float(i), fallback=i % 4 == 0, returned=0 if i == 7 else 3)
        for i in range(1, 21)
    ]
    events += [_ev(status=422, latency=1.0), _ev(status=503, latency=1.0)]
    events += [_ev(source="synthetic_demo") for _ in range(3)]
    out = summarize(events, min_events=20)
    assert set(out) == {"total_events", "groups"}
    api, demo = out["groups"]
    assert (api["source"], demo["source"]) == ("api", "synthetic_demo")
    assert api["requests"] == 22 and api["http_4xx"] == 1 and api["http_5xx"] == 1
    assert api["status"] == "OK"
    assert api["fallback_rate"] == pytest.approx(5 / 20)  # i = 4, 8, 12, 16, 20
    assert api["empty_rate"] == pytest.approx(1 / 20)
    import numpy as np

    lat = [float(i) for i in range(1, 21)] + [1.0, 1.0]
    assert api["latency_p95_ms"] == pytest.approx(float(np.percentile(lat, 95)))
    assert demo["status"] == INSUFFICIENT and demo["latency_p95_ms"] is None
    assert demo["requests"] == 3  # counts are still shown


def test_summary_separates_releases():
    out = summarize([_ev(release="rel-a")] * 2 + [_ev(release=None, status=503)], min_events=1)
    assert [(g["loaded_release_id"], g["requests"]) for g in out["groups"]] == [
        (None, 1),
        ("rel-a", 2),
    ]


def test_t10_sample_group():
    events = [
        _ev(latency=18, fallback=False, returned=1),
        _ev(status=422, latency=4),
        _ev(latency=30, fallback=True, returned=0),
    ]
    (g,) = summarize(events, min_events=3)["groups"]
    assert g["status"] == "OK"
    assert g["latency_p50_ms"] == pytest.approx(18)
    assert g["latency_p95_ms"] == pytest.approx(28.8)
    assert g["fallback_rate"] == g["empty_rate"] == pytest.approx(0.5)
    (g,) = summarize(events)["groups"]  # default minimum is 20
    assert g == {
        "loaded_release_id": "rel-a",
        "source": "api",
        "status": INSUFFICIENT,
        "requests": 3,
        "http_2xx": 2,
        "http_4xx": 1,
        "http_5xx": 0,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "fallback_rate": None,
        "empty_rate": None,
    }


def test_no_successful_request_keeps_latency_but_has_no_rates():
    (g,) = summarize([_ev(status=503, latency=2.0)] * 3, min_events=3)["groups"]
    assert (g["status"], g["latency_p50_ms"]) == ("OK", 2.0)
    assert g["fallback_rate"] is None and g["empty_rate"] is None


def test_summary_empty():
    out = summarize([], min_events=20)
    assert out == {"total_events": 0, "groups": []}


def test_cli_monitor_summary(champion, capsys):
    from reviewpulse import cli

    with TestClient(create_app()) as c:
        for _ in range(3):
            c.post("/v1/recommend", json=GOOD)
    assert cli.main(["monitor", "summary", "--min-events", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    (group,) = out["groups"]
    assert group["requests"] == 3 and group["status"] == "OK"
    assert cli.main(["monitor", "summary", "--since", "2999-01-01T00:00:00Z"]) == 0
    assert json.loads(capsys.readouterr().out)["total_events"] == 0
