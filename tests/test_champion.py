"""T10: champion CAS promotion and rollback (PROM-T01..05, task T8)."""

import json
import sqlite3
import threading

import pytest
import yaml

import reviewpulse.registry.champion as champ_mod
from conftest import train_run
from reviewpulse.registry.champion import VersionConflict, _cas, promote, rollback
from reviewpulse.registry.gate import QualityConfigError
from reviewpulse.registry.state import (
    Champion,
    RegistryError,
    create_registry,
    history,
    read_champion,
    registry_path,
)
from reviewpulse.release.package import package

NEVER = "rel-0000000000ff"


@pytest.fixture
def rels(home_env):
    """Two distinct passing Pop releases (A, B) and a BPR release that fails the gate."""
    runs = {
        "A": home_env["pop_run"],
        "B": train_run(home_env["home"], "Pop"),
        "BPR": home_env["bpr_run"],
    }
    ids = {name: package(run, home_env["split_dir"]) for name, run in runs.items()}
    assert len(set(ids.values())) == 3
    return {**home_env, **ids}


def _rows():
    with sqlite3.connect(registry_path()) as conn:
        return conn.execute("SELECT * FROM release_history ORDER BY version_counter").fetchall()


# --- PROM-T01: only successful switches are written ---------------------------------------


def test_prom_t01_dry_run_creates_nothing(rels):
    assert promote(rels["A"], 0).status == "DRY_RUN"
    assert rollback(rels["A"], 0).status == "REJECTED"
    assert promote(rels["BPR"], 0, execute=True).status == "REJECTED"
    assert promote(rels["A"], 5, execute=True).status == "CONFLICT"
    assert not registry_path().parent.exists()
    assert read_champion() == Champion(None, 0) and history(5) == []


def test_dry_run_rejection_and_conflict_add_no_rows(rels):
    assert promote(rels["A"], 0, execute=True).status == "PROMOTED"
    before = registry_path().read_bytes()
    assert promote(rels["B"], 1).status == "DRY_RUN"
    rejected = promote(rels["BPR"], 1, execute=True)
    assert rejected.status == "REJECTED"
    assert rejected.reason.startswith("NOT_BETTER_THAN_POP")
    conflict = promote(rels["B"], 0, execute=True)
    assert (conflict.status, conflict.version_counter) == ("CONFLICT", 1)
    assert rollback(rels["A"], 1).status == "DRY_RUN"
    assert registry_path().read_bytes() == before


# --- PROM-T02: first promotion -------------------------------------------------------------


def test_prom_t02_first_promotion(rels):
    r = promote(rels["A"], 0, execute=True)
    assert (r.status, r.version_counter, r.reason) == ("PROMOTED", 1, None)
    assert read_champion() == Champion(rels["A"], 1)
    assert history(5) == [{"version_counter": 1, "release_id": rels["A"]}]


def test_missing_threshold_refuses_promotion(rels):
    path = rels["home"] / "configs" / "quality.yaml"
    q = yaml.safe_load(path.read_text())
    q["quality"]["recommendation"]["min_improvement"] = None
    path.write_text(yaml.safe_dump(q))
    with pytest.raises(QualityConfigError, match="min_improvement"):
        promote(rels["A"], 0, execute=True)
    assert read_champion().version_counter == 0


# --- PROM-T03: two concurrent promotions with the same expected version --------------------


def _race(*jobs):
    results, errors = [], []

    def run(job):
        try:
            results.append(job())
        except Exception as exc:  # surface thread errors in the main thread
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(job,)) for job in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, errors
    return results


def test_prom_t03_concurrent_first_promotions_only_one_wins(rels, monkeypatch):
    barrier = threading.Barrier(2, timeout=60)
    real_gate = champ_mod.gate

    def gate_then_wait(release_id):
        decision = real_gate(release_id)
        barrier.wait()  # both have passed the gate; the registry does not exist yet
        return decision

    monkeypatch.setattr(champ_mod, "gate", gate_then_wait)
    results = _race(*(lambda n=n: promote(rels[n], 0, execute=True) for n in ("A", "B")))
    assert sorted((r.status, r.version_counter) for r in results) == [
        ("CONFLICT", 1),
        ("PROMOTED", 1),
    ]
    assert len(_rows()) == 1


def test_cas_reports_its_own_version_not_a_later_one(home_env, monkeypatch):
    """The old code re-read the version after COMMIT and could see the next switch."""
    real_connect = sqlite3.connect
    triggered = []

    class Spy(sqlite3.Connection):
        def execute(self, sql, *args):
            cursor = super().execute(sql, *args)
            if sql == "COMMIT" and not triggered:
                triggered.append(True)
                # another process switches right after our commit
                other = real_connect(registry_path())
                other.execute("INSERT INTO release_history VALUES (2, 'rel-later')")
                other.commit()
                other.close()
            return cursor

    create_registry()
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: real_connect(*a, factory=Spy, **kw))
    assert _cas("rel-first", 0) == 1
    assert read_champion() == Champion("rel-later", 2)


def test_cas_conflict_reports_the_version_seen_in_the_transaction(home_env):
    assert _cas("rel-1", 0) == 1
    with pytest.raises(VersionConflict) as exc:
        _cas("rel-2", 0)
    assert exc.value.actual == 1
    assert _rows() == [(1, "rel-1")]


# --- PROM-T04: A -> B -> A, then a stale version must conflict ---------------------------------


def test_prom_t04_aba_stale_version_conflicts(rels):
    assert promote(rels["A"], 0, execute=True).version_counter == 1
    assert promote(rels["B"], 1, execute=True).version_counter == 2
    assert rollback(rels["A"], 2).status == "DRY_RUN"
    assert read_champion().release_id == rels["B"]
    r = rollback(rels["A"], 2, execute=True)
    assert (r.status, r.version_counter) == ("ROLLED_BACK", 3)
    # someone still holding version 1 ("champion is A") must not be able to write
    stale = promote(rels["B"], 1, execute=True)
    assert (stale.status, stale.version_counter) == ("CONFLICT", 3)
    assert _rows() == [(1, rels["A"]), (2, rels["B"]), (3, rels["A"])]


def test_stale_gate_champion_conflicts(rels, monkeypatch):
    """If the champion moves between the gate and the write, the write must fail."""
    promote(rels["A"], 0, execute=True)
    real_gate = champ_mod.gate

    def gate_then_someone_else_promotes(release_id):
        decision = real_gate(release_id)  # compared against champion v1
        _cas(rels["A"], 1)  # now v2
        return decision

    monkeypatch.setattr(champ_mod, "gate", gate_then_someone_else_promotes)
    # the caller's version matches the registry, but not what the gate compared with
    assert promote(rels["B"], 2, execute=True).status == "CONFLICT"
    assert read_champion() == Champion(rels["A"], 2)


# --- PROM-T05: rollback eligibility -------------------------------------------------------------


def test_prom_t05_rollback_rejections(rels):
    promote(rels["A"], 0, execute=True)
    r = rollback(rels["B"], 1, execute=True)
    assert r.status == "REJECTED" and r.reason.startswith("NEVER_PROMOTED")
    promote(rels["B"], 1, execute=True)
    assert rollback(rels["A"], 1, execute=True).status == "CONFLICT"
    (rels["home"] / "releases" / rels["A"] / "pop.json").write_text("{}")
    r = rollback(rels["A"], 2, execute=True)
    assert r.status == "REJECTED" and r.reason.startswith("BUNDLE_INVALID")
    assert read_champion() == Champion(rels["B"], 2)


# --- T8: a broken registry is never "no champion yet" -----------------------------------------

OLD_SCHEMA = "CREATE TABLE champion (id INTEGER PRIMARY KEY, release_id TEXT)"


@pytest.mark.parametrize(
    "schema",
    [OLD_SCHEMA, "CREATE TABLE release_history (version_counter INTEGER PRIMARY KEY)", None, b"x"],
    ids=["old-champion-table", "missing-column", "zero-bytes", "not-a-database"],
)
def test_unusable_registry_is_an_error_and_is_left_alone(home_env, schema):
    path = registry_path()
    path.parent.mkdir(parents=True)
    if isinstance(schema, str):
        conn = sqlite3.connect(path)
        conn.execute(schema)
        conn.close()
    else:
        path.write_bytes((schema or b"") * 4096)
    before = path.read_bytes()
    rid = package(home_env["pop_run"], home_env["split_dir"])
    for call in (
        read_champion,
        lambda: history(5),
        lambda: promote(rid, 0, execute=True),
        lambda: rollback(NEVER, 0),
        lambda: _cas(rid, 0),
    ):
        with pytest.raises(RegistryError):
            call()
    assert path.read_bytes() == before


def test_empty_valid_table_allows_the_first_release(home_env):
    create_registry()
    assert read_champion() == Champion(None, 0)
    rid = package(home_env["pop_run"], home_env["split_dir"])
    assert promote(rid, 0, execute=True).status == "PROMOTED"
    create_registry()  # never resets an existing registry
    assert read_champion() == Champion(rid, 1)
    assert [p.name for p in registry_path().parent.iterdir()] == ["registry.db"]


def test_database_error_is_not_reported_as_a_conflict(home_env, monkeypatch):
    _cas("rel-1", 0)
    monkeypatch.setattr(champ_mod, "create_registry", lambda: registry_path().unlink())
    with pytest.raises(RegistryError):
        _cas("rel-2", 1)


# --- CLI -----------------------------------------------------------------------------------------


def test_cli_promote_rollback_show(rels, capsys):
    from reviewpulse import cli

    def run(*argv):
        code = cli.main(list(argv))
        return code, json.loads(capsys.readouterr().out)

    a = ("--release-id", rels["A"], "--expected-version")
    assert run("promote", *a, "0") == (
        0,
        {"status": "DRY_RUN", "version_counter": 0, "reason": None},
    )
    assert run("promote", *a, "0", "--execute")[0] == 0
    assert run("promote", *a, "0", "--execute")[0] == 4  # same expected version again
    assert run("promote", "--release-id", rels["BPR"], "--expected-version", "1")[0] == 3
    assert run("rollback", "--release-id", rels["B"], "--expected-version", "1")[0] == 3
    champion = {"release_id": rels["A"], "version_counter": 1}
    assert run("champion", "show", "--history", "5") == (
        0,
        {"champion": champion, "history": [champion]},
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["promote", "--release-id", rels["A"]])
    assert exc.value.code == 2
