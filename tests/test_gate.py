"""T09: quality gate (GATE-T01..04, task T7)."""

import inspect
import json
from types import SimpleNamespace

import pytest
import yaml

import reviewpulse.registry.gate as gate_mod
from reviewpulse import tracking
from reviewpulse.registry.champion import _cas
from reviewpulse.registry.gate import QualityConfigError, gate, load_quality
from reviewpulse.registry.state import Champion, registry_path
from reviewpulse.release.manifest import ReleaseIdError
from reviewpulse.release.package import package

CAND, CHAMP = "rel-00000000000a", "rel-00000000000b"


def _quality(home, **overrides):
    path = home / "configs" / "quality.yaml"
    q = yaml.safe_load(path.read_text())
    q["quality"]["recommendation"].update(overrides)
    path.write_text(yaml.safe_dump(q))


@pytest.fixture
def releases(home_env):
    ids = {k: package(home_env[f"{k}_run"], home_env["split_dir"]) for k in ("pop", "bpr")}
    return {**home_env, **ids}


# --- C-05: the gate has no score inputs ---------------------------------------------


def test_c05_gate_accepts_only_release_id():
    assert list(inspect.signature(gate).parameters) == ["release_id"]


# --- real bundles ---------------------------------------------------------------------


def test_gate_t03_pop_passes_and_gate_writes_nothing(releases):
    d = gate(releases["pop"])
    assert (d.status, d.reason, d.champion_version) == ("PASSED", None, 0)
    assert not (releases["home"] / "state").exists()


def test_gate_t03_bpr_not_better_than_pop(releases):
    d = gate(releases["bpr"])
    assert d.status == "REJECTED"
    assert d.reason.startswith("NOT_BETTER_THAN_POP: ")


def test_bpr_baseline_needs_no_pop_release(home_env):
    d = gate(package(home_env["bpr_run"], home_env["split_dir"]))
    assert d.reason.startswith("NOT_BETTER_THAN_POP: ")  # compared with its bound Pop score


def test_gate_t01_below_min_rejected_registry_unchanged(releases):
    _cas(releases["pop"], 0)
    before = registry_path().read_bytes()
    _quality(releases["home"], min_abs_ndcg=1.01)  # golden Pop ndcg is exactly 1.0
    assert gate(releases["pop"]).reason.startswith("BELOW_MIN: ")
    assert registry_path().read_bytes() == before


def test_gate_t04_dirty_build_rejected(home_env, monkeypatch):
    dirty = {"git_commit": "x", "git_dirty": "true"}
    monkeypatch.setattr(tracking, "git_info", lambda cwd=None: dirty)
    rid = package(home_env["pop_run"], home_env["split_dir"], allow_dirty=True)
    assert gate(rid).reason.startswith("DIRTY_BUILD: ")


def test_gate_bundle_invalid(releases):
    (releases["home"] / "releases" / releases["pop"] / "seen_items.json").write_text("{}")
    assert gate(releases["pop"]).reason.startswith("BUNDLE_INVALID: HASH_MISMATCH")


def test_gate_broken_champion_is_not_skipped(releases):
    _cas(releases["bpr"], 0)
    (releases["home"] / "releases" / releases["bpr"] / "model.pt").unlink()
    assert "current champion cannot load" in gate(releases["pop"]).reason


def test_gate_rejects_malformed_release_id(releases):
    with pytest.raises(ReleaseIdError):
        gate("../../etc")


def test_gate_same_release_vs_itself_is_not_a_regression(releases):
    _cas(releases["pop"], 0)
    d = gate(releases["pop"])
    assert (d.status, d.champion_version) == ("PASSED", 1)


# --- T7: controlled validation results, real thresholds ---------------------------------


@pytest.fixture
def decide(home_env, monkeypatch):
    """Gate a candidate described by its validation block against an optional champion."""
    digests = {"split_sha256": "s", "protocol_sha256": "p", "ground_truth_sha256": "g"}

    def _decide(candidate: dict, champion: dict | None = None, kind="BPR"):
        validations = {CAND: {"pop_ndcg_at_10": 0.020, **digests, **candidate}}
        if champion is not None:
            validations[CHAMP] = {**digests, **champion}
        monkeypatch.setattr(
            gate_mod,
            "load_release",
            lambda rid: SimpleNamespace(
                manifest={
                    "model_kind": kind,
                    "build": {"git_dirty": False},
                    "validation": validations[rid],
                }
            ),
        )
        state = Champion(CHAMP, 7) if champion else Champion(None, 0)
        monkeypatch.setattr(gate_mod, "read_champion", lambda: state)
        return gate(CAND)

    return _decide


def test_t7_margin_over_pop_is_strict(decide):
    champion = {"ndcg_at_10": 0.021}
    assert decide({"ndcg_at_10": 0.023}, champion).status == "PASSED"
    at_margin = 0.020 + load_quality()["min_improvement"]
    assert decide({"ndcg_at_10": at_margin}, champion).reason.startswith("NOT_BETTER_THAN_POP")
    # Pop is only exempt from beating itself
    assert decide({"ndcg_at_10": 0.021}, champion, kind="Pop").status == "PASSED"
    assert decide({"ndcg_at_10": 0.0209}, champion, kind="Pop").reason.startswith("REGRESSION")
    assert decide({"ndcg_at_10": 0.0039}, kind="Pop").reason.startswith("BELOW_MIN")
    assert decide({"ndcg_at_10": 0.004}, kind="Pop").status == "PASSED"


@pytest.mark.parametrize("key", ["split_sha256", "protocol_sha256", "ground_truth_sha256"])
def test_t7_every_digest_must_match_the_champion(decide, key):
    d = decide({"ndcg_at_10": 0.9, key: "other"}, {"ndcg_at_10": 0.021})
    assert d.reason == f"SPLIT_MISMATCH: {key} differs from the champion"
    assert d.champion_version == 7


def test_gate_t02_changed_protocol_is_not_comparable(releases):
    from conftest import train_run
    from reviewpulse import cli

    _cas(releases["pop"], 0)
    path = releases["home"] / "configs" / "split.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["evaluation"]["cold_start_report"] = "none"
    path.write_text(yaml.safe_dump(cfg))
    assert cli.main(["train", "--model", "Pop"]) == 1  # windows carry the old protocol
    assert cli.main(["data", "prepare"]) == 0
    other = package(train_run(releases["home"], "Pop"), releases["split_dir"])
    assert gate(other).reason.startswith("SPLIT_MISMATCH: protocol_sha256")


# --- thresholds ----------------------------------------------------------------------------


def test_real_thresholds(home_env):
    assert load_quality() == {
        "min_abs_ndcg": 0.004,
        "min_improvement": 0.0025,
        "max_regression": 0.0,  # zero is a real threshold, not a missing one
    }


@pytest.mark.parametrize("name", ["min_abs_ndcg", "min_improvement", "max_regression"])
@pytest.mark.parametrize("value", [None, -0.1, "high", True, float("nan"), float("inf")])
def test_missing_or_illegal_threshold_raises(home_env, name, value):
    _quality(home_env["home"], **{name: value})
    with pytest.raises(QualityConfigError, match=name):
        load_quality()


@pytest.mark.parametrize(
    "overrides", [{"primary_metric": "rec/val/recall_at_10"}, {"reject_dirty_build": False}]
)
def test_unsupported_quality_policy_raises(home_env, overrides):
    _quality(home_env["home"], **overrides)
    with pytest.raises(QualityConfigError):
        load_quality()


def test_cli_gate_exit_codes(releases, capsys):
    from reviewpulse import cli

    assert cli.main(["gate", "--release-id", releases["pop"]]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"status": "PASSED", "reason": None, "champion_version": 0}
    assert cli.main(["gate", "--release-id", releases["bpr"]]) == 3
    assert cli.main(["gate", "--release-id", "nope"]) == 1
