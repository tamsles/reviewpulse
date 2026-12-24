"""T08: release packaging and verified loading (REL-T01..05, task T6)."""

import json
import math
import shutil
import subprocess
import sys

import numpy as np
import pytest

import reviewpulse.release.package as pkg_mod
from conftest import OTHER_KEY, short
from reviewpulse import ReviewPulseError, tracking
from reviewpulse.io_utils import sha256_file
from reviewpulse.models.bpr import BPRError, BPRModel
from reviewpulse.models.pop import PopModel
from reviewpulse.ranking import ItemSpace
from reviewpulse.release.loader import BundleInvalid, LoadedRelease, _smoke, load_release
from reviewpulse.release.manifest import (
    ManifestError,
    compute_release_id,
    validate_manifest,
)
from reviewpulse.release.package import PackageError, package


def _pkg(env, which="pop_run", **kw):
    return package(env[which], env["split_dir"], **kw)


def _dir(env, release_id):
    return env["home"] / "releases" / release_id


def _manifest(env, release_id):
    return json.loads((_dir(env, release_id) / "manifest.json").read_text())


def _recommend(release, user_id, k=10):
    return release.recommend_key(release.keyer(user_id), k)


def _forge(env, release_id, change):
    """Change a bundle, then make every hash and the release id consistent again."""
    d = _dir(env, release_id)
    manifest = _manifest(env, release_id)
    change(d, manifest)
    manifest["files"] = {name: sha256_file(d / name) for name in manifest["files"]}
    (d / "manifest.json").write_text(json.dumps(manifest))
    new_id = compute_release_id(manifest)
    d.rename(d.parent / new_id)
    return new_id


def _reason(release_id):
    with pytest.raises(BundleInvalid) as exc:
        load_release(release_id)
    return exc.value.reason


# --- happy path -----------------------------------------------------------------


@pytest.mark.parametrize(
    "which,kind,files",
    [
        ("pop_run", "Pop", {"manifest.json", "pop.json", "seen_items.json"}),
        ("bpr_run", "BPR", {"manifest.json", "pop.json", "seen_items.json", "model.pt"}),
    ],
)
def test_package_and_load_without_mlflow_or_windows(home_env, which, kind, files):
    rid = _pkg(home_env, which)
    assert {f.name for f in _dir(home_env, rid).iterdir()} == files
    m = _manifest(home_env, rid)
    assert set(m) == {
        "schema_version",
        "run_id",
        "model_kind",
        "build",
        "key_id",
        "validation",
        "files",
    }
    assert m["model_kind"] == kind and m["run_id"] == home_env[which]
    assert m["build"] == {"git_commit": "abc123", "git_dirty": False}
    assert ("pop_ndcg_at_10" in m["validation"]) == (kind == "BPR")

    shutil.rmtree(home_env["split_dir"])
    shutil.rmtree(home_env["home"] / "mlruns")
    rel = load_release(rid)
    # golden: u1 has seen a, b -> recommended c, d
    assert set(short(_recommend(rel, "synthetic-u1").item_ids)) == {"c", "d"}
    assert _recommend(rel, "never-seen-user").fallback is True
    assert _recommend(rel, "synthetic-u1").fallback is False


def test_release_keeps_the_validation_result_of_the_run(home_env, tmp_path):
    validation = _manifest(home_env, _pkg(home_env, "bpr_run"))["validation"]
    params, metrics, _ = tracking.fetch_run(home_env["bpr_run"], str(tmp_path))
    for name in ("ndcg_at_10", "recall_at_10", "coverage_at_10", "pop_ndcg_at_10"):
        assert validation[name] == metrics[f"rec/val/{name}"]
    for name in ("split_sha256", "protocol_sha256", "ground_truth_sha256"):
        assert validation[name] == params[name]


def test_packaging_reads_the_train_window_only(home_env):
    for name in ("valid", "test"):
        (home_env["split_dir"] / f"{name}.parquet").unlink()
    load_release(_pkg(home_env, "bpr_run"))


def test_package_is_idempotent_but_does_not_reuse_a_damaged_bundle(home_env):
    rid = _pkg(home_env)
    assert _pkg(home_env) == rid
    assert [p.name for p in (home_env["home"] / "releases").iterdir()] == [rid]
    (_dir(home_env, rid) / "pop.json").write_text("{}")
    with pytest.raises(BundleInvalid):
        _pkg(home_env)
    assert (_dir(home_env, rid) / "pop.json").read_text() == "{}"  # left as found
    assert [p.name for p in (home_env["home"] / "releases").iterdir()] == [rid]


def test_seen_items_include_low_ratings_and_stop_at_train_end(home_env):
    rel = load_release(_pkg(home_env))
    seen = {k: short(v) for k, v in rel.seen.items()}
    assert seen[rel.keyer("synthetic-u2")] == ["a", "c"]  # c was a 2-star review
    assert seen[rel.keyer("synthetic-u1")] == ["a", "b"]  # valid-window c not included
    assert rel.keyer("synthetic-u4") not in seen  # u4 only appears in test
    assert short(rel.space.items) == ["a", "b", "c", "d"]
    assert list(rel.fallback.scores.values()) == [2, 1, 1, 0]


# --- REL-T01: two fresh processes give identical results ------------------------

SCRIPT = """
import json, sys
from reviewpulse.release.loader import load_release
rel = load_release(sys.argv[1])
out = {}
for u in json.loads(sys.argv[2]):
    r = rel.recommend_key(rel.keyer(u), 10)
    out[u] = [r.item_ids, r.scores, r.fallback]
print(json.dumps(out))
"""


def test_rel_t01_two_processes_same_recommendations(home_env):
    users = json.dumps(["synthetic-u1", "synthetic-u2", "synthetic-u3", "nobody"])
    argv = [sys.executable, "-c", SCRIPT, _pkg(home_env, "bpr_run"), users]
    outs = [
        subprocess.run(argv, capture_output=True, text=True, check=True).stdout for _ in range(2)
    ]
    assert outs[0] == outs[1]
    assert json.loads(outs[0])["nobody"][2] is True


# --- REL-T02 / T6: the Q row order is proven before the mapping is dropped --------


def _patch_artifacts(monkeypatch, change):
    real = tracking.fetch_run

    def fetch(run_id, dst):
        params, metrics, artifacts = real(run_id, dst)
        change(params, metrics, artifacts)
        return params, metrics, artifacts

    monkeypatch.setattr(tracking, "fetch_run", fetch)


def test_rel_t02_swapped_training_rows_are_refused_before_publishing(home_env, monkeypatch):
    def swap(params, metrics, artifacts):
        path = artifacts / "item_mapping.json"
        mapping = json.loads(path.read_text())
        a, b = sorted(mapping)[:2]
        mapping[a], mapping[b] = mapping[b], mapping[a]
        assert sorted(mapping.values()) == list(range(len(mapping)))  # still contiguous
        path.write_text(json.dumps(mapping))

    _patch_artifacts(monkeypatch, swap)
    with pytest.raises(BPRError, match="row order"):
        _pkg(home_env, "bpr_run")
    assert list((home_env["home"] / "releases").iterdir()) == []


def test_missing_mapping_or_metrics_are_refused(home_env, monkeypatch):
    with monkeypatch.context() as m:
        _patch_artifacts(m, lambda p, me, a: (a / "item_mapping.json").unlink())
        with pytest.raises(BPRError, match="item mapping"):
            _pkg(home_env, "bpr_run")
    with monkeypatch.context() as m:
        _patch_artifacts(m, lambda p, me, a: me.pop("rec/val/pop_ndcg_at_10"))
        with pytest.raises(PackageError, match="pop_ndcg_at_10 is missing"):
            _pkg(home_env, "bpr_run")
    with monkeypatch.context() as m:
        _patch_artifacts(m, lambda p, me, a: me.update({"rec/val/ndcg_at_10": 1.5}))
        with pytest.raises(ManifestError):
            _pkg(home_env)
    with monkeypatch.context() as m:
        _patch_artifacts(m, lambda p, me, a: PopModel({"other": 1}).save(a))
        with pytest.raises(PackageError, match="Pop scores"):
            _pkg(home_env)
    assert list((home_env["home"] / "releases").iterdir()) == []


@pytest.mark.parametrize("matrix", ["P", "Q"])
def test_forged_model_shape_is_refused_on_load(home_env, matrix):
    def cut(d, manifest):
        items = sorted(PopModel.load(d / "pop.json").scores)
        model = BPRModel.load(d / "model.pt", items)
        setattr(model, matrix, getattr(model, matrix)[:-1])
        model.save(d)
        (d / "item_mapping.json").unlink()

    forged = _forge(home_env, _pkg(home_env, "bpr_run"), cut)
    assert _reason(forged) == "MAPPING_MISMATCH"


# --- REL-T03: hashes, ids and format ----------------------------------------------


@pytest.mark.parametrize(
    "which,name", [("bpr_run", "model.pt"), ("pop_run", "pop.json"), ("pop_run", "seen_items.json")]
)
def test_rel_t03_file_hash_mismatch(home_env, which, name):
    rid = _pkg(home_env, which)
    f = _dir(home_env, rid) / name
    f.write_bytes(f.read_bytes() + b" ")
    assert _reason(rid) == "HASH_MISMATCH"


def test_edited_manifest_changes_the_id(home_env):
    rid = _pkg(home_env)
    m = _manifest(home_env, rid)
    m["validation"]["recall_at_10"] = 0.5
    (_dir(home_env, rid) / "manifest.json").write_text(json.dumps(m))
    assert _reason(rid) == "RELEASE_ID_MISMATCH"


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "1.2"},  # bundles of the previous format are refused, not guessed
        {"model_kind": "BPR"},  # needs model.pt and pop_ndcg_at_10
        {"extra": 1},
    ],
)
def test_wrong_manifest_format(home_env, change):
    rid = _pkg(home_env)
    m = {**_manifest(home_env, rid), **change}
    (_dir(home_env, rid) / "manifest.json").write_text(json.dumps(m))
    assert _reason(rid) == "MANIFEST_INVALID"


@pytest.mark.parametrize("value", [math.nan, math.inf, -0.1, "0.5", None])
def test_non_finite_or_illegal_metric_is_refused(home_env, value):
    rid = _pkg(home_env)
    m = _manifest(home_env, rid)
    m["validation"]["ndcg_at_10"] = value
    (_dir(home_env, rid) / "manifest.json").write_text(json.dumps(m))
    assert _reason(rid) == "MANIFEST_INVALID"


def test_missing_files_and_unknown_ids(home_env):
    rid = _pkg(home_env)
    (_dir(home_env, rid) / "seen_items.json").unlink()
    assert _reason(rid) == "FILE_MISSING"
    (_dir(home_env, rid) / "manifest.json").unlink()
    assert _reason(rid) == "FILE_MISSING"
    assert _reason("rel-000000000000") == "FILE_MISSING"
    assert _reason("../../etc") == "FILE_MISSING"


# --- smoke inference ----------------------------------------------------------------


def test_smoke_separates_a_legal_empty_result_from_a_broken_model():
    pop = PopModel({"a": 1, "b": 0})
    space = ItemSpace.from_items(pop.scores)
    seen = {"full": ["a", "b"], "partial": ["a"]}

    def release(model, seen):
        return LoadedRelease("rel-x", {}, model, pop, space, seen, keyer=None)

    _smoke(release(PopModel(pop.scores, known_users=seen), seen))
    only_full = {"full": ["a", "b"]}  # nobody known has a candidate left: still legal
    _smoke(release(PopModel(pop.scores, known_users=only_full), only_full))
    broken = BPRModel(["partial"], ["a", "b"], np.array([[np.nan]]), np.ones((2, 1)))
    with pytest.raises(BundleInvalid, match="SMOKE_FAILED"):
        _smoke(release(broken, seen))


# --- REL-T04: missing or wrong user key -------------------------------------------


def test_rel_t04_missing_or_wrong_user_key(home_env, monkeypatch):
    rid = _pkg(home_env)
    monkeypatch.setenv("RP_USER_KEY", OTHER_KEY)
    with pytest.raises(BundleInvalid) as exc:
        load_release(rid)
    assert exc.value.reason == "USER_KEY_UNAVAILABLE"
    assert OTHER_KEY not in str(exc.value)
    monkeypatch.delenv("RP_USER_KEY")
    assert _reason(rid) == "USER_KEY_UNAVAILABLE"


# --- REL-T05: no raw user ids anywhere in the release -------------------------------


@pytest.mark.parametrize("which", ["pop_run", "bpr_run"])
def test_rel_t05_no_raw_user_ids(home_env, which):
    for f in _dir(home_env, _pkg(home_env, which)).iterdir():
        data = f.read_bytes()
        assert b"synthetic-u" not in data, f.name
        assert b"test-only-secret" not in data, f.name  # nor the HMAC secret


# --- packaging failure paths --------------------------------------------------------


def test_package_refuses_dirty_tree(home_env, monkeypatch):
    dirty = {"git_commit": "x", "git_dirty": "true"}
    monkeypatch.setattr(tracking, "git_info", lambda cwd=None: dirty)
    with pytest.raises(PackageError, match="dirty"):
        _pkg(home_env)
    rid = _pkg(home_env, allow_dirty=True)
    assert _manifest(home_env, rid)["build"]["git_dirty"] is True
    load_release(rid)  # loadable, but the gate must reject it


@pytest.mark.parametrize("recorded", ["true", "unknown", None])
def test_clean_packaging_does_not_clean_a_dirty_run(home_env, monkeypatch, recorded):
    def change(params, metrics, artifacts):
        params.pop("git_dirty")
        if recorded is not None:
            params["git_dirty"] = recorded

    _patch_artifacts(monkeypatch, change)
    assert _manifest(home_env, _pkg(home_env))["build"]["git_dirty"] is True


def test_package_refuses_other_user_key(home_env, monkeypatch):
    monkeypatch.setenv("RP_USER_KEY", OTHER_KEY)
    with pytest.raises(PackageError, match="user_key_id"):
        _pkg(home_env)


def test_package_refuses_unknown_run(home_env):
    with pytest.raises(ReviewPulseError, match="not found"):
        package("0" * 32, home_env["split_dir"])


@pytest.mark.parametrize("key,param", [("valid_end", "split_sha256"), ("evaluation", "protocol")])
def test_package_refuses_changed_split(home_env, key, param):
    path = home_env["split_dir"] / "manifest.json"
    m = json.loads(path.read_text())
    m[key] = {**m[key], "protocol_version": "x"} if key == "evaluation" else "2023-05-01T00:00:00Z"
    path.write_text(json.dumps(m))
    with pytest.raises(PackageError, match=param):
        _pkg(home_env)
    assert not any((home_env["home"] / "releases").glob("rel-*"))


def test_package_leaves_no_staging_dir_on_failure(home_env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(pkg_mod, "seen_items_payload", boom)
    with pytest.raises(RuntimeError):
        _pkg(home_env)
    assert list((home_env["home"] / "releases").iterdir()) == []


def test_committed_manifest_example_follows_the_schema():
    from pathlib import Path

    path = Path(__file__).parents[1] / "docs" / "examples" / "release_manifest.example.json"
    if not path.exists():
        pytest.skip("docs/examples is not part of this checkout")
    validate_manifest(json.loads(path.read_text(encoding="utf-8")))


def test_cli_package(home_env, capsys):
    from reviewpulse import cli

    assert cli.main(["package", "--run-id", home_env["pop_run"]]) == 0
    assert load_release(json.loads(capsys.readouterr().out))
    assert cli.main(["package", "--run-id", "missing-run"]) == 1
