"""T14: one-shot final test evaluation (OPS-T04, C-02, task T5) on the synthetic fixture."""

import json
import math
import threading

import pytest

import reviewpulse.final_eval as final_mod
from conftest import OTHER_KEY
from reviewpulse import ReviewPulseError, cli, tracking
from reviewpulse.data.split import read_window
from reviewpulse.final_eval import FinalEvalError, evaluate_test, freeze


@pytest.fixture
def frozen(home_env):
    freeze([home_env["pop_run"], home_env["bpr_run"]], home_env["split_dir"])
    return home_env


def _test(env, which="pop_run", confirm=True):
    return evaluate_test(env[which], env["split_dir"], confirm_final=confirm)


def _results(env):
    d = env["home"] / "reports" / "test_eval"
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


def test_pop_test_eval_matches_golden(frozen):
    rec = _test(frozen)
    assert set(rec) == {"run_id", "metrics", "ground_truth_sha256"}
    assert rec["metrics"]["ndcg_at_10"] == pytest.approx(1 / math.log2(3), abs=1e-9)
    assert rec["metrics"]["recall_at_10"] == pytest.approx(1.0)
    assert rec["metrics"]["valid_user_count"] == 1
    path = frozen["home"] / "reports" / "test_eval" / f"{frozen['pop_run']}.json"
    assert {"run_id": frozen["pop_run"], **json.loads(path.read_text())} == rec
    assert b"\r" not in path.read_bytes()


def test_final_evaluation_touches_nothing_else(frozen):
    a, b = _test(frozen, "pop_run"), _test(frozen, "bpr_run")
    assert a["ground_truth_sha256"] == b["ground_truth_sha256"]
    assert _results(frozen) == sorted(f"{frozen[r]}.json" for r in ("pop_run", "bpr_run"))
    # no champion, no legacy log, and nothing the gate could read
    assert not (frozen["home"] / "state").exists()
    assert not (frozen["home"] / "reports" / "test_runs.log").exists()
    _, metrics, _ = tracking.fetch_run(frozen["pop_run"], str(frozen["home"] / "dl"))
    assert not any("test" in name for name in metrics)


def test_valid_window_is_not_read(frozen):
    (frozen["split_dir"] / "valid.parquet").unlink()
    _test(frozen)


# --- OPS-T04: only one formal record per run -------------------------------------------


def test_ops_t04_second_run_refused(frozen):
    _test(frozen)
    with pytest.raises(FinalEvalError, match="already has a formal test record"):
        _test(frozen)


def test_two_concurrent_evaluations_commit_once(frozen, monkeypatch):
    barrier = threading.Barrier(2, timeout=60)
    real = final_mod.evaluate

    def evaluate_then_wait(*args):
        metrics = real(*args)
        barrier.wait()  # both passed every check before either has written
        return metrics

    monkeypatch.setattr(final_mod, "evaluate", evaluate_then_wait)
    outcomes = []

    def work():
        try:
            outcomes.append(_test(frozen)["run_id"])
        except FinalEvalError as exc:
            outcomes.append(str(exc))

    threads = [threading.Thread(target=work) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert outcomes.count(frozen["pop_run"]) == 1
    assert sum("already has a formal test record" in o for o in outcomes) == 1
    assert _results(frozen) == [f"{frozen['pop_run']}.json"]  # and no temp file is left


def test_run_in_the_legacy_log_is_refused_even_without_a_result_file(frozen):
    log = frozen["home"] / "reports" / "test_runs.log"
    text = json.dumps({"formal": True, "run_id": frozen["pop_run"]}) + "\n"
    log.write_text(text, newline="\n")
    with pytest.raises(FinalEvalError, match="already has a formal test record"):
        _test(frozen)
    _test(frozen, "bpr_run")
    assert log.read_text() == text  # history is never appended to


# --- refusal paths: nothing is written ---------------------------------------------------


def test_requires_confirm_final(frozen):
    with pytest.raises(FinalEvalError, match="--confirm-final"):
        _test(frozen, confirm=False)
    assert _results(frozen) == []


def test_requires_freeze(home_env):
    with pytest.raises(FinalEvalError, match="freeze-test"):
        _test(home_env)


def test_refuses_run_not_frozen(home_env):
    freeze([home_env["pop_run"]], home_env["split_dir"])
    with pytest.raises(FinalEvalError, match="not in the frozen list"):
        _test(home_env, "bpr_run")


def test_freeze_refuses_bad_lists_and_unknown_runs(home_env):
    pop, split_dir = home_env["pop_run"], home_env["split_dir"]
    for run_ids in ([], [pop, pop]):
        with pytest.raises(FinalEvalError, match="exactly once"):
            freeze(run_ids, split_dir)
    with pytest.raises(ReviewPulseError, match="not found"):
        freeze([pop, "0" * 32], split_dir)
    assert not (home_env["home"] / "reports").exists()


def test_freeze_only_once(frozen):
    path = frozen["home"] / "reports" / "frozen_config.json"
    before = path.read_bytes()
    with pytest.raises(FinalEvalError, match="already exists"):
        freeze([frozen["pop_run"]], frozen["split_dir"])
    assert path.read_bytes() == before


def test_old_frozen_file_is_refused_and_kept(home_env):
    path = home_env["home"] / "reports" / "frozen_config.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"run_ids": [home_env["pop_run"]], "split_sha256": "0" * 64}))
    before = path.read_bytes()
    with pytest.raises(FinalEvalError, match="old format"):
        _test(home_env)
    with pytest.raises(FinalEvalError, match="already exists"):
        freeze([home_env["pop_run"]], home_env["split_dir"])
    assert path.read_bytes() == before


@pytest.mark.parametrize("config", ["source.yaml", "quality.yaml", "train.yaml", "split.yaml"])
def test_refuses_config_drift(frozen, config):
    path = frozen["home"] / "configs" / config
    path.write_text(path.read_text() + "\n# tweaked after looking at test\n")
    with pytest.raises(FinalEvalError, match="changed since freezing"):
        _test(frozen)
    assert _results(frozen) == []


def test_refuses_changed_windows_or_run(frozen, monkeypatch):
    real = tracking.fetch_run

    def replaced(run_id, dst):
        params, metrics, artifacts = real(run_id, dst)
        (artifacts / "pop.json").write_text((artifacts / "pop.json").read_text() + " ")
        return params, metrics, artifacts

    with monkeypatch.context() as m:
        m.setattr(tracking, "fetch_run", replaced)
        with pytest.raises(FinalEvalError, match="changed since freezing"):
            _test(frozen)
    path = frozen["split_dir"] / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["window_sha256"]["test"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(FinalEvalError, match="split changed since freezing"):
        _test(frozen)
    assert _results(frozen) == []


def test_refuses_dirty_tree(frozen, monkeypatch):
    dirty = {"git_commit": "x", "git_dirty": "true"}
    monkeypatch.setattr(tracking, "git_info", lambda cwd=None: dirty)
    with pytest.raises(FinalEvalError, match="dirty"):
        _test(frozen)
    with pytest.raises(FinalEvalError, match="dirty"):
        freeze([frozen["pop_run"]], frozen["split_dir"])


def test_refuses_other_user_key(frozen, monkeypatch):
    monkeypatch.setenv("RP_USER_KEY", OTHER_KEY)
    with pytest.raises(FinalEvalError, match="user_key_id"):
        _test(frozen)
    assert _results(frozen) == []


def test_history_still_ends_at_train_end(frozen, monkeypatch):
    seen = {}
    real = final_mod.build_context

    def spy(train, window, *args):
        seen["train"] = len(train)
        return real(train, window, *args)

    monkeypatch.setattr(final_mod, "build_context", spy)
    _test(frozen)
    assert seen["train"] == len(read_window(frozen["split_dir"], "train"))


def test_cli_freeze_and_evaluate(home_env, capsys):
    run = ["--run-id", home_env["pop_run"]]
    assert cli.main(["freeze-test", *run]) == 0
    assert json.loads(capsys.readouterr().out).endswith("frozen_config.json")
    assert cli.main(["evaluate-test", *run]) == 1
    assert "--confirm-final" in capsys.readouterr().err
    assert cli.main(["evaluate-test", *run, "--confirm-final"]) == 0
    capsys.readouterr()
    assert cli.main(["evaluate-test", *run, "--confirm-final"]) == 1
