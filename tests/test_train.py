"""T07: `reviewpulse train` + MLflow logging on the synthetic fixture (task T4)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import reviewpulse.data.split as split_mod
import reviewpulse.train as train_mod
from conftest import FAKE_KEY, make_home
from reviewpulse import cli, tracking
from reviewpulse.data.contracts import DataContractError
from reviewpulse.data.split import read_window
from reviewpulse.evaluation.evaluator import build_context, evaluate
from reviewpulse.keys import UserKeyer
from reviewpulse.models.bpr import BPRModel
from reviewpulse.models.pop import PopModel
from reviewpulse.release.package import PackageError, package
from reviewpulse.train import load_train_settings, train

METRICS = ("ndcg_at_10", "recall_at_10", "coverage_at_10", "valid_user_count")


def _settings(env):
    return load_train_settings(env["home"] / "configs" / "train.yaml")


def _artifact_names(path: Path) -> set[str]:
    return {f.name for f in path.iterdir()}


def test_pop_run_logged(home_env, tmp_path):
    params, metrics, artifacts = tracking.fetch_run(home_env["pop_run"], str(tmp_path / "run"))
    assert set(params) == {
        "model_kind",
        "split_sha256",
        "protocol_sha256",
        "ground_truth_sha256",
        "user_key_id",
        "git_commit",
        "git_dirty",
    }
    assert params["model_kind"] == "Pop" and params["git_dirty"] == "false"
    assert set(metrics) == {f"rec/val/{m}" for m in METRICS}
    assert metrics["rec/val/ndcg_at_10"] == pytest.approx(1.0)  # golden
    assert _artifact_names(artifacts) == {"pop.json"}


def test_bpr_run_logged(home_env, tmp_path):
    params, metrics, artifacts = tracking.fetch_run(home_env["bpr_run"], str(tmp_path / "run"))
    assert (params["dim"], params["lr"], params["reg"]) == ("64", "0.001", "0.0001")
    assert (params["max_epochs"], params["seed"]) == ("2", "42")
    assert metrics["rec/val/pop_ndcg_at_10"] == pytest.approx(1.0)
    assert _artifact_names(artifacts) == {"model.pt", "item_mapping.json", "pop.json"}
    curve = tracking.mlflow.MlflowClient().get_metric_history(
        home_env["bpr_run"], "rec/val/epoch_ndcg_at_10"
    )
    assert [m.step for m in curve] == [1, 2]
    assert max(m.value for m in curve) == metrics["rec/val/ndcg_at_10"]


def test_runs_are_comparable(home_env, tmp_path):
    a, _, _ = tracking.fetch_run(home_env["pop_run"], str(tmp_path / "a"))
    b, _, _ = tracking.fetch_run(home_env["bpr_run"], str(tmp_path / "b"))
    for key in ("split_sha256", "protocol_sha256", "ground_truth_sha256"):  # C-03
        assert a[key] == b[key]


def test_c09_no_raw_user_ids_in_runs(home_env, tmp_path):
    for run in ("pop_run", "bpr_run"):
        params, _, artifacts = tracking.fetch_run(home_env[run], str(tmp_path / run))
        for f in artifacts.iterdir():
            assert b"synthetic-u" not in f.read_bytes(), f.name
        assert not any("synthetic-u" in v for v in params.values())


# --- T4: shared baseline, recoverable runs ----------------------------------------


def test_grid_prepares_the_baseline_once_and_never_reads_test(home_env, tmp_path, monkeypatch):
    calls = {"pop_fit": 0, "context": 0, "eval_pop": 0, "eval_bpr": 0}
    windows = []
    real_fit, real_context, real_eval = PopModel.fit, build_context, evaluate
    real_read = split_mod.read_window

    def count_fit(frame):
        calls["pop_fit"] += 1
        return real_fit(frame)

    def count_context(*args):
        calls["context"] += 1
        return real_context(*args)

    def count_eval(ctx, model, fallback):
        calls["eval_pop" if isinstance(model, PopModel) else "eval_bpr"] += 1
        return real_eval(ctx, model, fallback)

    def record_read(split_dir, name):
        windows.append(name)
        return real_read(split_dir, name)

    monkeypatch.setattr(PopModel, "fit", count_fit)
    monkeypatch.setattr(train_mod, "build_context", count_context)
    monkeypatch.setattr(train_mod, "evaluate", count_eval)
    monkeypatch.setattr(train_mod, "read_window", record_read)
    (home_env["split_dir"] / "test.parquet").unlink()  # training must not need it

    run_ids = train("BPR", home_env["split_dir"], _settings(home_env), grid=True)
    assert len(set(run_ids)) == 8
    # per config: 2 epochs + 1 full evaluation of the best weights
    assert calls == {"pop_fit": 1, "context": 1, "eval_pop": 1, "eval_bpr": 8 * 3}
    assert windows == ["train", "valid"]


def test_each_run_can_be_reloaded_and_rescored(home_env, tmp_path):
    split_dir = home_env["split_dir"]
    train_df, valid = read_window(split_dir, "train"), read_window(split_dir, "valid")
    protocol = split_mod.read_manifest(split_dir)["evaluation"]
    ctx = build_context(train_df, valid, protocol, UserKeyer.from_env())
    for run in ("pop_run", "bpr_run"):
        _, metrics, artifacts = tracking.fetch_run(home_env[run], str(tmp_path / run))
        pop = PopModel.load(artifacts / "pop.json")
        model = pop if run == "pop_run" else BPRModel.load_run(artifacts, sorted(pop.scores))
        assert evaluate(ctx, model, pop) == {m: metrics[f"rec/val/{m}"] for m in METRICS}


# --- failure paths --------------------------------------------------------------


@pytest.mark.parametrize("name", ["train", "valid"])
def test_flipped_label_stops_training_and_packaging(home_env, name):
    """T3 regression: the old manifest only tracked ids, so this used to be accepted."""
    path = home_env["split_dir"] / f"{name}.parquet"
    df = pd.read_parquet(path)
    df.loc[0, "is_positive"] = not df.loc[0, "is_positive"]
    df.to_parquet(path, index=False)
    with pytest.raises(DataContractError, match="does not match its manifest"):
        train("Pop", home_env["split_dir"], _settings(home_env))
    if name == "train":
        with pytest.raises(DataContractError, match="does not match its manifest"):
            package(home_env["pop_run"], home_env["split_dir"])


def test_fetch_run_errors_and_foreign_runs(home_env, tmp_path):
    with pytest.raises(tracking.TrackingError, match="not found"):
        tracking.fetch_run("0" * 32, str(tmp_path))
    mlflow = tracking.mlflow
    tracking.configure("something-else")
    with mlflow.start_run() as run:
        mlflow.log_param("note", "not a reviewpulse run")
        mlflow.log_dict({}, "x.json")
    with pytest.raises(PackageError, match="unknown model_kind"):
        package(run.info.run_id, home_env["split_dir"])


def test_train_requires_a_usable_user_key(home_env, monkeypatch, capsys):
    monkeypatch.setenv("RP_USER_KEY", "short")
    assert cli.main(["train", "--model", "Pop"]) == 1
    monkeypatch.delenv("RP_USER_KEY")
    assert cli.main(["train", "--model", "Pop"]) == 1
    assert "RP_USER_KEY is not set" in capsys.readouterr().err


def test_train_requires_prepared_windows(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RP_HOME", str(make_home(tmp_path / "home")))
    monkeypatch.setenv("RP_USER_KEY", FAKE_KEY)
    assert cli.main(["train", "--model", "Pop"]) == 1
    assert "split manifest not found" in capsys.readouterr().err


def test_train_rejects_split_config_changed_after_prepare(home_env, capsys):
    configs = home_env["home"] / "configs"
    changed = yaml.safe_load((configs / "split.yaml").read_text())
    changed["temporal_split"]["train_end"] = "2022-12-01T00:00:00Z"
    (configs / "split2.yaml").write_text(yaml.safe_dump(changed))
    assert cli.main(["train", "--model", "Pop", "--split", "configs/split2.yaml"]) == 1
    assert "re-run" in capsys.readouterr().err


def test_grid_only_for_bpr_and_capped(home_env, capsys):
    assert cli.main(["train", "--model", "Pop", "--grid"]) == 1
    configs = home_env["home"] / "configs"
    cfg = yaml.safe_load((configs / "train.yaml").read_text())
    cfg["bpr"]["grid"]["dim"] = [8, 16, 32]
    (configs / "big.yaml").write_text(yaml.safe_dump(cfg))
    argv = ["train", "--model", "BPR", "--grid", "--train-config", "configs/big.yaml"]
    assert cli.main(argv) == 1
    assert "max 8" in capsys.readouterr().err


def test_cli_train_prints_run_ids_only_on_stdout(home_env, capsys):
    assert cli.main(["train", "--model", "BPR"]) == 0
    captured = capsys.readouterr()
    (run_id,) = json.loads(captured.out)
    assert tracking.mlflow.get_run(run_id).data.params["model_kind"] == "BPR"


def test_bpr_seed_reproduces_weights(home_env, tmp_path):
    (again,) = train("BPR", home_env["split_dir"], _settings(home_env))
    models = []
    for i, run_id in enumerate((home_env["bpr_run"], again)):
        _, _, artifacts = tracking.fetch_run(run_id, str(tmp_path / str(i)))
        pop = PopModel.load(artifacts / "pop.json")
        models.append(BPRModel.load_run(artifacts, sorted(pop.scores)))
    np.testing.assert_array_equal(models[0].P, models[1].P)
    np.testing.assert_array_equal(models[0].Q, models[1].Q)
