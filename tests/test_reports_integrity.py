"""The committed final-evaluation evidence in reports/ is self-consistent (runs in CI).

These files were written by the v1.2 pipeline: one log line per formal test evaluation,
plus correction lines for hashes first taken from CRLF files on Windows. They are
read-only history, so the checks live here and not in the package.
"""

import json
import shutil
from pathlib import Path

import jsonschema
import pytest

from reviewpulse.final_eval import FinalEvalError, evaluate_test
from reviewpulse.io_utils import sha256_file

REPO = Path(__file__).parents[1]
LOG = "reports/test_runs.log"
SCHEMA = REPO / "docs" / "schemas" / "evaluation-manifest.v1.2.schema.json"


def _records(root: Path) -> list[dict]:
    lines = (root / LOG).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def problems(root: Path) -> list[str]:
    """Compare every formal record with its evaluation file; empty means consistent."""
    records, found = _records(root), []
    for rec in (r for r in records if r.get("formal")):
        run_id, sha = rec["run_id"], rec["evaluation_sha256"]
        for fix in records:
            if fix.get("type") == "evaluation_sha256_correction" and fix["run_id"] == run_id:
                if fix["original_evaluation_sha256"] != sha:
                    found.append(f"{run_id}: correction does not chain to the record")
                sha = fix["evaluation_sha256"]
        path = root / rec["evaluation_file"]
        if not path.is_file():
            found.append(f"{run_id}: evaluation file missing")
            continue
        if sha256_file(path) != sha:
            found.append(f"{run_id}: evaluation file sha256 differs")
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        for key in ("metrics", "counts", "split_sha256", "ground_truth_sha256"):
            if evaluation[key] != rec[key]:
                found.append(f"{run_id}: {key} differs")
    return found


@pytest.fixture
def repo():
    if not (REPO / LOG).exists():
        pytest.skip("no final test evaluation recorded in this checkout")
    return REPO


@pytest.fixture
def frozen(repo):
    return json.loads((repo / "reports" / "frozen_config.json").read_text(encoding="utf-8"))


def test_committed_test_records_match_their_files(repo):
    assert problems(repo) == []
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    for f in (repo / "reports" / "test_eval").glob("*.json"):
        jsonschema.validate(json.loads(f.read_text(encoding="utf-8")), schema)


def test_the_check_detects_edited_evidence(repo, tmp_path):
    shutil.copytree(repo / "reports", tmp_path / "reports")
    rec = next(r for r in _records(tmp_path) if r.get("formal"))
    path = tmp_path / rec["evaluation_file"]
    evaluation = json.loads(path.read_text())
    evaluation["metrics"]["ndcg_at_10"] += 0.001
    path.write_text(json.dumps(evaluation))
    assert problems(tmp_path) == [
        f"{rec['run_id']}: evaluation file sha256 differs",
        f"{rec['run_id']}: metrics differs",
    ]
    path.unlink()
    assert problems(tmp_path) == [f"{rec['run_id']}: evaluation file missing"]


def test_one_formal_record_per_frozen_run(repo, frozen):
    formal = [r["run_id"] for r in _records(repo) if r.get("formal")]
    assert sorted(formal) == sorted(frozen["run_ids"])


def test_recorded_runs_cannot_be_tested_again(repo, frozen, tmp_path, monkeypatch):
    """Even if the per-run result files were lost."""
    from reviewpulse import tracking

    (tmp_path / "reports").mkdir()
    shutil.copy(repo / LOG, tmp_path / "reports")
    monkeypatch.setenv("RP_HOME", str(tmp_path))
    clean = {"git_commit": "x", "git_dirty": "false"}
    monkeypatch.setattr(tracking, "git_info", lambda cwd=None: clean)
    for run_id in frozen["run_ids"]:
        with pytest.raises(FinalEvalError, match="already has a formal test record"):
            evaluate_test(run_id, tmp_path / "unused", confirm_final=True)


def test_configs_unchanged_since_freezing(repo, frozen):
    for name, sha in frozen["config_sha256"].items():
        assert sha256_file(repo / "configs" / name) == sha, name


def test_report_files_have_lf_endings(repo):
    for f in [repo / LOG, *sorted((repo / "reports" / "test_eval").glob("*.json"))]:
        assert b"\r" not in f.read_bytes(), f.name
