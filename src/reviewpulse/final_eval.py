"""One-shot final test evaluation (spec 02/06, T14; C-02, OPS-T04).

1. `reviewpulse freeze-test --run-id A --run-id B` picks the runs from validation
   results and binds them, the split and the configs in reports/frozen_config.json.
2. `reviewpulse evaluate-test --run-id A --confirm-final` scores one frozen run on the
   test window, once, and writes reports/test_eval/A.json.
Seen items for the test split still stop at train_end (EVAL-01.6). Test metrics are
never passed to the gate.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from reviewpulse import ReviewPulseError, paths, tracking
from reviewpulse.data.split import read_manifest, read_window, validation_split_sha256
from reviewpulse.evaluation.evaluator import build_context, evaluate
from reviewpulse.io_utils import sha256_file, sha256_json, write_json_exclusive
from reviewpulse.keys import UserKeyer
from reviewpulse.models.bpr import BPRModel
from reviewpulse.models.pop import POP_FILE, PopModel

FROZEN_FILE = "reports/frozen_config.json"
TEST_EVAL_DIR = "reports/test_eval"
LEGACY_TEST_LOG = "reports/test_runs.log"  # read only: runs scored before the v2 format
FROZEN_CONFIGS = ("source.yaml", "split.yaml", "train.yaml", "quality.yaml")


class FinalEvalError(ReviewPulseError):
    """Raised when a final test evaluation is refused."""


def _require_clean_tree() -> None:
    if tracking.git_info()["git_dirty"] != "false":
        raise FinalEvalError("working tree is dirty; commit first")


def _data_and_config(split_dir: Path) -> dict[str, Any]:
    configs = paths.resolve("configs")
    return {
        "split": read_manifest(split_dir),  # three window hashes, boundaries, protocol
        "config_sha256": {name: sha256_file(configs / name) for name in FROZEN_CONFIGS},
    }


def _run_sha256(params: dict[str, str], artifacts: Path) -> str:
    """MLflow lets artifacts be replaced under the same run id, so bind their content."""
    files = {p.name: sha256_file(p) for p in artifacts.iterdir() if p.is_file()}
    return sha256_json({"params": params, "files": files})


def freeze(run_ids: list[str], split_dir: Path) -> None:
    if not run_ids or len(set(run_ids)) != len(run_ids):
        raise FinalEvalError("give each run to evaluate exactly once")
    _require_clean_tree()
    runs = {}
    for run_id in run_ids:
        with tempfile.TemporaryDirectory() as tmp:
            params, _, artifacts = tracking.fetch_run(run_id, tmp)
            runs[run_id] = _run_sha256(params, artifacts)
    try:
        write_json_exclusive(
            {"runs": runs, **_data_and_config(split_dir)}, paths.resolve(FROZEN_FILE)
        )
    except FileExistsError as exc:
        raise FinalEvalError(f"{FROZEN_FILE} already exists; the choice is final") from exc


def _read_frozen() -> dict[str, Any]:
    path = paths.resolve(FROZEN_FILE)
    if not path.exists():
        raise FinalEvalError(f"{FROZEN_FILE} not found; run freeze-test first")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if set(frozen) != {"runs", "split", "config_sha256"}:
        raise FinalEvalError(f"{FROZEN_FILE} was written in an old format; it is read-only history")
    return frozen


def _already_tested(run_id: str) -> bool:
    if (paths.resolve(TEST_EVAL_DIR) / f"{run_id}.json").exists():
        return True
    log = paths.resolve(LEGACY_TEST_LOG)
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    records = [json.loads(line) for line in lines if line.strip()]
    return any(r.get("formal") and r.get("run_id") == run_id for r in records)


def evaluate_test(run_id: str, split_dir: Path, confirm_final: bool = False) -> dict[str, Any]:
    if not confirm_final:
        raise FinalEvalError("the test split is evaluated once; pass --confirm-final")
    _require_clean_tree()
    if _already_tested(run_id):
        raise FinalEvalError(f"run {run_id} already has a formal test record")
    frozen = _read_frozen()
    if run_id not in frozen["runs"]:
        raise FinalEvalError(f"run {run_id} is not in the frozen list")
    for key, value in _data_and_config(split_dir).items():
        if frozen[key] != value:
            raise FinalEvalError(f"{key} changed since freezing; test evaluation refused")

    keyer = UserKeyer.from_env()
    train = read_window(split_dir, "train")
    pop = PopModel.fit(train)
    protocol = frozen["split"]["evaluation"]
    expected = {
        "split_sha256": validation_split_sha256(frozen["split"]),
        "protocol_sha256": sha256_json(protocol),
        "user_key_id": keyer.key_id,
    }
    with tempfile.TemporaryDirectory() as tmp:
        params, _, artifacts = tracking.fetch_run(run_id, tmp)
        if _run_sha256(params, artifacts) != frozen["runs"][run_id]:
            raise FinalEvalError(f"run {run_id} changed since freezing; test evaluation refused")
        for key, value in expected.items():
            if params.get(key) != value:
                raise FinalEvalError(f"run param {key} does not match the frozen data/key")
        if PopModel.load(artifacts / POP_FILE).scores != pop.scores:
            raise FinalEvalError("run Pop fallback differs from the current train window")
        is_bpr = params["model_kind"] == "BPR"
        model = BPRModel.load_run(artifacts, sorted(pop.scores)) if is_bpr else pop

    ctx = build_context(train, read_window(split_dir, "test"), protocol, keyer)
    record = {
        "metrics": evaluate(ctx, model, pop),
        "ground_truth_sha256": ctx.ground_truth_sha256,
    }
    try:
        write_json_exclusive(record, paths.resolve(TEST_EVAL_DIR) / f"{run_id}.json")
    except FileExistsError as exc:
        raise FinalEvalError(f"run {run_id} already has a formal test record") from exc
    return {"run_id": run_id, **record}
