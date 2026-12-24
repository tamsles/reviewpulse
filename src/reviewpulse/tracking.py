"""Thin MLflow wrapper: tracking URI under RP_HOME, run download, git provenance."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

from reviewpulse import ReviewPulseError, paths  # noqa: E402

# src/reviewpulse/tracking.py -> repository root of an editable checkout
CODE_ROOT = Path(__file__).resolve().parents[2]
VAL_PREFIX = "rec/val/"  # prefix of the validation metrics of a run


class TrackingError(ReviewPulseError):
    """Raised when an MLflow run cannot be read."""


def _use_tracking_uri() -> None:
    default = f"sqlite:///{(paths.rp_home() / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or default)


def configure(experiment: str) -> None:
    """Point MLflow at RP_HOME (unless MLFLOW_TRACKING_URI is set) and select experiment."""
    _use_tracking_uri()
    if mlflow.get_experiment_by_name(experiment) is None:
        artifacts = Path(os.environ.get("RP_MLRUNS_DIR", paths.rp_home() / "mlruns"))
        mlflow.create_experiment(experiment, artifact_location=artifacts.resolve().as_uri())
    mlflow.set_experiment(experiment)


def fetch_run(run_id: str, dst: str) -> tuple[dict[str, str], dict[str, float], Path]:
    """Params, metrics and downloaded artifact directory of one run.

    The caller owns `dst` (a temporary directory) and decides what the run may be used for.
    """
    _use_tracking_uri()
    try:
        run = mlflow.get_run(run_id)
        artifacts = mlflow.artifacts.download_artifacts(run_id=run_id, dst_path=dst)
    except Exception as exc:  # mlflow raises its own exception types
        raise TrackingError(f"MLflow run {run_id} not found or unreadable: {exc}") from exc
    return dict(run.data.params), dict(run.data.metrics), Path(artifacts)


def git_info(cwd: Path | None = None) -> dict[str, str]:
    """Commit hash and dirty flag of the code that produced a run.

    Looks at the repository that contains this source code, not at RP_HOME: the data
    home may live elsewhere (e.g. a temp dir in the demo). Outside a git checkout
    (e.g. a pip-installed wheel) the build is reported as unknown and dirty.
    """
    cwd = cwd or CODE_ROOT
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "true"}
    return {"git_commit": commit, "git_dirty": "true" if status.strip() else "false"}
