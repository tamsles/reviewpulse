"""`reviewpulse train`: fit Pop or BPR on train, evaluate on validation, log to MLflow."""

from __future__ import annotations

import itertools
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml

from reviewpulse.data.contracts import DataContractError
from reviewpulse.data.split import read_manifest, read_window, validation_split_sha256
from reviewpulse.evaluation.evaluator import EvalContext, build_context, evaluate
from reviewpulse.io_utils import sha256_json
from reviewpulse.keys import UserKeyer
from reviewpulse.models.bpr import BPRConfig, BPRModel
from reviewpulse.models.pop import PopModel

MAX_GRID = 8


@dataclass(frozen=True)
class TrainSettings:
    seed: int
    experiment: str
    bpr_default: dict[str, float]
    bpr_grid: dict[str, list]
    max_epochs: int
    patience: int
    batch_size: int


def load_train_settings(path: str | Path) -> TrainSettings:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    bpr = raw.get("bpr") or {}
    try:
        return TrainSettings(
            seed=int(raw["seed"]),
            experiment=str((raw.get("mlflow") or {}).get("experiment", "reviewpulse")),
            bpr_default=dict(bpr["default"]),
            bpr_grid={k: list(v) for k, v in bpr["grid"].items()},
            max_epochs=int(bpr["max_epochs"]),
            patience=int(bpr["patience"]),
            batch_size=int(bpr["batch_size"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DataContractError(f"invalid train config: {exc}") from exc


def bpr_configs(settings: TrainSettings, grid: bool) -> list[BPRConfig]:
    common = {
        "max_epochs": settings.max_epochs,
        "patience": settings.patience,
        "batch_size": settings.batch_size,
        "seed": settings.seed,
    }
    if not grid:
        return [BPRConfig(**settings.bpr_default, **common)]
    keys = sorted(settings.bpr_grid)
    combos = list(itertools.product(*(settings.bpr_grid[k] for k in keys)))
    if len(combos) > MAX_GRID:
        raise DataContractError(f"BPR grid has {len(combos)} combinations (max {MAX_GRID})")
    return [BPRConfig(**dict(zip(keys, c, strict=True)), **common) for c in combos]


def train(
    model_kind: Literal["Pop", "BPR"],
    split_dir: Path,
    settings: TrainSettings,
    grid: bool = False,
) -> list[str]:
    """Train one Pop run, or one BPR run per config, and return the MLflow run ids.

    Reads the train and valid windows only. Pop, the validation context and the Pop
    baseline score are computed once and shared by every run of the call.
    """
    from reviewpulse import tracking
    from reviewpulse.tracking import VAL_PREFIX, mlflow

    if model_kind not in ("Pop", "BPR"):
        raise DataContractError("model must be Pop or BPR")
    if grid and model_kind != "BPR":
        raise DataContractError("--grid only applies to BPR")
    configs = bpr_configs(settings, grid) if model_kind == "BPR" else [None]
    keyer = UserKeyer.from_env()

    manifest = read_manifest(split_dir)
    train_df = read_window(split_dir, "train")
    ctx = build_context(train_df, read_window(split_dir, "valid"), manifest["evaluation"], keyer)
    pop = PopModel.fit(train_df)
    pop_metrics = evaluate(ctx, pop, pop)
    shared_params = {
        "model_kind": model_kind,
        "split_sha256": validation_split_sha256(manifest),
        "protocol_sha256": sha256_json(ctx.protocol),
        "ground_truth_sha256": ctx.ground_truth_sha256,
        "user_key_id": keyer.key_id,
        **tracking.git_info(),
    }

    tracking.configure(settings.experiment)
    run_ids = []
    for cfg in configs:
        name = f"BPR-d{cfg.dim}-lr{cfg.lr}-reg{cfg.reg}" if cfg else "Pop"
        with mlflow.start_run(run_name=name) as run, tempfile.TemporaryDirectory() as tmp:
            artifacts = Path(tmp)
            mlflow.log_params(shared_params)
            pop.save(artifacts)  # the model itself, or the fallback used by BPR
            if cfg is None:
                metrics = pop_metrics
            else:
                mlflow.log_params(asdict(cfg))
                model = _fit_bpr(train_df, ctx, pop, keyer, cfg)
                model.save(artifacts)
                metrics = {
                    **evaluate(ctx, model, pop),
                    "pop_ndcg_at_10": pop_metrics["ndcg_at_10"],
                }
            mlflow.log_metrics({VAL_PREFIX + k: float(v) for k, v in metrics.items()})
            mlflow.log_artifacts(str(artifacts))
            run_ids.append(run.info.run_id)
    return run_ids


def _fit_bpr(
    train_df: pd.DataFrame, ctx: EvalContext, pop: PopModel, keyer: UserKeyer, cfg: BPRConfig
) -> BPRModel:
    """Fit one config; the per-epoch validation curve goes to the active MLflow run."""
    from reviewpulse.tracking import VAL_PREFIX, mlflow

    epochs = itertools.count(1)

    def eval_fn(model: BPRModel) -> float:
        ndcg = evaluate(ctx, model, pop)["ndcg_at_10"]
        mlflow.log_metric(VAL_PREFIX + "epoch_ndcg_at_10", ndcg, step=next(epochs))
        return ndcg

    return BPRModel.fit(train_df, keyer, cfg, eval_fn)
