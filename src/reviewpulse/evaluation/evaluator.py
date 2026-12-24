"""Offline evaluator (spec 02, EVAL-01..03).

Definitions (C = train_end, W = evaluation window):
- seen(u): items u reviewed before C with any rating
- eligible: items with any review before C
- rel(u, W): items u rated positively in W, minus seen(u), intersected with eligible
- valid user: reviewed anything before C and |rel| >= 1
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from reviewpulse import ReviewPulseError
from reviewpulse.evaluation.protocol import validate_protocol
from reviewpulse.io_utils import sha256_lines
from reviewpulse.models.pop import PopModel
from reviewpulse.ranking import ItemSpace, Recommender, rank


class EvaluationError(ReviewPulseError):
    """Raised when an evaluation cannot produce trustworthy metrics."""


@dataclass(frozen=True)
class EvalContext:
    """Everything an evaluation needs besides the model; reused for every epoch and run."""

    space: ItemSpace
    seen: dict[str, frozenset[str]]  # user_key -> seen items (warm users active in W)
    users: list[dict[str, Any]]  # valid users: {"user_key", "relevant"}
    protocol: dict[str, Any]
    ground_truth_sha256: str


def build_context(
    train: pd.DataFrame,
    window: pd.DataFrame,
    protocol: dict[str, Any],
    key_fn: Callable[[str], str],
) -> EvalContext:
    validate_protocol(protocol)
    space = ItemSpace.from_items(train["item_id"])

    warm_train = train[train["user_id"].isin(set(window["user_id"]))]
    seen = {u: frozenset(g) for u, g in warm_train.groupby("user_id")["item_id"]}

    pos = window.loc[window["is_positive"], ["user_id", "item_id"]]
    relevant: dict[str, set[str]] = {}
    for user, item in zip(pos["user_id"], pos["item_id"], strict=True):
        if user in seen and item in space.index and item not in seen[user]:
            relevant.setdefault(user, set()).add(item)

    # The digest uses raw user ids, so it does not depend on the user-key secret.
    # Raw ids are not kept after this function.
    truth = sorted(f"{u}\t{i}" for u, items in relevant.items() for i in items)
    return EvalContext(
        space=space,
        seen={key_fn(u): items for u, items in seen.items()},
        users=[
            {"user_key": key_fn(u), "relevant": frozenset(relevant[u])} for u in sorted(relevant)
        ],
        protocol=protocol,
        ground_truth_sha256=sha256_lines(truth),
    )


def _dcg_weight(rank_pos: int) -> float:
    return 1.0 / math.log2(rank_pos + 1)


def _ndcg(hits: list[int], n_rel: int, k: int) -> float:
    dcg = sum(_dcg_weight(r) for r in hits)
    idcg = sum(_dcg_weight(r) for r in range(1, min(n_rel, k) + 1))
    return dcg / idcg


def evaluate(ctx: EvalContext, model: Recommender, fallback: PopModel) -> dict[str, float | int]:
    """Metrics averaged over valid users, plus how many users that is."""
    if not ctx.users:
        raise EvaluationError("no valid users in the evaluation window")

    k = ctx.protocol["topk"]
    ndcg_sum = recall_sum = 0.0
    covered: set[str] = set()
    for user in ctx.users:
        key, relevant = user["user_key"], user["relevant"]
        result = rank(model, key, ctx.seen[key], ctx.space, fallback, k)
        covered.update(result.item_ids)
        hits = [r for r, item in enumerate(result.item_ids, start=1) if item in relevant]
        ndcg_sum += _ndcg(hits, len(relevant), k)
        recall_sum += len(hits) / len(relevant)

    n = len(ctx.users)
    metrics = {
        "ndcg_at_10": ndcg_sum / n,
        "recall_at_10": recall_sum / n,
        "coverage_at_10": len(covered) / len(ctx.space),
    }
    for name, value in metrics.items():
        if not 0.0 <= value <= 1.0:  # also false for NaN
            raise EvaluationError(f"metric {name}={value!r} is not finite or out of [0, 1]")
    return {**metrics, "valid_user_count": n}
