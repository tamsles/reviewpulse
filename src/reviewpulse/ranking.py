"""The single ranking function shared by offline evaluation and the API (MODEL-01).

Responsibilities kept here (and nowhere else):
- candidate set = eligible items minus the user's seen items (full ranking)
- reject non-finite scores
- score descending, ties broken by item_id ascending
- Pop fallback for users the model does not know
- top-k truncation
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from reviewpulse import ReviewPulseError


class RankingError(ReviewPulseError):
    """Raised for invalid ranking inputs or non-finite model scores."""


class Recommender(Protocol):
    """What rank() needs from a model; implemented by PopModel and BPRModel."""

    def knows_user(self, user_key: str) -> bool: ...

    def score_items(self, user_key: str, item_ids: Sequence[str]) -> np.ndarray:
        """Return one score per item_id, in the given order."""
        ...


@dataclass(frozen=True)
class ItemSpace:
    """Eligible items sorted by item_id, so index order equals tie-break order."""

    items: tuple[str, ...]
    index: dict[str, int] = field(repr=False)

    @classmethod
    def from_items(cls, item_ids: Iterable[str]) -> ItemSpace:
        items = tuple(sorted(set(item_ids)))
        if not items:
            raise RankingError("eligible item set is empty")
        return cls(items=items, index={i: n for n, i in enumerate(items)})

    def __len__(self) -> int:
        return len(self.items)


@dataclass(frozen=True)
class RankResult:
    item_ids: list[str]  # best first; an item's rank is its position, counted from 1
    scores: list[float]
    fallback: bool
    candidate_count: int  # before top-k truncation


def _scores(model: Recommender, user_key: str, space: ItemSpace) -> np.ndarray:
    scores = np.asarray(model.score_items(user_key, space.items), dtype=np.float64)
    name = type(model).__name__
    if scores.shape != (len(space),):
        raise RankingError(f"{name} returned {scores.shape} scores for {len(space)} items")
    if not np.isfinite(scores).all():
        raise RankingError(f"{name} produced non-finite scores for a user")
    return scores


def rank(
    model: Recommender,
    user_key: str,
    seen: Collection[str],
    space: ItemSpace,
    fallback: Recommender,
    k: int,
) -> RankResult:
    if k < 1:
        raise RankingError("k must be >= 1")
    use_fallback = not model.knows_user(user_key)
    if use_fallback and not fallback.knows_user(user_key):
        raise RankingError("fallback model must score every user")
    scores = _scores(fallback if use_fallback else model, user_key, space)

    mask = np.ones(len(space), dtype=bool)
    mask[[space.index[i] for i in seen if i in space.index]] = False
    cand = np.flatnonzero(mask)
    candidate_count = int(cand.size)

    cand_scores = scores[cand]
    if candidate_count > k:
        # keep everything tied with the k-th score, then sort exactly
        kth = np.partition(cand_scores, candidate_count - k)[candidate_count - k]
        keep = cand_scores >= kth
        cand, cand_scores = cand[keep], cand_scores[keep]
    top = cand[np.lexsort((cand, -cand_scores))[:k]]
    return RankResult(
        item_ids=[space.items[i] for i in top],
        scores=[float(s) for s in scores[top]],
        fallback=use_fallback,
        candidate_count=candidate_count,
    )
