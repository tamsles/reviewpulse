"""Popularity baseline (spec 03, MODEL-02).

score(i) = number of distinct users who rated i positively before train_end.
Items with only low ratings score 0 but stay recommendable (they are eligible).
"""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from reviewpulse import ReviewPulseError
from reviewpulse.io_utils import write_text_lf

POP_FILE = "pop.json"
POP_FORMAT = "reviewpulse.pop.v1"


class PopModelError(ReviewPulseError):
    """Raised when a Pop model file is invalid."""


class PopModel:
    def __init__(self, scores: dict[str, int], known_users: Collection[str] | None = None):
        self.scores = scores
        # None = knows everyone (offline evaluation, fallback). When serving a Pop
        # champion, known_users = users with history before train_end, so users without
        # history go through rank()'s fallback path and are flagged fallback_used=true.
        self.known_users = known_users
        # (item_ids, scores) of the last call; the scores are the same for every user
        self._cache: tuple[Sequence[str], np.ndarray] | None = None

    @classmethod
    def fit(cls, train: pd.DataFrame) -> PopModel:
        """Fit on the train window only (callers must not pass later data)."""
        items = sorted(set(train["item_id"]))
        pos = train.loc[train["is_positive"], ["user_id", "item_id"]].drop_duplicates()
        counts = pos.groupby("item_id").size()
        return cls({i: int(counts.get(i, 0)) for i in items})

    def knows_user(self, user_key: str) -> bool:
        return self.known_users is None or user_key in self.known_users

    def score_items(self, user_key: str, item_ids: Sequence[str]) -> np.ndarray:
        cache = self._cache
        if cache is not None and item_ids is cache[0]:
            return cache[1]
        values = np.array([self.scores.get(i, 0) for i in item_ids], dtype=np.float64)
        if isinstance(item_ids, tuple):  # only an immutable sequence is safe to remember
            self._cache = (item_ids, values)
        return values

    def save(self, directory: Path) -> Path:
        path = directory / POP_FILE
        payload = {"format": POP_FORMAT, "scores": self.scores}
        write_text_lf(path, json.dumps(payload, sort_keys=True, indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> PopModel:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PopModelError(f"cannot read Pop model: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("format") != POP_FORMAT:
            raise PopModelError("not a reviewpulse Pop model file")
        scores = payload.get("scores")
        if not isinstance(scores, dict) or not scores:
            raise PopModelError("Pop model has no scores")
        for item, s in scores.items():
            if isinstance(s, bool) or not isinstance(s, int) or s < 0:
                raise PopModelError(f"invalid Pop score for {item!r}: {s!r}")
        return cls(scores)
