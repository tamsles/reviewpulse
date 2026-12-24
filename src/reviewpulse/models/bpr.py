"""BPR matrix factorization in plain PyTorch (spec 03, MODEL-03; ADR-0009 D2).

score(u, i) = P[u] . Q[i]
loss = -mean(log sigmoid(s(u,i) - s(u,j))) + reg * mean(|P[u]|^2 + |Q[i]|^2 + |Q[j]|^2)
- positives: distinct (u, i) with is_positive in the train window
- negative j: uniform over items u has NOT reviewed in train (any rating).
  "Not reviewed" means unobserved, not disliked (C-12).
- P rows: users with >= 1 positive in train, sorted by user_key.
- Q rows: all eligible items, sorted by item_id. A release does not store this order;
  it is rebuilt from the Pop scores, so load_run() proves it before packaging.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from reviewpulse import ReviewPulseError
from reviewpulse.io_utils import write_text_lf

log = logging.getLogger(__name__)

MODEL_FILE = "model.pt"
ITEM_MAPPING_FILE = "item_mapping.json"  # training evidence in the MLflow run only
BPR_FORMAT = "reviewpulse.bpr.v2"
MAX_NEGATIVE_ROUNDS = 100


class BPRError(ReviewPulseError):
    """Raised for invalid BPR training state or model files."""


@dataclass(frozen=True)
class BPRConfig:
    dim: int = 64
    lr: float = 1e-3
    reg: float = 1e-4
    max_epochs: int = 50
    patience: int = 5
    batch_size: int = 4096
    seed: int = 42
    init_std: float = 0.1

    def __post_init__(self) -> None:
        for name in ("dim", "max_epochs", "patience", "batch_size"):
            if int(getattr(self, name)) < 1:
                raise BPRError(f"BPRConfig.{name} must be >= 1")
        if not (math.isfinite(self.lr) and self.lr > 0):
            raise BPRError("BPRConfig.lr must be a positive finite number")
        if not (math.isfinite(self.reg) and self.reg >= 0):
            raise BPRError("BPRConfig.reg must be a non-negative finite number")


def _weights(emb: torch.nn.Embedding) -> np.ndarray:
    return emb.weight.detach().numpy().copy()


class BPRModel:
    def __init__(self, user_keys: Sequence[str], items: Sequence[str], P, Q):
        self.user_index = {u: n for n, u in enumerate(user_keys)}
        self.item_index = {i: n for n, i in enumerate(items)}
        if len(self.user_index) != len(user_keys):
            raise BPRError("duplicate user_key in P rows")
        if P.ndim != 2 or len(P) != len(user_keys):
            raise BPRError(f"user embedding shape {P.shape} does not fit {len(user_keys)} users")
        if Q.shape != (len(items), P.shape[1]):
            raise BPRError(f"item embedding shape {Q.shape} != {(len(items), P.shape[1])}")
        self.P = np.ascontiguousarray(P, dtype=np.float32)
        self.Q = np.ascontiguousarray(Q, dtype=np.float32)
        self._items = tuple(items)

    # --- Recommender interface ------------------------------------------------

    def knows_user(self, user_key: str) -> bool:
        return user_key in self.user_index

    def score_items(self, user_key: str, item_ids: Sequence[str]) -> np.ndarray:
        u = self.user_index[user_key]
        if item_ids is not self._items:
            if item_ids != self._items:  # a subset or another order
                try:
                    rows = [self.item_index[i] for i in item_ids]
                except KeyError as exc:
                    raise BPRError(f"item {exc.args[0]!r} is not a BPR item") from exc
                return self.Q[rows] @ self.P[u]
            self._items = item_ids  # equal tuple: later calls only compare identity
        return self.Q @ self.P[u]  # common case: avoid copying Q for every user

    # --- training ---------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        key_fn: Callable[[str], str],
        cfg: BPRConfig,
        eval_fn: Callable[[BPRModel], float],
    ) -> BPRModel:
        """Train, calling `eval_fn` (validation NDCG@10) after every epoch.

        Stops after `patience` epochs without a strict improvement and returns the
        model with the weights of the best epoch.
        """
        items = sorted(set(train["item_id"]))
        item_index = {i: n for n, i in enumerate(items)}
        pos = train.loc[train["is_positive"], ["user_id", "item_id"]].drop_duplicates()
        if pos.empty:
            raise BPRError("no positive interactions in train")
        key_of = {u: key_fn(u) for u in pos["user_id"].unique()}
        user_index = {k: n for n, k in enumerate(sorted(key_of.values()))}
        if len(user_index) != len(key_of):
            raise BPRError("user_key collision")

        # user index for every train row of a mapped user (for negative exclusion)
        n_items = len(items)
        mapped = train[train["user_id"].isin(key_of.keys())]
        rev_u = mapped["user_id"].map(key_of).map(user_index).to_numpy(np.int64)
        rev_i = mapped["item_id"].map(item_index).to_numpy(np.int64)
        reviewed = np.unique(rev_u * n_items + rev_i)
        if (np.bincount(reviewed // n_items, minlength=len(user_index)) >= n_items).any():
            raise BPRError("a user reviewed every item; no negatives can be sampled")

        pu = pos["user_id"].map(key_of).map(user_index).to_numpy(np.int64)
        pi = pos["item_id"].map(item_index).to_numpy(np.int64)
        order = np.lexsort((pi, pu))  # deterministic sample order before shuffling
        pu, pi = pu[order], pi[order]

        rng = np.random.default_rng(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        P = torch.nn.Embedding(len(user_index), cfg.dim, sparse=True)
        Q = torch.nn.Embedding(n_items, cfg.dim, sparse=True)
        with torch.no_grad():
            P.weight.normal_(0.0, cfg.init_std, generator=gen)
            Q.weight.normal_(0.0, cfg.init_std, generator=gen)
        opt = torch.optim.SparseAdam(list(P.parameters()) + list(Q.parameters()), lr=cfg.lr)

        model = cls(list(user_index), items, _weights(P), _weights(Q))
        best = -math.inf
        best_weights = (model.P, model.Q)
        bad_epochs = 0

        for epoch in range(1, cfg.max_epochs + 1):
            perm = rng.permutation(len(pu))
            neg = sample_negatives(pu[perm], reviewed, n_items, rng)
            total, count = 0.0, 0
            for s in range(0, len(perm), cfg.batch_size):
                b = perm[s : s + cfg.batch_size]
                u = torch.from_numpy(pu[b])
                i = torch.from_numpy(pi[b])
                j = torch.from_numpy(neg[s : s + cfg.batch_size])
                pu_e, qi_e, qj_e = P(u), Q(i), Q(j)
                # BPR pairwise loss: the positive item should outscore the negative
                x_uij = (pu_e * qi_e).sum(1) - (pu_e * qj_e).sum(1)
                bpr = -F.logsigmoid(x_uij).mean()
                l2 = (pu_e.pow(2).sum(1) + qi_e.pow(2).sum(1) + qj_e.pow(2).sum(1)).mean()
                loss = bpr + cfg.reg * l2
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(b)
                count += len(b)
            epoch_loss = total / count
            if not math.isfinite(epoch_loss):
                raise BPRError(f"non-finite training loss at epoch {epoch}")
            # new arrays every epoch, so the best snapshot is never overwritten
            model.P, model.Q = _weights(P), _weights(Q)
            score = eval_fn(model)
            log.info("epoch %d loss=%.5f val_ndcg@10=%.5f", epoch, epoch_loss, score)
            if score > best:
                best, bad_epochs = score, 0
                best_weights = (model.P, model.Q)
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    break

        model.P, model.Q = best_weights
        return model

    # --- persistence --------------------------------------------------------------

    def save(self, directory: Path) -> None:
        """Write model.pt plus the item -> Q row mapping that load_run() checks."""
        torch.save(
            {
                "format": BPR_FORMAT,
                "P": torch.from_numpy(self.P),
                "Q": torch.from_numpy(self.Q),
                "user_keys": list(self.user_index),
            },
            directory / MODEL_FILE,
        )
        mapping = json.dumps(self.item_index, sort_keys=True) + "\n"
        write_text_lf(directory / ITEM_MAPPING_FILE, mapping)

    @classmethod
    def load(cls, path: Path, items: Sequence[str]) -> BPRModel:
        """Load model.pt; `items` must be in Q row order."""
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # torch raises several types for a corrupt file
            raise BPRError(f"cannot load BPR model: {exc}") from exc
        if not isinstance(state, dict) or state.get("format") != BPR_FORMAT:
            raise BPRError("not a reviewpulse BPR model file (or an old format)")
        return cls(state["user_keys"], items, state["P"].numpy(), state["Q"].numpy())

    @classmethod
    def load_run(cls, directory: Path, items: Sequence[str]) -> BPRModel:
        """Load a training run's artifacts after proving that Q rows follow `items`."""
        try:
            mapping = json.loads((directory / ITEM_MAPPING_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise BPRError(f"cannot read the item mapping of the run: {exc}") from exc
        if mapping != {item: row for row, item in enumerate(items)}:
            raise BPRError("the item mapping of the run does not match the expected Q row order")
        return cls.load(directory / MODEL_FILE, items)


def sample_negatives(
    users: np.ndarray, reviewed: np.ndarray, n_items: int, rng: np.random.Generator
) -> np.ndarray:
    """Uniform negatives, resampling any item the user reviewed in train.

    `reviewed` is the sorted array of user * n_items + item codes.
    """
    neg = rng.integers(0, n_items, size=len(users))
    todo = np.arange(len(users))
    for _ in range(MAX_NEGATIVE_ROUNDS):
        codes = users[todo] * n_items + neg[todo]
        pos = np.searchsorted(reviewed, codes)
        hit = (pos < len(reviewed)) & (reviewed[np.minimum(pos, len(reviewed) - 1)] == codes)
        todo = todo[hit]
        if todo.size == 0:
            return neg
        neg[todo] = rng.integers(0, n_items, size=todo.size)
    raise BPRError("negative sampling did not converge")
