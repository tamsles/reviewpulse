"""T06: BPR (REC-T02, REC-T03, REC-T06) plus negative-sampling counterexamples."""

import itertools
import json
import logging
import subprocess
import sys

import numpy as np
import pytest

from reviewpulse.evaluation.evaluator import build_context, evaluate
from reviewpulse.models.bpr import BPRConfig, BPRError, BPRModel, sample_negatives
from reviewpulse.models.pop import PopModel
from reviewpulse.ranking import ItemSpace, RankingError, rank

ITEM = "synthetic-item-"
CFG = BPRConfig(dim=8, lr=0.05, reg=1e-4, max_epochs=2, batch_size=2, seed=7)


def _key(u):
    return "key-" + u


def _increasing():
    """An eval_fn that improves every epoch, so the last epoch is kept."""
    epochs = itertools.count(1)
    return lambda model: next(epochs)


def _fit(golden, cfg=CFG, eval_fn=None):
    return BPRModel.fit(golden["frames"]["train"], _key, cfg, eval_fn or _increasing())


# --- REC-T02: trains on fixture with finite loss ------------------------------


def test_rec_t02_trains_two_epochs_finite_loss(golden, caplog):
    with caplog.at_level(logging.INFO, logger="reviewpulse"):
        model = _fit(golden)
    losses = [record.args[1] for record in caplog.records]
    assert len(losses) == 2 and np.isfinite(losses).all()
    assert np.isfinite(model.P).all() and np.isfinite(model.Q).all()


def test_bpr_mappings(golden):
    model = _fit(golden)
    # users with >= 1 positive in train: u1 (a, b), u2 (a), u3 (c)
    assert set(model.user_index) == {"key-synthetic-u1", "key-synthetic-u2", "key-synthetic-u3"}
    # all eligible items, including d which only has a 1-star review
    assert set(model.item_index) == {ITEM + x for x in "abcd"}
    assert model.P.shape == (3, 8) and model.Q.shape == (4, 8)


def test_bpr_user_with_only_low_ratings_not_mapped(golden):
    train = golden["frames"]["train"].copy()
    low = train[train.user_id == "synthetic-u3"].copy()
    low["user_id"], low["rating"], low["is_positive"] = "synthetic-u8", 1.0, False
    import pandas as pd

    model = BPRModel.fit(pd.concat([train, low]), _key, CFG, _increasing())
    assert not model.knows_user("key-synthetic-u8")


def test_bpr_training_is_deterministic(golden):
    a = _fit(golden)
    b = _fit(golden)
    np.testing.assert_array_equal(a.P, b.P)
    np.testing.assert_array_equal(a.Q, b.Q)


def test_bpr_early_stopping_keeps_best_epoch(golden):
    scores = iter([0.5, 0.9, 0.1, 0.1, 0.1, 0.1])
    cfg = BPRConfig(dim=8, lr=0.05, max_epochs=10, patience=3, batch_size=2, seed=7)
    snapshots = []

    def eval_fn(m):
        snapshots.append((m.P.copy(), m.Q.copy()))
        return next(scores)

    model = _fit(golden, cfg, eval_fn)
    assert len(snapshots) == 5  # stopped after 3 epochs without improvement
    np.testing.assert_array_equal(model.P, snapshots[1][0])  # epoch 2 was the best
    np.testing.assert_array_equal(model.Q, snapshots[1][1])
    assert not np.array_equal(model.P, snapshots[-1][0])


def test_bpr_evaluates_with_shared_evaluator(golden):
    f = golden["frames"]
    ctx = build_context(f["train"], f["valid"], golden["protocol"], key_fn=_key)
    model = _fit(golden)
    pop = PopModel.fit(f["train"])
    assert all(model.knows_user(u["user_key"]) for u in ctx.users)
    assert 0.0 <= evaluate(ctx, model, pop)["ndcg_at_10"] <= 1.0


# --- negative sampling counterexamples ---------------------------------------


def test_negatives_never_reviewed_items_including_low_ratings():
    n_items = 5
    # user 0 reviewed items 0..3 (some could be low-rated); only item 4 is a valid negative
    reviewed = np.array(sorted([0 * n_items + i for i in range(4)] + [1 * n_items + 2]))
    users = np.array([0] * 200 + [1] * 200)
    neg = sample_negatives(users, reviewed, n_items, np.random.default_rng(0))
    assert (neg[:200] == 4).all()
    assert not (neg[200:] == 2).any()
    assert set(neg[200:]) == {0, 1, 3, 4}


def test_bpr_negatives_exclude_low_rated_train_items(golden, monkeypatch):
    import reviewpulse.models.bpr as bpr_mod

    captured = []
    real = bpr_mod.sample_negatives

    def spy(users, reviewed, n_items, rng):
        out = real(users, reviewed, n_items, rng)
        captured.append((users.copy(), out.copy()))
        return out

    monkeypatch.setattr(bpr_mod, "sample_negatives", spy)
    model = _fit(golden)
    inv_items = {v: k for k, v in model.item_index.items()}
    inv_users = {v: k for k, v in model.user_index.items()}
    train = golden["frames"]["train"]
    reviewed = {(_key(u), i) for u, i in zip(train.user_id, train.item_id, strict=True)}
    for users, negs in captured:
        for u, j in zip(users, negs, strict=True):
            assert (inv_users[u], inv_items[j]) not in reviewed
    # u2 rated c with 2 stars: c must never be u2's negative
    assert all(
        inv_items[j] != ITEM + "c"
        for users, negs in captured
        for u, j in zip(users, negs, strict=True)
        if inv_users[u] == "key-synthetic-u2"
    )


def test_negative_sampling_impossible_raises(golden):
    import pandas as pd

    train = golden["frames"]["train"]
    full = train.copy()
    rows = [
        dict(full.iloc[0], user_id="synthetic-u9", item_id=ITEM + x, is_positive=True)
        for x in "abcd"
    ]
    with pytest.raises(BPRError, match="every item"):
        BPRModel.fit(pd.concat([train, pd.DataFrame(rows)]), _key, CFG, _increasing())


# --- REC-T03: save -> new process load -> identical top-10 --------------------

LOAD_SCRIPT = """
import json, sys
from pathlib import Path
from reviewpulse.models.bpr import BPRModel
from reviewpulse.models.pop import PopModel
from reviewpulse.ranking import ItemSpace, rank
d = Path(sys.argv[1])
pop = PopModel.load(d / "pop.json")
space = ItemSpace.from_items(pop.scores)
m = BPRModel.load_run(d, space.items)
out = {}
for user in json.loads(sys.argv[2]):
    r = rank(m, user, [], space, pop, k=10)
    out[user] = [r.item_ids, r.scores, r.fallback]
print(json.dumps(out))
"""


def test_rec_t03_save_load_new_process_same_top10(golden, tmp_path):
    model = _fit(golden)
    pop = PopModel.fit(golden["frames"]["train"])
    model.save(tmp_path)
    pop.save(tmp_path)
    users = ["key-synthetic-u1", "key-synthetic-u2", "key-unknown"]
    space = ItemSpace.from_items(model.item_index)
    expected = {}
    for u in users:
        r = rank(model, u, [], space, pop, k=10)
        expected[u] = [r.item_ids, r.scores, r.fallback]
    proc = subprocess.run(
        [sys.executable, "-c", LOAD_SCRIPT, str(tmp_path), json.dumps(users)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == expected
    assert expected["key-unknown"][2] is True


def test_bpr_load_run_rejects_swapped_rows(golden, tmp_path):
    """Same keys, same indices 0..n-1, but two items point at each other's row."""
    model = _fit(golden)
    model.save(tmp_path)
    items = sorted(model.item_index)
    BPRModel.load_run(tmp_path, items)
    mapping = json.loads((tmp_path / "item_mapping.json").read_text())
    a, b = items[:2]
    mapping[a], mapping[b] = mapping[b], mapping[a]
    (tmp_path / "item_mapping.json").write_text(json.dumps(mapping))
    with pytest.raises(BPRError, match="row order"):
        BPRModel.load_run(tmp_path, items)


def test_bpr_load_rejects_wrong_shapes(golden, tmp_path):
    model = _fit(golden)
    model.save(tmp_path)
    with pytest.raises(BPRError, match="item embedding shape"):
        BPRModel.load(tmp_path / "model.pt", [*model.item_index, "one-more-item"])
    with pytest.raises(BPRError, match="user embedding shape"):
        BPRModel(["k"], list(model.item_index), model.P, model.Q)
    with pytest.raises(BPRError, match="item embedding shape"):
        BPRModel(list(model.user_index), list(model.item_index), model.P, model.Q[:, :4])
    with pytest.raises(BPRError, match="duplicate"):
        BPRModel(["k", "k", "l"], list(model.item_index), model.P, model.Q)


def test_bpr_load_rejects_missing_or_corrupt_file(tmp_path):
    with pytest.raises(BPRError):
        BPRModel.load(tmp_path / "model.pt", ["a"])
    (tmp_path / "model.pt").write_bytes(b"not a torch file")
    with pytest.raises(BPRError):
        BPRModel.load(tmp_path / "model.pt", ["a"])


# --- REC-T06: NaN / Inf scores raise ------------------------------------------


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rec_t06_non_finite_scores_raise(golden, bad):
    model = _fit(golden)
    pop = PopModel.fit(golden["frames"]["train"])
    model.Q[model.item_index[ITEM + "c"], 0] = bad
    space = ItemSpace.from_items(model.item_index)
    with pytest.raises(RankingError, match="non-finite"):
        rank(model, "key-synthetic-u1", [], space, pop, k=10)


def test_rec_t06_non_finite_loss_raises(golden):
    cfg = BPRConfig(dim=8, lr=0.05, max_epochs=2, batch_size=2, seed=7, init_std=float("inf"))
    with pytest.raises(BPRError, match="non-finite"):
        _fit(golden, cfg)


@pytest.mark.parametrize(
    "kwargs", [{"lr": float("nan")}, {"lr": 0.0}, {"reg": -1.0}, {"dim": 0}, {"patience": 0}]
)
def test_bpr_config_rejects_invalid_values(kwargs):
    with pytest.raises(BPRError):
        BPRConfig(**kwargs)


def test_score_items_fast_path_matches_reordered_items(golden):
    model = _fit(golden)
    items = tuple(sorted(model.item_index))
    shuffled = tuple(reversed(items))
    u = "key-synthetic-u1"
    fast = model.score_items(u, items)
    slow = model.score_items(u, shuffled)
    np.testing.assert_allclose(fast, slow[::-1], rtol=1e-6)
    np.testing.assert_allclose(fast, model.Q @ model.P[model.user_index[u]], rtol=1e-6)
    subset = (items[2], items[0])  # scores follow the given order
    np.testing.assert_allclose(model.score_items(u, subset), [fast[2], fast[0]], rtol=1e-6)
    with pytest.raises(BPRError, match="not a BPR item"):
        model.score_items(u, ("unknown-item",))
