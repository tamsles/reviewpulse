"""T04: rank() + evaluator. Golden-case tests."""

import copy
import math

import numpy as np
import pandas as pd
import pytest

from conftest import short
from reviewpulse.evaluation.evaluator import EvaluationError, build_context, evaluate
from reviewpulse.evaluation.protocol import ProtocolError
from reviewpulse.io_utils import sha256_json
from reviewpulse.models.bpr import BPRModel
from reviewpulse.models.pop import PopModel
from reviewpulse.ranking import ItemSpace, RankingError, rank

ITEM = "synthetic-item-"


class StubModel:
    """Fixed per-item scores; optionally only knows some users."""

    def __init__(self, scores: dict[str, float], known=None):
        self._scores = scores
        self._known = known

    def knows_user(self, user_key):
        return self._known is None or user_key in self._known

    def score_items(self, user_key, item_ids):
        return np.array([self._scores.get(i, 0.0) for i in item_ids], dtype=float)


# Hand-computed Pop scores for the golden train window: a=2, b=1, c=1, d=0
GOLDEN_POP = StubModel({ITEM + "a": 2, ITEM + "b": 1, ITEM + "c": 1, ITEM + "d": 0})


def _eval(golden, window, model=GOLDEN_POP, fallback=GOLDEN_POP, protocol=None):
    f = golden["frames"]
    ctx = build_context(f["train"], f[window], protocol or golden["protocol"], key_fn=lambda u: u)
    return ctx, evaluate(ctx, model, fallback)


def _relevant(ctx):
    return {u["user_key"]: short(sorted(u["relevant"])) for u in ctx.users}


# --- TE-T07: golden case ----------------------------------------------------


def test_te_t07_golden_validation(golden):
    ctx, ev = _eval(golden, "valid")
    assert short(ctx.space.items) == ["a", "b", "c", "d"]
    assert ev["ndcg_at_10"] == pytest.approx(1.0, abs=1e-9)
    assert ev["recall_at_10"] == pytest.approx(1.0, abs=1e-9)
    assert ev["valid_user_count"] == 2
    # u3 rated a with 3 stars: active in the window, but nothing relevant
    assert _relevant(ctx) == {"synthetic-u1": ["c"], "synthetic-u2": ["b"]}
    # u1 -> c, d ; u2 -> b, d ; covered {b, c, d} of 4 eligible
    assert ev["coverage_at_10"] == pytest.approx(3 / 4, abs=1e-9)


def test_te_t07_golden_test(golden):
    ctx, ev = _eval(golden, "test")
    assert ev["ndcg_at_10"] == pytest.approx(1 / math.log2(3), abs=1e-9)
    assert ev["ndcg_at_10"] == pytest.approx(0.6309, abs=1e-4)
    assert ev["recall_at_10"] == pytest.approx(1.0, abs=1e-9)
    assert ev["valid_user_count"] == 1
    # u1 -> a is already seen; u4 has no history and e is not eligible
    assert _relevant(ctx) == {"synthetic-u2": ["d"]}
    assert "synthetic-u4" not in ctx.seen  # test-only users are not warm (TE-T03)


def test_te_t07_golden_rank_lists(golden):
    ctx, _ = _eval(golden, "valid")
    u1 = rank(GOLDEN_POP, "synthetic-u1", ctx.seen["synthetic-u1"], ctx.space, GOLDEN_POP, k=10)
    u2 = rank(GOLDEN_POP, "synthetic-u2", ctx.seen["synthetic-u2"], ctx.space, GOLDEN_POP, k=10)
    assert short(u1.item_ids) == ["c", "d"]
    assert short(u2.item_ids) == ["b", "d"]
    assert u1.candidate_count == 2


def test_test_seen_stops_at_train_end(golden):
    # EVAL-01.6: valid-window reviews are NOT added to seen for the test split
    ctx, _ = _eval(golden, "test")
    assert short(sorted(ctx.seen["synthetic-u1"])) == ["a", "b"]  # c (valid) not included


# --- TE-T08: low-rated seen items never recommended -------------------------


def test_te_t08_low_rated_seen_items_excluded(golden):
    ctx, _ = _eval(golden, "valid")
    # give the low-rated items the highest scores to make the test meaningful
    model = StubModel({ITEM + "c": 100, ITEM + "d": 100, ITEM + "a": 1, ITEM + "b": 1})
    u2 = rank(model, "synthetic-u2", ctx.seen["synthetic-u2"], ctx.space, GOLDEN_POP, k=10)
    u3 = rank(model, "synthetic-u3", ctx.seen["synthetic-u3"], ctx.space, GOLDEN_POP, k=10)
    assert ITEM + "c" not in u2.item_ids  # u2 rated c with 2 stars
    assert ITEM + "d" not in u3.item_ids  # u3 rated d with 1 star
    assert ITEM + "c" not in u3.item_ids  # u3 rated c with 5 stars


# --- EVAL-T01: |rel| = 0 users ------------------------------------------------


def test_eval_t01_no_relevance_users_not_averaged(golden):
    # u3 has no relevance in valid; if it were averaged as 0 the mean would be 2/3
    _, ev = _eval(golden, "valid")
    assert ev["valid_user_count"] == 2
    assert ev["ndcg_at_10"] == pytest.approx(1.0)


# --- EVAL-T02: invalid metrics / no valid users -------------------------------


def test_eval_t02_zero_valid_users_raises(golden):
    f = golden["frames"]
    empty = f["valid"].iloc[0:0]
    ctx = build_context(f["train"], empty, golden["protocol"], key_fn=lambda u: u)
    with pytest.raises(EvaluationError, match="valid users"):
        evaluate(ctx, GOLDEN_POP, GOLDEN_POP)


def test_eval_t02_nan_scores_raise(golden):
    nan_model = StubModel({ITEM + "a": float("nan")})
    with pytest.raises((EvaluationError, RankingError)):
        _eval(golden, "valid", model=nan_model)


def test_eval_t02_nan_metric_raises(golden, monkeypatch):
    import reviewpulse.evaluation.evaluator as ev_mod

    monkeypatch.setattr(ev_mod, "_ndcg", lambda hits, n_rel, k: float("nan"))
    with pytest.raises(EvaluationError, match="not finite"):
        _eval(golden, "valid")


# --- REC-T04: no seen, no duplicates, contiguous ranks ------------------------


def test_rec_t04_rank_invariants():
    items = [f"i{n:03d}" for n in range(50)]
    space = ItemSpace.from_items(items)
    rng = np.random.default_rng(0)
    scores = {i: float(s) for i, s in zip(items, rng.integers(0, 5, 50), strict=True)}
    model = StubModel(scores)
    seen = {"i001", "i010", "i020", "not-eligible"}
    res = rank(model, "u", seen, space, model, k=10)
    assert len(res.item_ids) == 10
    assert not set(res.item_ids) & seen
    assert len(set(res.item_ids)) == 10
    assert res.candidate_count == 47
    # sorted by score desc, ties by item_id asc
    pairs = list(zip(res.scores, res.item_ids, strict=True))
    assert pairs == sorted(pairs, key=lambda p: (-p[0], p[1]))


def test_rec_t04_k_larger_than_candidates():
    space = ItemSpace.from_items(["b", "a", "c"])
    assert space.items == ("a", "b", "c")
    m = StubModel({"a": 1, "b": 1, "c": 1})
    res = rank(m, "u", {"b"}, space, m, k=10)
    assert res.item_ids == ["a", "c"]


@pytest.mark.parametrize("k", [0, -1])
def test_rec_t04_invalid_k(k):
    space = ItemSpace.from_items(["a"])
    m = StubModel({"a": 1})
    with pytest.raises(RankingError):
        rank(m, "u", set(), space, m, k=k)


def test_rank_all_items_seen_is_a_normal_empty_result():
    space = ItemSpace.from_items(["a", "b"])
    m = StubModel({"a": 1, "b": 2})
    res = rank(m, "u", {"a", "b"}, space, m, k=3)
    assert (res.item_ids, res.scores, res.candidate_count, res.fallback) == ([], [], 0, False)


def test_rank_rejects_wrong_length_scores():
    class Short(StubModel):
        def score_items(self, user_key, item_ids):
            return np.zeros(len(item_ids) - 1)

    space = ItemSpace.from_items(["a", "b"])
    with pytest.raises(RankingError, match="scores for 2 items"):
        rank(Short({}), "u", set(), space, StubModel({}), k=1)


# --- REC-T05: unknown users fall back to Pop ----------------------------------


def test_rec_t05_unknown_user_falls_back(golden):
    ctx, _ = _eval(golden, "valid")
    bpr_like = StubModel({ITEM + "d": 9}, known={"synthetic-u1"})
    known = rank(bpr_like, "synthetic-u1", ctx.seen["synthetic-u1"], ctx.space, GOLDEN_POP, k=10)
    unknown = rank(bpr_like, "synthetic-u2", ctx.seen["synthetic-u2"], ctx.space, GOLDEN_POP, k=10)
    assert not known.fallback and short(known.item_ids) == ["d", "c"]
    assert unknown.fallback and short(unknown.item_ids) == ["b", "d"]


def test_rec_t05_unknown_user_is_evaluated_with_the_fallback(golden):
    # u1 knows only d and misses c at rank 1; u2 falls back to Pop and hits b at rank 1
    bpr_like = StubModel({ITEM + "d": 9}, known={"synthetic-u1"})
    _, ev = _eval(golden, "valid", model=bpr_like)
    assert ev["ndcg_at_10"] == pytest.approx((1 / math.log2(3) + 1.0) / 2)


def test_fallback_model_must_know_everyone(golden):
    picky = StubModel({}, known=set())
    with pytest.raises(RankingError, match="fallback"):
        _eval(golden, "valid", model=picky, fallback=picky)


# --- protocol -----------------------------------------------------------------


def test_protocol_hash_ignores_key_order(golden):
    p = golden["protocol"]
    reordered = dict(reversed(list(p.items())))
    assert sha256_json(p) == sha256_json(reordered)
    changed = dict(p, topk=20)
    assert sha256_json(p) != sha256_json(changed)


@pytest.mark.parametrize(
    "key,value",
    [
        ("seen_item_policy", "positive_only"),
        ("ranking_mode", "sampled"),
        ("tie_break", "random"),
        ("observed_history_policy", "train_and_valid"),
    ],
)
def test_protocol_rejects_unimplemented_policies(golden, key, value):
    p = copy.deepcopy(golden["protocol"])
    p[key] = value
    with pytest.raises(ProtocolError):
        _eval(golden, "valid", protocol=p)


def test_ground_truth_hash_is_model_independent(golden):
    a, _ = _eval(golden, "valid")
    b, _ = _eval(golden, "valid", model=StubModel({}))
    assert a.ground_truth_sha256 == b.ground_truth_sha256
    t, _ = _eval(golden, "test")
    assert t.ground_truth_sha256 != a.ground_truth_sha256
    # independent of the user-key secret, so runs stay comparable
    f = golden["frames"]
    keyed = build_context(f["train"], f["valid"], golden["protocol"], key_fn=lambda u: "k" + u)
    assert keyed.ground_truth_sha256 == a.ground_truth_sha256


# --- hand-made weights (task T1 / T2): rows of P are k1, k2; rows of Q are a, b, c, d ----


@pytest.fixture
def hand(golden):
    columns = ["user_id", "item_id", "is_positive"]
    train = pd.DataFrame(
        [
            ("u1", "a", True),
            ("u1", "c", False),
            ("u2", "a", True),
            ("u2", "b", True),
            ("u3", "d", False),
        ],
        columns=columns,
    )
    valid = pd.DataFrame(
        [
            (u, i, True)
            for u, i in [("u1", "a"), ("u1", "b"), ("u1", "x"), ("u2", "c"), ("u4", "a")]
        ],
        columns=columns,
    )
    P = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float32)
    Q = np.array([[1.0, 0.0], [0.75, 0.0], [0.0, 0.25], [0.25, 0.75]], dtype=np.float32)
    ctx = build_context(train, valid, golden["protocol"], key_fn=lambda u: u.replace("u", "k"))
    return ctx, BPRModel(["k1", "k2"], list("abcd"), P, Q), PopModel.fit(train)


def test_t1_hand_weights_ranking(hand):
    ctx, bpr, pop = hand
    assert pop.scores == {"a": 2, "b": 1, "c": 0, "d": 0}
    np.testing.assert_array_equal(bpr.score_items("k1", ctx.space.items), [1, 0.75, 0.125, 0.625])
    r = rank(bpr, "k1", {"a", "c"}, ctx.space, pop, k=1)
    assert (r.item_ids, r.scores, r.candidate_count, r.fallback) == (["b"], [0.75], 2, False)
    # k3 has history but no positive, so no P row: Pop scores, still without the seen d
    r = rank(bpr, "k3", {"d"}, ctx.space, pop, k=10)
    assert (r.item_ids, r.candidate_count, r.fallback) == (["a", "b", "c"], 3, True)
    r = rank(pop, "nobody", set(), ctx.space, pop, k=10)
    assert r.item_ids == ["a", "b", "c", "d"]  # c and d tie at 0: item_id order


def test_t2_hand_weights_metrics(hand):
    ctx, bpr, pop = hand
    assert [(u["user_key"], sorted(u["relevant"])) for u in ctx.users] == [
        ("k1", ["b"]),
        ("k2", ["c"]),
    ]
    metrics = evaluate(ctx, bpr, pop)
    assert metrics == pytest.approx(
        {
            "ndcg_at_10": 0.8154648768,
            "recall_at_10": 1.0,
            "coverage_at_10": 0.75,
            "valid_user_count": 2,
        },
        abs=1e-9,
    )
    assert evaluate(ctx, pop, pop)["ndcg_at_10"] == pytest.approx(1.0, abs=1e-9)
