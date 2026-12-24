# ReviewPulse Design

This document describes what the system guarantees and how each guarantee is enforced. The real-data numbers are in [`reports/experiment.md`](../reports/experiment.md); they were produced by the v1.2 format, which this version refuses to mix with its own (see section 10). Machine-readable contracts are in [`schemas/`](schemas/).

## 1. Invariants

Every rule below is backed by at least one test.

| ID | Rule | Enforced by |
|---|---|---|
| C-01 | Training data, features and seen-item sets use only data before `train_end`. | Future-injection test: adding a later review leaves the train and valid file hashes unchanged. |
| C-02 | Mappings, Pop scores and thresholds come from the train window only. Tuning uses validation; test is evaluated once, after the config is frozen. | `freeze-test` / `evaluate-test`, `reports/`, integrity tests in CI |
| C-03 | Compared models must share the same split, protocol and ground truth (three hashes). | BPR and its Pop baseline are scored in one context; the gate rejects a champion comparison with `SPLIT_MISMATCH` |
| C-04 | Model, seen set and Pop scores (which define the eligible set and the fallback) ship in one release bundle and are hash-checked on load. | A swapped item row stops packaging; a changed file stops loading |
| C-05 | The gate reads only the validation block of the release manifest and has no score argument. | `gate(release_id)` signature |
| C-06 | The champion changes only through a compare-and-swap (CAS) on `version_counter`. A failed CAS changes nothing. | Concurrency and stale-version tests |
| C-07 | The service reports the release it actually loaded, not the latest champion on disk. | `/ready` test after a promotion without restart |
| C-08 | With no champion the service still starts; `/ready` returns 503; nothing loads at import time. | Startup tests |
| C-09 | Runs, logs, events and release bundles contain no raw `user_id` and no review text. Events contain no user identifier at all. | Scanning tests over all artifacts |
| C-10 | Promotion and rollback are dry-run by default; only `--execute` writes. | Dry-run test |
| C-11 | CI is offline and deterministic and uses only a synthetic fixture. | CI configuration |
| C-12 | Honest wording: a rated review is not a purchase, a missing review is not a negative, offline NDCG is not online CTR, and a losing model is reported as losing. | Report review |

## 2. Data and time split

- **Source**: one category of Amazon Reviews'23 (`All_Beauty`). Only the download script and configs are committed.
- **Contract**: `user_id` non-empty, `parent_asin` used as `item_id`, `rating` finite in [1, 5], timestamp unit declared explicitly in `configs/source.yaml` (a missing unit is an error). Any invalid row fails the whole batch.
- **Normalization**: exact duplicates `(user_id, item_id, event_time, rating)` are dropped. `is_positive = rating >= 4.0`. This is a positive review, not a click or purchase label.
- **Global time split**, all windows half-open: train `< train_end`, valid `[train_end, valid_end)`, test `[valid_end, test_end)`. Later records are dropped. No k-core or other filtering; low ratings stay, because they are history.
- **Output**: `reviewpulse data prepare` writes three parquet files with `user_id, item_id, event_time_utc, is_positive`, then `manifest.json` with the boundaries, the evaluation protocol and the SHA-256 of each file. The windows do not depend on input row order.
- **Verified reads**: every consumer uses `read_window(split_dir, name)`, which opens one window and checks the bytes it parses. Training reads train and valid, packaging reads train, the final evaluation reads train and test.
- **Validation identity**: `split_sha256` hashes the train and valid file hashes with `train_end` and `valid_end`, so a changed label or boundary makes results incomparable.

## 3. Offline evaluation protocol

Let `C = train_end` and `W` be the evaluation window.

1. **seen(u)**: every item `u` reviewed before `C`, with any rating, low ratings included. These items are never recommended.
2. **eligible**: items with at least one review before `C`.
3. **Ground truth** `rel(u, W)` = items `u` reviewed positively in `W`, minus `seen(u)`, intersected with `eligible`.
4. **Valid user**: has any review before `C` and `|rel| >= 1`. Users with `|rel| = 0` are excluded from the average.
5. Valid users the model does not know are scored by Pop.
6. For the test window, `seen(u)` still stops at `C`. Validation reviews are not added to it.

**Metrics**: NDCG@10 (binary relevance) and Recall@10 (denominator `|rel|`), both averaged per user. Coverage@10 = distinct items in all top-10 lists / `|eligible|`. Ranking is **full ranking** over `eligible - seen(u)`, with no sampled negatives. Ties are broken by `item_id` ascending. The evaluator raises an error on NaN metrics or zero valid users instead of returning 0.

**One ranking function**: offline evaluation and the API call the same `rank()` (`src/reviewpulse/ranking.py`), so filtering, tie-breaking and fallback cannot drift apart.

### Golden case (hand-computed, tested exactly)

Data: [`tests/fixtures/synthetic_reviews.jsonl`](../tests/fixtures/synthetic_reviews.jsonl). Split: `train_end=2023-01-01`, `valid_end=2023-04-01`, `test_end=2023-07-01`.

- Train: u1: a(5), b(4); u2: a(4), c(2); u3: c(5), d(1). seen: u1={a,b}, u2={a,c}, u3={c,d}; eligible={a,b,c,d}.
- Pop scores (distinct positive reviewers before `C`): a=2, b=1, c=1, d=0, so the order is a, b, c, d (b and c tie, broken by id).

| Window | Outcome for Pop |
|---|---|
| validation | u1 rel={c}, candidates c,d, hit at rank 1. u2 rel={b}, candidates b,d, hit at rank 1. u3 rated a with 3, so rel is empty and u3 is excluded. NDCG@10 = 1.0, Recall@10 = 1.0, 2 valid users. |
| test | u1 rates a with 5: already seen, so not relevant. u4 rates e with 4: u4 has no history and e is cold. u2 rates d with 5: rel={d}, candidates b,d, hit at rank 2. NDCG@10 = 1/log2(3) ~ 0.6309, Recall@10 = 1.0, 1 valid user. |

Items a user rated low during training never appear as candidates (u2's c, u3's d).

## 4. Models

Both models implement `score_items(user_key, item_ids)` and `knows_user(user_key)`. Filtering, top-K and fallback are done by `rank()`.

- **Pop**: score = number of distinct users who reviewed the item positively before `C`. It is deterministic, has no parameters, and is both the cold-start fallback and the gate baseline.
- **BPR** (plain PyTorch, about 100 lines): `s(u,i) = P[u] . Q[i]`. Positives are the train-window positive pairs. For each positive, one negative is sampled uniformly from items the user never reviewed in train. Loss: `-mean(log sigmoid(s(u,i) - s(u,j))) + reg * (|P[u]|^2 + |Q[i]|^2 + |Q[j]|^2)`. The grid is `dim {32,64}` x `lr {1e-3,5e-3}` x `reg {1e-5,1e-4}`, with early stopping on validation NDCG@10 (patience 5, up to 50 epochs) and a fixed seed. A negative only means "not observed", not "disliked".
- One `train` call fits Pop, builds the validation context and scores the Pop baseline once; all grid configs share them.
- Every config is an MLflow run: params hold the three hashes, the key fingerprint, git commit and dirty flag; metrics hold the validation result (BPR also the Pop NDCG from the same context and the per-epoch curve); artifacts hold the model, the Pop scores and, for BPR, `item_mapping.json` as evidence of the Q row order.

## 5. Release bundle

```text
releases/<release_id>/
  manifest.json        # src/reviewpulse/schemas/release-manifest.v2.schema.json
  pop.json             # all scores, zeros included = eligible items + fallback ranking
  seen_items.json      # user_key -> every item reviewed before C
  model.pt             # BPR only: P, Q and the user_keys of the P rows
```

- Nothing that can be derived is stored: the item order is `sorted(pop scores)`, and the release id is computed from the manifest. Before the training item mapping is dropped, packaging compares it row by row with that order and refuses any difference.
- `user_key = HMAC-SHA256(RP_USER_KEY, user_id)`. The key comes from the environment only. The manifest stores a 16-hex-character key fingerprint, so a wrong key is detected at startup.
- Every file has a sha256 in the manifest. `release_id = "rel-" + sha256(canonical manifest)[:12]` is the directory name and is recomputed on load.
- The loader is shared by the service and the gate. It fails with `BundleInvalid(reason)` on a missing file, hash mismatch, mapping/model shape mismatch, missing or wrong key, or a failed smoke inference (one unknown user, and one known user who still has candidates).
- The manifest is marked dirty if training or packaging ran on a dirty or unknown tree. Such a build can be packaged for development, but the gate always rejects it; committing later does not clean an old run.

## 6. Quality gate

The only input is `release_id`. Checks run in order and the first failure rejects:

| # | Check | Reason on failure |
|---|---|---|
| 1 | Bundle loads completely; its metrics are finite and within [0, 1] | `BUNDLE_INVALID` |
| 2 | `git_dirty == false` | `DIRTY_BUILD` |
| 3 | `ndcg_at_10 >= min_abs_ndcg` | `BELOW_MIN` |
| 4 | Non-Pop only: `ndcg > pop_ndcg + min_improvement`, with the Pop score bound to the same run | `NOT_BETTER_THAN_POP` |
| 5 | If a champion exists: same split, protocol and ground-truth hashes, and `ndcg >= champion_ndcg - max_regression` | `SPLIT_MISMATCH` / `REGRESSION` |

Pop is exempt from check 4 because it is the baseline. So when BPR loses to Pop, Pop can still be promoted and the service stays up. Thresholds live in `configs/quality.yaml`; their rationale is in the experiment report. A missing or illegal threshold is an error; 0 is a valid threshold. The decision (`status`, `reason`, `champion_version`) is returned and not stored, so a past rejection cannot be replayed from the registry. Release directories are never modified after packaging.

## 7. Promotion and rollback

```sql
CREATE TABLE release_history (
  version_counter INTEGER PRIMARY KEY,
  release_id TEXT NOT NULL
);
```

- The table holds successful switches only; the row with the highest version is the champion. Dry runs, rejections and conflicts write nothing.
- `promote(release_id, expected_version, execute=False)`: run the gate. If it fails, the result is `REJECTED`. Without `execute` the result is `DRY_RUN`. With `execute`, the version seen by the gate must equal `expected_version`; then one `BEGIN IMMEDIATE` transaction reads the latest version, compares it again and inserts `expected_version + 1`. A mismatch is `CONFLICT`; otherwise `PROMOTED`.
- A missing file or an empty table means "nothing released yet". A damaged database or another table structure is an error, never an empty champion.
- **Why a version counter and not the release ID**: after A -> B -> A the release ID is A again, so comparing IDs cannot see that anything changed (the ABA problem). The counter only grows, so a request holding a stale version always gets `CONFLICT`.
- `rollback` uses the same CAS. The target must have been promoted before and must still load. Status: `ROLLED_BACK`.
- Promotion only records the new champion. The service picks up the new release after a restart, and `GET /ready` shows `loaded_release_id` to confirm it.

## 8. Serving and monitoring

- FastAPI loads the champion in `lifespan`, never at import. If there is no champion, `/ready` returns 503 `NO_CHAMPION`. If the registry is unusable, the reason is `REGISTRY_INVALID`. If loading fails, it is `BUNDLE_INVALID`, `USER_KEY_UNAVAILABLE` or `SMOKE_FAILED`, and **does not fall back to another release**. The service runs a single worker and has no hot reload.
- `GET /health`, `GET /ready`, `POST /v1/recommend` (`{"user_id", "top_k"}`). See [`schemas/openapi.v1.yaml`](schemas/openapi.v1.yaml).
- `user_id` must be non-blank and at most 128 characters; `top_k` is 1..50. Unknown users get the Pop fallback with `fallback_used=true`. Seen items are excluded, results are unique, ranks are contiguous, and scores are ranking scores, not probabilities. If no candidates remain, the response is 200 with `items=[]` and `empty_reason="NO_CANDIDATES"`.
- Errors use one `ApiError` shape: 422 `INVALID_ARGUMENT` (including malformed JSON), 503 `MODEL_NOT_READY`, 500 `INTERNAL_ERROR`.
- Every recommend request, errors included, writes an event to `state/events.db` with seven fields: time, loaded release, source, HTTP status, latency, fallback flag and number of returned items (the last two are null when there is no result). If writing an event fails, the response still succeeds.
- `reviewpulse monitor summary` reports request count, 4xx/5xx, p50/p95 latency, fallback rate and empty rate per release and source. A group with fewer than 20 events is marked `INSUFFICIENT_DATA` and its statistics are null. Online recommendation quality is not measured, because there are no impressions or clicks.

## 9. Final test evaluation

`reviewpulse freeze-test` binds the chosen runs (params and artifact hashes), the split manifest and the four config hashes in `reports/frozen_config.json`. It can be written only once. `reviewpulse evaluate-test --run-id <id> --confirm-final` then refuses any run that is not frozen, any drift, and any run that already has a result. The result goes to `reports/test_eval/<run_id>.json`, which is created exclusively, so two concurrent evaluations commit at most one. Test metrics never reach the gate.

The committed files in `reports/` are the v1.2 evidence, including the append-only `reports/test_runs.log` with its corrections. The current code only reads that log, to refuse a second evaluation of those runs. CI checks that the evidence is self-consistent and that the frozen configs have not changed.

## 10. Formats of earlier versions

Windows, MLflow runs, releases and registries written by v1.2 are refused with an explicit error and are never converted or overwritten. To move on, prepare the raw data, train, package and promote again in a new `RP_HOME`; the old version keeps working with the old directory. `monitor summary` can still read an old `events.db`, but new events are not written to it.

## 11. Scope: deliberately left out

This is a single-machine project built in five days. These parts are designed but not implemented:

| Left out | Why | What production would need |
|---|---|---|
| Deployment verification (desired vs. actual state) | One process on one machine; `/ready` is enough | `deploy verify` across replicas |
| Separate keys for bundles and telemetry | The dataset IDs are already anonymized; no multi-team boundary | Two keys with rotation |
| Drift monitoring and feedback retraining | No live traffic | Drift detection, a retraining state machine, and champion re-evaluation on the new split |
| Content features and fusion re-ranking | Out of scope for the first version | Text or item features for the many cold items |
| Library models (RecBole, LightGCN) | Compatibility risk; a hand-written BPR is easy to explain and is scored by the project's own evaluator | A new decision record if they are added |
