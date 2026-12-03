# ReviewPulse

[![ci](https://github.com/tamsles/reviewpulse/actions/workflows/ci.yml/badge.svg)](https://github.com/tamsles/reviewpulse/actions/workflows/ci.yml)

A single-machine, end-to-end **recommender-system MLOps pipeline** built on Amazon Reviews'23 (`All_Beauty`):

data contract -> time-based split -> Pop / BPR training -> one shared offline evaluator -> MLflow tracking -> hashed release bundles -> quality gate -> CAS-based champion promotion and rollback -> FastAPI recommendation service -> request events and a monitoring summary.

The point of the project is not model strength. It is **evaluation you can trust, releases you can audit, and results reported as they are**. On this dataset BPR loses to the popularity baseline, so the quality gate rejects BPR and Pop is promoted to production.

## Contents

- [Architecture](#architecture)
- [Quick start (synthetic data)](#quick-start-synthetic-data-no-download)
- [Running on real data](#running-on-real-data)
- [CLI reference](#cli-reference)
- [Configuration](#configuration)
- [Evaluation protocol](#evaluation-protocol)
- [Release, gate and promotion](#release-gate-and-promotion)
- [API](#api)
- [Monitoring](#monitoring)
- [Docker](#docker)
- [Testing and CI](#testing-and-ci)
- [Results](#results)
- [Project layout](#project-layout)
- [Data and citation](#data-and-citation)
- [日本語の概要](#日本語の概要)

## Architecture

```mermaid
flowchart LR
  raw[(Amazon Reviews'23<br/>jsonl.gz)] --> prep[data prepare<br/>contract / dedup / hash]
  prep --> split[data split<br/>train &lt; valid &lt; test]
  split --> train[train Pop / BPR<br/>validation eval]
  train --> mlflow[(MLflow<br/>params / metrics / artifacts)]
  mlflow --> pkg[package<br/>releases/rel-xxxx<br/>file hashes + HMAC user_key]
  pkg --> gate{gate<br/>reads evaluation.json only}
  gate -- PASSED --> promote[promote / rollback<br/>SQLite version_counter CAS]
  gate -- REJECTED --> stop[reason written to state/gate]
  promote --> reg[(state/registry.db<br/>champion pointer)]
  reg -- loaded once at startup --> api[FastAPI<br/>/health /ready /v1/recommend]
  api --> events[(state/events.db<br/>no raw user_id)]
  events --> mon[monitor summary]
  split -. once, after freezing .-> test[evaluate-test]
```

Key design points:

- **One ranking function.** Offline evaluation and the API both call the same `rank()` in `src/reviewpulse/ranking.py`, so offline numbers describe exactly what the service returns.
- **Full ranking, no sampled negatives.** Every eligible item is scored. Items the user has already seen are removed, ties are broken by `item_id` ascending, and unknown users fall back to Pop.
- **No leakage across time.** The split is strictly chronological; features and the seen-item set are computed only from data before the cutoff. Counter-example tests check this.
- **Releases are self-verifying.** A release bundles the model, id mappings and seen sets, records the SHA-256 of every file and is smoke-tested on load.
- **The gate cannot be fed numbers by hand.** It only reads the registered `evaluation.json` inside the release.
- **Promotion is compare-and-swap.** The champion pointer carries a `version_counter`; a promote or rollback with a stale version always fails.
- **No raw user ids at rest.** Users are keyed by `HMAC-SHA256(RP_USER_KEY, user_id)` in releases, logs and events.

## Quick start (synthetic data, no download)

Requirements: Python 3.11, Git, bash (Git Bash on Windows) and curl. Dependencies are installed with [uv](https://docs.astral.sh/uv/), which picks the CPU build of PyTorch.

```bash
git clone https://github.com/tamsles/reviewpulse.git
cd reviewpulse
python -m pip install uv
uv venv --python 3.11
source .venv/bin/activate          # Windows (Git Bash): source .venv/Scripts/activate
uv pip install -e ".[dev]"

pytest                             # ~230 tests, offline, synthetic fixture only
bash scripts/demo.sh               # full pipeline on 13 synthetic reviews (~1-2 min)
```

`scripts/demo.sh` works in a temporary directory and does not modify the repository. It:

1. Runs prepare -> split -> train Pop and BPR -> package.
2. Runs the gate: **BPR is rejected with `NOT_BETTER_THAN_POP`**, Pop passes.
3. Promotes Pop: dry-run first, then `--execute`.
4. Promotes B, rolls back to A, then shows that a promote with a stale version number is **rejected by the CAS check**.
5. Starts the API and calls it for a known user, an unknown user (fallback) and an invalid argument.
6. Prints the monitoring summary.

Set `RP_DEMO_KEEP=1` to keep the temporary directory, or `RP_DEMO_PORT` to change the API port (default 8765).

## Running on real data

```bash
python scripts/download_data.py --category All_Beauty   # ~94 MB into data/raw/ (git-ignored)
python scripts/data_spike.py --raw data/raw/All_Beauty.jsonl.gz   # field / timestamp / volume checks
export RP_USER_KEY="<random secret, >= 16 chars>"        # keep it: releases are keyed by it

reviewpulse data prepare                 # configs/source.yaml -> data/processed/
reviewpulse data split                   # configs/split.yaml
reviewpulse train --model Pop
reviewpulse train --model BPR --grid     # 8 configs, ~6 min on a laptop CPU
reviewpulse package --run-id <run_id>
reviewpulse gate --release-id <release_id>
reviewpulse promote --release-id <release_id> --expected-version 0            # dry-run
reviewpulse promote --release-id <release_id> --expected-version 0 --execute
reviewpulse serve                        # http://127.0.0.1:8000
```

Notes:

- `data prepare` is deterministic: running it twice on the same input gives identical output hashes, recorded in a manifest.
- `package` expects a clean git worktree. Otherwise the release is marked dirty and the gate rejects it (`DIRTY_BUILD`). `--allow-dirty` exists for local experiments only.
- The test split is scored only by `evaluate-test`, and only after `freeze-test` has recorded the configs, data hashes and run ids. Each run can be scored once; repeats, config drift and dirty worktrees are refused.

### Making a promotion take effect

1. `reviewpulse promote --release-id <new> --expected-version <n> --execute` — this only moves the pointer.
2. **Restart the service.** The champion is loaded once at startup; there is no hot swap.
3. `curl http://127.0.0.1:8000/ready` and check that `loaded_release_id` is the new release.

Rollback is the same three steps with `reviewpulse rollback`. The target must have been champion before and must still load and pass its smoke test.

## CLI reference

All commands are subcommands of `reviewpulse` (`reviewpulse --help`, `reviewpulse <cmd> --help`).

| Command | Purpose |
|---|---|
| `data prepare [--source]` | Raw reviews -> normalized parquet, with data contract checks, dedup and a manifest |
| `data split [--split]` | Time-based train / valid / test split with a split manifest |
| `train --model {Pop,BPR} [--grid]` | Train, evaluate on validation, log everything to MLflow |
| `package --run-id ID [--allow-dirty]` | Build a hashed release bundle under `releases/` from an MLflow run |
| `gate --release-id ID` | Run the quality gate (read-only; writes its decision to `state/gate/`) |
| `promote --release-id ID --expected-version N [--execute]` | Move the champion pointer (dry-run by default) |
| `rollback --release-id ID --expected-version N [--execute]` | Point back to a previous champion (dry-run by default) |
| `champion show [--history N]` | Show the current champion and the last N log entries |
| `freeze-test --run-id ID [--run-id ID ...]` | Freeze configs, data hashes and runs before the final test evaluation |
| `evaluate-test --run-id ID --confirm-final` | One-shot test-split evaluation of a frozen run |
| `serve [--host] [--port]` | Start the recommendation API (single worker) |
| `monitor summary [--since] [--min-events]` | Summarize request events |

## Configuration

All configs live in `configs/`. Paths are resolved relative to `RP_HOME`.

| File | Contents |
|---|---|
| `source.yaml` | Dataset, category, download URL, field mapping, timestamp unit (ms), positive-rating threshold (>= 4) |
| `split.yaml` | Split boundaries (UTC) and the evaluation protocol (see below) |
| `train.yaml` | Seed, MLflow experiment, BPR defaults, grid (at most 8 combinations), early stopping |
| `quality.yaml` | Gate thresholds and promotion settings |
| `runtime.yaml` | API host / port, `max_top_k` (<= 50), minimum events per monitoring group |

Environment variables:

| Variable | Meaning |
|---|---|
| `RP_USER_KEY` | Secret for the HMAC user key. Required for packaging and serving; never written to disk |
| `RP_HOME` | Root for `configs/`, `data/`, `releases/`, `state/`, `mlruns/` (default: project root) |
| `MLFLOW_TRACKING_URI` | Override MLflow tracking (default: `sqlite:///$RP_HOME/mlflow.db`) |
| `RP_MLRUNS_DIR` | Override the MLflow artifact directory (default: `$RP_HOME/mlruns`) |

## Evaluation protocol

Defined in `configs/split.yaml` and validated in `src/reviewpulse/evaluation/protocol.py`. A config that asks for an unimplemented policy is rejected instead of silently ignored.

- **Split:** train < 2021-05-01 <= valid < 2022-01-01 <= test < 2023-10-01 (UTC), strictly chronological.
- **Task:** rank items for each user; relevant = positive reviews (rating >= 4) in the evaluation window.
- **Candidates:** items with any review before the cutoff, minus items the user rated before the cutoff (low ratings count as seen too).
- **Ground truth:** positive items in the window, minus seen items, intersected with eligible items. Relevant items that drop out are counted and reported, not hidden.
- **Metrics:** NDCG@10 and Recall@10 (denominator = number of relevant items), full ranking over all candidates.
- **Users:** the main report covers warm users (history in train); cold-start users are reported separately.
- **Pop score:** number of distinct users with a positive review before the cutoff.
- **Hyperparameters are tuned on validation only.** The test split is used once per model, after freezing.

The evaluator is pinned by hand-computed **golden-case tests** in `tests/test_evaluation.py`.

## Release, gate and promotion

**Release bundle** (`releases/rel-xxxx/`): model weights or popularity table, id mappings, HMAC-keyed seen sets, `evaluation.json` and a manifest with the SHA-256 of every file, the split hash, the protocol hash, git provenance and a fingerprint of `RP_USER_KEY`. The loader verifies all of it and runs a smoke test; any failure is `BUNDLE_INVALID`, `USER_KEY_UNAVAILABLE` or `SMOKE_FAILED`.

**Gate** (`configs/quality.yaml`, primary metric `rec/val/ndcg_at_10`):

| Check | Rejection reason |
|---|---|
| 1. Release loads and verifies | `BUNDLE_INVALID` |
| 2. Built from a clean worktree | `DIRTY_BUILD` |
| 3. Validation metrics present and finite | `INVALID_METRICS` |
| 4. NDCG@10 >= `min_abs_ndcg` (0.004) | `BELOW_MIN` |
| 5. Non-Pop models beat Pop on the same protocol by >= `min_improvement` (0.0025) | `PROTOCOL_MISMATCH`, `NOT_BETTER_THAN_POP` |
| 6. Same split as the current champion, and no regression | `SPLIT_MISMATCH`, `REGRESSION` |

Checks run in order and stop at the first rejection; skipped checks (e.g. no champion yet) are recorded as `SKIPPED`.

The thresholds were set from real validation numbers: 0.004 is far above random ranking and catches broken bundles; 0.0025 is about twice the paired standard error of BPR - Pop, so a model must beat Pop by more than sampling noise.

**Promotion and rollback** use a SQLite `version_counter` as a compare-and-swap. Both are dry-run unless `--execute` is given, and every change is appended to the champion log.

## API

Start with `reviewpulse serve` (default `127.0.0.1:8000`). The champion is loaded in the FastAPI lifespan, not at import time, so the service starts even without a champion.

| Endpoint | Behaviour |
|---|---|
| `GET /health` | Liveness: always `{"status": "alive"}` |
| `GET /ready` | 200 with `loaded_release_id` when a champion is loaded; 503 with a reason (`LOADING`, `NO_CHAMPION`, `BUNDLE_INVALID`, ...) otherwise |
| `POST /v1/recommend` | Top-k recommendations for one user |

```bash
curl -s -X POST http://127.0.0.1:8000/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "synthetic-u1", "top_k": 3}'
```

```json
{
  "request_id": "00000000-0000-4000-8000-000000000001",
  "loaded_release_id": "rel-synthetic-demo",
  "items": [
    {"item_id": "synthetic-item-c", "rank": 1, "score": 0.91},
    {"item_id": "synthetic-item-d", "rank": 2, "score": 0.7}
  ],
  "fallback_used": false,
  "fusion_used": false,
  "candidate_count": 2,
  "empty_reason": null
}
```

- `top_k` must be within `1..max_top_k` (50). Invalid input returns 422 `INVALID_ARGUMENT`; the error message lists field names only and never echoes the request body.
- No champion loaded returns 503 `MODEL_NOT_READY`.
- Unknown users get the Pop fallback with `fallback_used: true`. An empty result has `empty_reason: "NO_CANDIDATES"`.
- JSON schemas for requests, events, manifests and the champion state are in `docs/schemas/`.

## Monitoring

Every request, including errors, writes one event to `state/events.db`: request id, release id, hashed user key, `top_k`, candidate and returned counts, fallback flag, latency, HTTP status and error code. Raw user ids and review text are never stored.

`reviewpulse monitor summary` groups events by release and source and reports, per group: request count, HTTP 4xx / 5xx counts, latency p50 / p95 and fallback and empty-result rates (over HTTP 200 responses). Groups with fewer than `min_events` events show `INSUFFICIENT_DATA` instead of misleading numbers. Online recommendation quality is explicitly reported as `UNAVAILABLE`, since no impressions or clicks are collected.

## Docker

```bash
docker build -t reviewpulse .
docker run -p 8000:8000 -e RP_USER_KEY="$RP_USER_KEY" \
  -v "$PWD/releases:/app/releases:ro" -v "$PWD/state:/app/state" reviewpulse
```

The image holds only code, configs and dependencies (CPU-only PyTorch) and runs as a non-root user. Releases and state are mounted as volumes. Without a champion the container still starts and `/ready` returns 503. On a Linux host, add `--user "$(id -u)"` if the mounted directories are not owned by uid 1000.

## Testing and CI

```bash
pytest                 # all tests, offline, synthetic fixtures in tests/fixtures/
ruff check . && ruff format --check .
```

The tests cover normal and failure paths for every module, including:

- golden cases for NDCG / Recall computed by hand,
- counter-examples for time-split leakage and seen-item filtering,
- CAS conflicts after A -> B -> A rollback,
- tampered release files, wrong `RP_USER_KEY` and failed smoke tests,
- `/ready` behaviour with no champion, and an end-to-end test from raw data to an API response.

GitHub Actions runs lint, the full test suite and a Docker build on every push and pull request. CI never downloads the dataset.

## Results

Real data (All_Beauty, ~700k reviews). Both models use the same split; the test split was scored once per model after the configs were frozen.

| Model | val NDCG@10 | val Recall@10 | test NDCG@10 | test Recall@10 | Gate |
|---|---|---|---|---|---|
| Pop | 0.00842 | 0.01579 | **0.00797** | **0.02026** | PASSED -> champion |
| BPR (dim 64, lr 5e-3) | 0.00458 | 0.00872 | 0.00296 | 0.00793 | `NOT_BETTER_THAN_POP` |

- Validation has 2,122 evaluable users, test has 1,135.
- The 95% bootstrap CI of BPR - Pop NDCG@10 on validation is [-0.0065, -0.0015]: BPR is clearly worse. The data is very sparse — 92% of users have a single review, and most positive reviews in the evaluation windows are for items that did not exist during training.
- API server-side latency p95: 2.4 ms (local machine, one worker, `top_k=10`).
- These are **offline** metrics. A rated review is not a purchase, and offline NDCG is not online CTR.

## Project layout

```text
src/reviewpulse/
  data/          contracts.py, prepare.py, split.py, timeutil.py
  evaluation/    evaluator.py, protocol.py
  models/        base.py, pop.py, bpr.py (PyTorch, early stopping)
  release/       package.py, loader.py, manifest.py
  registry/      gate.py, champion.py, state.py
  serving/       app.py (FastAPI)
  monitoring/    events.py, summary.py
  ranking.py     shared rank() for evaluation and serving
  train.py, final_eval.py, tracking.py, keys.py, paths.py, cli.py
configs/         source / split / train / quality / runtime
tests/           pytest suite and synthetic fixtures
scripts/         download_data.py, data_spike.py, demo.sh
docs/schemas/    JSON schemas used by the code and tests
```

## Data and citation

The data is Amazon Reviews'23 by McAuley Lab. The dataset has no formal license; the maintainers describe it as provided mainly for research ([discussion](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1)). This is a non-commercial portfolio project. The repository contains only a download script and code; it does not include or redistribute raw data or review text.

```bibtex
@article{hou2024bridging,
  title={Bridging Language and Items for Retrieval and Recommendation},
  author={Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi and McAuley, Julian},
  journal={arXiv preprint arXiv:2403.03952},
  year={2024}
}
```

## 日本語の概要

- **目的**：Amazon Reviews'23（All_Beauty、約 70 万件）を使い、推薦システムの MLOps パイプラインを一人で構築したポートフォリオです。
- **技術スタック**：Python 3.11、pandas / PyArrow、PyTorch（BPR を自作）、MLflow、FastAPI、SQLite、Docker、GitHub Actions。
- **工夫した点①**：時系列分割と評価口径（既視商品の除外、除外件数の報告、手計算の Golden テスト）を厳密に定義し、未来データのリークを反例テストで防いでいます。
- **工夫した点②**：モデル・マッピング・既視集合を 1 つのリリースにまとめてハッシュで検証し、品質ゲートは登録済みの評価ファイルだけを読みます（スコアの手入力は不可）。
- **工夫した点③**：Champion の切り替えは `version_counter` による CAS で行い、A→B→A のロールバック後でも古いバージョン番号での更新は必ず失敗します。dry-run がデフォルトです。
- **工夫した点④**：モデルは import 時ではなく起動時に読み込みます。Champion がなくてもサービスは起動し、`/ready` は 503 を返します。ログやイベントには生の user_id を残しません。
- **結果**：ユーザーの 92% がレビュー 1 件のみと非常に疎なデータで、BPR（test NDCG@10 0.0030）は人気順 Pop（0.0080）に負けました。品質ゲートが BPR を却下し、Pop を本番モデルとして昇格させています。
- **正直さ**：レビュー評価は購入ではなく、オフライン NDCG はオンライン CTR ではありません。test 評価は設定を凍結したうえで、各モデル 1 回だけ実施しました。
