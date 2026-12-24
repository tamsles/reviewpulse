# ReviewPulse

[![ci](https://github.com/tamsles/reviewpulse/actions/workflows/ci.yml/badge.svg)](https://github.com/tamsles/reviewpulse/actions/workflows/ci.yml)

> 日本語の概要は[こちら](#日本語の概要)

A single-machine, end-to-end **recommender-system MLOps pipeline** built on Amazon Reviews'23 (`All_Beauty`):

data contract -> time-based split -> Pop / BPR training -> one shared offline evaluator -> MLflow tracking -> hashed release bundles -> quality gate -> CAS-based champion promotion and rollback -> FastAPI recommendation service -> request events and a monitoring summary.

The point of the project is not model strength. It is **evaluation you can trust, releases you can audit, and results reported as they are**.

## Results

Real data (All_Beauty, ~700k reviews). Both models use the same split; the test split was scored once per model after the configs were frozen.

| Model | val NDCG@10 | val Recall@10 | test NDCG@10 | test Recall@10 | Gate |
|---|---|---|---|---|---|
| Pop | 0.00842 | 0.01579 | **0.00797** | **0.02026** | PASSED -> champion |
| BPR (dim 64, lr 5e-3) | 0.00458 | 0.00872 | 0.00296 | 0.00793 | `NOT_BETTER_THAN_POP` |

- **The gate did its job:** it blocked a model that looked reasonable but was measurably worse. The 95% bootstrap CI of BPR - Pop NDCG@10 on validation is [-0.0065, -0.0015].
- The data is very sparse: 92% of users have a single review, and most positive reviews in the evaluation windows are for items that did not exist during training.
- Validation has 2,122 evaluable users, test has 1,135. API server-side latency p95: 2.4 ms (local machine, one worker, `top_k=10`).
- These are **offline** metrics. A rated review is not a purchase, and offline NDCG is not online CTR.

## Architecture

```mermaid
flowchart LR
  raw[(Amazon Reviews'23<br/>jsonl.gz)] --> prep[data prepare<br/>contract / dedup / time split]
  prep --> split[(data/split<br/>train &lt; valid &lt; test<br/>file hashes)]
  split --> train[train Pop / BPR<br/>validation eval]
  train --> mlflow[(MLflow<br/>params / metrics / artifacts)]
  mlflow --> pkg[package<br/>releases/rel-xxxx<br/>file hashes + HMAC user_key]
  pkg --> gate{gate<br/>reads the release manifest only}
  gate -- PASSED --> promote[promote / rollback<br/>SQLite version_counter CAS]
  gate -- REJECTED --> stop[reason returned, nothing written]
  promote --> reg[(state/registry.db<br/>release_history)]
  reg -- loaded once at startup --> api[FastAPI<br/>/health /ready /v1/recommend]
  api --> events[(state/events.db<br/>no user identifier)]
  events --> mon[monitor summary]
  split -. once, after freezing .-> test[evaluate-test]
```

Key design points:

- **One ranking function.** Offline evaluation and the API both call the same `rank()` in `src/reviewpulse/ranking.py`, so offline numbers describe exactly what the service returns.
- **Full ranking, no sampled negatives.** Every eligible item is scored. Seen items are removed, ties are broken by `item_id`, and unknown users fall back to Pop.
- **No leakage across time.** The split is strictly chronological, and features and seen sets use only data before the cutoff. Counter-example tests check this.
- **Releases are self-verifying.** A release holds only what serving needs (Pop: 3 files, BPR: 4), records the SHA-256 of every file and is smoke-tested on load. It works without MLflow or the training data.
- **The gate cannot be fed numbers by hand.** It only reads the validation block inside the release manifest, and it always rejects a run that was trained or packaged from a dirty working tree.
- **Promotion is compare-and-swap.** A promote or rollback with a stale `version_counter` always fails.
- **The service runs exactly one known release.** The champion is loaded once at startup; there is no hot swap.
- **No raw user ids in runs, releases or events.** Users are keyed by `HMAC-SHA256(RP_USER_KEY, user_id)` in runs and releases; events hold no user identifier at all. The git-ignored window files under `data/` are the only place with raw ids.

Details: [docs/design.md](docs/design.md) (evaluation protocol, gate, promotion, monitoring).

## Quick start (synthetic data, no download)

Requirements: Python 3.11, Git, bash (Git Bash on Windows) and curl.

```bash
git clone https://github.com/tamsles/reviewpulse.git
cd reviewpulse
python -m pip install uv
uv venv --python 3.11
source .venv/bin/activate          # Windows (Git Bash): source .venv/Scripts/activate
uv pip install -e ".[dev]"

pytest                             # ~300 tests, offline, synthetic fixture only
bash scripts/demo.sh               # full pipeline on 13 synthetic reviews (~1-2 min)
```

The demo runs in a temporary directory and shows the whole flow: train Pop and BPR, **the gate rejects BPR**, Pop is promoted (dry-run, then `--execute`), a rollback A -> B -> A, **a stale promote rejected by the CAS check**, API calls for a known user, an unknown user (fallback) and an invalid argument, and the monitoring summary.

## Running on real data

```bash
python scripts/download_data.py --category All_Beauty   # ~94 MB into data/raw/ (git-ignored)
export RP_USER_KEY="<random secret, >= 16 chars>"

reviewpulse data prepare                 # clean, label and split into data/split/
reviewpulse train --model Pop
reviewpulse train --model BPR --grid     # 8 configs, ~6 min on a laptop CPU
reviewpulse package --run-id <run_id>
reviewpulse gate --release-id <release_id>
reviewpulse promote --release-id <release_id> --expected-version 0 --execute
reviewpulse serve                        # http://127.0.0.1:8000
```

Notes:

- Results are printed to stdout as JSON (`train`: list of run ids, `package`: release id); progress goes to stderr. Exit codes: 0 success or dry run, 1 error, 2 usage, 3 rejected, 4 version conflict.
- `promote` and `rollback` are dry runs unless `--execute` is given. `--expected-version` is compared with `version_counter`; `reviewpulse champion show --history 5` shows it. The user-key secret is always read from `RP_USER_KEY`.
- `monitor summary` reports counts, latency, fallback rate and empty rate per release. Groups below `min_events` (20) show `null` instead of statistics. There are no clicks or impressions, so online recommendation quality is not measured.
- `configs/{source,split,train,quality}.yaml` are frozen byte for byte, because `reports/frozen_config.json` records their hashes. Some keys in them no longer have an effect: `quality.promotion.*`, `output.processed_dir`, `split.evaluation.report_excluded_relevance`, and the descriptive `source` fields.

**Data written by earlier versions.** Windows, runs, releases and the registry of the previous format are refused with an error, never converted or overwritten. Use a new `RP_HOME` (copy `configs/`, link or copy the raw file) and run the pipeline again there; the old version still works with the old directory. `reports/` is the untouched evidence of the v1.2 final evaluation: a run recorded there cannot be evaluated on test again.

## Tech stack

Python 3.11, pandas / PyArrow, PyTorch (BPR implemented from scratch), MLflow, FastAPI, SQLite, Docker, GitHub Actions, pytest, ruff.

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
- **工夫した点①**：時系列分割と評価口径（既視商品の除外、手計算の Golden テスト）を厳密に定義し、未来データのリークを反例テストで防いでいます。
- **工夫した点②**：モデル・人気スコア・既視集合を 1 つのリリースにまとめてハッシュで検証し、品質ゲートはリリースのマニフェストに記録された検証結果だけを読みます（スコアの手入力は不可）。
- **工夫した点③**：Champion の切り替えは `version_counter` による CAS で行い、A→B→A のロールバック後でも古いバージョン番号での更新は必ず失敗します。dry-run がデフォルトです。
- **工夫した点④**：モデルは import 時ではなく起動時に読み込みます。Champion がなくてもサービスは起動し、`/ready` は 503 を返します。ログやイベントには生の user_id を残しません。
- **結果**：ユーザーの 92% がレビュー 1 件のみと非常に疎なデータで、BPR（test NDCG@10 0.0030）は人気順 Pop（0.0080）に負けました。品質ゲートが BPR を却下し、Pop を本番モデルとして昇格させています。
- **正直さ**：レビュー評価は購入ではなく、オフライン NDCG はオンライン CTR ではありません。test 評価は設定を凍結したうえで、各モデル 1 回だけ実施しました。