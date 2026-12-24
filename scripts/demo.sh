#!/usr/bin/env bash
# ReviewPulse end-to-end demo on the 13-row SYNTHETIC fixture (no download, ~1-2 min).
#
#   bash scripts/demo.sh
#
# Everything is written to a temporary RP_HOME; the repository is not modified.
# Steps: prepare (clean + time split) -> train Pop/BPR -> package -> gate (BPR rejected, Pop passes)
#        -> promote (dry-run, execute) -> promote B -> roll back to A -> stale version
#        conflict -> serve the champion and call the API -> monitor summary.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
command -v reviewpulse >/dev/null || { echo "reviewpulse CLI not found: run 'pip install -e .' first"; exit 1; }

DEMO_HOME="$(mktemp -d)"
PORT="${RP_DEMO_PORT:-8765}"
SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; fi
  if [ "${RP_DEMO_KEEP:-0}" != "1" ]; then rm -rf "$DEMO_HOME"; fi
}
trap cleanup EXIT

export RP_HOME="$DEMO_HOME"
export RP_USER_KEY="demo-only-key-not-a-secret-0123456789"   # synthetic demo only
export MLFLOW_TRACKING_URI="sqlite:///$("$PY" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).as_posix())' "$DEMO_HOME/mlflow.db")"
export RP_MLRUNS_DIR="$DEMO_HOME/mlruns"
export MLFLOW_DISABLE_AGENT_HINT=1
export MLFLOW_DISABLE_TELEMETRY=true
export PYTHONUTF8=1

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
say() { printf '   %s\n' "$*"; }
json() { "$PY" -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
# expect <exit code> <text in the reason> <command...>: a refusal is part of the demo,
# but only the refusal we expect; anything else stops the script
expect() {
  local want="$1" text="$2" out code=0
  shift 2
  out=$("$@") || code=$?
  if [ "$code" != "$want" ] || [[ "$out" != *"$text"* ]]; then
    echo "expected exit $want with '$text', got exit $code: $out" >&2
    exit 1
  fi
  printf '%s' "$out" | json '"  ", d["status"], "|", d["reason"]'
}

mkdir -p "$DEMO_HOME/configs"
cp "$REPO"/configs/quality.yaml "$REPO"/configs/runtime.yaml "$DEMO_HOME/configs/"
cp "$REPO"/tests/fixtures/split.yaml "$REPO"/tests/fixtures/train.yaml "$DEMO_HOME/configs/"
cp "$REPO"/tests/fixtures/synthetic_reviews.jsonl "$DEMO_HOME/raw.jsonl"
sed 's#^  raw_path: .*#  raw_path: raw.jsonl#' "$REPO/tests/fixtures/source.yaml" > "$DEMO_HOME/configs/source.yaml"
say "RP_HOME = $DEMO_HOME (temporary)"

step "1. prepare: validate, dedupe, label, split train < 2023-01-01 <= valid < 2023-04-01 <= test"
reviewpulse data prepare | json '{k: v[:12] for k, v in d["window_sha256"].items()}'

step "2. train Pop and BPR (2 epochs), evaluate on validation, log to MLflow"
POP_RUN=$(reviewpulse train --model Pop | json 'd[0]')
BPR_RUN=$(reviewpulse train --model BPR | json 'd[0]')
POP2_RUN=$(reviewpulse train --model Pop | json 'd[0]')
say "Pop run $POP_RUN, BPR run $BPR_RUN, second Pop run $POP2_RUN"

step "3. package each run into an immutable, hashed release"
A=$(reviewpulse package --run-id "$POP_RUN" | json 'd')
BPR=$(reviewpulse package --run-id "$BPR_RUN" | json 'd')
B=$(reviewpulse package --run-id "$POP2_RUN" | json 'd')
say "Pop A = $A, BPR = $BPR, Pop B = $B"

step "4. quality gate: BPR must beat Pop by min_improvement, Pop is the baseline"
expect 3 NOT_BETTER_THAN_POP reviewpulse gate --release-id "$BPR"
expect 0 PASSED reviewpulse gate --release-id "$A"

step "5. promote Pop A: dry-run first (writes nothing), then --execute with expected version 0"
expect 0 DRY_RUN reviewpulse promote --release-id "$A" --expected-version 0
expect 0 PROMOTED reviewpulse promote --release-id "$A" --expected-version 0 --execute
say "BPR cannot be promoted:"
expect 3 NOT_BETTER_THAN_POP reviewpulse promote --release-id "$BPR" --expected-version 1 --execute

step "6. A -> B -> A: promote B (v2), roll back to A (v3)"
expect 0 PROMOTED reviewpulse promote --release-id "$B" --expected-version 1 --execute
expect 0 ROLLED_BACK reviewpulse rollback --release-id "$A" --expected-version 2 --execute
say "someone still holding version 1 tries to promote B: CAS on version_counter rejects it"
expect 4 "expected_version 1 != champion version 3" \
  reviewpulse promote --release-id "$B" --expected-version 1 --execute
say "only the three successful switches are recorded:"
reviewpulse champion show --history 10 | json '[(h["version_counter"], h["release_id"]) for h in d["history"]]'

step "7. serve the champion (loaded once at startup) and call the API"
reviewpulse serve --port "$PORT" >"$DEMO_HOME/serve.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:$PORT/ready" >/dev/null 2>&1; then break; fi
  sleep 1
done
say "GET /ready -> $(curl -s "http://127.0.0.1:$PORT/ready")"
post() { curl -s -w ' [HTTP %{http_code}]' -X POST "http://127.0.0.1:$PORT/v1/recommend" \
  -H 'Content-Type: application/json' -H 'X-RP-Source: synthetic_demo' -d "$1"; echo; }
say "known user synthetic-u1 (has seen a, b -> gets c, d):"
post '{"user_id": "synthetic-u1", "top_k": 3}'
say "unknown user (no history -> Pop list, fallback_used=true):"
post '{"user_id": "someone-new", "top_k": 3}'
say "invalid argument (top_k=0 -> 422 ApiError):"
post '{"user_id": "synthetic-u1", "top_k": 0}'

step "8. monitor summary (request counts, latency, fallback; no online quality metric)"
reviewpulse monitor summary --min-events 1 | json '[(g["loaded_release_id"], g["source"], g["requests"], g["http_4xx"], g["fallback_rate"]) for g in d["groups"]]'

step "done"
say "set RP_DEMO_KEEP=1 to keep $DEMO_HOME for inspection"
