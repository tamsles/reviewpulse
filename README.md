# ReviewPulse

Single-machine recommendation pipeline on Amazon Reviews 2023: data preparation,
temporal split, Pop / BPR models, evaluation, release packaging, quality gate,
champion promotion / rollback, FastAPI serving and request monitoring.

## Setup

Python 3.11.

    pip install -e ".[dev]"
    pytest

## Usage

    reviewpulse data prepare
    reviewpulse data split
    reviewpulse train --model Pop
    reviewpulse train --model BPR
    reviewpulse package --run-id <run_id>
    reviewpulse gate --release-id <release_id>
    reviewpulse promote --release-id <release_id> --expected-version 0            # dry-run
    reviewpulse promote --release-id <release_id> --expected-version 0 --execute
    reviewpulse champion show
    reviewpulse serve
    reviewpulse monitor summary

Run `reviewpulse --help` for all commands. Configs live in `configs/`.
Set `RP_USER_KEY` (HMAC key for user ids) before packaging or serving.

## Demo

`bash scripts/demo.sh` runs the whole flow on a small synthetic fixture.
