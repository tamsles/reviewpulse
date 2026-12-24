import json
import os
from dataclasses import replace
from pathlib import Path

# before anything imports mlflow: tests stay offline (C-11)
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

import pytest  # noqa: E402
import yaml  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_JSONL = FIXTURES / "synthetic_reviews.jsonl"


def read_fixture_rows() -> list[dict]:
    return [json.loads(x) for x in FIXTURE_JSONL.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def source_dict() -> dict:
    return yaml.safe_load((FIXTURES / "source.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def make_source(tmp_path, source_dict):
    """Build a SourceConfig pointing at a tmp copy of the given rows."""
    from reviewpulse.data.contracts import parse_source_config

    def _make(rows: list[dict], name: str = "raw.jsonl", **overrides):
        raw = write_jsonl(tmp_path / name, rows)
        d = json.loads(json.dumps(source_dict))
        d["source"]["raw_path"] = str(raw)
        d["source"].update(overrides)
        return parse_source_config(d)

    return _make


SPLIT_YAML = FIXTURES / "split.yaml"


def prepare_into(source, base: Path, **split_overrides) -> dict:
    """Run prepare with the synthetic split config, writing to base/split."""
    from reviewpulse.data.prepare import prepare
    from reviewpulse.data.split import load_split_config

    cfg = replace(load_split_config(SPLIT_YAML), split_dir=str(base / "split"), **split_overrides)
    return prepare(source, cfg)


@pytest.fixture
def golden(tmp_path, make_source):
    """Run the real prepare step on the synthetic fixture."""
    from reviewpulse.data.split import read_window

    manifest = prepare_into(make_source(read_fixture_rows()), tmp_path)
    frames = {n: read_window(tmp_path / "split", n) for n in ("train", "valid", "test")}
    return {"frames": frames, "protocol": manifest["evaluation"], "dir": tmp_path}


def short(item_ids):
    """'synthetic-item-a' -> 'a' for readable assertions."""
    return [i.rsplit("-", 1)[-1] for i in item_ids]


FAKE_KEY = "test-only-secret-0123456789abcdef"
OTHER_KEY = "another-test-secret-fedcba9876543210"


def make_home(home: Path) -> Path:
    """An RP_HOME with the synthetic inputs and the real quality/runtime configs."""
    import shutil

    (home / "configs").mkdir(parents=True)
    shutil.copy(FIXTURE_JSONL, home / "raw.jsonl")
    src = yaml.safe_load((FIXTURES / "source.yaml").read_text(encoding="utf-8"))
    src["source"]["raw_path"] = "raw.jsonl"
    (home / "configs" / "source.yaml").write_text(yaml.safe_dump(src))
    for name in ("split.yaml", "train.yaml"):
        shutil.copy(FIXTURES / name, home / "configs" / name)
    for name in ("quality.yaml", "runtime.yaml"):
        shutil.copy(Path(__file__).parents[1] / "configs" / name, home / "configs")
    return home


def train_run(home: Path, kind: str) -> str:
    """Train one default config and return its run id."""
    from reviewpulse.train import load_train_settings, train

    settings = load_train_settings(home / "configs" / "train.yaml")
    (run_id,) = train(kind, home / "data" / "split", settings)
    return run_id


@pytest.fixture(scope="session")
def trained_home(tmp_path_factory):
    """Session-wide home with prepare -> train Pop and BPR (2 epochs) done."""
    from reviewpulse import cli, tracking

    home = make_home(tmp_path_factory.mktemp("trained") / "home")
    with pytest.MonkeyPatch.context() as mp:
        for k, v in home_vars(home).items():
            mp.setenv(k, v)
        mp.setattr(tracking, "git_info", _clean_git)
        assert cli.main(["data", "prepare"]) == 0
        return {
            "home": home,
            "pop_run": train_run(home, "Pop"),
            "bpr_run": train_run(home, "BPR"),
        }


def _clean_git(cwd=None):
    return {"git_commit": "abc123", "git_dirty": "false"}


def home_vars(home: Path) -> dict[str, str]:
    return {
        "RP_HOME": str(home),
        "RP_USER_KEY": FAKE_KEY,
        "MLFLOW_TRACKING_URI": f"sqlite:///{(home / 'mlflow.db').as_posix()}",
        "RP_MLRUNS_DIR": str(home / "mlruns"),
    }


@pytest.fixture
def home_env(trained_home, tmp_path, monkeypatch):
    """Per-test copy of the trained home, with env vars set and a clean git state."""
    import shutil

    home = tmp_path / "home"
    shutil.copytree(trained_home["home"], home)
    for k, v in home_vars(home).items():
        monkeypatch.setenv(k, v)
    from reviewpulse import tracking

    monkeypatch.setattr(tracking, "git_info", _clean_git)
    return {**trained_home, "home": home, "split_dir": home / "data" / "split"}
