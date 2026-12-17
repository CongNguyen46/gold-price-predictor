"""Train all configured models and persist them with metadata."""

import json
import os
import subprocess
from pathlib import Path

import pandas as pd

from goldpred.config import Config
from goldpred.models import REGISTRY, Model


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, timeout=10
    )
    return out.stdout.strip()


def current_git_sha() -> str:
    """Commit the code is running from.

    On CI this is ``$GITHUB_SHA``. Locally, ``-dirty`` is appended when the
    working tree has uncommitted or untracked changes, so a row or model made
    from unreleased code can't pass for a clean commit.
    """
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        head = _git("rev-parse", "HEAD")
        if not head:
            return "unknown"
        dirty = _git("status", "--porcelain") != ""
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{head}-dirty" if dirty else head


def train_all(
    features: pd.DataFrame, cfg: Config, models_dir: Path, git_sha: str
) -> dict[str, dict]:
    train = features.dropna(subset=["target"])
    trained_through = train.index[-1].date().isoformat()
    metas: dict[str, dict] = {}
    for name in cfg.models:
        model = REGISTRY[name]().fit(train, cfg.seed)
        out = models_dir / name
        out.mkdir(parents=True, exist_ok=True)
        model.save(out)
        meta = {
            "name": name,
            "trained_through": trained_through,
            "features": list(model.feature_columns),
            "hyperparameters": model.hyperparameters(),
            "seed": cfg.seed,
            "git_sha": git_sha,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        metas[name] = meta
    return metas


def load_models(models_dir: Path, names: list[str]) -> dict[str, tuple[Model, dict]]:
    loaded: dict[str, tuple[Model, dict]] = {}
    for name in names:
        d = models_dir / name
        meta = json.loads((d / "meta.json").read_text())
        loaded[name] = (REGISTRY[name].load(d), meta)
    return loaded
