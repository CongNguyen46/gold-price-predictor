"""Train all configured models and persist them with metadata."""

import json
import os
import subprocess
from pathlib import Path

import pandas as pd

from goldpred.config import Config
from goldpred.models import REGISTRY, Model


def current_git_sha() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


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
