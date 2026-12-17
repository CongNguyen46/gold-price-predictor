import json
import subprocess
from pathlib import Path

import numpy as np
from conftest import make_prices

from goldpred.config import Config
from goldpred.features import FEATURE_COLUMNS, V1_COLUMNS, build_features
from goldpred.train import current_git_sha, load_models, train_all

CFG = Config(
    gold_ticker="GC=F",
    exog={},
    start="2022-01-01",
    horizon=1,
    seed=7,
    headline_model="ridge",
    models=["naive", "drift", "v1_linear", "ridge", "lgbm"],
)


def test_train_all_writes_meta_and_excludes_nan_target_row(tmp_path: Path):
    feats = build_features(make_prices())
    metas = train_all(feats, CFG, tmp_path, "abc123")
    assert set(metas) == set(CFG.models)
    expected = feats.index[-2].date().isoformat()
    for name in CFG.models:
        on_disk = json.loads((tmp_path / name / "meta.json").read_text())
        assert on_disk == metas[name]
        assert on_disk["name"] == name
        assert on_disk["trained_through"] == expected
        assert on_disk["seed"] == 7
        assert on_disk["git_sha"] == "abc123"
    assert metas["ridge"]["features"] == FEATURE_COLUMNS
    assert metas["v1_linear"]["features"] == V1_COLUMNS
    assert metas["ridge"]["hyperparameters"] == {"alpha": 1.0}
    assert metas["lgbm"]["hyperparameters"]["n_estimators"] == 300


def test_load_models_roundtrip(tmp_path: Path):
    feats = build_features(make_prices())
    train_all(feats, CFG, tmp_path, "abc123")
    loaded = load_models(tmp_path, CFG.models)
    assert set(loaded) == set(CFG.models)
    for name, (model, meta) in loaded.items():
        assert meta["name"] == name
        assert model.predict(feats).shape == (len(feats),)
        assert np.isfinite(model.predict(feats)).all()


def test_current_git_sha_never_raises(monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "deadbeef")
    assert current_git_sha() == "deadbeef"
    monkeypatch.delenv("GITHUB_SHA")
    monkeypatch.setenv("PATH", "")
    assert current_git_sha() == "unknown"


def _git(cwd: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def test_current_git_sha_marks_dirty_tree_off_ci(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("1")
    _git(tmp_path, "add", "a.txt")
    _git(
        tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.invalid",
        "commit", "-q", "-m", "init",
    )  # fmt: skip
    head = _git(tmp_path, "rev-parse", "HEAD")
    monkeypatch.chdir(tmp_path)
    assert current_git_sha() == head
    (tmp_path / "a.txt").write_text("2")
    assert current_git_sha() == f"{head}-dirty"
    (tmp_path / "a.txt").write_text("1")
    (tmp_path / "new.txt").write_text("x")  # untracked files count too
    assert current_git_sha() == f"{head}-dirty"


def test_current_git_sha_on_ci_ignores_dirty_tree(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "cafef00d")
    _git(tmp_path, "init", "-q")
    (tmp_path / "x.txt").write_text("x")
    monkeypatch.chdir(tmp_path)
    assert current_git_sha() == "cafef00d"
