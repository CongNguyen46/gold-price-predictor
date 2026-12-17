import json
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
