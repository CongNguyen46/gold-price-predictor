import numpy as np
import pandas as pd
import pytest
from conftest import make_prices

from goldpred.features import build_features
from goldpred.models import REGISTRY


@pytest.fixture(scope="module")
def feats() -> pd.DataFrame:
    return build_features(make_prices())


@pytest.fixture(scope="module")
def train(feats: pd.DataFrame) -> pd.DataFrame:
    return feats.dropna(subset=["target"])


def test_registry_keys():
    assert set(REGISTRY) == {"naive", "drift", "v1_linear", "ridge", "lgbm", "lstm"}
    for key, cls in REGISTRY.items():
        assert cls.name == key


# The LSTM needs history rows (its causality tests live in tests/test_lstm.py), so
# the generic checks below that call predict without history skip it.
NON_SEQUENCE = [n for n in REGISTRY if n != "lstm"]


@pytest.mark.parametrize("name", NON_SEQUENCE)
def test_predict_shape_and_finite(name, train, feats):
    model = REGISTRY[name]().fit(train, seed=0)
    pred = model.predict(feats)
    assert pred.shape == (len(feats),)
    assert np.isfinite(pred).all()


@pytest.mark.parametrize("name", NON_SEQUENCE)
def test_save_load_roundtrip_predicts_identically(name, train, feats, tmp_path):
    model = REGISTRY[name]().fit(train, seed=0)
    model.save(tmp_path)
    loaded = REGISTRY[name].load(tmp_path)
    np.testing.assert_array_equal(model.predict(feats), loaded.predict(feats))


@pytest.mark.parametrize("name", NON_SEQUENCE)
def test_predict_ignores_history_for_non_sequence_models(name, train, feats):
    model = REGISTRY[name]().fit(train, seed=0)
    X = feats.iloc[-5:].drop(columns="target")
    history = feats.iloc[:-5].drop(columns="target")
    np.testing.assert_array_equal(
        model.predict(X, history=None), model.predict(X, history=history)
    )


def test_naive_predicts_zero(train, feats):
    pred = REGISTRY["naive"]().fit(train, seed=0).predict(feats)
    assert (pred == 0.0).all()


def test_drift_predicts_mean_target(train, feats):
    pred = REGISTRY["drift"]().fit(train, seed=0).predict(feats)
    np.testing.assert_allclose(pred, train["target"].mean())


def _linear_path_feats() -> pd.DataFrame:
    n = 120
    prices = make_prices(n).copy()
    prices["close"] = 1800.0 + 2.0 * np.arange(n)
    prices["high"] = prices["close"] * 1.005
    prices["low"] = prices["close"] * 0.995
    return build_features(prices)


def _implied(feats: pd.DataFrame) -> np.ndarray:
    return np.log((feats["close"] + 2.0) / feats["close"]).to_numpy()


def test_v1_linear_returns_implied_log_return():
    feats = _linear_path_feats()
    train = feats.dropna(subset=["target"])
    pred = REGISTRY["v1_linear"]().fit(train, seed=0).predict(feats)
    np.testing.assert_allclose(pred, _implied(feats), atol=1e-8)


def test_v1_linear_label_survives_non_contiguous_train():
    feats = _linear_path_feats()
    gappy = feats.dropna(subset=["target"]).iloc[::2]
    pred = REGISTRY["v1_linear"]().fit(gappy, seed=0).predict(feats)
    np.testing.assert_allclose(pred, _implied(feats), atol=1e-8)


def test_lgbm_is_deterministic_for_seed(train, feats):
    a = REGISTRY["lgbm"]().fit(train, seed=7).predict(feats)
    b = REGISTRY["lgbm"]().fit(train, seed=7).predict(feats)
    np.testing.assert_array_equal(a, b)


def test_lgbm_hyperparameters_record_determinism_settings(train):
    hp = REGISTRY["lgbm"]().fit(train, seed=7).hyperparameters()
    assert hp["deterministic"] is True
    assert hp["force_row_wise"] is True
    assert hp["n_jobs"] == 1
