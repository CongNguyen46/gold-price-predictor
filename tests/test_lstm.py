import json
import math

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices

from goldpred.features import FEATURE_COLUMNS, build_features
from goldpred.models.lstm import LstmModel

F = build_features(make_prices(300))
train = F.iloc[:200]
small = {"window": 10, "hidden": 8, "max_epochs": 3}
X = F.iloc[200:220].drop(columns="target")
hist = F.iloc[:200].drop(columns="target")


def test_fit_predict_shapes_and_finite():
    m = LstmModel(**small).fit(train, seed=1)
    X = F.iloc[200:220].drop(columns="target")
    hist = F.iloc[:200].drop(columns="target")
    p = m.predict(X, history=hist)
    assert p.shape == (20,) and np.isfinite(p).all()


def test_scaler_and_target_stats_come_from_train_only():
    m = LstmModel(**small).fit(train, seed=1)
    np.testing.assert_allclose(m.scaler.mean_, train[FEATURE_COLUMNS].mean().to_numpy())
    assert m.target_mean == pytest.approx(train["target"].mean())
    before = (
        m.scaler.mean_.copy(),
        m.scaler.scale_.copy(),
        m.target_mean,
        m.target_std,
    )
    # predicting on wildly shifted rows must not refit or move the scaler (v1's leak)
    shifted = F.drop(columns="target") * 1000
    m.predict(shifted.iloc[200:220], history=shifted.iloc[:200])
    np.testing.assert_array_equal(m.scaler.mean_, before[0])
    np.testing.assert_array_equal(m.scaler.scale_, before[1])
    assert (m.target_mean, m.target_std) == before[2:]


def test_same_seed_is_bit_identical_and_other_seed_differs():
    p1 = LstmModel(**small).fit(train, seed=1).predict(X, hist)
    p2 = LstmModel(**small).fit(train, seed=1).predict(X, hist)
    p3 = LstmModel(**small).fit(train, seed=2).predict(X, hist)
    np.testing.assert_array_equal(p1, p2)
    assert not np.array_equal(p1, p3)


def test_predictions_are_causal():
    # predicting X[:k] gives the same first k values as predicting X; changing X rows
    # after k changes nothing before k
    m = LstmModel(**small).fit(train, seed=1)
    k = 7
    full = m.predict(X, hist)
    np.testing.assert_array_equal(m.predict(X.iloc[:k], hist), full[:k])
    changed = X.copy()
    changed.iloc[k:] = changed.iloc[k:] * 50 + 3
    np.testing.assert_array_equal(m.predict(changed, hist)[:k], full[:k])
    # a one-row forecast (as in the live run) equals the block value for that day
    longer_hist = pd.concat([hist, X.iloc[:k]])
    np.testing.assert_array_equal(m.predict(X.iloc[[k]], longer_hist), full[[k]])


def test_predict_ignores_target_column_and_old_history():
    m = LstmModel(**small).fit(train, seed=1)
    full = m.predict(X, hist)
    # a target column on X is never read
    with_target = F.iloc[200:220].copy()
    with_target["target"] = 1e6
    np.testing.assert_array_equal(m.predict(with_target, hist), full)
    # only the last window - 1 history rows matter
    old_changed = hist.copy()
    old_changed.iloc[: -(small["window"] - 1)] = 999.0
    np.testing.assert_array_equal(m.predict(X, old_changed), full)


def test_validation_is_the_latest_windows():
    m = LstmModel(**small).fit(train, seed=1)
    n_windows = len(train) - small["window"] + 1
    assert m.n_train_windows + m.n_val_windows == n_windows
    assert m.n_val_windows == math.ceil(0.1 * (m.n_train_windows + m.n_val_windows))
    assert m.train_end < m.val_start
    # window ending at row i is labelled target[i]: the last training window ends at
    # row window - 1 + n_train_windows - 1, the first validation window right after
    first_end = small["window"] - 1
    assert m.train_end == train.index[first_end + m.n_train_windows - 1]
    assert m.val_start == train.index[first_end + m.n_train_windows]


def test_early_stopping_restores_best_and_bounds_epochs():
    m = LstmModel(window=10, hidden=8, max_epochs=6, patience=1, lr=0.05).fit(
        train, seed=1
    )
    assert 1 <= m.epochs_trained <= 6
    assert m.epochs_trained < 6  # stopped early, so restore-best is not vacuous
    assert isinstance(m.best_val_loss, float) and math.isfinite(m.best_val_loss)
    # the restored weights reproduce the best validation loss
    assert m._val_loss() == pytest.approx(m.best_val_loss, rel=1e-6)
    hp = m.hyperparameters()
    assert hp["epochs_trained"] == m.epochs_trained
    assert hp["best_val_loss"] == m.best_val_loss
    assert hp["window"] == 10 and hp["patience"] == 1


def test_defaults():
    m = LstmModel()
    assert (m.window, m.hidden, m.max_epochs, m.patience) == (30, 32, 50, 5)
    assert (m.batch_size, m.lr, m.val_fraction) == (64, 1e-3, 0.1)
    assert LstmModel.name == "lstm" and LstmModel.feature_columns == FEATURE_COLUMNS


def test_save_load_round_trip_is_identical(tmp_path):
    m = LstmModel(**small).fit(train, seed=1)
    m.save(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} >= {
        "model.pt",
        "scaler.joblib",
        "params.json",
    }
    loaded = LstmModel.load(tmp_path)
    np.testing.assert_array_equal(loaded.predict(X, hist), m.predict(X, hist))
    assert loaded.hyperparameters() == m.hyperparameters()
    np.testing.assert_array_equal(loaded.scaler.mean_, m.scaler.mean_)
    assert (loaded.target_mean, loaded.target_std) == (m.target_mean, m.target_std)


def test_too_little_history_or_train_raises():
    m = LstmModel(**small).fit(train, seed=1)
    with pytest.raises(ValueError, match="history"):
        m.predict(X, history=None)
    with pytest.raises(ValueError, match="history"):
        m.predict(X, history=hist.iloc[-(small["window"] - 2) :])
    # exactly window - 1 history rows is enough
    assert m.predict(X, history=hist.iloc[-(small["window"] - 1) :]).shape == (20,)
    with pytest.raises(ValueError, match="history"):
        m.predict(X, history=F.iloc[:205].drop(columns="target"))  # overlaps X
    with pytest.raises(ValueError, match="window"):
        LstmModel(**small).fit(train.iloc[: small["window"] + 9], seed=1)
    LstmModel(**small).fit(train.iloc[: small["window"] + 10], seed=1)


def test_load_rejects_model_saved_with_different_feature_count(tmp_path):
    m = LstmModel(**small).fit(train, seed=1)
    m.save(tmp_path)
    params = json.loads((tmp_path / "params.json").read_text())
    params["n_features"] = len(FEATURE_COLUMNS) + 1
    (tmp_path / "params.json").write_text(json.dumps(params))
    with pytest.raises(ValueError, match="n_features"):
        LstmModel.load(tmp_path)
