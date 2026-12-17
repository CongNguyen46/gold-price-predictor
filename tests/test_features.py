import numpy as np
import pandas as pd

from goldpred.features import FEATURE_COLUMNS, V1_COLUMNS, build_features


def make_prices(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n, name="Date")

    def walk(start: float, vol: float) -> np.ndarray:
        return start * np.exp(np.cumsum(rng.normal(0, vol, n)))

    close = walk(1800, 0.01)
    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": rng.integers(1000, 5000, n).astype(float),
            "dxy": walk(100, 0.003),
            "tnx": 3 + np.cumsum(rng.normal(0, 0.02, n)),
            "spx": walk(4000, 0.008),
            "vix": walk(20, 0.03),
        },
        index=idx,
    )


def test_no_lookahead():
    prices = make_prices()
    base = build_features(prices)
    bumped = prices.copy()
    bumped.iloc[201:] = bumped.iloc[201:] * 1.5
    other = build_features(bumped)
    cols = FEATURE_COLUMNS + V1_COLUMNS
    cutoff = prices.index[200]
    pd.testing.assert_frame_equal(base.loc[:cutoff, cols], other.loc[:cutoff, cols])


def test_target_is_next_day_log_return():
    prices = make_prices()
    feats = build_features(prices)
    both = feats.dropna(subset=["target"])
    nxt = prices["close"].shift(-1).loc[both.index]
    expected = np.log(nxt / prices["close"].loc[both.index])
    np.testing.assert_allclose(both["target"], expected)


def test_last_row_kept_with_nan_target():
    prices = make_prices()
    feats = build_features(prices)
    assert feats.index[-1] == prices.index[-1]
    assert np.isnan(feats["target"].iloc[-1])
    assert feats["target"].iloc[:-1].notna().all()
    assert feats[FEATURE_COLUMNS + V1_COLUMNS].notna().all().all()


def test_ret_lag_1_is_todays_return():
    prices = make_prices()
    feats = build_features(prices)
    expected = np.log(prices["close"] / prices["close"].shift(1)).loc[feats.index]
    np.testing.assert_allclose(feats["ret_lag_1"], expected)
    np.testing.assert_allclose(
        feats["ret_lag_2"],
        np.log(prices["close"].shift(1) / prices["close"].shift(2)).loc[feats.index],
    )


def test_zero_volume_does_not_drop_rows():
    prices = make_prices()
    prices.iloc[-1, prices.columns.get_loc("volume")] = 0.0
    prices.iloc[-2, prices.columns.get_loc("volume")] = 0.0
    feats = build_features(prices)
    assert feats.index[-1] == prices.index[-1]
    assert feats["volume_change"].iloc[-1] == 0.0
    assert np.isfinite(feats["volume_change"]).all()


def test_column_layout():
    feats = build_features(make_prices())
    assert list(feats.columns) == FEATURE_COLUMNS + V1_COLUMNS + ["close", "target"]
    assert V1_COLUMNS == [f"close_lag_{k}" for k in range(5)]
