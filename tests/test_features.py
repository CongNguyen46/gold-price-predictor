import numpy as np
import pandas as pd
from conftest import make_prices

from goldpred.features import FEATURE_COLUMNS, V1_COLUMNS, build_features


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
    # volume_change is lagged a day, so zeros on days -2/-3 reach the last row
    # as 0/0 (NaN -> 0); the zero on day -4 makes day -3's change x/0 (inf -> 0).
    for k in (2, 3, 4):
        prices.iloc[-k, prices.columns.get_loc("volume")] = 0.0
    feats = build_features(prices)
    assert feats.index[-1] == prices.index[-1]
    assert feats["volume_change"].iloc[-1] == 0.0
    assert feats["volume_change"].iloc[-2] == 0.0
    assert np.isfinite(feats["volume_change"]).all()


def test_volume_change_is_previous_days_change():
    # Yahoo's latest-bar volume is often a placeholder (a copy of the previous
    # day's), so the forecast row must not read today's volume.
    prices = make_prices()
    feats = build_features(prices)
    vol = prices["volume"]
    expected = (vol.shift(1) / vol.shift(2) - 1).loc[feats.index]
    np.testing.assert_allclose(feats["volume_change"], expected)

    bumped = prices.copy()
    bumped.iloc[-1, bumped.columns.get_loc("volume")] *= 7
    assert build_features(bumped)["volume_change"].iloc[-1] == feats[
        "volume_change"
    ].iloc[-1]


def test_nan_volume_on_latest_day_keeps_row():
    prices = make_prices()
    prices.iloc[-1, prices.columns.get_loc("volume")] = np.nan
    feats = build_features(prices)
    assert feats.index[-1] == prices.index[-1]
    assert np.isfinite(feats["volume_change"]).all()


def test_column_layout():
    feats = build_features(make_prices())
    assert list(feats.columns) == FEATURE_COLUMNS + V1_COLUMNS + ["close", "target"]
    assert V1_COLUMNS == [f"close_lag_{k}" for k in range(5)]
