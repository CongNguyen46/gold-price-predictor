"""Feature engineering and the next-day log-return target."""

import numpy as np
import pandas as pd

RET_LAGS = 10
EXOG_LAGS = 5
V1_LAGS = 5
RSI_PERIOD = 14

FEATURE_COLUMNS: list[str] = (
    [f"ret_lag_{k}" for k in range(1, RET_LAGS + 1)]
    + [f"ret_mean_{w}" for w in (5, 10, 20)]
    + [f"ret_std_{w}" for w in (5, 10, 20)]
    + ["rsi_14", "close_sma20_ratio", "close_sma50_ratio", "hl_range", "volume_change"]
    + [
        f"{name}_ret_lag_{k}"
        for name in ("dxy", "spx", "vix")
        for k in range(1, EXOG_LAGS + 1)
    ]
    + [f"tnx_diff_lag_{k}" for k in range(1, EXOG_LAGS + 1)]
)
V1_COLUMNS: list[str] = [f"close_lag_{k}" for k in range(V1_LAGS)]


def _rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = (
        delta.clip(lower=0)
        .ewm(alpha=1 / period, adjust=False, min_periods=period)
        .mean()
    )
    loss = (
        (-delta.clip(upper=0))
        .ewm(alpha=1 / period, adjust=False, min_periods=period)
        .mean()
    )
    return 100 - 100 / (1 + gain / loss)


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    close = prices["close"]
    logret = np.log(close / close.shift(1))
    cols: dict[str, pd.Series] = {}

    for k in range(1, RET_LAGS + 1):
        cols[f"ret_lag_{k}"] = logret.shift(k - 1)
    for w in (5, 10, 20):
        cols[f"ret_mean_{w}"] = logret.rolling(w).mean()
    for w in (5, 10, 20):
        cols[f"ret_std_{w}"] = logret.rolling(w).std()

    cols["rsi_14"] = _rsi(close)
    cols["close_sma20_ratio"] = close / close.rolling(20).mean()
    cols["close_sma50_ratio"] = close / close.rolling(50).mean()
    cols["hl_range"] = (prices["high"] - prices["low"]) / close
    # Yesterday's volume change: Yahoo's latest-bar volume is often a placeholder
    # (a copy of the previous day's), so the forecast row must not read today's.
    # Zero or missing volume makes the change inf/NaN; treat it as "no change"
    # so rows are not dropped.
    vol = prices["volume"]
    cols["volume_change"] = (
        (vol / vol.shift(1) - 1)
        .replace([np.inf, -np.inf], np.nan)
        .shift(1)
        .fillna(0.0)
    )

    for name in ("dxy", "spx", "vix"):
        r = np.log(prices[name] / prices[name].shift(1))
        for k in range(1, EXOG_LAGS + 1):
            cols[f"{name}_ret_lag_{k}"] = r.shift(k - 1)
    tnx_diff = prices["tnx"].diff()
    for k in range(1, EXOG_LAGS + 1):
        cols[f"tnx_diff_lag_{k}"] = tnx_diff.shift(k - 1)

    for k in range(V1_LAGS):
        cols[f"close_lag_{k}"] = close.shift(k)

    out = pd.DataFrame(cols, index=prices.index)[FEATURE_COLUMNS + V1_COLUMNS]
    out["close"] = close
    out["target"] = np.log(close.shift(-1) / close)
    return out.dropna(subset=FEATURE_COLUMNS + V1_COLUMNS)
