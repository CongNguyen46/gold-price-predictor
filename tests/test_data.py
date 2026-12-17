from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices

from goldpred.config import Config
from goldpred.data import (
    FetchError,
    fetch_prices,
    load_snapshot,
    save_snapshot,
    validate_prices,
)

CFG = Config(
    gold_ticker="GC=F",
    exog={"dxy": "DX-Y.NYB", "tnx": "^TNX", "spx": "^GSPC", "vix": "^VIX"},
    start="2020-01-01",
    horizon=1,
    seed=42,
    headline_model="lightgbm",
    models=["naive"],
)
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


def frame(dates, base=100.0):
    idx = pd.DatetimeIndex(dates)
    n = len(idx)
    close = base + np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.full(n, 1000.0),
        },
        index=idx,
    )


class Fake:
    def __init__(self, frames):
        self.frames = frames
        self.calls = []

    def __call__(self, ticker, start):
        self.calls.append(ticker)
        return self.frames[ticker]


def make(gold_dates, exog_dates=None):
    exog_dates = exog_dates or {}
    frames = {"GC=F": frame(gold_dates)}
    for t in CFG.exog.values():
        frames[t] = frame(exog_dates.get(t, gold_dates), base=50.0)
    return Fake(frames)


def run(fake, now=NOW, sleeps=None):
    rec = [] if sleeps is None else sleeps
    return fetch_prices(CFG, downloader=fake, now=now, sleep=rec.append)


def test_aligns_exog_to_gold_days_with_ffill_limit_3():
    gold = pd.date_range("2026-12-01", periods=10)  # Dec 1..10
    vix = "^VIX"
    # VIX missing Dec 3-4 (2-day gap, filled) ...
    ok = [d for d in gold if d not in (gold[2], gold[3])]
    out = run(make(gold, {vix: ok}))
    assert len(out) == 10
    assert out.loc[gold[2], "vix"] == out.loc[gold[1], "vix"]
    assert list(out.columns) == [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "dxy",
        "tnx",
        "spx",
        "vix",
    ]
    # ... and a 4-day gap leaves NaN on the 4th day, which is dropped
    ok = [d for d in gold if d not in gold[3:7]]
    out = run(make(gold, {vix: ok}))
    assert gold[5] in out.index and gold[6] not in out.index
    assert out.loc[gold[5], "vix"] == out.loc[gold[2], "vix"]
    assert len(out) == 9


def test_ffill_carries_exog_value_from_date_not_in_gold_index():
    gold = pd.DatetimeIndex(["2026-12-01", "2026-12-03"])
    exog = pd.DatetimeIndex(["2026-12-01", "2026-12-02"])
    out = run(make(gold, {"^VIX": exog}))
    assert out.loc["2026-12-03", "vix"] == 51.0  # Dec 2 value, not in gold


def test_keeps_latest_gold_row_when_exog_lags_one_day():
    gold = pd.date_range("2026-12-14", periods=5)
    out = run(make(gold, {"^TNX": gold[:-1]}))
    assert out.index[-1] == gold[-1]
    assert not out.loc[gold[-1]].isna().any()


def test_retries_then_raises_fetch_error_when_ticker_always_empty():
    gold = pd.date_range("2026-12-01", periods=5)
    fake = make(gold)
    fake.frames["^VIX"] = frame([]).iloc[0:0]
    sleeps = []
    with pytest.raises(FetchError):
        run(fake, sleeps=sleeps)
    assert fake.calls.count("^VIX") == 3
    assert sleeps == [15, 60]  # no sleep after the final attempt


def test_downloader_exception_counts_as_failed_attempt_then_succeeds():
    gold = pd.date_range("2026-12-01", periods=5)
    fake = make(gold)
    good = fake.frames["GC=F"]
    state = {"n": 0}

    def flaky(ticker, start):
        if ticker == "GC=F":
            state["n"] += 1
            if state["n"] < 3:
                raise OSError("boom")
            return good
        return fake(ticker, start)

    sleeps = []
    out = fetch_prices(CFG, downloader=flaky, now=NOW, sleep=sleeps.append)
    assert len(out) == 5 and sleeps == [15, 60]


def test_partial_bar_dropped_before_1700_new_york():
    gold = pd.date_range("2026-12-15", periods=3)  # Dec 15,16,17
    now = datetime(2026, 12, 17, 16, 0, tzinfo=ZoneInfo("America/New_York"))
    out = run(make(gold), now=now)
    assert out.index[-1] == pd.Timestamp("2026-12-16")


@pytest.mark.parametrize(
    "now,day",
    [
        (datetime(2026, 12, 17, 22, 30, tzinfo=UTC), "2026-12-17"),
        (datetime(2026, 7, 15, 22, 30, tzinfo=UTC), "2026-07-15"),
    ],
)
def test_partial_bar_kept_after_cron_in_winter_and_summer(now, day):
    gold = pd.date_range(end=day, periods=3)
    out = run(make(gold), now=now)
    assert out.index[-1] == pd.Timestamp(day)


def test_naive_now_treated_as_utc():
    gold = pd.date_range("2026-12-15", periods=3)
    out = run(make(gold), now=datetime(2026, 12, 17, 22, 30))
    assert out.index[-1] == pd.Timestamp("2026-12-17")


def prices(closes, start="2026-12-01"):
    idx = pd.date_range(start, periods=len(closes))
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000.0] * len(closes),
        },
        index=idx,
    )


def test_validate_flags_moves_over_15_percent():
    p = prices([100.0, 101.0, 120.0, 121.0])
    assert validate_prices(p, None) == [date(2026, 12, 3)]


def test_validate_raises_when_latest_date_moves_backwards():
    p = prices([100.0, 101.0])
    with pytest.raises(FetchError):
        validate_prices(p, date(2026, 12, 25))
    assert validate_prices(p, date(2026, 12, 2)) == []


def test_validate_raises_on_empty_and_non_positive():
    with pytest.raises(FetchError):
        validate_prices(prices([]), None)
    with pytest.raises(FetchError):
        validate_prices(prices([100.0, 0.0, 100.0]), None)


@pytest.mark.parametrize(
    "now,day,kept",
    [
        # 21:30 UTC is after 17:00 on the UTC clock but 16:30 EST: drop.
        (datetime(2026, 12, 17, 21, 30, tzinfo=UTC), "2026-12-17", False),
        # Same UTC instant in July is 17:30 EDT: keep.
        (datetime(2026, 7, 15, 21, 30, tzinfo=UTC), "2026-07-15", True),
    ],
)
def test_partial_bar_boundary_depends_on_new_york_conversion(now, day, kept):
    gold = pd.date_range(end=day, periods=3)
    out = run(make(gold), now=now)
    assert (out.index[-1] == pd.Timestamp(day)) is kept


def test_exog_nan_close_on_latest_day_is_forward_filled():
    gold = pd.date_range("2026-12-14", periods=5)
    fake = make(gold)
    fake.frames["^VIX"].iloc[-1, fake.frames["^VIX"].columns.get_loc("Close")] = np.nan
    out = run(fake)
    assert out.index[-1] == gold[-1]
    assert out.loc[gold[-1], "vix"] == out.loc[gold[-2], "vix"]


@pytest.mark.parametrize(
    "now,gold_end,latest",
    [
        # Summer cron: 22:30 UTC is 18:30 EDT, after Globex reopened at 18:00,
        # so Yahoo already has a partial bar dated tomorrow.
        (datetime(2026, 7, 15, 22, 30, tzinfo=UTC), "2026-07-16", "2026-07-15"),
        # Sunday evening: Monday's bar has started; Friday is the last complete.
        (
            datetime(2026, 12, 13, 19, 0, tzinfo=ZoneInfo("America/New_York")),
            "2026-12-14",
            "2026-12-11",
        ),
        # Winter 21:30 UTC is 16:30 EST: today's and tomorrow's bars dropped.
        (datetime(2026, 12, 17, 21, 30, tzinfo=UTC), "2026-12-18", "2026-12-16"),
    ],
)
def test_bars_dated_after_last_complete_session_are_dropped(now, gold_end, latest):
    gold = pd.bdate_range(end=gold_end, periods=6)
    out = run(make(gold), now=now)
    assert out.index[-1] == pd.Timestamp(latest)


def _nan_latest(fake, ticker, col):
    df = fake.frames[ticker]
    df.iloc[-1, df.columns.get_loc(col)] = np.nan


def test_nan_volume_on_latest_day_keeps_row():
    gold = pd.date_range("2026-12-14", periods=5)
    fake = make(gold)
    _nan_latest(fake, "GC=F", "Volume")
    out = run(fake)
    assert out.index[-1] == gold[-1]
    assert np.isnan(out.loc[gold[-1], "volume"])


@pytest.mark.parametrize("col", ["High", "Low"])
def test_nan_high_or_low_on_latest_day_is_set_to_close(col):
    gold = pd.date_range("2026-12-14", periods=5)
    fake = make(gold)
    _nan_latest(fake, "GC=F", col)
    out = run(fake)
    assert out.index[-1] == gold[-1]
    last = out.loc[gold[-1]]
    assert last[col.lower()] == last["close"]
    assert not last[["open", "high", "low", "close"]].isna().any()


def test_nan_close_row_is_dropped():
    gold = pd.date_range("2026-12-14", periods=5)
    fake = make(gold)
    _nan_latest(fake, "GC=F", "Close")
    out = run(fake)
    assert out.index[-1] == gold[-2]
    assert out.attrs["last_gold_bar"] == gold[-2].date()


def test_last_gold_bar_recorded_even_when_latest_row_dropped_for_stale_exog():
    gold = pd.date_range("2026-12-10", periods=8)
    out = run(make(gold, {"^VIX": gold[:-4]}))  # 4 days stale > ffill limit 3
    assert out.index[-1] == gold[-2]
    assert out.attrs["last_gold_bar"] == gold[-1].date()


def test_last_gold_bar_ignores_partial_bars():
    gold = pd.bdate_range(end="2026-07-16", periods=6)
    out = run(make(gold), now=datetime(2026, 7, 15, 22, 30, tzinfo=UTC))
    assert out.attrs["last_gold_bar"] == date(2026, 7, 15)


def test_validate_raises_on_nan_close_or_missing_column():
    p = prices([100.0, np.nan, 101.0])
    with pytest.raises(FetchError, match="NaN close"):
        validate_prices(p, None)
    with pytest.raises(FetchError, match="missing columns"):
        validate_prices(prices([100.0, 101.0]).drop(columns=["volume"]), None)


def test_single_failure_sleeps_15_seconds_then_succeeds():
    gold = pd.date_range("2026-12-01", periods=5)
    fake = make(gold)
    state = {"n": 0}

    def flaky(ticker, start):
        if ticker == "GC=F" and state["n"] == 0:
            state["n"] += 1
            raise OSError("rate limited")
        return fake(ticker, start)

    sleeps = []
    fetch_prices(CFG, downloader=flaky, now=NOW, sleep=sleeps.append)
    assert sleeps == [15]


def test_snapshot_round_trips_exactly(tmp_path):
    prices = make_prices(300)
    path = tmp_path / "s" / "snap.csv"
    save_snapshot(prices, path)
    pd.testing.assert_frame_equal(load_snapshot(path), prices, check_freq=False)
