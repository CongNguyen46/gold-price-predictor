"""Price download, alignment onto the gold calendar, and validation."""

import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from goldpred.config import Config

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
REQUIRED_COLUMNS = [c.lower() for c in OHLCV]
ATTEMPTS = 3
# Seconds to wait after each failed attempt; Yahoo rate-limits GitHub runners.
BACKOFF = (15, 60, 180)
FFILL_LIMIT = 3
JUMP_THRESHOLD = 0.15
NY = ZoneInfo("America/New_York")
SETTLE_CUTOFF = dtime(17, 0)

Downloader = Callable[[str, str], pd.DataFrame]


class FetchError(RuntimeError):
    pass


def yahoo_downloader(ticker: str, start: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(
        start=start, interval="1d", auto_adjust=False, raise_errors=True
    )
    df = df[OHLCV].copy()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    return df


def _download_with_retry(
    ticker: str, start: str, downloader: Downloader, sleep: Callable[[float], None]
) -> pd.DataFrame:
    last: Exception | None = None
    for attempt in range(ATTEMPTS):
        try:
            df = downloader(ticker, start)
            if df is not None and len(df) > 0:
                return df
            last = FetchError("empty frame")
        except Exception as exc:  # noqa: BLE001 - any failure is a failed attempt
            last = exc
        if attempt < ATTEMPTS - 1:  # no point sleeping after the final attempt
            sleep(BACKOFF[attempt])
    raise FetchError(f"{ticker}: no data after {ATTEMPTS} attempts ({last})")


def last_complete_session(now_ny: datetime) -> date:
    """Latest date whose gold bar can be complete at ``now_ny`` (New York time).

    Today's bar settles at 17:00 New York. Globex reopens at 18:00 and Yahoo
    then starts a bar dated the next day, so any bar dated after this is
    partial and must be dropped. A Sunday-evening Monday bar is dated after
    Sunday, so weekends need no special case.
    """
    today = now_ny.date()
    return today if now_ny.time() >= SETTLE_CUTOFF else today - timedelta(days=1)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_prices(
    cfg: Config,
    downloader: Downloader = yahoo_downloader,
    now: datetime | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    now_ny = now.astimezone(NY)

    gold = _clean(_download_with_retry(cfg.gold_ticker, cfg.start, downloader, sleep))
    _require_columns(cfg.gold_ticker, gold, OHLCV)
    gold = gold[OHLCV]
    gold.columns = [c.lower() for c in OHLCV]

    gold = gold[gold.index <= pd.Timestamp(last_complete_session(now_ny))]
    gold = gold[gold["close"].notna()]
    # A missing high/low must not cost the whole day: treat the bar as having
    # no range (high = low = close, so hl_range = 0). A missing volume is left
    # as NaN; build_features treats it as "no volume change".
    for col in ("high", "low"):
        gold[col] = gold[col].fillna(gold["close"])

    out = gold
    for name, ticker in cfg.exog.items():
        ex = _clean(_download_with_retry(ticker, cfg.start, downloader, sleep))
        _require_columns(ticker, ex, ["Close"])
        # Forward-fill from the exog's own prior dates onto gold's calendar.
        out[name] = (
            ex["Close"].dropna().reindex(gold.index, method="ffill", limit=FFILL_LIMIT)
        )

    out = out.dropna(subset=list(cfg.exog))
    # The latest completed gold bar with a close, before exog-based dropping.
    # Callers compare it with the latest feature date so a day lost to stale
    # exog data fails loudly instead of being skipped.
    out.attrs["last_gold_bar"] = gold.index.max().date() if len(gold) else None
    return out


def _require_columns(ticker: str, df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise FetchError(f"{ticker}: missing columns {missing}")


def validate_prices(prices: pd.DataFrame, last_logged_as_of: date | None) -> list[date]:
    if prices.empty:
        raise FetchError("price frame is empty")
    missing = [c for c in REQUIRED_COLUMNS if c not in prices.columns]
    if missing:
        raise FetchError(f"price frame is missing columns {missing}")
    if prices["close"].isna().any():
        raise FetchError("price frame has a NaN close")
    cols = [c for c in prices.columns if c != "volume"]
    if (prices[cols] <= 0).any().any():
        raise FetchError("non-positive price found")
    latest = prices.index.max().date()
    if last_logged_as_of is not None and latest < last_logged_as_of:
        raise FetchError(
            f"latest price date {latest} is earlier than last logged {last_logged_as_of}"
        )
    jumps = prices["close"].pct_change().abs() > JUMP_THRESHOLD
    return [d.date() for d in prices.index[jumps]]


def save_snapshot(prices: pd.DataFrame, path: Path) -> None:
    """Write the price frame so that reloading it reproduces it exactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = prices.copy()
    out.index.name = "Date"
    out.to_csv(path, float_format="%.17g", lineterminator="\n")


def load_snapshot(path: Path) -> pd.DataFrame:
    """Read a snapshot written by save_snapshot."""
    df = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
    return df.astype("float64")
