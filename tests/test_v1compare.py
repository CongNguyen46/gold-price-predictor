import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from goldpred.v1compare import (
    NO_V2,
    compare_v1,
    load_v1_close,
    load_v1_report,
    render_v1_section,
    v1_linear_split,
    write_v1_report,
)

V1_CSV = Path(__file__).parent.parent / "data" / "v1" / "gold_price.csv"
PINNED_SHA = "3296665e007275ff2faf46a6cdfbe5c9df04601d4146b14a543362db4d2de2e4"


def synthetic_close(n: int = 60) -> pd.Series:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.Series(2000 + np.cumsum(rng.normal(0, 10, n)), index=idx, name="close")


def write_v1_csv(path: Path, close: pd.Series) -> None:
    """Write `close` in the 3-row yfinance header shape of the real v1 file."""
    lines = [
        "Price,Close,High,Low,Open,Volume",
        "Ticker,GC=F,GC=F,GC=F,GC=F,GC=F",
        "Date,,,,,",
    ]
    for d, c in close.items():
        lines.append(f"{d.date().isoformat()},{c!r},{c!r},{c!r},{c!r},1")
    path.write_text("\n".join(lines) + "\n")


def v1_test_dates(close: pd.Series) -> pd.DatetimeIndex:
    return v1_linear_split(close)[3].index


def pred_rows(
    model: str, close: pd.Series, targets, pred_offset: float
) -> pd.DataFrame:
    """Backtest-shaped rows that forecast `targets`.

    As in the real file, `date` is the as-of day (the trading day before the
    target), `last_close` is that day's close and `actual_price` is the target's.
    """
    pos = close.index.get_indexer(pd.DatetimeIndex(targets))
    asof = close.index[pos - 1]
    last = close.iloc[pos - 1].to_numpy()
    return pd.DataFrame(
        {
            "date": asof,
            "model": model,
            "refit_date": asof,
            "last_close": last,
            "pred_return": 0.0,
            "actual_return": 0.0,
            "pred_price": last + pred_offset,
            "actual_price": close.iloc[pos].to_numpy(),
        }
    )


def padded(full: pd.Series, n: int = 50):
    """v1's close is `full[:n]`; v2 also knows the day after, so the last
    test day's row has a known target."""
    close = full.iloc[:n]
    return close, v1_test_dates(close)


@pytest.fixture(scope="module")
def real_result():
    return compare_v1(load_v1_close(V1_CSV), None)


def test_v1_file_is_unmodified():
    assert hashlib.sha256(V1_CSV.read_bytes()).hexdigest() == PINNED_SHA


def test_load_v1_close():
    close = load_v1_close(V1_CSV)
    assert len(close) == 1439
    assert close.index[0] == pd.Timestamp("2020-01-02")
    assert close.index[-1] == pd.Timestamp("2025-09-19")
    assert close.notna().all()
    assert close.name == "close"


def test_reproduces_v1_linear_and_naive(real_result):
    assert real_result["test"] == {
        "start": "2024-08-01",
        "end": "2025-09-19",
        "days": 287,
    }
    lin, nai = real_result["v1_rows"]
    assert lin["model"] == "v1_linear" and nai["model"] == "naive"
    assert (lin["mae"], lin["rmse"], lin["mape"]) == pytest.approx(
        (25.7029, 34.4678, 0.8552), abs=1e-3
    )
    assert (nai["mae"], nai["rmse"], nai["mape"]) == pytest.approx(
        (25.2787, 34.0856, 0.8410), abs=1e-3
    )
    assert lin["ratio"] == pytest.approx(1.0168, abs=1e-3)
    assert nai["ratio"] == 1.0


def test_v1_lstm_window(real_result):
    lstm = real_result["v1_lstm"]
    assert lstm["start"] == "2024-08-08"
    assert lstm["end"] == "2025-09-19"
    assert lstm["days"] == 282
    assert lstm["naive_mae"] == pytest.approx(25.5291, abs=1e-3)
    assert lstm["ratio_notebook"] == pytest.approx(1.786, abs=1e-3)
    assert lstm["ratio_report"] == pytest.approx(2.013, abs=1e-3)


def test_v2_rows_use_common_dates():
    full = synthetic_close()
    close, dates = padded(full)
    extra = full.index[50:51]  # the as-of row for the last test day
    preds = pd.concat(
        [
            pred_rows("naive", full, dates.append(extra), 0.0),
            pred_rows("m", full, dates[1:], 1.0),
            pred_rows("outside", full, close.index[:5][1:], 0.0),
        ],
        ignore_index=True,
    )
    result = compare_v1(close, preds)
    rows = {r["model"]: r for r in result["v2_rows"]}
    assert set(rows) == {"naive", "m"}
    m = rows["m"]
    assert m["days"] == result["test"]["days"] - 1
    own = dates[1:]
    prev = full.shift(1)
    naive_mae = np.mean(np.abs(full.loc[own] - prev.loc[own]))
    own_mae = np.mean(np.abs(full.loc[own] - prev.loc[own] - 1.0))
    assert m["mae"] == pytest.approx(own_mae)
    assert m["ratio"] == pytest.approx(m["mae"] / naive_mae)
    assert rows["naive"]["days"] == result["test"]["days"]
    assert rows["naive"]["ratio"] == 1.0
    ratios = [r["ratio"] for r in result["v2_rows"]]
    assert ratios == sorted(ratios)


def test_v2_rows_align_on_target_dates():
    full = synthetic_close()
    close, dates = padded(full)
    t, t2 = dates[0], dates[1]
    # The row as-of T-1 forecasts v1 test day T and counts for it.
    row = pred_rows("naive", full, pd.DatetimeIndex([t]), 0.0)
    assert row["date"].iloc[0] < t
    pad = pred_rows("naive", full, pd.DatetimeIndex([t2]), 0.0)  # as-of T
    rows = compare_v1(close, pd.concat([row, pad]))["v2_rows"]
    assert [(r["model"], r["days"]) for r in rows] == [("naive", 1)]
    assert rows[0]["mae"] == pytest.approx(
        abs(full.loc[t] - full.loc[row["date"].iloc[0]])
    )
    # The row as-of T forecasts T+1, so it never counts for day T.
    t3 = dates[2]
    nxt = pred_rows("naive", full, pd.DatetimeIndex([t3]), 0.0)  # as-of T+1
    rows = compare_v1(close, pd.concat([pad, nxt]))["v2_rows"]
    assert rows[0]["days"] == 1
    assert rows[0]["mae"] == pytest.approx(abs(full.loc[t2] - full.loc[t]))


def test_v2_rows_empty_without_overlap():
    close = synthetic_close()
    preds = pred_rows("naive", close, close.index[2:5], 0.0)
    assert compare_v1(close, preds)["v2_rows"] == []
    assert compare_v1(close, None)["v2_rows"] == []


def test_section_without_v2_rows(real_result):
    text = render_v1_section(real_result)
    assert NO_V2 in text
    assert text.count("| Model |") == 1


def test_price_revision_sentence():
    full = synthetic_close()
    close, dates = padded(full)
    targets = dates.append(full.index[50:51])
    same = pred_rows("naive", full, targets, 0.0)
    assert compare_v1(close, same)["price_revision"] is None
    assert "Yahoo has since revised" not in render_v1_section(compare_v1(close, same))

    revised = same.copy()
    i = revised.index[revised["date"] == dates[0]][0]
    revised.loc[i, "last_close"] = 2435.0  # v2's close on the first test day
    result = compare_v1(close, revised)
    rev = result["price_revision"]
    assert rev["date"] == dates[0].date().isoformat()
    assert rev["v2_close"] == 2435.0
    assert rev["v1_close"] == pytest.approx(close.loc[dates[0]])
    text = render_v1_section(result)
    assert "Yahoo has since revised its GC=F history" in text
    assert "$2,435.00 today" in text
    assert f"${rev['v1_close']:,.2f} in v1's download" in text


def test_price_revision_on_real_backtest_file():
    path = Path(__file__).parent.parent / "reports" / "backtest" / "predictions.csv"
    preds = pd.read_csv(path, parse_dates=["date"])
    close = load_v1_close(V1_CSV)
    rev = compare_v1(close, preds)["price_revision"]
    if rev is None:
        pytest.skip("Yahoo's history currently matches v1's download")
    row = preds[preds["date"] == pd.Timestamp(rev["date"])]
    assert not row.empty
    # The revised close is the committed naive last_close on that as-of date.
    assert rev["v2_close"] == pytest.approx(row["last_close"].iloc[0])
    assert rev["v2_close"] != pytest.approx(rev["v1_close"])


def test_string_dates_give_the_same_comparison():
    """`backtest` passes walk_forward's frame, whose dates are ISO strings."""
    path = Path(__file__).parent.parent / "reports" / "backtest" / "predictions.csv"
    parsed = pd.read_csv(path, parse_dates=["date"])
    as_text = pd.read_csv(path)
    assert not pd.api.types.is_datetime64_any_dtype(as_text["date"])
    close = load_v1_close(V1_CSV)
    expected = compare_v1(close, parsed)
    got = compare_v1(close, as_text)
    assert expected["v2_rows"]
    assert got["v2_rows"] == expected["v2_rows"]
    assert got["price_revision"] == expected["price_revision"]


def test_section_is_deterministic_and_worse_sentence(real_result):
    assert render_v1_section(real_result) == render_v1_section(real_result)
    text = render_v1_section(real_result)
    assert "v1's model was 1.7% worse than simply repeating the previous close." in text
    assert "reported MAE $25.70 and MAPE 0.85%" in text


def test_write_and_load_report(tmp_path, real_result):
    write_v1_report(real_result, tmp_path / "v1")
    assert (
        (tmp_path / "v1" / "comparison.md")
        .read_text()
        .startswith("# v1 → v2 comparison")
    )
    assert load_v1_report(tmp_path / "v1" / "comparison.json") == real_result
    assert load_v1_report(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(ValueError):
        load_v1_report(bad)
    bad.write_text("{}")
    with pytest.raises(ValueError):
        load_v1_report(bad)
