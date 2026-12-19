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


def pred_rows(model: str, close: pd.Series, dates, pred_offset: float) -> pd.DataFrame:
    actual = close.loc[dates]
    return pd.DataFrame(
        {
            "date": dates,
            "model": model,
            "refit_date": dates,
            "last_close": close.shift(1).loc[dates].to_numpy(),
            "pred_return": 0.0,
            "actual_return": 0.0,
            "pred_price": close.shift(1).loc[dates].to_numpy() + pred_offset,
            "actual_price": actual.to_numpy(),
        }
    )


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
    close = synthetic_close()
    dates = v1_test_dates(close)
    preds = pd.concat(
        [
            pred_rows("naive", close, dates, 0.0),
            pred_rows("m", close, dates[1:], 1.0),
            pred_rows("outside", close, close.index[:5][1:], 0.0),
        ],
        ignore_index=True,
    )
    result = compare_v1(close, preds)
    rows = {r["model"]: r for r in result["v2_rows"]}
    assert set(rows) == {"naive", "m"}
    m = rows["m"]
    assert m["days"] == result["test"]["days"] - 1
    own = dates[1:]
    naive_mae = np.mean(np.abs(close.loc[own] - close.shift(1).loc[own]))
    own_mae = np.mean(np.abs(close.loc[own] - close.shift(1).loc[own] - 1.0))
    assert m["mae"] == pytest.approx(own_mae)
    assert m["ratio"] == pytest.approx(m["mae"] / naive_mae)
    assert rows["naive"]["days"] == result["test"]["days"]
    assert rows["naive"]["ratio"] == 1.0
    ratios = [r["ratio"] for r in result["v2_rows"]]
    assert ratios == sorted(ratios)


def test_v2_rows_empty_without_overlap():
    close = synthetic_close()
    preds = pred_rows("naive", close, close.index[1:5], 0.0)
    assert compare_v1(close, preds)["v2_rows"] == []
    assert compare_v1(close, None)["v2_rows"] == []


def test_section_without_v2_rows(real_result):
    text = render_v1_section(real_result)
    assert NO_V2 in text
    assert text.count("| Model |") == 1


def test_price_revision_sentence():
    close = synthetic_close()
    dates = v1_test_dates(close)
    same = pred_rows("naive", close, dates, 0.0)
    assert compare_v1(close, same)["price_revision"] is None
    assert "Yahoo has since revised" not in render_v1_section(compare_v1(close, same))

    revised = same.copy()
    revised.loc[0, "actual_price"] = 2435.0
    result = compare_v1(close, revised)
    rev = result["price_revision"]
    assert rev["date"] == dates[0].date().isoformat()
    assert rev["v2_close"] == 2435.0
    text = render_v1_section(result)
    assert "Yahoo has since revised its GC=F history" in text
    assert "$2,435.00 today" in text
    assert f"${rev['v1_close']:,.2f} in v1's download" in text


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
