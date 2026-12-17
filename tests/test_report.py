import json

import numpy as np
import pandas as pd
import pytest

from goldpred.config import BacktestConfig, Config
from goldpred.metrics import METRIC_COLUMNS, PRED_COLUMNS
from goldpred.report import (
    build_results,
    headline_model,
    load_results,
    pick_champion,
    render_backtest_section,
    write_report,
)


def _table(rows):
    df = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    return df


def _row(model, ratio, stat=np.nan, p=np.nan):
    return [model, 100, 1.0, 1.2, 0.5, 0.5, ratio, stat, p]


def _cfg(models=("naive", "drift", "ridge", "lgbm"), headline="ridge"):
    return Config(
        gold_ticker="GC=F",
        exog={},
        start="2010-01-01",
        horizon=1,
        seed=7,
        headline_model=headline,
        models=list(models),
        backtest=BacktestConfig(recent_years=2),
    )


def test_pick_champion_ignores_ineligible_even_if_lower():
    t = _table([_row("naive", np.nan), _row("drift", 0.5), _row("ridge", 0.9, -2.5, 0.01)])
    c = pick_champion(t, ["ridge", "lgbm"])
    assert c["model"] == "ridge"
    assert c["beats_naive"] is True
    assert c["significant"] is True


def test_pick_champion_tie_alphabetical_and_nan_skipped():
    t = _table([_row("ridge", 0.9), _row("lgbm", 0.9), _row("ets", np.nan)])
    assert pick_champion(t, ["ridge", "lgbm", "ets"])["model"] == "lgbm"


def test_pick_champion_none_when_nothing_eligible():
    t = _table([_row("naive", np.nan), _row("ridge", np.nan)])
    assert pick_champion(t, ["ridge"]) is None
    assert pick_champion(t, []) is None


def test_pick_champion_boundaries():
    c = pick_champion(_table([_row("ridge", 1.0, -3.0, 0.001)]), ["ridge"])
    assert c["beats_naive"] is False
    c = pick_champion(_table([_row("ridge", 0.9, 2.0, 0.04)]), ["ridge"])
    assert c["beats_naive"] is True and c["significant"] is False
    c = pick_champion(_table([_row("ridge", 0.9, -2.0, 0.04)]), ["ridge"])
    assert c["significant"] is True


def _preds():
    dates = pd.bdate_range("2021-01-04", "2023-12-29")
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, len(dates))
    frames = []
    for model, scale in [("naive", 0.0), ("ridge", 0.0005), ("lgbm", 0.002)]:
        if model == "naive":
            pred = np.zeros(len(dates))
        else:
            pred = base + rng.normal(0, scale, len(dates))
        last = np.full(len(dates), 100.0)
        frames.append(
            pd.DataFrame(
                {
                    "date": [d.strftime("%Y-%m-%d") for d in dates],
                    "model": model,
                    "refit_date": "2021-01-04",
                    "last_close": last,
                    "pred_return": pred,
                    "actual_return": base,
                    "pred_price": last * np.exp(pred),
                    "actual_price": last * np.exp(base),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[PRED_COLUMNS]


def test_build_results_periods_and_champion():
    preds = _preds()
    res = build_results(preds, _cfg(), "2023-12-29", "data/snapshots/x.csv", "abc")
    assert res["data_end"] == "2023-12-29" and res["git_sha"] == "abc"
    assert res["seed"] == 7 and res["refit_every"] == 21 and res["recent_years"] == 2
    assert res["models"] == ["naive", "drift", "ridge", "lgbm"]
    full, recent = res["periods"]["full"], res["periods"]["recent"]
    assert full["start"] == "2021-01-04" and full["end"] == "2023-12-29"
    assert recent["start"] > "2021-12-29"
    assert recent["start"] <= "2022-01-04"
    assert {r["model"] for r in full["rows"]} == {"naive", "ridge", "lgbm"}
    assert res["champion"]["model"] == "ridge"
    rrow = next(r for r in recent["rows"] if r["model"] == "ridge")
    assert res["champion"]["mae_ratio_vs_naive"] == rrow["mae_ratio_vs_naive"]


def _res(champion, y=2):
    return {
        "test_start": "2020-01-01",
        "data_end": "2026-12-17",
        "refit_every": 21,
        "recent_years": y,
        "periods": {
            "full": {
                "start": "2020-01-02",
                "end": "2026-12-17",
                "rows": [
                    {"model": "naive", "n": 10, "mae": 5.0, "rmse": 6.0, "mape": 0.3,
                     "hit_rate": None, "mae_ratio_vs_naive": None, "dm_stat": None,
                     "dm_pvalue": None},
                ],
            }
        },
        "champion": champion,
    }


def _champ(ratio, stat, p, beats, sig):
    return {"model": "ridge", "mae_ratio_vs_naive": ratio, "dm_stat": stat,
            "dm_pvalue": p, "beats_naive": beats, "significant": sig}


def test_render_texts():
    t = render_backtest_section(_res(_champ(0.9, -2.5, 0.0123, True, True)))
    assert (
        "Champion: **ridge**. Over the last 2 years of the backtest its MAE is 0.90× "
        "the naive forecast's (10.0% lower), and a Diebold–Mariano test says the "
        "difference is significant (p = 0.012)."
    ) in t
    t = render_backtest_section(_res(_champ(0.9, -1.0, 0.3, True, False)))
    assert (
        "Champion: **ridge**. Over the last 2 years of the backtest its MAE is 0.90× "
        "the naive forecast's (10.0% lower), but a Diebold–Mariano test can't tell "
        "that apart from luck (p = 0.300)."
    ) in t
    t = render_backtest_section(_res(_champ(1.05, 1.0, 0.3, False, False)))
    assert (
        'No model beats the naive "tomorrow = today" forecast over the last 2 years '
        "of the backtest. The closest is **ridge** at 1.05× naive's MAE. It leads the "
        "dashboard anyway, but its forecasts should be read as no better than naive."
    ) in t
    t = render_backtest_section(_res(None))
    assert "No champion: no eligible model could be compared with naive." in t


def test_render_title_table_and_dash():
    t = render_backtest_section(_res(None))
    assert (
        "Walk-forward backtest, 2020-01-01 to 2026-12-17, refit every 21 trading days."
    ) in t
    assert (
        "| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive "
        "| DM p-value vs naive |"
    ) in t
    naive_line = next(ln for ln in t.splitlines() if ln.startswith("| naive"))
    assert naive_line.count("—") == 3


def test_write_report_json_and_idempotent(tmp_path):
    preds = _preds()
    res = build_results(preds, _cfg(), "2023-12-29", "s.csv", "abc")
    write_report(res, preds, tmp_path)
    raw = (tmp_path / "results.json").read_text()
    assert "NaN" not in raw and raw.endswith("\n")
    loaded = json.loads(raw)
    naive = next(r for r in loaded["periods"]["full"]["rows"] if r["model"] == "naive")
    assert naive["hit_rate"] is None and naive["dm_pvalue"] is None
    md = (tmp_path / "results.md").read_text()
    assert md.startswith("# Backtest results\n")
    assert render_backtest_section(loaded) in md
    assert (tmp_path / "predictions.csv").read_text().splitlines()[0] == ",".join(PRED_COLUMNS)
    first = [(tmp_path / n).read_bytes() for n in ("results.json", "results.md", "predictions.csv")]
    write_report(res, preds, tmp_path)
    second = [(tmp_path / n).read_bytes() for n in ("results.json", "results.md", "predictions.csv")]
    assert first == second


def test_load_results(tmp_path):
    assert load_results(tmp_path / "nope.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError):
        load_results(bad)
    nochamp = tmp_path / "nc.json"
    nochamp.write_text("{}")
    with pytest.raises(ValueError):
        load_results(nochamp)
    badchamp = tmp_path / "bc.json"
    badchamp.write_text('{"champion": "lgbm"}')
    with pytest.raises(ValueError):
        load_results(badchamp)
    ok = tmp_path / "ok.json"
    ok.write_text('{"champion": null}')
    with pytest.raises(ValueError):  # loads as a dict but cannot be rendered
        load_results(ok)


def test_headline_model():
    cfg = _cfg(headline="ridge")
    assert headline_model(cfg, {"champion": {"model": "lgbm"}}) == "lgbm"
    assert headline_model(cfg, None) == "ridge"
    assert headline_model(cfg, {"champion": None}) == "ridge"
    assert headline_model(cfg, {"champion": {"model": "zzz"}}) == "ridge"
