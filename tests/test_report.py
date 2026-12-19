import json

import numpy as np
import pandas as pd
import pytest

from goldpred.config import BacktestConfig, Config
from goldpred.metrics import METRIC_COLUMNS, PRED_COLUMNS
from goldpred.report import (
    CAVEAT,
    build_results,
    headline_caveat,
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
            },
            "recent": {
                "start": "2024-12-18",
                "end": "2026-12-17",
                "rows": [
                    {"model": "naive", "n": 4, "mae": 5.0, "rmse": 6.0, "mape": 0.3,
                     "hit_rate": None, "mae_ratio_vs_naive": None, "dm_stat": None,
                     "dm_pvalue": None},
                ],
            },
        },
        "champion": champion,
    }


def _champ(ratio, stat, p, beats, sig):
    return {"model": "ridge", "mae_ratio_vs_naive": ratio, "dm_stat": stat,
            "dm_pvalue": p, "beats_naive": beats, "significant": sig}


def _r(model, mae, ratio, stat, p, hit=0.53):
    return {"model": model, "n": 502, "mae": mae, "rmse": mae * 1.47, "mape": 1.15,
            "hit_rate": hit, "mae_ratio_vs_naive": ratio, "dm_stat": stat,
            "dm_pvalue": p}  # fmt: skip


def _real(champion=None):
    """Shaped like the real smoke run: drift edges naive, lgbm is champion."""
    lgbm = {"model": "lgbm", "mae_ratio_vs_naive": 1.001315, "dm_stat": 0.088,
            "dm_pvalue": 0.9299, "beats_naive": False, "significant": False}  # fmt: skip
    return {
        "test_start": "2020-01-01",
        "data_end": "2026-12-16",
        "refit_every": 21,
        "recent_years": 2,
        "periods": {
            "full": {
                "start": "2020-01-02",
                "end": "2026-12-15",
                "rows": [
                    _r("drift", 23.565, 0.998281, -2.2685, 0.023419),
                    _r("naive", 23.606, None, None, None, hit=None),
                    _r("ridge", 23.886, 1.011892, 1.9519, 0.051110),
                    _r("lgbm", 24.043, 1.018508, 1.9881, 0.046962),
                ],
            },
            "recent": {
                "start": "2024-12-17",
                "end": "2026-12-15",
                "rows": [
                    _r("drift", 46.273, 0.998546, -1.1773, 0.239633),
                    _r("naive", 46.341, None, None, None, hit=None),
                    _r("lgbm", 46.402, 1.001315, 0.0881, 0.929862),
                    _r("ridge", 46.705, 1.007864, 0.8637, 0.388174),
                ],
            },
        },
        "champion": lgbm if champion is None else champion,
    }


DRIFT_LINE = (
    "The drift baseline (the average past daily return) does edge out naive over "
    "the same 2 years: 0.999× its MAE (DM p = 0.240, better)."
)


def test_render_texts():
    t = render_backtest_section(_res(_champ(0.9, -2.5, 0.0123, True, True)))
    assert (
        "Champion: **ridge**. Over the last 2 years of the backtest its MAE is 0.900× "
        "the naive forecast's (10.0% lower), and a Diebold–Mariano test says the "
        "difference is significant (p = 0.012)."
    ) in t
    t = render_backtest_section(_res(_champ(0.9, -1.0, 0.3, True, False)))
    assert (
        "Champion: **ridge**. Over the last 2 years of the backtest its MAE is 0.900× "
        "the naive forecast's (10.0% lower), but a Diebold–Mariano test can't tell "
        "that apart from luck (p = 0.300)."
    ) in t
    t = render_backtest_section(_res(_champ(1.05, 1.0, 0.3, False, False)))
    assert (
        'No eligible model beats the naive "tomorrow = today" forecast over the last '
        "2 years of the backtest (naive and drift are baselines and can't be "
        "champion). The closest is **ridge** at 1.050× naive's MAE. It leads the "
        "dashboard anyway, but its forecasts should be read as no better than naive."
    ) in t
    t = render_backtest_section(_res(None))
    assert "No champion: no eligible model could be compared with naive." in t
    assert "baseline" not in t  # no drift row, so no baseline sentence


def test_real_shaped_results_never_claim_no_model_beats_naive():
    t = render_backtest_section(_real())
    assert "No model beats" not in t
    assert "No eligible model beats" in t
    assert "The closest is **lgbm** at 1.001× naive's MAE." in t
    assert DRIFT_LINE in t


@pytest.mark.parametrize(
    "champ",
    [
        _champ(0.9, -2.5, 0.0123, True, True),
        _champ(0.9, -1.0, 0.3, True, False),
        _champ(1.05, 1.0, 0.3, False, False),
    ],
)
def test_drift_sentence_follows_every_champion_text(champ):
    t = render_backtest_section(_real(champ))
    assert DRIFT_LINE in t


def test_drift_sentence_absent_when_drift_does_not_beat_naive():
    res = _real()
    drift = res["periods"]["recent"]["rows"][0]
    drift["mae_ratio_vs_naive"], drift["dm_stat"] = 1.002, 0.5
    assert "drift baseline" not in render_backtest_section(res)


def test_drift_sentence_says_worse_when_dm_stat_positive():
    res = _real()
    res["periods"]["recent"]["rows"][0]["dm_stat"] = 0.4
    assert "(DM p = 0.240, worse)." in render_backtest_section(res)


def test_table_ratios_three_decimals_and_dm_direction():
    t = render_backtest_section(_real())
    assert "| DM p-value vs naive (direction) |" in t
    t = t[t.index("**Full test period") :]  # the full-period table
    assert "| drift | 502 | 23.57 | " in t
    drift = next(ln for ln in t.splitlines() if ln.startswith("| drift"))
    assert drift.endswith("| 0.998 | 0.023 (better) |")
    lgbm = next(ln for ln in t.splitlines() if ln.startswith("| lgbm"))
    assert lgbm.endswith("| 1.019 | 0.047 (worse) |")
    naive = next(ln for ln in t.splitlines() if ln.startswith("| naive"))
    assert naive.endswith("| — | — | — |")


def test_two_tables_recent_first_with_real_dates():
    t = render_backtest_section(_real())
    intro = (
        "Walk-forward backtest, refit every 21 trading days; predictions from "
        "2020-01-02 to 2026-12-15."
    )
    recent = (
        "**Last 2 years (2024-12-17 to 2026-12-15): the champion is chosen on this "
        "period.**"
    )
    full = "**Full test period (2020-01-02 to 2026-12-15).**"
    assert t.startswith(intro + "\n")
    i, j = t.index(recent), t.index(full)
    assert i < j
    header = "| Model | Days | MAE | RMSE | MAPE |"
    assert t.count(header) == 2
    # The recent table holds the recent ratios, the full table the full ones.
    lgbm_lines = [ln for ln in t.splitlines() if ln.startswith("| lgbm")]
    assert len(lgbm_lines) == 2
    assert t.index(lgbm_lines[0]) < j and "| 1.001 | 0.930 (worse) |" in lgbm_lines[0]
    assert t.index(lgbm_lines[1]) > j and "| 1.019 | 0.047 (worse) |" in lgbm_lines[1]
    # The champion paragraph sits right under the table it is chosen on.
    k = t.index("No eligible model beats")
    assert t.index(lgbm_lines[0]) < k < j


def test_load_results_accepts_real_shape_and_validates_recent(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(_real()))
    assert load_results(path)["champion"]["model"] == "lgbm"
    res = _real()
    del res["periods"]["recent"]
    path.write_text(json.dumps(res))
    with pytest.raises(ValueError, match="recent"):
        load_results(path)
    res = _real()
    del res["periods"]["recent"]["end"]
    path.write_text(json.dumps(res))
    with pytest.raises(ValueError, match="periods.recent.end"):
        load_results(path)
    res = _real()
    del res["periods"]["recent"]["rows"][2]["dm_stat"]
    path.write_text(json.dumps(res))
    with pytest.raises(ValueError, match="dm_stat"):
        load_results(path)
    res = _real()
    res["periods"]["recent"]["rows"] = {}
    path.write_text(json.dumps(res))
    with pytest.raises(ValueError, match="periods.recent.rows"):
        load_results(path)


def test_load_results_huge_number_is_a_value_error(tmp_path):
    path = tmp_path / "r.json"
    res = _real()
    res["periods"]["recent"]["rows"][0]["n"] = 10**400  # hand-edited, 401 digits
    path.write_text(json.dumps(res))
    with pytest.raises(ValueError):
        load_results(path)


def test_render_title_table_and_dash():
    t = render_backtest_section(_res(None))
    assert (
        "| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive "
        "| DM p-value vs naive (direction) |"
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
    assert load_results(tmp_path / "results.json") == loaded  # real output loads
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


def test_headline_model_falls_back_when_champion_not_logged():
    cfg = _cfg(models=("naive", "ridge", "lgbm", "lstm"), headline="ridge")
    res = {"champion": {"model": "lstm"}}
    assert headline_model(cfg, res, logged={"naive", "ridge", "lgbm"}) == "ridge"
    assert headline_model(cfg, res, logged={"ridge", "lstm"}) == "lstm"
    assert headline_model(cfg, res) == "lstm"  # logged=None keeps old behaviour


def test_headline_caveat():
    assert CAVEAT == (
        'Backtest: this model doesn\'t beat the naive "tomorrow = today" forecast; '
        "see the backtest section."
    )
    res = _real()  # lgbm champion, beats_naive false
    assert headline_caveat(res, "lgbm") == CAVEAT
    assert headline_caveat(res, "ridge") == ""  # headline fell back to config
    assert headline_caveat(None, "lgbm") == ""
    assert headline_caveat(_real({**res["champion"], "beats_naive": True}), "lgbm") == ""
    res["champion"] = None
    assert headline_caveat(res, "lgbm") == ""
