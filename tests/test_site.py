import html as htmllib
import re
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from jinja2 import Environment, PackageLoader

from goldpred.config import Config
from goldpred.forecast_log import LOG_COLUMNS
from goldpred.metrics import PRED_COLUMNS
from goldpred.score import SCORE_COLUMNS, SUMMARY_COLUMNS
from goldpred.site import build_site

BUILT = datetime(2026, 12, 17, 6, 0, tzinfo=UTC)


@pytest.fixture
def cfg():
    return Config(
        gold_ticker="GC=F",
        exog={},
        start="2020-01-01",
        horizon=1,
        seed=0,
        headline_model="ridge",
        models=["naive", "ridge"],
    )


@pytest.fixture
def prices():
    idx = pd.bdate_range("2026-01-01", "2026-12-16", name="Date")
    return pd.DataFrame({"close": np.linspace(2000.0, 2100.0, len(idx))}, index=idx)


def _row(model, as_of, target, pred_price, last_close):
    return {
        "run_utc": "2026-12-16T06:00:00Z",
        "as_of_date": as_of,
        "target_date": target,
        "horizon": "1",
        "model": model,
        "model_version": "v1",
        "pred_return": str(pred_price / last_close - 1),
        "pred_price": str(pred_price),
        "last_close": str(last_close),
        "git_sha": "abc",
        "prev_hash": "",
        "row_hash": "",
    }


@pytest.fixture
def log():
    rows = [
        _row("ridge", "2026-12-15", "2026-12-16", 2090.0, 2095.0),
        _row("naive", "2026-12-16", "2026-12-17", 2100.0, 2100.0),
        _row("ridge", "2026-12-16", "2026-12-17", 2121.0, 2100.0),
    ]
    return pd.DataFrame(rows, columns=LOG_COLUMNS, dtype=str)


@pytest.fixture
def empty_scores():
    return pd.DataFrame(columns=SCORE_COLUMNS)


@pytest.fixture
def empty_summary():
    return pd.DataFrame(columns=SUMMARY_COLUMNS)


def _html(path):
    return path.read_text(encoding="utf-8")


def test_template_is_packaged():
    env = Environment(loader=PackageLoader("goldpred", "templates"))
    source, _, _ = env.loader.get_source(env, "dashboard.html.j2")
    assert "data-latest-as-of" in source


def test_site_contains_headline_for_ridge_and_disclaimer(
    tmp_path, prices, log, cfg, empty_scores, empty_summary, monkeypatch
):
    monkeypatch.setenv("GITHUB_REPOSITORY", "me/gold")
    p = build_site(prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT)
    assert p == tmp_path / "index.html"
    html = _html(p)
    assert "2026-12-17" in html
    assert "2,121.00" in html
    assert "+1.00%" in html
    assert "ridge" in html
    assert "Not financial advice." in html
    assert "https://github.com/me/gold" in html
    assert "Last updated" in html and "2026-12-17" in html
    assert "plotly" in html.lower()


def test_site_marks_latest_as_of_for_stale_check(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    html = _html(
        build_site(prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT)
    )
    assert 'data-latest-as-of="2026-12-16"' in html
    assert 'id="stale-warning"' in html
    assert "hidden" in html


def test_site_renders_with_empty_scores(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    html = _html(
        build_site(prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT)
    )
    assert "No scored forecasts yet" in html


def test_site_renders_leaderboard(tmp_path, prices, log, cfg, empty_scores):
    summary = pd.DataFrame(
        [["ridge", 5, 10.0, 12.0, 0.5, 0.9, 0.6]], columns=SUMMARY_COLUMNS
    )
    html = _html(build_site(prices, log, empty_scores, summary, cfg, tmp_path, BUILT))
    assert "Live track record" in html
    assert "ridge" in html
    assert "No scored forecasts yet" not in html
    assert "<td>0.900</td>" in html  # ratios to 3 decimals, as in the backtest


def test_site_renders_with_empty_log(
    tmp_path, prices, cfg, empty_scores, empty_summary, monkeypatch
):
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    log = pd.DataFrame(columns=LOG_COLUMNS, dtype=str)
    html = _html(
        build_site(prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT)
    )
    assert "No forecast yet" in html
    assert 'data-latest-as-of=""' in html
    assert "github.com" not in html
    assert "Not financial advice." in html


def test_leaderboard_has_no_nan_text(tmp_path, prices, log, cfg, empty_scores):
    summary = pd.DataFrame(
        [
            ["naive", 5, 10.0, 12.0, 0.5, 1.0, float("nan")],
            ["ridge", 5, 10.0, 12.0, 0.5, float("nan"), 0.6],
        ],
        columns=SUMMARY_COLUMNS,
    )
    html = _html(build_site(prices, log, empty_scores, summary, cfg, tmp_path, BUILT))
    table = html[html.index("<table") : html.index("</table>")]
    assert "nan" not in table.lower()
    assert "\u2014" in table
    assert "60%" in table
    assert "10.00" in table


def test_values_are_html_escaped(tmp_path, prices, cfg, empty_scores):
    log = pd.DataFrame(
        [_row("<b>x</b>", "2026-12-16", "2026-12-17", 2121.0, 2100.0)],
        columns=LOG_COLUMNS,
        dtype=str,
    )
    cfg = Config(**{**cfg.__dict__, "headline_model": "<b>x</b>"})
    summary = pd.DataFrame(
        [["<b>x</b>", 5, 10.0, 12.0, 0.5, 0.9, 0.6]], columns=SUMMARY_COLUMNS
    )
    html = _html(build_site(prices, log, empty_scores, summary, cfg, tmp_path, BUILT))
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert "<b>x</b>" not in html


def _bt(champion):
    keys = ["model", "n", "mae", "rmse", "mape", "hit_rate",
            "mae_ratio_vs_naive", "dm_stat", "dm_pvalue"]
    rows = [
        dict(zip(keys, ["naive", 100, 10.0, 12.0, 0.5, None, 1.0, None, None])),
        dict(zip(keys, ["lgbm", 100, 10.5, 12.5, 0.52, 0.51, 1.05, 1.2, 0.23])),
    ]
    recent = [dict(r) for r in rows]
    recent[1].update(mae_ratio_vs_naive=1.0123, dm_stat=0.4, dm_pvalue=0.61)
    return {
        "data_end": "2026-12-16",
        "test_start": "2020-01-01",
        "refit_every": 21,
        "recent_years": 2,
        "periods": {
            "full": {"start": "2020-01-02", "end": "2026-12-15", "rows": rows},
            "recent": {"start": "2024-12-17", "end": "2026-12-15", "rows": recent},
        },
        "champion": champion,
    }


def test_site_backtest_section_when_nothing_beats_naive(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    champ = {
        "model": "lgbm", "mae_ratio_vs_naive": 1.05, "dm_stat": 1.2,
        "dm_pvalue": 0.23, "beats_naive": False, "significant": False,
    }
    html = _html(
        build_site(
            prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT,
            backtest=_bt(champ),
        )
    )
    assert "<h2>Backtest</h2>" in html
    assert "No eligible model beats the naive" in html
    assert "No model beats" not in html
    assert "<th>DM p-value vs naive (direction)</th>" in html
    assert "<td>1.050</td><td>0.230 (worse)</td>" in html
    assert "<strong>lgbm</strong>" in html
    assert "**" not in html
    assert "<td>naive</td>" in html and "<td>lgbm</td>" in html
    assert html.index("Live track record") < html.index("<h2>Backtest</h2>")


def test_site_backtest_shows_recent_then_full_table(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    champ = {
        "model": "lgbm", "mae_ratio_vs_naive": 1.0123, "dm_stat": 0.4,
        "dm_pvalue": 0.61, "beats_naive": False, "significant": False,
    }
    html = _html(
        build_site(
            prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT,
            backtest=_bt(champ),
        )
    )
    section = html[html.index("<h2>Backtest</h2>") :]
    assert (
        "Walk-forward backtest, refit every 21 trading days; predictions from "
        "2020-01-02 to 2026-12-15."
    ) in section
    recent = section.index(
        "<strong>Last 2 years (2024-12-17 to 2026-12-15): the champion is chosen "
        "on this period.</strong>"
    )
    full = section.index("<strong>Full test period (2020-01-02 to 2026-12-15).</strong>")
    assert recent < full
    assert section.count("<table>") == 2
    assert recent < section.index("<td>1.012</td><td>0.610 (worse)</td>") < full
    assert full < section.index("<td>1.050</td><td>0.230 (worse)</td>")
    assert "**" not in section


def test_site_without_backtest_has_no_backtest_heading(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    html = _html(
        build_site(prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT)
    )
    assert "Backtest" not in html


def test_site_backtest_escapes_model_names(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    bt = _bt(
        {
            "model": "<b>x</b>", "mae_ratio_vs_naive": 0.9, "dm_stat": -2.0,
            "dm_pvalue": 0.01, "beats_naive": True, "significant": True,
        }
    )
    bt["periods"]["full"]["rows"][1]["model"] = "<b>x</b>"
    bt["periods"]["recent"]["rows"][1]["model"] = "<b>x</b>"
    html = _html(
        build_site(
            prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT,
            backtest=bt,
        )
    )
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert "<b>x</b>" not in html
    assert "<strong>" in html


CAVEAT = 'Backtest: this model doesn\'t beat the naive "tomorrow = today" forecast; see the backtest section.'


def _caveat_site(tmp_path, prices, log, cfg, empty_scores, empty_summary, bt):
    path = build_site(
        prices, log, empty_scores, empty_summary, cfg, tmp_path, BUILT, backtest=bt
    )
    return htmllib.unescape(_html(path))


def _ridge_champ(beats):
    return {
        "model": "ridge", "mae_ratio_vs_naive": 0.98 if beats else 1.02,
        "dm_stat": 0.5, "dm_pvalue": 0.6, "beats_naive": beats, "significant": False,
    }


def test_site_headline_caveat_when_champion_does_not_beat_naive(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    page = _caveat_site(
        tmp_path, prices, log, cfg, empty_scores, empty_summary, _bt(_ridge_champ(False))
    )
    assert CAVEAT in page
    assert page.index("model: ridge") < page.index("Last close") < page.index(CAVEAT)


@pytest.mark.parametrize("case", ["no results", "beats naive", "fell back"])
def test_site_no_headline_caveat(
    tmp_path, prices, log, cfg, empty_scores, empty_summary, case
):
    bt = {
        "no results": None,
        "beats naive": _bt(_ridge_champ(True)),
        "fell back": _bt({**_ridge_champ(False), "model": "zzz"}),
    }[case]
    page = _caveat_site(tmp_path, prices, log, cfg, empty_scores, empty_summary, bt)
    assert "this model doesn't beat" not in page


def _scores(rows):
    df = pd.DataFrame(rows, columns=["as_of_date", "model", "abs_error"])
    df["as_of_date"] = pd.to_datetime(df["as_of_date"])
    return df.reindex(columns=SCORE_COLUMNS)


def _build(tmp_path, prices, log, cfg, scores, summary, **kw):
    return _html(build_site(prices, log, scores, summary, cfg, tmp_path, BUILT, **kw))


def test_forecast_card_and_last_close(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    html = _build(tmp_path, prices, log, cfg, empty_scores, empty_summary)
    assert 'id="forecast"' in html
    assert "Next-day forecast (" in html
    assert "Thu 17 Dec" in html
    assert "\u25b2" in html and "+1.00%" in html
    assert "model: ridge" in html
    assert "Last close (" in html
    assert 'id="price-chart"' in html and 'id="how"' in html


def test_forecast_card_arrow_down_and_flat(
    tmp_path, prices, cfg, empty_scores, empty_summary
):
    for pred, arrow in [(2079.0, "\u25bc"), (2100.0, "\u2013")]:
        log = pd.DataFrame(
            [_row("ridge", "2026-12-16", "2026-12-17", pred, 2100.0)],
            columns=LOG_COLUMNS,
            dtype=str,
        )
        html = _build(tmp_path, prices, log, cfg, empty_scores, empty_summary)
        card = html[html.index('id="forecast"') : html.index('id="price-chart"')]
        assert arrow in card
        assert ("\u25b2" in card) is False


def test_single_plotly_script(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    scores = _scores(
        [("2026-12-01", "naive", 1.0), ("2026-12-01", "ridge", 2.0)]
    )
    html = _build(
        tmp_path, prices, log, cfg, scores, empty_summary,
        backtest_preds=_preds(),
    )
    assert html.count("cdn.plot.ly/plotly-") == 1
    tag = html[html.rindex("<script", 0, html.index("cdn.plot.ly/plotly-")) :]
    tag = tag[: tag.index(">") + 1]
    assert 'integrity="sha' in tag and 'crossorigin="anonymous"' in tag
    assert html.index("cdn.plot.ly") < html.index("<body")


def test_live_chart_present_only_with_scores(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    assert 'id="live"' in _build(
        tmp_path, prices, log, cfg, empty_scores, empty_summary
    )
    assert 'id="live-chart"' not in _build(
        tmp_path, prices, log, cfg, empty_scores, empty_summary
    )
    only_naive = _scores([("2026-12-01", "naive", 1.0)])
    assert 'id="live-chart"' not in _build(
        tmp_path, prices, log, cfg, only_naive, empty_summary
    )
    scores = _scores([("2026-12-01", "naive", 1.0), ("2026-12-01", "ridge", 2.0)])
    html = _build(tmp_path, prices, log, cfg, scores, empty_summary)
    assert 'id="live-chart"' in html
    assert "naive" in html[html.index('id="live-chart"') :]
    assert "lower error than naive so far" in html
    assert "With 1 scored day this says nothing about skill yet." in html
    assert "a model beat naive" not in html


def _preds():
    dates = pd.bdate_range("2023-01-02", "2026-12-15")
    frames = []
    for i, model in enumerate(["naive", "ridge", "lgbm"]):
        price = 2000.0 + np.arange(len(dates)) * 0.123456
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "model": model,
                    "refit_date": dates,
                    "last_close": price,
                    "pred_return": 0.0,
                    "actual_return": 0.0,
                    "pred_price": price + i,
                    "actual_price": price + 0.5,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[PRED_COLUMNS]


def test_backtest_chart_dropdown_has_one_button_per_model(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    html = _build(
        tmp_path, prices, log, cfg, empty_scores, empty_summary,
        backtest_preds=_preds(),
    )
    assert 'id="backtest-chart"' in html
    chart = html[html.index('id="backtest-chart"') :]
    assert "updatemenus" in chart
    for model in ["naive", "ridge", "lgbm"]:
        assert f'"label":"{model}"' in chart
    assert chart.count('"label":') == 3
    assert "2023-01-02" not in chart  # only the recent period is drawn
    assert re.search(r"\b\d{4}\.\d{1,2}\b", chart)
    assert not re.search(r"\b\d{4}\.\d{3,}", chart)  # prices rounded to 2 dp
    no_preds = _build(tmp_path, prices, log, cfg, empty_scores, empty_summary)
    assert 'id="backtest-chart"' not in no_preds


def test_backtest_chart_initial_model_is_champion(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    champ = {
        "model": "ridge", "mae_ratio_vs_naive": 1.02, "dm_stat": 0.5,
        "dm_pvalue": 0.6, "beats_naive": False, "significant": False,
    }
    html = _build(
        tmp_path, prices, log, cfg, empty_scores, empty_summary,
        backtest=_bt(champ), backtest_preds=_preds(),
    )
    chart = html[html.index('id="backtest-chart"') :]
    assert "2024-12-17" in chart  # recent period start from the results
    assert '"name":"ridge","visible":true' in chart
    assert '"name":"lgbm","visible":false' in chart
    plain = _build(
        tmp_path, prices, log, cfg, empty_scores, empty_summary,
        backtest_preds=_preds(),
    )
    chart = plain[plain.index('id="backtest-chart"') :]
    assert '"name":"lgbm","visible":true' in chart  # first alphabetically
    assert '"name":"ridge","visible":false' in chart


def _v1(model="<b>x</b>", with_v2=True, revision=True):
    row = {"days": 287, "mae": 25.7029, "rmse": 34.4678, "mape": 0.8552, "ratio": 1.0168}
    v1 = {
        "v1_data": {"start": "2020-01-02", "end": "2025-09-19", "rows": 1400},
        "test": {"start": "2024-08-01", "end": "2025-09-19", "days": 287},
        "v1_rows": [
            {"model": "v1_linear", "label": "v1 linear regression (re-run)", **row},
            {"model": "naive", "label": "naive (tomorrow = today)",
             **row, "mae": 25.2787, "ratio": 1.0},
        ],
        "v1_lstm": {
            "start": "2024-08-08", "end": "2025-09-19", "days": 282,
            "naive_mae": 25.5291, "reported_notebook": 45.6, "reported_report": 51.4,
            "ratio_notebook": 1.786, "ratio_report": 2.013,
        },
        "v2_rows": [{"model": model, **row, "ratio": 0.98}] if with_v2 else [],
        "price_revision": (
            {"date": "2024-08-01", "v1_close": 2440.0, "v2_close": 2441.5}
            if revision else None
        ),
    }
    return v1


def test_v1_section_renders_and_escapes(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    html = _build(
        tmp_path, prices, log, cfg, empty_scores, empty_summary,
        backtest_preds=_preds(), v1=_v1(),
    )
    assert 'id="v1-v2"' in html
    assert "&lt;b&gt;" in html and "<b>x</b>" not in html
    assert "v1 linear regression (re-run)" in html
    assert "1.7% worse" in html
    assert "(notebook)" in html and "Yahoo has since revised" in html
    assert html.index('id="backtest"') < html.index('id="v1-v2"') < html.index('id="how"')
    assert 'id="v1-v2"' not in _build(
        tmp_path, prices, log, cfg, empty_scores, empty_summary
    )


def test_v1_section_without_v2_rows_or_revision(
    tmp_path, prices, log, cfg, empty_scores, empty_summary
):
    html = _build(
        tmp_path, prices, log, cfg, empty_scores, empty_summary,
        v1=_v1(with_v2=False, revision=False),
    )
    assert "The v2 rows appear after the next backtest run." in html
    assert "Yahoo has since revised" not in html


def test_notebook_link_only_with_repo_url(
    tmp_path, prices, log, cfg, empty_scores, empty_summary, monkeypatch
):
    monkeypatch.setenv("GITHUB_REPOSITORY", "me/gold")
    html = _build(tmp_path, prices, log, cfg, empty_scores, empty_summary)
    assert "https://github.com/me/gold/blob/main/notebooks/01_story.ipynb" in html
    monkeypatch.delenv("GITHUB_REPOSITORY")
    html = _build(tmp_path, prices, log, cfg, empty_scores, empty_summary)
    assert "01_story.ipynb" not in html


def _trace_xy(html, name):
    import json

    tail = html[html.index("Plotly.newPlot") :]
    data = json.JSONDecoder().raw_decode(tail[tail.index("[{") :])[0]
    return next((t["x"], t["y"]) for t in data if t["name"] == name)


def test_backtest_chart_plots_on_target_dates():
    from goldpred.charts import backtest_chart

    d = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"])
    preds = pd.DataFrame(
        {
            "date": list(d) * 2,
            "model": ["naive"] * 3 + ["ridge"] * 3,
            "actual_price": [10.0, 20.0, 30.0] * 2,
            "pred_price": [11.0, 21.0, 31.0, 12.0, 22.0, 32.0],
        }
    )
    html = backtest_chart(preds)
    x, y = _trace_xy(html, "Actual")
    assert x == ["2026-12-02", "2026-12-03"] and y == [10.0, 20.0]
    x, y = _trace_xy(html, "ridge")
    assert x == ["2026-12-02", "2026-12-03"] and y == [12.0, 22.0]


def test_backtest_chart_start_is_an_as_of_date():
    from goldpred.charts import backtest_chart

    d = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"])
    preds = pd.DataFrame(
        {
            "date": d, "model": ["naive"] * 3,
            "actual_price": [10.0, 20.0, 30.0], "pred_price": [11.0, 21.0, 31.0],
        }
    )
    x, _ = _trace_xy(backtest_chart(preds, start="2026-12-02"), "Actual")
    assert x == ["2026-12-03"]  # only the as-of 12-02 row (target 12-03)


def test_live_chart_ticks_are_date_only_and_thin_with_span():
    from goldpred.charts import live_figure

    day = 86_400_000
    short = _scores(
        [("2026-12-16", "naive", 1.0), ("2026-12-16", "ridge", 2.0),
         ("2026-12-17", "naive", 1.0), ("2026-12-17", "ridge", 1.0)]
    )
    dates = pd.bdate_range("2026-01-01", periods=200)
    rows = [(d, m, 1.0 + (m == "ridge")) for d in dates for m in ("naive", "ridge")]
    long = _scores(rows)
    s_axis = live_figure(short).layout.xaxis
    l_axis = live_figure(long).layout.xaxis
    assert s_axis.dtick == day and s_axis.tickformat == "%d %b"
    assert l_axis.dtick != day and l_axis.dtick == "M1"
    for axis in (s_axis, l_axis):
        assert "%H" not in axis.tickformat and "%M" not in axis.tickformat
    mid = _scores([(d, m, 1.0) for d in dates[:40] for m in ("naive", "ridge")])
    assert live_figure(mid).layout.xaxis.dtick == 7 * day
    assert live_figure(_scores([("2026-12-16", "naive", 1.0)])) is None
