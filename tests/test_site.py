import html as htmllib
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from jinja2 import Environment, PackageLoader

from goldpred.config import Config
from goldpred.forecast_log import LOG_COLUMNS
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
    assert page.index("Model: ridge") < page.index(CAVEAT) < page.index("Last close")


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
