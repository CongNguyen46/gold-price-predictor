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
    assert env.get_template("dashboard.html.j2") is not None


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
