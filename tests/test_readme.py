import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from goldpred.readme import (
    BT_END,
    BT_START,
    MARK_END,
    MARK_START,
    V1_END,
    V1_START,
    render_chart_svg,
    render_section,
    update_readme,
)
from goldpred.score import SUMMARY_COLUMNS

HEADLINE = {
    "model": "ridge",
    "as_of": "2026-12-16",
    "target_date": "2026-12-17",
    "pred_price": 3647.7,
    "last_close": 3638.8,
    "pct_change": (3647.7 / 3638.8 - 1) * 100,
}
SITE = "https://example.github.io/gold-price-predictor/"
CHART = "docs/forecast-chart.svg"
EMPTY = pd.DataFrame(columns=SUMMARY_COLUMNS)


@pytest.fixture
def prices():
    idx = pd.bdate_range("2026-01-01", "2026-12-16", name="Date")
    return pd.DataFrame({"close": np.linspace(2000.0, 2100.0, len(idx))}, index=idx)


def test_section_shows_headline_chart_and_site_link():
    md = render_section(HEADLINE, EMPTY, SITE, CHART)
    assert "**2026-12-17: $3,647.70 (+0.24%)**" in md
    assert "ridge" in md
    assert "2026-12-16 close of $3,638.80" in md
    assert "![" in md and f"]({CHART})" in md
    assert SITE in md
    assert "No scored forecasts yet." in md


CAVEAT = 'Backtest: this model doesn\'t beat the naive "tomorrow = today" forecast; see the backtest section.'


def test_section_shows_caveat_under_headline():
    md = render_section(HEADLINE, EMPTY, SITE, CHART, caveat=CAVEAT)
    lines = md.splitlines()
    i = lines.index(CAVEAT)
    assert lines[i - 2].startswith("Model: ridge")
    assert md.index(CAVEAT) < md.index("![")


def test_section_without_caveat_by_default():
    assert "Backtest:" not in render_section(HEADLINE, EMPTY, SITE, CHART)


def test_section_without_forecast():
    md = render_section(None, EMPTY, SITE, CHART)
    assert "No forecast yet." in md


def test_section_table_formats_metrics_and_missing_values():
    summary = pd.DataFrame(
        [
            {"model": "ridge", "n": 3, "mae": 12.345, "rmse": 15.0, "mape": 0.3333,
             "mae_ratio_vs_naive": 0.9, "hit_rate": 2 / 3},
            {"model": "naive", "n": 3, "mae": 13.0, "rmse": 16.0, "mape": 0.35,
             "mae_ratio_vs_naive": 1.0, "hit_rate": math.nan},
        ],
        columns=SUMMARY_COLUMNS,
    )  # fmt: skip
    md = render_section(HEADLINE, summary, SITE, CHART)
    assert "| ridge | 3 | 12.35 | 15.00 | 0.33% | 0.900 | 67% |" in md
    assert "| naive | 3 | 13.00 | 16.00 | 0.35% | 1.000 | \u2014 |" in md
    assert "No scored forecasts yet." not in md


def test_section_is_deterministic():
    assert render_section(HEADLINE, EMPTY, SITE, CHART) == render_section(
        HEADLINE, EMPTY, SITE, CHART
    )


def test_update_replaces_only_between_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\nintro\n\n{MARK_START}\nold\n{MARK_END}\n\n## Rest\n")
    assert update_readme(readme, "new section") is True
    assert readme.read_text() == (
        f"# Title\n\nintro\n\n{MARK_START}\nnew section\n{MARK_END}\n\n## Rest\n"
    )
    assert update_readme(readme, "new section") is False  # unchanged on rerun


def test_update_without_markers_leaves_file_alone(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n")
    assert update_readme(readme, "x") is False
    assert readme.read_text() == "# Title\n"


def test_update_missing_file_is_a_no_op(tmp_path):
    assert update_readme(tmp_path / "nope.md", "x") is False


def test_chart_is_valid_svg_with_line_and_forecast(prices):
    svg = render_chart_svg(prices, HEADLINE)
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    assert root.tag == f"{ns}svg"
    assert root.findall(f".//{ns}polyline")
    assert root.find(f".//{ns}polygon[@data-role='forecast']") is not None
    assert render_chart_svg(prices, HEADLINE) == svg  # deterministic


def test_chart_without_forecast_has_no_marker(prices):
    root = ET.fromstring(render_chart_svg(prices, None))
    ns = "{http://www.w3.org/2000/svg}"
    assert root.find(f".//{ns}polygon[@data-role='forecast']") is None


def test_update_readme_marker_pairs_are_independent(tmp_path):
    path = tmp_path / "R.md"
    path.write_text(
        f"{MARK_START}\nL\n{MARK_END}\n\n{BT_START}\nB\n{BT_END}\n", encoding="utf-8"
    )
    assert update_readme(path, "NEW-BT", BT_START, BT_END)
    text = path.read_text(encoding="utf-8")
    assert f"{BT_START}\nNEW-BT\n{BT_END}" in text
    assert f"{MARK_START}\nL\n{MARK_END}" in text
    assert update_readme(path, "NEW-L")
    text = path.read_text(encoding="utf-8")
    assert f"{MARK_START}\nNEW-L\n{MARK_END}" in text
    assert f"{BT_START}\nNEW-BT\n{BT_END}" in text


def test_repo_readme_structure():
    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    positions = []
    for marker in (MARK_START, MARK_END, BT_START, BT_END, V1_START, V1_END):
        assert text.count(marker) == 1, marker
        positions.append(text.index(marker))
    assert positions == sorted(positions)
    for needle in (
        "notebooks/01_story.ipynb",
        "docs/going-live.md",
        "Not financial advice",
    ):
        assert needle in text
    assert "## Going live" not in text
