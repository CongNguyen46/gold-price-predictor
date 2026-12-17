"""Render the static dashboard page."""

import math
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, PackageLoader
from markupsafe import Markup, escape

from goldpred.config import Config

CHART_MONTHS = 6


def _fmt(value, spec: str = ".2f", scale: float = 1.0) -> str:
    """Format a metric, or an em-dash when it is missing or non-finite."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "\u2014"
    if not math.isfinite(x):
        return "\u2014"
    return format(x * scale, spec)


def _md_bold(text: str) -> Markup:
    """Escape first, then turn the report's **bold** markers into <strong>."""
    return Markup(re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", str(escape(text))))


def _headline(log: pd.DataFrame, model: str) -> dict | None:
    rows = log[log["model"] == model]
    if rows.empty:
        return None
    latest = rows[rows["as_of_date"] == rows["as_of_date"].max()].iloc[-1]
    pred = float(latest["pred_price"])
    last = float(latest["last_close"])
    return {
        "model": model,
        "as_of": latest["as_of_date"],
        "target_date": latest["target_date"],
        "pred_price": pred,
        "last_close": last,
        "pct_change": (pred / last - 1) * 100,
    }


def _chart(prices: pd.DataFrame, headline: dict | None) -> str:
    close = prices["close"].dropna()
    close = close[close.index >= close.index.max() - pd.DateOffset(months=CHART_MONTHS)]
    fig = go.Figure()
    fig.add_scatter(x=close.index, y=close.values, mode="lines", name="Close")
    if headline is not None:
        fig.add_scatter(
            x=[headline["target_date"]],
            y=[headline["pred_price"]],
            mode="markers",
            name=f"Forecast ({headline['model']})",
            marker={"size": 12, "symbol": "diamond"},
        )
    fig.update_layout(
        margin={"l": 40, "r": 10, "t": 10, "b": 30},
        height=380,
        yaxis_title="USD / oz",
    )
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def build_site(
    prices: pd.DataFrame,
    log: pd.DataFrame,
    scores: pd.DataFrame,
    summary: pd.DataFrame,
    cfg: Config,
    out_dir: Path,
    built_utc: datetime,
    backtest: dict | None = None,
) -> Path:
    from goldpred.report import backtest_view, headline_caveat  # report imports us

    headline = _headline(log, cfg.headline_model)
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    env = Environment(
        loader=PackageLoader("goldpred", "templates"),
        autoescape=True,
    )
    env.filters["fmt"] = _fmt
    view = None
    if backtest is not None:
        view = backtest_view(backtest)
        for table in view["tables"]:
            table["title_html"] = _md_bold(table["title"])
            table["champion_html"] = _md_bold(table["champion_text"])
    html = env.get_template("dashboard.html.j2").render(
        headline=headline,
        headline_model=cfg.headline_model,
        caveat=headline_caveat(backtest, cfg.headline_model),
        last_close=float(prices["close"].dropna().iloc[-1]),
        last_close_date=prices["close"].dropna().index[-1].strftime("%Y-%m-%d"),
        latest_as_of=headline["as_of"] if headline else "",
        chart_html=_chart(prices, headline),
        summary=summary.to_dict("records"),
        backtest=view,
        built=built_utc.strftime("%Y-%m-%d %H:%M UTC"),
        repo_url=f"https://github.com/{repo}" if repo else "",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path
