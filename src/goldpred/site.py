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

from goldpred.charts import backtest_chart, figure_html, live_chart, plotly_script_tag
from goldpred.config import Config
from goldpred.score import live_ratio_series

CHART_MONTHS = 6


def _live_n(scores: pd.DataFrame) -> int:
    """The most scored days any model has in the live ratio series."""
    series = live_ratio_series(scores)
    return int(series["n"].max()) if not series.empty else 0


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


def _arrow(pct: float) -> str:
    if pct > 0:
        return "\u25b2"
    return "\u25bc" if pct < 0 else "\u2013"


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
        "arrow": _arrow(pred / last - 1),
        "target_label": pd.Timestamp(latest["target_date"]).strftime("%a %d %b"),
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
        margin={"l": 45, "r": 10, "t": 10, "b": 30},
        height=380,
        yaxis_title="USD / oz",
        legend={"orientation": "h", "y": -0.15},
    )
    return figure_html(fig)


def build_site(
    prices: pd.DataFrame,
    log: pd.DataFrame,
    scores: pd.DataFrame,
    summary: pd.DataFrame,
    cfg: Config,
    out_dir: Path,
    built_utc: datetime,
    backtest: dict | None = None,
    backtest_preds: pd.DataFrame | None = None,
    v1: dict | None = None,
) -> Path:
    # report and v1compare import this module, so import them late
    from goldpred.report import backtest_view, headline_caveat
    from goldpred.v1compare import section_view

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
    backtest_html = ""
    if backtest_preds is not None:
        champion = (backtest or {}).get("champion") or {}
        recent = ((backtest or {}).get("periods") or {}).get("recent") or {}
        backtest_html = backtest_chart(
            backtest_preds, recent.get("start"), champion.get("model")
        )
    closes = prices["close"].dropna()
    html = env.get_template("dashboard.html.j2").render(
        headline=headline,
        headline_model=cfg.headline_model,
        caveat=headline_caveat(backtest, cfg.headline_model),
        last_close=float(closes.iloc[-1]),
        last_close_label=closes.index[-1].strftime("%a %d %b"),
        plotly_tag=Markup(plotly_script_tag()),
        live_chart_html=live_chart(scores),
        live_n=_live_n(scores),
        backtest_chart_html=backtest_html,
        v1=section_view(v1) if v1 is not None else None,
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
