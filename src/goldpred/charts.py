"""Plotly figures for the dashboard.

Plotly is loaded once by a tag in the page head (``plotly_script_tag``); every
figure here is rendered without its own copy of the library.
"""

import re

import pandas as pd
import plotly.graph_objects as go

from goldpred.metrics import with_target_dates
from goldpred.score import live_ratio_series

BACKTEST_YEARS = 2
_TAG = re.compile(
    r'<script[^>]*src="https://cdn\.plot\.ly/plotly-[^"]*"[^>]*></script>'
)
_CONFIG = {"responsive": True, "displayModeBar": False}


def plotly_script_tag() -> str:
    """The CDN <script> tag Plotly emits, with its version and SRI hash intact."""
    html = go.Figure().to_html(full_html=False, include_plotlyjs="cdn")
    match = _TAG.search(html)
    if match is None or "integrity=" not in match.group(0):
        raise RuntimeError("could not find Plotly's CDN script tag")
    return match.group(0)


def figure_html(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config=_CONFIG)


def _date_ticks(days: pd.Series) -> dict:
    """Date-only tick spacing that stays readable as the record grows."""
    span = (days.max() - days.min()).days
    if span <= 14:
        return {"dtick": 86_400_000, "tickformat": "%d %b"}
    if span <= 120:
        return {"dtick": 7 * 86_400_000, "tickformat": "%d %b"}
    return {"dtick": "M1", "tickformat": "%b %Y"}


def live_figure(scores: pd.DataFrame) -> go.Figure | None:
    series = live_ratio_series(scores)
    if series.empty:
        return None
    fig = go.Figure()
    for model, g in series.groupby("model", sort=True):
        fig.add_scatter(
            x=g["as_of_date"].dt.strftime("%Y-%m-%d").tolist(),
            y=g["ratio"].round(4).tolist(),
            mode="lines+markers",
            name=str(model),
        )
    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color="#888",
        annotation_text="naive",
        annotation_position="top left",
    )
    fig.update_layout(
        margin={"l": 45, "r": 10, "t": 10, "b": 30},
        height=320,
        yaxis_title="MAE vs naive (cumulative)",
        xaxis={
            "title": "forecast made on",
            "type": "date",
            **_date_ticks(series["as_of_date"]),
        },
        legend={"orientation": "h", "y": -0.3},
    )
    return fig


def live_chart(scores: pd.DataFrame) -> str:
    """Cumulative MAE ratio vs naive per model; empty when there is nothing to draw."""
    fig = live_figure(scores)
    return "" if fig is None else figure_html(fig)


def backtest_chart(
    preds: pd.DataFrame, start: str | None = None, champion: str | None = None
) -> str:
    """Actual vs predicted over the recent period, with a model dropdown."""
    if preds.empty:
        return ""
    # `date` is the as-of date; each row forecasts the next trading day.
    preds = with_target_dates(preds)
    if preds.empty:
        return ""
    # `start` is an as-of date (as in the backtest table), so filter on `date`.
    cutoff = (
        pd.Timestamp(start)
        if start
        else preds["date"].max() - pd.DateOffset(years=BACKTEST_YEARS)
    )
    recent = preds[preds["date"] >= cutoff].sort_values("target")
    if recent.empty:
        return ""
    models = sorted(recent["model"].unique())
    shown = champion if champion in models else models[0]
    actual = recent.drop_duplicates("target")

    def days(frame: pd.DataFrame) -> list[str]:
        return frame["target"].dt.strftime("%Y-%m-%d").tolist()

    fig = go.Figure()
    fig.add_scatter(
        x=days(actual),
        y=actual["actual_price"].round(2).tolist(),
        mode="lines",
        name="Actual",
        line={"color": "#222"},
    )
    for model in models:
        g = recent[recent["model"] == model]
        fig.add_scatter(
            x=days(g),
            y=g["pred_price"].round(2).tolist(),
            mode="lines",
            name=model,
            visible=model == shown,
        )
    buttons = [
        {
            "label": model,
            "method": "update",
            "args": [{"visible": [True] + [m == model for m in models]}],
        }
        for model in models
    ]
    fig.update_layout(
        margin={"l": 45, "r": 10, "t": 50, "b": 30},
        height=380,
        yaxis_title="USD / oz",
        legend={"orientation": "h", "y": -0.15},
        updatemenus=[
            {
                "type": "dropdown",
                "buttons": buttons,
                "active": models.index(shown),
                "x": 0,
                "xanchor": "left",
                "y": 1.15,
                "yanchor": "top",
            }
        ],
    )
    return figure_html(fig)
