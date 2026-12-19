"""Keep a 'latest forecast' section in the README, plus a static SVG chart.

GitHub READMEs can't run JavaScript, so the interactive dashboard can't be
embedded. Instead the daily job rewrites the text between two HTML-comment
markers and redraws a plain SVG chart that the README links to.

Nothing here contains a timestamp: the output depends only on the log, scores
and prices, so a rerun on the same data changes no bytes and makes no commit.
"""

from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from goldpred.site import CHART_MONTHS, _fmt

MARK_START = "<!-- goldpred:latest:start -->"
MARK_END = "<!-- goldpred:latest:end -->"
BT_START = "<!-- goldpred:backtest:start -->"
BT_END = "<!-- goldpred:backtest:end -->"
V1_START = "<!-- goldpred:v1:start -->"
V1_END = "<!-- goldpred:v1:end -->"

WIDTH, HEIGHT = 800, 320
PAD_L, PAD_R, PAD_T, PAD_B = 60, 20, 20, 40
LINE_COLOUR = "#636efa"
FORECAST_COLOUR = "#ef553b"


def render_section(
    headline: dict | None,
    summary: pd.DataFrame,
    site_url: str,
    chart_path: str,
    caveat: str = "",
) -> str:
    """Markdown for the README's latest-forecast section.

    `caveat` is an optional line shown under the headline (see
    report.headline_caveat).
    """
    lines = []
    if headline is None:
        lines.append("No forecast yet.")
    else:
        lines.append(
            f"**{headline['target_date']}: ${headline['pred_price']:,.2f} "
            f"({headline['pct_change']:+.2f}%)**"
        )
        lines.append("")
        lines.append(
            f"Model: {headline['model']}, from the {headline['as_of']} close of "
            f"${headline['last_close']:,.2f}."
        )
    if caveat:
        lines += ["", caveat]
    lines += [
        "",
        (
            f"![Gold close over the last {CHART_MONTHS} months with the latest forecast]"
            f"({chart_path})"
        ),
        "",
        "Updated automatically each weekday."
        + (f" Interactive version: {site_url}" if site_url else ""),
        "",
        "### Live track record",
        "",
    ]
    if summary.empty:
        lines.append("No scored forecasts yet.")
    else:
        lines += [
            "| Model | Scored | MAE | RMSE | MAPE | MAE vs naive | Direction hit rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in summary.to_dict("records"):
            mape = _fmt(r["mape"])
            hit = _fmt(r["hit_rate"], ".0f", 100)
            lines.append(
                f"| {r['model']} | {_fmt(r['n'], '.0f')} | {_fmt(r['mae'])} "
                f"| {_fmt(r['rmse'])} | {mape}{'%' if mape != '\u2014' else ''} "
                f"| {_fmt(r['mae_ratio_vs_naive'], '.3f')} "
                f"| {hit}{'%' if hit != '\u2014' else ''} |"
            )
    return "\n".join(lines)


def update_readme(
    path: Path, section: str, start: str = MARK_START, end: str = MARK_END
) -> bool:
    """Replace the text between the markers. Returns True if the file changed.

    A missing file or missing markers is not an error: the README is
    presentation, and the daily forecast must not fail because of it.
    """
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    i = text.find(start)
    j = text.find(end, i + len(start)) if i != -1 else -1
    if i == -1 or j == -1:
        return False
    new = text[: i + len(start)] + "\n" + section + "\n" + text[j:]
    if new == text:
        return False
    path.write_text(new, encoding="utf-8")
    return True


def _nice_step(span: float) -> float:
    raw = span / 5
    mag = 10 ** len(str(int(raw))) / 10 if raw >= 1 else 1
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def render_chart_svg(prices: pd.DataFrame, headline: dict | None) -> str:
    """A static line chart of recent closes with the forecast as a diamond."""
    close = prices["close"].dropna()
    close = close[close.index >= close.index.max() - pd.DateOffset(months=CHART_MONTHS)]
    xs = list(close.index)
    ys = [float(v) for v in close.values]
    fc_date = fc_price = None
    if headline is not None:
        fc_date = pd.Timestamp(headline["target_date"])
        fc_price = float(headline["pred_price"])

    t0 = xs[0]
    t1 = max(xs[-1], fc_date) if fc_date is not None else xs[-1]
    lo = min(ys + ([fc_price] if fc_price is not None else []))
    hi = max(ys + ([fc_price] if fc_price is not None else []))
    step = _nice_step(max(hi - lo, 1.0))
    y_lo = (lo // step) * step
    y_hi = -((-hi) // step) * step
    if y_hi == y_lo:
        y_hi = y_lo + step

    plot_w = WIDTH - PAD_L - PAD_R
    plot_h = HEIGHT - PAD_T - PAD_B
    span_days = max((t1 - t0).days, 1)

    def px(t: pd.Timestamp) -> float:
        return PAD_L + (t - t0).days / span_days * plot_w

    def py(v: float) -> float:
        return PAD_T + (y_hi - v) / (y_hi - y_lo) * plot_h

    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="sans-serif" font-size="12">'
        ),
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        (
            f'<rect x="{PAD_L}" y="{PAD_T}" width="{plot_w}" height="{plot_h}" '
            'fill="#e5ecf6"/>'
        ),
    ]
    v = y_lo
    while v <= y_hi + 1e-9:
        y = py(v)
        out.append(
            f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{PAD_L + plot_w}" y2="{y:.1f}" '
            'stroke="#ffffff"/>'
        )
        out.append(
            f'<text x="{PAD_L - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#444">'
            f"{v:,.0f}</text>"
        )
        v += step
    for m in pd.date_range(t0 + pd.offsets.MonthBegin(0), t1, freq="MS"):
        x = px(m)
        out.append(
            f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" y2="{PAD_T + plot_h}" '
            'stroke="#ffffff"/>'
        )
        out.append(
            f'<text x="{x:.1f}" y="{HEIGHT - PAD_B + 18}" text-anchor="middle" '
            f'fill="#444">{m.strftime("%b %Y")}</text>'
        )
    points = " ".join(f"{px(t):.1f},{py(c):.1f}" for t, c in zip(xs, ys, strict=True))
    out.append(
        f'<polyline points="{points}" fill="none" stroke="{LINE_COLOUR}" '
        'stroke-width="2"/>'
    )
    legend = [("Close", LINE_COLOUR)]
    if fc_date is not None:
        x, y, r = px(fc_date), py(fc_price), 7
        out.append(
            f'<polygon data-role="forecast" points="{x:.1f},{y - r:.1f} '
            f'{x + r:.1f},{y:.1f} {x:.1f},{y + r:.1f} {x - r:.1f},{y:.1f}" '
            f'fill="{FORECAST_COLOUR}"/>'
        )
        legend.append((f"Forecast ({headline['model']})", FORECAST_COLOUR))
    lx = PAD_L + 12
    for i, (label, colour) in enumerate(legend):
        ly = PAD_T + 18 + i * 18
        out.append(
            f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" fill="{colour}"/>'
        )
        out.append(
            f'<text x="{lx + 18}" y="{ly + 1}" fill="#222">{escape(label)}</text>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"
