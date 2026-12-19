"""Backtest results: champion selection, JSON/Markdown/CSV report files."""

import json
import math
from collections.abc import Collection
from pathlib import Path

import pandas as pd

from goldpred.config import Config
from goldpred.metrics import METRIC_COLUMNS, metrics_table
from goldpred.site import _fmt

_NOT_ELIGIBLE = {"naive", "drift"}


def pick_champion(table: pd.DataFrame, eligible: list[str]) -> dict | None:
    """Eligible model with the lowest finite MAE ratio vs naive (ties: name)."""
    best = None
    for row in table.to_dict("records"):
        ratio = row["mae_ratio_vs_naive"]
        if row["model"] not in eligible or not math.isfinite(ratio):
            continue
        key = (ratio, row["model"])
        if best is None or key < best[0]:
            best = (key, row)
    if best is None:
        return None
    row = best[1]
    stat, p = row["dm_stat"], row["dm_pvalue"]
    return {
        "model": row["model"],
        "mae_ratio_vs_naive": float(row["mae_ratio_vs_naive"]),
        "dm_stat": float(stat),
        "dm_pvalue": float(p),
        "beats_naive": bool(row["mae_ratio_vs_naive"] < 1),
        "significant": bool(p < 0.05 and stat < 0),
    }


def _period(preds: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    table = metrics_table(preds)
    period = {
        "start": str(preds["date"].min()),
        "end": str(preds["date"].max()),
        "rows": table[METRIC_COLUMNS].to_dict("records"),
    }
    return period, table


def build_results(
    preds: pd.DataFrame, cfg: Config, data_end: str, snapshot: str, git_sha: str
) -> dict:
    bt = cfg.backtest
    cutoff = (
        pd.Timestamp(data_end) - pd.DateOffset(years=bt.recent_years)
    ).strftime("%Y-%m-%d")
    full, _ = _period(preds)
    recent_preds = preds[preds["date"] > cutoff]
    recent, recent_table = _period(recent_preds)
    eligible = [m for m in cfg.models if m not in _NOT_ELIGIBLE]
    return {
        "data_end": data_end,
        "snapshot": snapshot,
        "git_sha": git_sha,
        "seed": cfg.seed,
        "test_start": bt.test_start,
        "refit_every": bt.refit_every,
        "recent_years": bt.recent_years,
        "models": list(cfg.models),
        "periods": {"full": full, "recent": recent},
        "champion": pick_champion(recent_table, eligible),
    }


def _clean(obj):
    """Replace non-finite floats with None, recursively, for strict JSON."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if hasattr(obj, "item"):
        return _clean(obj.item())
    return obj


# What each baseline forecasts, for the sentence that says a baseline beats naive.
_BASELINE_DESCRIPTIONS = {"drift": "the average past daily return"}

COLUMNS = (
    "Model", "Days", "MAE", "RMSE", "MAPE", "Direction hit rate", "MAE vs naive",
    "DM p-value vs naive (direction)",
)  # fmt: skip


def _num(value) -> float | None:
    """The value as a finite float, or None."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _ratio(value) -> str:
    return _fmt(value, ".3f")


def _direction(stat) -> str:
    """Which side of naive a DM statistic puts the model on (loss = model - naive)."""
    x = _num(stat)
    if x is None or x == 0:
        return ""
    return "better" if x < 0 else "worse"


def _dm_cell(p, stat) -> str:
    text = _fmt(p, ".3f")
    side = _direction(stat)
    return f"{text} ({side})" if text != "\u2014" and side else text


def _baseline_text(results: dict) -> str:
    """Sentences for any non-naive baseline that beats naive over the recent period."""
    y = results["recent_years"]
    recent = results.get("periods", {}).get("recent", {})
    out = []
    for row in recent.get("rows", []):
        name = row["model"]
        ratio = _num(row["mae_ratio_vs_naive"])
        if name not in _NOT_ELIGIBLE or name == "naive" or ratio is None or ratio >= 1:
            continue
        desc = _BASELINE_DESCRIPTIONS.get(name)
        label = f"The {name} baseline" + (f" ({desc})" if desc else "")
        text = (
            f"{label} does edge out naive over the same {y} years: "
            f"{_ratio(ratio)}× its MAE"
        )
        p = _num(row["dm_pvalue"])
        if p is not None:
            side = "better" if (_num(row["dm_stat"]) or 0) < 0 else "worse"
            text += f" (DM p = {p:.3f}, {side})"
        out.append(text + ".")
    return " ".join(out)


def _champion_text(results: dict) -> str:
    text = _champion_core(results)
    extra = _baseline_text(results)
    return f"{text} {extra}" if extra else text


def _champion_core(results: dict) -> str:
    champ = results.get("champion")
    if not champ:
        return "No champion: no eligible model could be compared with naive."
    y = results["recent_years"]
    m = champ["model"]
    ratio = champ["mae_ratio_vs_naive"]
    r = _ratio(ratio)
    p = _fmt(champ["dm_pvalue"], ".3f")
    if not champ["beats_naive"]:
        return (
            f'No eligible model beats the naive "tomorrow = today" forecast over the '
            f"last {y} years of the backtest (naive and drift are baselines and can't "
            f"be champion). The closest is **{m}** at {r}× naive's MAE. It leads the "
            "dashboard anyway, but its forecasts should be read as no better than naive."
        )
    pct = _fmt(abs(1 - ratio) * 100, ".1f")
    head = (
        f"Champion: **{m}**. Over the last {y} years of the backtest its MAE is "
        f"{r}× the naive forecast's ({pct}% lower), "
    )
    if champ["significant"]:
        return head + f"and a Diebold–Mariano test says the difference is significant (p = {p})."
    return head + f"but a Diebold–Mariano test can't tell that apart from luck (p = {p})."


def _table_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        hit = _fmt(r["hit_rate"], ".1f", 100)
        out.append(
            {
                "model": r["model"],
                "n": _fmt(r["n"], ".0f"),
                "mae": _fmt(r["mae"]),
                "rmse": _fmt(r["rmse"]),
                "mape": _fmt(r["mape"]) + "%",
                "hit": hit if hit == "—" else hit + "%",
                "ratio": _ratio(r["mae_ratio_vs_naive"]),
                "dm": _dm_cell(r["dm_pvalue"], r["dm_stat"]),
            }
        )
    return out


def backtest_view(results: dict) -> dict:
    """Formatted pieces of the backtest section, shared by Markdown and HTML.

    Two tables, recent first (the champion is chosen on it), then the full
    test period. Titles use Markdown **bold**; the HTML side converts it.
    """
    full = results["periods"]["full"]
    recent = results["periods"]["recent"]
    y = results["recent_years"]
    return {
        "intro": (
            f"Walk-forward backtest, refit every {results['refit_every']} trading "
            f"days; predictions from {full['start']} to {full['end']}."
        ),
        "columns": COLUMNS,
        "tables": [
            {
                "title": (
                    f"**Last {y} years ({recent['start']} to {recent['end']}): "
                    "the champion is chosen on this period.**"
                ),
                "rows": _table_rows(recent["rows"]),
                "champion_text": _champion_text(results),
            },
            {
                "title": f"**Full test period ({full['start']} to {full['end']}).**",
                "rows": _table_rows(full["rows"]),
                "champion_text": "",
            },
        ],
    }


_CELLS = ("model", "n", "mae", "rmse", "mape", "hit", "ratio", "dm")


def render_backtest_section(results: dict) -> str:
    view = backtest_view(results)
    lines = [view["intro"]]
    for table in view["tables"]:
        lines += [
            "",
            table["title"],
            "",
            "| " + " | ".join(view["columns"]) + " |",
            "|---|" + "---:|" * (len(view["columns"]) - 1),
        ]
        lines += ["| " + " | ".join(r[c] for c in _CELLS) + " |" for r in table["rows"]]
        if table["champion_text"]:
            lines += ["", table["champion_text"]]
    return "\n".join(lines)


def write_report(results: dict, preds: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(results), indent=2, sort_keys=True, allow_nan=False)
    (out_dir / "results.json").write_text(text + "\n", encoding="utf-8")
    md = "# Backtest results\n\n" + render_backtest_section(_clean(results)) + "\n"
    (out_dir / "results.md").write_text(md, encoding="utf-8")
    preds.to_csv(out_dir / "predictions.csv", index=False, float_format="%.8f")


def load_results(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or "champion" not in data:
        raise ValueError(f"{path} has no 'champion' key")
    try:
        _check_structure(data)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"{path} has an unexpected structure: {exc!r}") from exc
    return data


_CHAMPION_KEYS = (
    "model", "mae_ratio_vs_naive", "dm_stat", "dm_pvalue", "beats_naive", "significant"
)  # fmt: skip


def _check_structure(data: dict) -> None:
    """Raise if anything the renderers or headline_model need is missing/mistyped."""
    for key in ("test_start", "data_end", "refit_every", "recent_years"):
        if key not in data:
            raise KeyError(key)
    champ = data["champion"]
    if champ is not None:
        if not isinstance(champ, dict):
            raise TypeError("'champion' must be an object or null")
        for key in _CHAMPION_KEYS:
            if key not in champ:
                raise KeyError(f"champion.{key}")
    for name in ("full", "recent"):
        period = data["periods"][name]
        for key in ("start", "end", "rows"):
            if key not in period:
                raise KeyError(f"periods.{name}.{key}")
        if not isinstance(period["rows"], list):
            raise TypeError(f"periods.{name}.rows must be a list")
        for row in period["rows"]:
            for col in METRIC_COLUMNS:
                if col not in row:
                    raise KeyError(f"periods.{name}.rows[].{col}")
    backtest_view(data)  # the renderers must work on it


CAVEAT = (
    'Backtest: this model doesn\'t beat the naive "tomorrow = today" forecast; '
    "see the backtest section."
)


def headline_caveat(results: dict | None, model: str) -> str:
    """The line under the headline when it is a champion that doesn't beat naive.

    Empty when there are no results, when the champion beats naive, or when
    the headline is not the champion (it fell back to the config's model).
    """
    champ = (results or {}).get("champion")
    if champ and champ.get("model") == model and not champ.get("beats_naive"):
        return CAVEAT
    return ""


def headline_model(
    cfg: Config, results: dict | None, logged: Collection[str] | None = None
) -> str:
    """The backtest champion if it is configured and (when ``logged`` is given)
    has forecast rows in the log; otherwise the configured headline model."""
    champ = (results or {}).get("champion")
    if (
        champ
        and champ.get("model") in cfg.models
        and (logged is None or champ["model"] in logged)
    ):
        return champ["model"]
    return cfg.headline_model
