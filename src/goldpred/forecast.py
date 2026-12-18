"""Turn trained models and the latest feature row into forecast-log rows."""

import math
from datetime import UTC, datetime

import pandas as pd

from goldpred.calendar import next_session
from goldpred.config import Config
from goldpred.models import Model


def make_forecast_rows(
    features: pd.DataFrame,
    models: dict[str, tuple[Model, dict]],
    cfg: Config,
    run_utc: datetime,
    git_sha: str,
) -> list[dict[str, str]]:
    """One row per model, forecast from the last feature row."""
    if run_utc.tzinfo is None:
        raise ValueError("run_utc must be timezone-aware")
    last = features.iloc[[-1]]
    X = last.drop(columns="target")
    history = features.iloc[:-1].drop(columns="target")
    as_of = last.index[0]
    target = next_session(as_of.date(), cfg.horizon)
    last_close = float(last["close"].iloc[0])
    run = run_utc.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for name, (model, meta) in models.items():
        pred_return = float(model.predict(X, history)[0])
        pred_price = (
            last_close * math.exp(pred_return)
            if math.isfinite(pred_return)
            else math.nan
        )
        if not all(math.isfinite(v) for v in (pred_return, last_close, pred_price)):
            raise ValueError(f"non-finite forecast for {name}")
        rows.append(
            {
                "run_utc": run,
                "as_of_date": as_of.date().isoformat(),
                "target_date": target.isoformat(),
                "horizon": str(cfg.horizon),
                "model": name,
                "model_version": str(meta["trained_through"]),
                "pred_return": f"{pred_return:.8f}",
                "pred_price": f"{pred_price:.4f}",
                "last_close": f"{last_close:.4f}",
                "git_sha": git_sha,
            }
        )
    return rows
