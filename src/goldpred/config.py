"""Project configuration loaded from config.yaml."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class BacktestConfig:
    test_start: str = "2020-01-01"
    refit_every: int = 21
    recent_years: int = 2
    min_train_rows: int = 252


@dataclass(frozen=True)
class Config:
    gold_ticker: str
    exog: dict[str, str]
    start: str
    horizon: int
    seed: int
    headline_model: str
    models: list[str]
    backtest: BacktestConfig = field(default_factory=BacktestConfig)


def load_config(path: Path = Path("config.yaml")) -> Config:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(
        gold_ticker=raw["gold_ticker"],
        exog=dict(raw["exog"]),
        start=str(raw["start"]),
        horizon=int(raw["horizon"]),
        seed=int(raw["seed"]),
        headline_model=raw["headline_model"],
        models=list(raw["models"]),
        backtest=_load_backtest(raw.get("backtest")),
    )


def _load_backtest(raw: dict | None) -> BacktestConfig:
    defaults = BacktestConfig()
    raw = raw or {}
    return BacktestConfig(
        test_start=str(raw.get("test_start", defaults.test_start)),
        refit_every=int(raw.get("refit_every", defaults.refit_every)),
        recent_years=int(raw.get("recent_years", defaults.recent_years)),
        min_train_rows=int(raw.get("min_train_rows", defaults.min_train_rows)),
    )
