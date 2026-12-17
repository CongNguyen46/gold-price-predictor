"""Project configuration loaded from config.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    gold_ticker: str
    exog: dict[str, str]
    start: str
    horizon: int
    seed: int
    headline_model: str
    models: list[str]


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
    )
