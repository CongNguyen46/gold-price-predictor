from pathlib import Path

from goldpred.config import BacktestConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_config_reads_repo_config():
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert cfg.gold_ticker == "GC=F"
    assert cfg.exog["tnx"] == "^TNX"
    assert cfg.horizon == 1
    assert cfg.models == ["naive", "drift", "v1_linear", "ridge", "lgbm", "lstm"]
    assert cfg.headline_model == "ridge"


def test_config_backtest_defaults_and_yaml(tmp_path):
    base = (REPO_ROOT / "config.yaml").read_text().split("backtest:")[0]
    p = tmp_path / "c.yaml"
    p.write_text(base)
    assert load_config(p).backtest == BacktestConfig()
    p.write_text(base + "backtest:\n  refit_every: 5\n")
    bt = load_config(p).backtest
    assert bt.refit_every == 5
    assert bt.test_start == "2020-01-01"
    assert bt.recent_years == 2
    assert bt.min_train_rows == 252
    assert load_config(REPO_ROOT / "config.yaml").backtest == BacktestConfig()
