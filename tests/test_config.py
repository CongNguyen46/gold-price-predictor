from pathlib import Path

from goldpred.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_config_reads_repo_config():
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert cfg.gold_ticker == "GC=F"
    assert cfg.exog["tnx"] == "^TNX"
    assert cfg.horizon == 1
    assert cfg.models == ["naive", "drift", "v1_linear", "ridge", "lgbm"]
    assert cfg.headline_model == "ridge"
