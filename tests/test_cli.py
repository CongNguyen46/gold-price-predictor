import json
import os
import re

import pandas as pd
import pytest
from conftest import make_prices
from typer.testing import CliRunner

from goldpred import cli
from goldpred.data import FetchError
from goldpred.forecast_log import LOG_COLUMNS, read_log, verify_chain
from goldpred.models import REGISTRY
from goldpred.models.lstm import LstmModel

runner = CliRunner()

CONFIG = """\
gold_ticker: GC=F
exog:
  dxy: DX
  tnx: TNX
  spx: SPX
  vix: VIX
start: "2022-01-01"
horizon: 1
seed: 3
headline_model: ridge
models: [naive, drift, v1_linear, ridge, lgbm]
"""
EXOG = {"DX": "dxy", "TNX": "tnx", "SPX": "spx", "VIX": "vix"}


def fake_downloader(n: int = 300):
    p = make_prices(n)

    def dl(ticker: str, start: str) -> pd.DataFrame:
        if ticker == "GC=F":
            df = p[["open", "high", "low", "close", "volume"]].copy()
            df.columns = ["Open", "High", "Low", "Close", "Volume"]
            return df
        return pd.DataFrame({"Close": p[EXOG[ticker]]})

    return dl


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DOWNLOADER", fake_downloader())
    # Relative defaults (such as data/v1 and reports/v1) must not touch the repo.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(CONFIG)
    args = [
        "--config", str(tmp_path / "config.yaml"),
        "--log", str(tmp_path / "d" / "forecasts.csv"),
        "--scores", str(tmp_path / "d" / "scores.csv"),
        "--models-dir", str(tmp_path / "models"),
        "--site-dir", str(tmp_path / "site"),
        "--readme", str(tmp_path / "README.md"),
        "--chart", str(tmp_path / "docs" / "chart.svg"),
        "--reports-dir", str(tmp_path / "reports"),
        "--snapshots-dir", str(tmp_path / "snaps"),
    ]
    return tmp_path, args


def run(args, cmd):
    return runner.invoke(cli.app, [cmd, *args])


def test_train_then_daily_with_lstm(env, monkeypatch):
    tmp, args = env
    small = {"window": 10, "hidden": 8, "max_epochs": 3}

    class TinyLstm(LstmModel):
        def __init__(self, **kw):
            super().__init__(**{**small, **kw})

    monkeypatch.setitem(REGISTRY, "lstm", TinyLstm)
    cfg = tmp / "config.yaml"
    cfg.write_text(CONFIG.replace("lgbm]", "lgbm, lstm]"))
    assert run(args, "train").exit_code == 0
    assert (tmp / "models" / "lstm" / "model.pt").exists()
    r = run(args, "daily")
    assert r.exit_code == 0, r.output
    log = read_log(tmp / "d" / "forecasts.csv")
    assert len(log) == 6
    assert "lstm" in set(log["model"])
    verify_chain(log)


def test_daily_appends_then_rerun_skips(env):
    tmp, args = env
    assert run(args, "train").exit_code == 0
    r1 = run(args, "daily")
    assert r1.exit_code == 0, r1.output
    log_path = tmp / "d" / "forecasts.csv"
    log = read_log(log_path)
    assert len(log) == 5
    verify_chain(log)
    assert (tmp / "d" / "scores.csv").exists()
    index = tmp / "site" / "index.html"
    assert index.exists()
    before = log_path.read_bytes()
    os.utime(index, (1, 1))

    r2 = run(args, "daily")
    assert r2.exit_code == 0, r2.output
    assert "No new trading day; skipping forecast." in r2.output
    assert log_path.read_bytes() == before
    assert index.stat().st_mtime > 1000


def test_daily_exits_nonzero_on_broken_chain_without_writing(env):
    tmp, args = env
    assert run(args, "train").exit_code == 0
    assert run(args, "daily").exit_code == 0
    log_path = tmp / "d" / "forecasts.csv"
    text = log_path.read_text()
    log_path.write_text(text.replace("naive", "naiv3", 1))
    (tmp / "d" / "scores.csv").unlink()
    (tmp / "site" / "index.html").unlink()
    tampered = log_path.read_bytes()

    r = run(args, "daily")
    assert r.exit_code == 1
    assert log_path.read_bytes() == tampered
    assert not (tmp / "d" / "scores.csv").exists()
    assert not (tmp / "site" / "index.html").exists()


def test_daily_exits_nonzero_on_fetch_error_without_writing(env, monkeypatch):
    tmp, args = env
    assert run(args, "train").exit_code == 0

    def boom(ticker, start):
        raise RuntimeError("network down")

    monkeypatch.setattr(cli, "DOWNLOADER", boom)
    monkeypatch.setattr(cli, "SLEEP", lambda s: None)
    r = run(args, "daily")
    assert r.exit_code == 1
    assert not (tmp / "d").exists()
    assert not (tmp / "site").exists()


def test_daily_fails_before_writing_when_validation_fails(env, monkeypatch):
    tmp, args = env
    assert run(args, "train").exit_code == 0

    def bad(*a, **k):
        raise FetchError("bad prices")

    monkeypatch.setattr(cli, "validate_prices", bad)
    r = run(args, "daily")
    assert r.exit_code == 1
    assert not (tmp / "d").exists()
    assert not (tmp / "site").exists()


def test_fetch_train_forecast_score_build_site(env):
    tmp, args = env
    assert run(args, "fetch").exit_code == 0
    assert run(args, "train").exit_code == 0
    assert (tmp / "models" / "ridge" / "meta.json").exists()
    assert run(args, "forecast").exit_code == 0
    assert list(read_log(tmp / "d" / "forecasts.csv").columns) == LOG_COLUMNS
    assert run(args, "score").exit_code == 0
    assert (tmp / "d" / "scores.csv").exists()
    assert run(args, "build-site").exit_code == 0
    assert (tmp / "site" / "index.html").exists()


def _patched_downloader(n: int = 300, **overrides):
    """fake_downloader with per-ticker frame edits applied after the fact."""
    base = fake_downloader(n)

    def dl(ticker: str, start: str) -> pd.DataFrame:
        df = base(ticker, start)
        edit = overrides.get(ticker)
        return edit(df.copy()) if edit else df

    return dl


def test_daily_forecasts_when_latest_volume_is_nan(env, monkeypatch):
    tmp, args = env
    assert run(args, "train").exit_code == 0

    def nan_volume(df):
        df.iloc[-1, df.columns.get_loc("Volume")] = float("nan")
        return df

    monkeypatch.setattr(cli, "DOWNLOADER", _patched_downloader(**{"GC=F": nan_volume}))
    r = run(args, "daily")
    assert r.exit_code == 0, r.output
    log = read_log(tmp / "d" / "forecasts.csv")
    assert len(log) == 5
    assert set(log["as_of_date"]) == {make_prices(300).index[-1].date().isoformat()}


def test_daily_exits_nonzero_when_latest_bar_has_stale_exog(env, monkeypatch):
    tmp, args = env
    assert run(args, "train").exit_code == 0
    monkeypatch.setattr(
        cli, "DOWNLOADER", _patched_downloader(VIX=lambda df: df.iloc[:-4])
    )
    r = run(args, "daily")
    assert r.exit_code == 1
    latest = make_prices(300).index[-1].date().isoformat()
    assert f"latest gold bar {latest} could not be turned into features" in r.output
    assert not (tmp / "d").exists()
    assert not (tmp / "site").exists()


def _frame_downloader(p: pd.DataFrame):
    def dl(ticker: str, start: str) -> pd.DataFrame:
        if ticker == "GC=F":
            df = p[["open", "high", "low", "close", "volume"]].copy()
            df.columns = ["Open", "High", "Low", "Close", "Volume"]
            return df
        return pd.DataFrame({"Close": p[EXOG[ticker]]})

    return dl


def test_day_two_appends_scores_and_shows_numeric_mae(env, monkeypatch):
    tmp, args = env
    full = make_prices(301)
    monkeypatch.setattr(cli, "DOWNLOADER", _frame_downloader(full.iloc[:300]))
    assert run(args, "train").exit_code == 0
    assert run(args, "daily").exit_code == 0
    log_path = tmp / "d" / "forecasts.csv"
    assert len(read_log(log_path)) == 5

    # Next business day's bar arrives.
    monkeypatch.setattr(cli, "DOWNLOADER", _frame_downloader(full))
    r = run(args, "daily")
    assert r.exit_code == 0, r.output
    log = read_log(log_path)
    assert len(log) == 10
    verify_chain(log)
    day1, day2 = (d.date().isoformat() for d in full.index[-2:])
    assert list(log["as_of_date"]) == [day1] * 5 + [day2] * 5

    scores = pd.read_csv(tmp / "d" / "scores.csv")
    assert len(scores) == 5
    assert set(scores["as_of_date"]) == {day1}
    assert set(scores["actual_date"]) == {day2}

    html = (tmp / "site" / "index.html").read_text()
    for model in ("naive", "drift", "v1_linear", "ridge", "lgbm"):
        m = re.search(
            rf"<tr><td>{model}</td><td>1</td><td>(\d+\.\d{{2}})</td>", html
        )
        assert m, f"no numeric MAE for {model}"


def test_daily_refreshes_readme_section_and_chart(env):
    tmp, args = env
    from goldpred.readme import MARK_END, MARK_START

    readme = tmp / "README.md"
    readme.write_text(f"# Repo\n\n{MARK_START}\nplaceholder\n{MARK_END}\n\n## More\n")
    assert run(args, "train").exit_code == 0
    r = run(args, "daily")
    assert r.exit_code == 0, r.output
    text = readme.read_text()
    assert "placeholder" not in text
    assert "](docs/chart.svg)" in text
    assert text.startswith("# Repo\n") and text.endswith("\n## More\n")
    assert (tmp / "docs" / "chart.svg").read_text().startswith("<svg")

    before = readme.read_bytes(), (tmp / "docs" / "chart.svg").read_bytes()
    assert run(args, "daily").exit_code == 0
    after = readme.read_bytes(), (tmp / "docs" / "chart.svg").read_bytes()
    assert before == after  # rerun on the same data changes nothing


def test_daily_without_readme_still_succeeds(env):
    tmp, args = env
    assert run(args, "train").exit_code == 0
    r = run(args, "daily")
    assert r.exit_code == 0, r.output
    assert not (tmp / "README.md").exists()


BT_README = """# t

<!-- goldpred:latest:start -->
old latest
<!-- goldpred:latest:end -->

## Backtest

<!-- goldpred:backtest:start -->
Filled in by the backtest workflow.
<!-- goldpred:backtest:end -->
"""


def test_backtest_snapshot_and_reproduce(env, monkeypatch):
    import json

    tmp, args = env
    (tmp / "config.yaml").write_text(
        CONFIG + 'backtest: {test_start: "2022-09-01", min_train_rows: 100}\n'
    )
    (tmp / "README.md").write_text(BT_README)
    monkeypatch.setattr(cli, "current_git_sha", lambda: "sha-one")
    r1 = run(args, "backtest")
    assert r1.exit_code == 0, r1.output
    snaps = list((tmp / "snaps").glob("*.csv"))
    assert len(snaps) == 1
    res_path = tmp / "reports" / "results.json"
    first = json.loads(res_path.read_text())
    assert first["champion"]["model"]
    assert first["snapshot"] == snaps[0].as_posix()
    readme = (tmp / "README.md").read_text()
    assert "Filled in by the backtest workflow." not in readme
    assert "old latest" in readme
    assert "champion" in r1.output.lower()
    preds1 = (tmp / "reports" / "predictions.csv").read_bytes()

    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(cli, "DOWNLOADER", boom)
    monkeypatch.setattr(cli, "current_git_sha", lambda: "sha-two")
    a2 = [*args, "--snapshot", str(snaps[0])]
    r2 = run(a2, "backtest")
    assert r2.exit_code == 0, r2.output
    second = json.loads(res_path.read_text())
    assert second["git_sha"] == "sha-two"
    first["git_sha"] = second["git_sha"] = ""
    assert first == second
    assert (tmp / "reports" / "predictions.csv").read_bytes() == preds1
    assert len(list((tmp / "snaps").glob("*.csv"))) == 1


V1_README = (
    "# x\n\n<!-- goldpred:v1:start -->\nold v1\n<!-- goldpred:v1:end -->\n"
)


def _v1_csv(tmp):
    from test_v1compare import synthetic_close, write_v1_csv

    close = synthetic_close(40)
    path = tmp / "v1.csv"
    write_v1_csv(path, close)
    return close, path


def test_v1_compare_command(env):
    from test_v1compare import pred_rows, v1_test_dates

    tmp, args = env
    close, csv = _v1_csv(tmp)
    (tmp / "reports").mkdir()
    pred_rows("naive", close, v1_test_dates(close), 0.0).to_csv(
        tmp / "reports" / "predictions.csv", index=False
    )
    (tmp / "README.md").write_text(V1_README)
    v1_dir = tmp / "v1out"
    r = run([*args, "--v1-csv", str(csv), "--v1-dir", str(v1_dir)], "v1-compare")
    assert r.exit_code == 0, r.output
    assert (v1_dir / "comparison.json").exists()
    assert (v1_dir / "comparison.md").exists()
    text = (tmp / "README.md").read_text()
    assert "old v1" not in text
    assert "MAE vs naive" in text
    data = json.loads((v1_dir / "comparison.json").read_text())
    assert data["v2_rows"][0]["model"] == "naive"


def test_v1_compare_without_predictions(env):
    tmp, args = env
    _, csv = _v1_csv(tmp)
    (tmp / "README.md").write_text(V1_README)
    r = run([*args, "--v1-csv", str(csv), "--v1-dir", str(tmp / "v1out")], "v1-compare")
    assert r.exit_code == 0, r.output
    assert "The v2 rows appear after the next backtest run." in (tmp / "README.md").read_text()


def test_v1_compare_missing_csv_exits_1(env):
    tmp, args = env
    r = run([*args, "--v1-csv", str(tmp / "nope.csv")], "v1-compare")
    assert r.exit_code == 1


def _backtest_env(tmp):
    (tmp / "config.yaml").write_text(
        CONFIG + 'backtest: {test_start: "2022-09-01", min_train_rows: 100}\n'
    )
    (tmp / "README.md").write_text(BT_README + V1_README)


def test_backtest_writes_v1_comparison_when_csv_exists(env):
    tmp, args = env
    _backtest_env(tmp)
    _, csv = _v1_csv(tmp)
    v1_dir = tmp / "v1out"
    r = run([*args, "--v1-csv", str(csv), "--v1-dir", str(v1_dir)], "backtest")
    assert r.exit_code == 0, r.output
    assert (v1_dir / "comparison.json").exists()
    assert "MAE vs naive" in (tmp / "README.md").read_text()


def test_backtest_v1_comparison_keeps_v2_rows(env):
    """v1's test days fall inside the backtest, so the v2 rows must survive."""
    from test_v1compare import write_v1_csv

    tmp, args = env
    _backtest_env(tmp)
    csv = tmp / "v1.csv"
    write_v1_csv(csv, make_prices()["close"].iloc[-60:])
    v1_dir = tmp / "v1out"
    r = run([*args, "--v1-csv", str(csv), "--v1-dir", str(v1_dir)], "backtest")
    assert r.exit_code == 0, r.output
    data = json.loads((v1_dir / "comparison.json").read_text())
    assert "naive" in [row["model"] for row in data["v2_rows"]]
    assert data["price_revision"] is None  # same prices on both sides
    assert "v2 models on the same days" in (tmp / "README.md").read_text()


def test_backtest_skips_v1_when_csv_missing(env):
    tmp, args = env
    _backtest_env(tmp)
    v1_dir = tmp / "v1out"
    r = run([*args, "--v1-csv", str(tmp / "nope.csv"), "--v1-dir", str(v1_dir)], "backtest")
    assert r.exit_code == 0, r.output
    assert not (v1_dir / "comparison.json").exists()
    assert "skipping v1" in r.output


def test_backtest_v1_failure_warns_and_still_publishes(env):
    tmp, args = env
    _backtest_env(tmp)
    bad = tmp / "bad.csv"
    bad.write_text("garbage\n")
    r = run([*args, "--v1-csv", str(bad), "--v1-dir", str(tmp / "v1out")], "backtest")
    assert r.exit_code == 0, r.output
    assert "warning: v1 comparison skipped:" in r.output
    assert (tmp / "reports" / "results.json").exists()
    assert "Filled in by the backtest workflow." not in (tmp / "README.md").read_text()


def test_backtest_too_little_history_exits_1(env):
    tmp, args = env
    (tmp / "config.yaml").write_text(
        CONFIG + 'backtest: {test_start: "2030-01-01"}\n'
    )
    r = run(args, "backtest")
    assert r.exit_code == 1


def _results(champion_model, beats=False, recent=True):
    champ = (
        None
        if champion_model is None
        else {
            "model": champion_model, "mae_ratio_vs_naive": 0.98 if beats else 1.02,
            "dm_stat": 0.5, "dm_pvalue": 0.6, "beats_naive": beats,
            "significant": False,
        }
    )
    rows = [{
        "model": "naive", "n": 10, "mae": 1.0, "rmse": 1.0, "mape": 0.1,
        "hit_rate": None, "mae_ratio_vs_naive": 1.0, "dm_stat": None,
        "dm_pvalue": None}]
    periods = {"full": {"start": "2020-01-02", "end": "2026-01-01", "rows": rows}}
    if recent:
        periods["recent"] = {"start": "2024-01-02", "end": "2026-01-01", "rows": rows}
    return json.dumps(
        {
            "data_end": "2026-01-01", "test_start": "2020-01-01", "refit_every": 21,
            "recent_years": 2, "champion": champ, "periods": periods,
        }
    )


def _daily_with_results(env, text):
    from goldpred.readme import MARK_END, MARK_START

    tmp, args = env
    (tmp / "reports").mkdir()
    (tmp / "reports" / "results.json").write_text(text)
    (tmp / "README.md").write_text(f"{MARK_START}\nx\n{MARK_END}\n")
    assert run(args, "train").exit_code == 0
    r = run(args, "daily")
    return tmp, r


CAVEAT = "this model doesn't beat the naive"


def _site_text(tmp):
    import html

    return html.unescape((tmp / "site" / "index.html").read_text())


def test_daily_headline_follows_champion(env):
    tmp, r = _daily_with_results(env, _results("lgbm"))
    assert r.exit_code == 0, r.output
    assert "model: lgbm" in (tmp / "site" / "index.html").read_text()
    assert "lgbm" in (tmp / "README.md").read_text()
    assert "<h2>Backtest</h2>" in (tmp / "site" / "index.html").read_text()
    assert CAVEAT in (tmp / "README.md").read_text()
    assert CAVEAT in _site_text(tmp)


def test_daily_no_caveat_when_champion_beats_naive(env):
    tmp, r = _daily_with_results(env, _results("lgbm", beats=True))
    assert r.exit_code == 0, r.output
    assert "model: lgbm" in (tmp / "site" / "index.html").read_text()
    assert CAVEAT not in (tmp / "README.md").read_text()
    assert CAVEAT not in _site_text(tmp)


def test_daily_champion_not_in_models_falls_back(env):
    tmp, r = _daily_with_results(env, _results("zzz"))
    assert r.exit_code == 0, r.output
    assert "model: ridge" in (tmp / "site" / "index.html").read_text()
    assert "zzz" not in (tmp / "README.md").read_text()
    assert CAVEAT not in (tmp / "README.md").read_text()
    assert CAVEAT not in _site_text(tmp)


def test_daily_malformed_results_warns_and_continues(env):
    tmp, r = _daily_with_results(env, "{")
    assert r.exit_code == 0, r.output
    assert "warning: ignoring" in r.output
    assert len(read_log(tmp / "d" / "forecasts.csv")) == 5
    assert "<h2>Backtest</h2>" not in (tmp / "site" / "index.html").read_text()
    assert CAVEAT not in (tmp / "README.md").read_text()  # no usable results


@pytest.mark.parametrize(
    "text",
    [
        '{"champion": null}',
        '{"champion": {"model": "lgbm"}}',
        '{"champion": null, "periods": {}}',
        _results("lgbm", recent=False),
        _results("lgbm").replace('"n": 10,', '"n": 1' + "0" * 400 + ","),
    ],
)
def test_daily_garbled_results_warns_and_falls_back(env, text):
    tmp, r = _daily_with_results(env, text)
    assert r.exit_code == 0, r.output
    assert "warning: ignoring" in r.output
    assert len(read_log(tmp / "d" / "forecasts.csv")) == 5
    assert "model: ridge" in (tmp / "site" / "index.html").read_text()
    assert "<h2>Backtest</h2>" not in (tmp / "site" / "index.html").read_text()


def test_daily_headline_falls_back_to_logged_model(env):
    from goldpred.readme import MARK_END, MARK_START

    tmp, args = env
    cfg = tmp / "config.yaml"
    cfg.write_text(CONFIG.replace("ridge, lgbm]", "ridge]"))
    (tmp / "README.md").write_text(f"{MARK_START}\nx\n{MARK_END}\n")
    assert run(args, "train").exit_code == 0
    assert run(args, "daily").exit_code == 0
    assert "lgbm" not in set(read_log(tmp / "d" / "forecasts.csv")["model"])
    cfg.write_text(CONFIG)  # lgbm is configured now, but has no logged rows
    (tmp / "reports").mkdir()
    (tmp / "reports" / "results.json").write_text(_results("lgbm"))
    r = run(args, "daily")
    assert r.exit_code == 0, r.output
    readme = (tmp / "README.md").read_text()
    assert "Model: ridge" in readme
    assert "No forecast yet" not in readme
    assert "model: ridge" in (tmp / "site" / "index.html").read_text()


def test_daily_survives_bad_predictions_and_v1_files(env):
    tmp, args = env
    (tmp / "reports" / "v1").mkdir(parents=True)
    (tmp / "reports" / "predictions.csv").write_text("garbage\n")
    (tmp / "reports" / "v1" / "comparison.json").write_text("{")
    assert run(args, "train").exit_code == 0
    r = run(args, "daily")
    assert r.exit_code == 0, r.output
    assert r.output.count("warning: ignoring") == 2
    assert "predictions.csv" in r.output and "comparison.json" in r.output
    html = (tmp / "site" / "index.html").read_text()
    assert 'id="backtest-chart"' not in html
    assert 'id="v1-v2"' not in html


def _good_preds_rows():
    dates = pd.bdate_range("2025-01-01", periods=30)
    return [
        {"date": d, "model": m, "refit_date": d, "last_close": 2000.0,
         "pred_return": 0.0, "actual_return": 0.0, "pred_price": 2000.0 + i,
         "actual_price": 2001.0}
        for m, i in [("naive", 0), ("ridge", 1)] for d in dates
    ]


def test_daily_survives_blank_model_cell(env):
    tmp, args = env
    (tmp / "reports").mkdir()
    rows = _good_preds_rows()
    rows[3]["model"] = None
    pd.DataFrame(rows).to_csv(tmp / "reports" / "predictions.csv", index=False)
    assert run(args, "train").exit_code == 0
    r = run(args, "daily")
    assert r.exit_code == 0, r.output


def test_daily_survives_unreadable_v1_comparison(env):
    tmp, args = env
    (tmp / "reports" / "v1" / "comparison.json").mkdir(parents=True)
    assert run(args, "train").exit_code == 0
    r = run(args, "daily")
    assert r.exit_code == 0, r.output
    assert "warning: ignoring" in r.output and "comparison.json" in r.output


def test_build_site_draws_charts_from_good_files(env):
    from goldpred.v1compare import compare_v1, write_v1_report

    tmp, args = env
    (tmp / "reports").mkdir()
    dates = pd.bdate_range("2025-01-01", periods=30)
    rows = [
        {"date": d, "model": m, "refit_date": d, "last_close": 2000.0,
         "pred_return": 0.0, "actual_return": 0.0, "pred_price": 2000.0 + i,
         "actual_price": 2001.0}
        for m, i in [("naive", 0), ("ridge", 1)] for d in dates
    ]
    pd.DataFrame(rows).to_csv(tmp / "reports" / "predictions.csv", index=False)
    close = make_prices(300)["close"]
    close.index = pd.bdate_range("2024-01-01", periods=300)
    write_v1_report(compare_v1(close, None), tmp / "reports" / "v1")
    assert run(args, "train").exit_code == 0
    r = run(args + ["--v1-dir", str(tmp / "reports" / "v1")], "build-site")
    assert r.exit_code == 0, r.output
    assert "warning" not in r.output
    html = (tmp / "site" / "index.html").read_text()
    assert 'id="backtest-chart"' in html and 'id="v1-v2"' in html
