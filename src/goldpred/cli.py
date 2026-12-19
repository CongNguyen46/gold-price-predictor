"""Command-line entry point: fetch, train, forecast, score, build-site, daily."""

import dataclasses
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from goldpred.backtest import walk_forward
from goldpred.config import Config, load_config
from goldpred.data import (
    FetchError,
    fetch_prices,
    load_snapshot,
    save_snapshot,
    validate_prices,
    yahoo_downloader,
)
from goldpred.features import build_features
from goldpred.forecast import make_forecast_rows
from goldpred.forecast_log import (
    ChainError,
    append_rows,
    last_as_of,
    read_log,
    verify_chain,
)
from goldpred.readme import (
    BT_END,
    BT_START,
    V1_END,
    V1_START,
    render_chart_svg,
    render_section,
    update_readme,
)
from goldpred.report import (
    build_results,
    headline_caveat,
    headline_model,
    load_results,
    render_backtest_section,
    write_report,
)
from goldpred.score import score_forecasts, summarise_scores
from goldpred.site import _headline, build_site
from goldpred.train import current_git_sha, load_models, train_all
from goldpred.v1compare import (
    compare_v1,
    load_v1_close,
    load_v1_report,
    render_v1_section,
    section_view,
    write_v1_report,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)

# Module-level seams so tests can run without the network or real sleeps.
DOWNLOADER = yahoo_downloader
SLEEP: Callable[[float], None] = time.sleep

ConfigOpt = Annotated[Path, typer.Option("--config", help="Config YAML.")]
LogOpt = Annotated[Path, typer.Option("--log", help="Forecast log CSV.")]
ScoresOpt = Annotated[Path, typer.Option("--scores", help="Scores CSV.")]
ModelsOpt = Annotated[
    Path, typer.Option("--models-dir", help="Trained models directory.")
]
SiteOpt = Annotated[Path, typer.Option("--site-dir", help="Site output directory.")]
ReadmeOpt = Annotated[
    Path, typer.Option("--readme", help="README with a latest-forecast section.")
]
ChartOpt = Annotated[Path, typer.Option("--chart", help="SVG chart for the README.")]
ReportsOpt = Annotated[
    Path, typer.Option("--reports-dir", help="Backtest report directory.")
]
V1CsvOpt = Annotated[Path, typer.Option("--v1-csv", help="v1's price CSV.")]
V1DirOpt = Annotated[Path, typer.Option("--v1-dir", help="v1 comparison directory.")]
SnapshotsOpt = Annotated[
    Path, typer.Option("--snapshots-dir", help="Price snapshot directory.")
]
SnapshotOpt = Annotated[
    Path | None,
    typer.Option("--snapshot", help="Reuse this price snapshot instead of fetching."),
]

DEFAULT_CONFIG = Path("config.yaml")
DEFAULT_LOG = Path("data/forecasts/forecasts.csv")
DEFAULT_SCORES = Path("data/forecasts/scores.csv")
DEFAULT_MODELS = Path("models")
DEFAULT_SITE = Path("site")
DEFAULT_README = Path("README.md")
DEFAULT_CHART = Path("docs/forecast-chart.svg")
DEFAULT_REPORTS = Path("reports/backtest")
DEFAULT_SNAPSHOTS = Path("data/snapshots")
DEFAULT_V1_CSV = Path("data/v1/gold_price.csv")
DEFAULT_V1_DIR = Path("reports/v1")

_EXPECTED_ERRORS = (FetchError, ChainError, ValueError, FileNotFoundError)


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(f"error: {exc}", err=True)
    return typer.Exit(code=1)


def _prices(cfg: Config, log: pd.DataFrame | None) -> pd.DataFrame:
    prices = fetch_prices(cfg, downloader=DOWNLOADER, sleep=SLEEP)
    flagged = validate_prices(prices, None if log is None else last_as_of(log))
    typer.echo(
        f"Prices: {prices.index[0].date()} to {prices.index[-1].date()} ({len(prices)} rows)"
    )
    if flagged:
        typer.echo("Flagged large moves: " + ", ".join(d.isoformat() for d in flagged))
    return prices


def _forecast_if_new(
    cfg: Config,
    prices: pd.DataFrame,
    log: pd.DataFrame,
    log_path: Path,
    models_dir: Path,
) -> None:
    """Append one row per model for the latest feature date, if not yet logged."""
    features = build_features(prices)
    latest = features.index[-1].date()
    bar = prices.attrs["last_gold_bar"]  # set by fetch_prices
    if bar is not None and latest < bar:
        raise FetchError(
            f"latest gold bar {bar.isoformat()} could not be turned into features "
            "(missing exog/indicator data); refusing to skip silently"
        )
    last = last_as_of(log)
    if last is not None and latest <= last:
        typer.echo("No new trading day; skipping forecast.")
        return
    models = load_models(models_dir, cfg.models)
    rows = make_forecast_rows(
        features, models, cfg, run_utc=datetime.now(UTC), git_sha=current_git_sha()
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    n = append_rows(log_path, rows)
    typer.echo(f"Appended {n} forecast rows for {latest}.")


def _score(
    cfg: Config, prices: pd.DataFrame, log_path: Path, scores_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    log = read_log(log_path)
    scores = score_forecasts(log, prices)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(scores_path, index=False)
    return log, scores, summarise_scores(scores)


def _with_champion(
    cfg: Config, reports_dir: Path, log: pd.DataFrame
) -> tuple[Config, dict | None]:
    """Config whose headline model is the backtest champion, plus the results.

    A missing results file means "no champion yet"; a malformed one warns and
    is ignored, so it can never fail a daily run.
    """
    path = reports_dir / "results.json"
    try:
        results = load_results(path)
    except ValueError as exc:
        typer.echo(f"warning: ignoring {path}: {exc}", err=True)
        results = None
    return (
        dataclasses.replace(
            cfg, headline_model=headline_model(cfg, results, set(log["model"]))
        ),
        results,
    )


def _backtest_preds(reports_dir: Path) -> pd.DataFrame | None:
    """The backtest's predictions for the site chart, or None.

    A missing file is fine; an unreadable one warns and is ignored, so it can
    never fail a daily run.
    """
    path = reports_dir / "predictions.csv"
    if not path.exists():
        return None
    try:
        preds = pd.read_csv(path)
        missing = {"date", "model", "pred_price", "actual_price"} - set(preds.columns)
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        preds["date"] = pd.to_datetime(preds["date"])
        preds = preds.dropna(subset=["date", "model"])
        preds["model"] = preds["model"].astype(str)
        for col in ("pred_price", "actual_price"):
            preds[col] = pd.to_numeric(preds[col])
    except (ValueError, OSError, pd.errors.ParserError) as exc:
        typer.echo(f"warning: ignoring {path}: {exc}", err=True)
        return None
    return preds


def _v1_report(v1_dir: Path) -> dict | None:
    """The v1 comparison for the site, or None (warning if it is malformed)."""
    path = v1_dir / "comparison.json"
    try:
        report = load_v1_report(path)
        if report is not None:
            section_view(report)  # fails now, not while the page is built
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        typer.echo(f"warning: ignoring {path}: {exc!s}", err=True)
        return None
    return report


def _site(
    cfg,
    prices,
    log,
    scores,
    summary,
    site_dir: Path,
    backtest=None,
    preds=None,
    v1=None,
) -> None:
    out = build_site(
        prices,
        log,
        scores,
        summary,
        cfg,
        site_dir,
        datetime.now(UTC),
        backtest,
        preds,
        v1,
    )
    typer.echo(f"Site written to {out}")


def _pages_url() -> str:
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if "/" not in repo:
        return ""
    owner, name = repo.split("/", 1)
    return f"https://{owner.lower()}.github.io/{name}/"


def _readme(cfg, prices, log, summary, readme: Path, chart: Path, results=None) -> None:
    """Refresh the README's latest-forecast section and its SVG chart."""
    if not readme.exists():
        typer.echo(f"No {readme}; skipping README update.")
        return
    headline = _headline(log, cfg.headline_model)
    chart.parent.mkdir(parents=True, exist_ok=True)
    chart.write_text(render_chart_svg(prices, headline), encoding="utf-8")
    rel = Path(os.path.relpath(chart.resolve(), readme.resolve().parent)).as_posix()
    caveat = headline_caveat(results, cfg.headline_model)
    section = render_section(headline, summary, _pages_url(), rel, caveat)
    changed = update_readme(readme, section)
    typer.echo(f"README {'updated' if changed else 'unchanged'}.")


@app.command()
def fetch(
    config: ConfigOpt = DEFAULT_CONFIG,
    log: LogOpt = DEFAULT_LOG,
    scores: ScoresOpt = DEFAULT_SCORES,
    models_dir: ModelsOpt = DEFAULT_MODELS,
    site_dir: SiteOpt = DEFAULT_SITE,
    readme: ReadmeOpt = DEFAULT_README,
    chart: ChartOpt = DEFAULT_CHART,
    reports_dir: ReportsOpt = DEFAULT_REPORTS,
    snapshots_dir: SnapshotsOpt = DEFAULT_SNAPSHOTS,
    snapshot: SnapshotOpt = None,
) -> None:
    """Download prices and report the date range and flagged dates."""
    try:
        _prices(load_config(config), None)
    except _EXPECTED_ERRORS as exc:
        raise _fail(exc) from exc


@app.command()
def train(
    config: ConfigOpt = DEFAULT_CONFIG,
    log: LogOpt = DEFAULT_LOG,
    scores: ScoresOpt = DEFAULT_SCORES,
    models_dir: ModelsOpt = DEFAULT_MODELS,
    site_dir: SiteOpt = DEFAULT_SITE,
    readme: ReadmeOpt = DEFAULT_README,
    chart: ChartOpt = DEFAULT_CHART,
    reports_dir: ReportsOpt = DEFAULT_REPORTS,
    snapshots_dir: SnapshotsOpt = DEFAULT_SNAPSHOTS,
    snapshot: SnapshotOpt = None,
) -> None:
    """Fetch prices, build features and train all models."""
    try:
        cfg = load_config(config)
        prices = _prices(cfg, None)
        metas = train_all(build_features(prices), cfg, models_dir, current_git_sha())
    except _EXPECTED_ERRORS as exc:
        raise _fail(exc) from exc
    typer.echo(f"Trained {', '.join(metas)} into {models_dir}")


@app.command()
def forecast(
    config: ConfigOpt = DEFAULT_CONFIG,
    log: LogOpt = DEFAULT_LOG,
    scores: ScoresOpt = DEFAULT_SCORES,
    models_dir: ModelsOpt = DEFAULT_MODELS,
    site_dir: SiteOpt = DEFAULT_SITE,
    readme: ReadmeOpt = DEFAULT_README,
    chart: ChartOpt = DEFAULT_CHART,
    reports_dir: ReportsOpt = DEFAULT_REPORTS,
    snapshots_dir: SnapshotsOpt = DEFAULT_SNAPSHOTS,
    snapshot: SnapshotOpt = None,
) -> None:
    """Fetch prices and append the next forecast to the log."""
    try:
        cfg = load_config(config)
        existing = read_log(log)
        prices = _prices(cfg, existing)
        verify_chain(existing)
        _forecast_if_new(cfg, prices, existing, log, models_dir)
    except _EXPECTED_ERRORS as exc:
        raise _fail(exc) from exc


@app.command()
def score(
    config: ConfigOpt = DEFAULT_CONFIG,
    log: LogOpt = DEFAULT_LOG,
    scores: ScoresOpt = DEFAULT_SCORES,
    models_dir: ModelsOpt = DEFAULT_MODELS,
    site_dir: SiteOpt = DEFAULT_SITE,
    readme: ReadmeOpt = DEFAULT_README,
    chart: ChartOpt = DEFAULT_CHART,
    reports_dir: ReportsOpt = DEFAULT_REPORTS,
    snapshots_dir: SnapshotsOpt = DEFAULT_SNAPSHOTS,
    snapshot: SnapshotOpt = None,
) -> None:
    """Fetch prices and write the scores CSV."""
    try:
        cfg = load_config(config)
        existing = read_log(log)
        prices = _prices(cfg, existing)
        verify_chain(existing)
        _score(cfg, prices, log, scores)
    except _EXPECTED_ERRORS as exc:
        raise _fail(exc) from exc
    typer.echo(f"Scores written to {scores}")


@app.command("build-site")
def build_site_cmd(
    config: ConfigOpt = DEFAULT_CONFIG,
    log: LogOpt = DEFAULT_LOG,
    scores: ScoresOpt = DEFAULT_SCORES,
    models_dir: ModelsOpt = DEFAULT_MODELS,
    site_dir: SiteOpt = DEFAULT_SITE,
    readme: ReadmeOpt = DEFAULT_README,
    chart: ChartOpt = DEFAULT_CHART,
    reports_dir: ReportsOpt = DEFAULT_REPORTS,
    snapshots_dir: SnapshotsOpt = DEFAULT_SNAPSHOTS,
    snapshot: SnapshotOpt = None,
    v1_dir: V1DirOpt = DEFAULT_V1_DIR,
) -> None:
    """Fetch prices and render the static site."""
    try:
        cfg = load_config(config)
        existing = read_log(log)
        prices = _prices(cfg, existing)
        verify_chain(existing)
        scores = score_forecasts(existing, prices)
        cfg, results = _with_champion(cfg, reports_dir, existing)
        _site(
            cfg,
            prices,
            existing,
            scores,
            summarise_scores(scores),
            site_dir,
            results,
            _backtest_preds(reports_dir),
            _v1_report(v1_dir),
        )
    except _EXPECTED_ERRORS as exc:
        raise _fail(exc) from exc


@app.command()
def daily(
    config: ConfigOpt = DEFAULT_CONFIG,
    log: LogOpt = DEFAULT_LOG,
    scores: ScoresOpt = DEFAULT_SCORES,
    models_dir: ModelsOpt = DEFAULT_MODELS,
    site_dir: SiteOpt = DEFAULT_SITE,
    readme: ReadmeOpt = DEFAULT_README,
    chart: ChartOpt = DEFAULT_CHART,
    reports_dir: ReportsOpt = DEFAULT_REPORTS,
    snapshots_dir: SnapshotsOpt = DEFAULT_SNAPSHOTS,
    snapshot: SnapshotOpt = None,
    v1_dir: V1DirOpt = DEFAULT_V1_DIR,
) -> None:
    """Fetch, forecast if there is a new trading day, score, rebuild the site and README."""
    try:
        cfg = load_config(config)
        existing = read_log(log)
        prices = _prices(cfg, existing)
        verify_chain(existing)
        _forecast_if_new(cfg, prices, existing, log, models_dir)
        current, scored, summary = _score(cfg, prices, log, scores)
        cfg, results = _with_champion(cfg, reports_dir, current)
        _site(
            cfg,
            prices,
            current,
            scored,
            summary,
            site_dir,
            results,
            _backtest_preds(reports_dir),
            _v1_report(v1_dir),
        )
        _readme(cfg, prices, current, summary, readme, chart, results)
    except _EXPECTED_ERRORS as exc:
        raise _fail(exc) from exc


def _v1_compare(
    v1_csv: Path, v1_dir: Path, preds: pd.DataFrame | None, readme: Path
) -> None:
    """Re-run v1, write its report and refresh the README's v1 section."""
    result = compare_v1(load_v1_close(v1_csv), preds)
    write_v1_report(result, v1_dir)
    update_readme(readme, render_v1_section(result), V1_START, V1_END)
    typer.echo(f"v1 comparison written to {v1_dir}")


@app.command()
def backtest(
    config: ConfigOpt = DEFAULT_CONFIG,
    log: LogOpt = DEFAULT_LOG,
    scores: ScoresOpt = DEFAULT_SCORES,
    models_dir: ModelsOpt = DEFAULT_MODELS,
    site_dir: SiteOpt = DEFAULT_SITE,
    readme: ReadmeOpt = DEFAULT_README,
    chart: ChartOpt = DEFAULT_CHART,
    reports_dir: ReportsOpt = DEFAULT_REPORTS,
    snapshots_dir: SnapshotsOpt = DEFAULT_SNAPSHOTS,
    snapshot: SnapshotOpt = None,
    v1_csv: V1CsvOpt = DEFAULT_V1_CSV,
    v1_dir: V1DirOpt = DEFAULT_V1_DIR,
) -> None:
    """Walk-forward backtest from a price snapshot; write reports and README section."""
    try:
        cfg = load_config(config)
        if snapshot is not None:
            prices = load_snapshot(snapshot)
            snap_path = snapshot
        else:
            prices = _prices(cfg, None)
            snap_path = snapshots_dir / f"{prices.index[-1].date().isoformat()}.csv"
            save_snapshot(prices, snap_path)
        data_end = prices.index[-1].date().isoformat()
        preds = walk_forward(build_features(prices), cfg)
        results = build_results(
            preds, cfg, data_end, snap_path.as_posix(), current_git_sha()
        )
        write_report(results, preds, reports_dir)
        update_readme(readme, render_backtest_section(results), BT_START, BT_END)
        if v1_csv.exists():
            try:
                _v1_compare(v1_csv, v1_dir, preds, readme)
            # v1 must never block the backtest publish
            except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                typer.echo(f"warning: v1 comparison skipped: {exc}", err=True)
        else:
            typer.echo(f"No {v1_csv}; skipping v1 comparison.")
    except _EXPECTED_ERRORS as exc:
        raise _fail(exc) from exc
    champ = results["champion"]
    if champ:
        typer.echo(
            f"Champion: {champ['model']} (MAE {champ['mae_ratio_vs_naive']:.3f}x naive, "
            f"beats naive: {'yes' if champ['beats_naive'] else 'no'}). "
            f"Reports in {reports_dir}"
        )
    else:
        typer.echo(
            f"No champion: no eligible model could be compared. Reports in {reports_dir}"
        )


@app.command("v1-compare")
def v1_compare(
    config: ConfigOpt = DEFAULT_CONFIG,
    log: LogOpt = DEFAULT_LOG,
    scores: ScoresOpt = DEFAULT_SCORES,
    models_dir: ModelsOpt = DEFAULT_MODELS,
    site_dir: SiteOpt = DEFAULT_SITE,
    readme: ReadmeOpt = DEFAULT_README,
    chart: ChartOpt = DEFAULT_CHART,
    reports_dir: ReportsOpt = DEFAULT_REPORTS,
    snapshots_dir: SnapshotsOpt = DEFAULT_SNAPSHOTS,
    snapshot: SnapshotOpt = None,
    v1_csv: V1CsvOpt = DEFAULT_V1_CSV,
    v1_dir: V1DirOpt = DEFAULT_V1_DIR,
) -> None:
    """Re-run v1 on its own data and compare it with naive and the v2 backtest."""
    try:
        path = reports_dir / "predictions.csv"
        preds = pd.read_csv(path, parse_dates=["date"]) if path.exists() else None
        _v1_compare(v1_csv, v1_dir, preds, readme)
    except _EXPECTED_ERRORS as exc:
        raise _fail(exc) from exc


if __name__ == "__main__":
    app()
