# goldpred

A gold price forecasting package: compares naive, drift, linear, ridge, LightGBM and LSTM models against honest baselines on daily gold futures data.

Not financial advice.

## Latest forecast

<!-- goldpred:latest:start -->
**2026-12-18: $3,727.46 (+0.07%)**

Model: lgbm, from the 2026-12-17 close of $3,725.00.

Backtest: this model doesn't beat the naive "tomorrow = today" forecast; see the backtest section.

![Gold close over the last 6 months with the latest forecast](docs/forecast-chart.svg)

Updated automatically each weekday. Interactive version: https://congnguyen46.github.io/gold-price-predictor/

### Live track record

| Model | Scored | MAE | RMSE | MAPE | MAE vs naive | Direction hit rate |
|---|---:|---:|---:|---:|---:|---:|
| ridge | 1 | 77.30 | 77.30 | 2.08% | 0.897 | 100% |
| lgbm | 1 | 84.52 | 84.52 | 2.27% | 0.981 | 100% |
| v1_linear | 1 | 84.75 | 84.75 | 2.28% | 0.983 | 100% |
| drift | 1 | 85.18 | 85.18 | 2.29% | 0.988 | 100% |
| naive | 1 | 86.20 | 86.20 | 2.31% | 1.000 | — |
<!-- goldpred:latest:end -->

## Backtest

<!-- goldpred:backtest:start -->
Walk-forward backtest, refit every 21 trading days; predictions from 2020-01-02 to 2026-12-16.

**Last 2 years (2024-12-18 to 2026-12-16): the champion is chosen on this period.**

| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive | DM p-value vs naive (direction) |
|---|---:|---:|---:|---:|---:|---:|---:|
| drift | 502 | 46.44 | 68.23 | 1.15% | 54.6% | 0.998 | 0.217 (better) |
| naive | 502 | 46.51 | 68.23 | 1.16% | — | — | — |
| lstm | 502 | 46.58 | 68.30 | 1.16% | 52.2% | 1.001 | 0.840 (worse) |
| lgbm | 502 | 46.58 | 68.39 | 1.16% | 53.4% | 1.001 | 0.926 (worse) |
| ridge | 502 | 46.86 | 68.03 | 1.16% | 50.2% | 1.008 | 0.408 (worse) |
| v1_linear | 502 | 46.94 | 69.02 | 1.16% | 53.8% | 1.009 | 0.191 (worse) |

No eligible model beats the naive "tomorrow = today" forecast over the last 2 years of the backtest (naive and drift are baselines and can't be champion). The closest is **lstm** at 1.001× naive's MAE. It leads the dashboard anyway, but its forecasts should be read as no better than naive. The drift baseline (the average past daily return) does edge out naive over the same 2 years: 0.998× its MAE (DM p = 0.217, better).

**Full test period (2020-01-02 to 2026-12-16).**

| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive | DM p-value vs naive (direction) |
|---|---:|---:|---:|---:|---:|---:|---:|
| drift | 1752 | 23.61 | 40.26 | 0.86% | 54.3% | 0.998 | 0.022 (better) |
| naive | 1752 | 23.65 | 40.27 | 0.86% | — | — | — |
| lstm | 1752 | 23.73 | 40.31 | 0.87% | 52.1% | 1.004 | 0.411 (worse) |
| v1_linear | 1752 | 23.79 | 40.66 | 0.87% | 50.2% | 1.006 | 0.126 (worse) |
| ridge | 1752 | 23.92 | 40.23 | 0.87% | 50.7% | 1.012 | 0.056 (worse) |
| lgbm | 1752 | 24.08 | 40.53 | 0.89% | 52.7% | 1.018 | 0.049 (worse) |
<!-- goldpred:backtest:end -->

## How it works

- Fetch daily gold futures prices.
- Build features from the price history.
- Run 6 models (naive, drift, linear, ridge, LightGBM, LSTM) to forecast the next day. The LSTM reads the last 30 days of features; its scaler is fit on the training window only, its seeds are fixed, and it stops training early on the most recent tenth of the training windows.
- Append each forecast to a hash-chained log (`data/forecasts/forecasts.csv`).
- Score past forecasts against what actually happened (`data/forecasts/scores.csv`).
- Backtest every model with a walk-forward test from 2020 on: refit on an expanding window every 21 trading days, then predict the days until the next refit. Each model is compared with naive using a Diebold-Mariano test. Naive and drift are baselines, not eligible to be champion. The champion is the eligible model (linear, ridge, LightGBM or LSTM) with the lowest MAE ratio against naive over the last 2 years; if none beats naive, the report says so plainly, and also says whether a baseline does (`reports/backtest/`).
- Retrain the live models every Saturday (`retrain` workflow) and use the champion as the headline model.
- Render a static site from the log and scores, published with GitHub Pages, and refresh the "Latest forecast" section of this README with a static chart (`docs/forecast-chart.svg`).

v1 → v2: v1's LSTM leaked future information by scaling on the full series before the train/test split. v2 fits scaling only inside each training window.

Dates and data handling:

- `as_of_date` is the latest completed gold session. A bar is complete once New York time passes 17:00 on its date; bars dated later (Globex reopens at 18:00 and starts the next day's bar) are dropped.
- `target_date` = next US exchange session (approximate calendar; scoring always uses the first actual close after `as_of_date`).
- A missing high or low on a bar is set to that bar's close (so its high-low range is 0), and a missing volume counts as no volume change; neither drops the day. A bar with a missing close is dropped. If the latest completed gold bar cannot be turned into features (for example, an exogenous series is more than 3 days stale), the daily run fails instead of silently skipping the day.

## Run it locally

```
uv sync
uv run goldpred train
uv run goldpred daily
```

The site is written to `site/index.html`.

To run the backtest without touching the committed files:

```
uv run goldpred backtest --reports-dir /tmp/goldpred/reports --snapshots-dir /tmp/goldpred/snapshots --readme /tmp/goldpred/README.md
```

Warning: with the default paths, `train` overwrites the committed `models/` and `daily` appends to the committed forecast log (`data/forecasts/`), which is meant to be written only by the scheduled job. When experimenting, point every path somewhere disposable:

```
uv run goldpred train --models-dir /tmp/goldpred/models
uv run goldpred daily --log /tmp/goldpred/forecasts.csv --scores /tmp/goldpred/scores.csv \
  --models-dir /tmp/goldpred/models --site-dir /tmp/goldpred/site
```

## Running the backtest

Go to Actions > backtest > Run workflow. It commits the results (`reports/backtest/`), the data snapshot it used (`data/snapshots/`) and the README backtest section. The dashboard picks up the champion on the next daily run.

To reproduce the committed results from the committed snapshot, without touching any committed file:

```
uv run goldpred backtest --snapshot data/snapshots/<date>.csv --reports-dir /tmp/goldpred/reports --snapshots-dir /tmp/goldpred/snapshots --readme /tmp/goldpred/README.md
```

The numbers should match `reports/backtest/results.json`, apart from `git_sha`. Rerunning on the same platform gives byte-identical results (checked); on a different CPU type, results may differ in the last decimals.

## Tamper evidence

Each row in the forecast log contains the hash of the previous row, so editing or deleting an old row breaks the chain and is detectable. Branch protection on `main` (no force-push, no deletion) and weekly `record-YYYY-Www` tags add public, dated checkpoints of the log, and the commit history shows when each forecast was added.

These prove that the log was not quietly edited after the fact and that forecasts were published before their target dates. They do not prove the forecasts are any good; that is what the scores are for. They also do not stop someone with admin rights on the repo from rewriting history and re-hashing the whole chain. Such a rewrite would be visible, though, to anyone who cloned earlier or noted a tag or commit, because their copy would no longer match.

## Going live

The forecast log is permanent once published, so the order matters. Every log row records the `git_sha` of the code that made it, and the log starts empty (`data/forecasts/` holds only a `.gitkeep`) so that no row points at a commit that is later rewritten.

1. Fix the commit author email/history (this rewrites every commit SHA, so it must happen before anything records a SHA that matters).
2. Retrain from the new HEAD (`uv run goldpred train`) and commit `models/`, so each `meta.json` carries a real, clean `git_sha`.
3. Create a public GitHub repo named `gold-price-predictor`, add it as `origin`, and push `main`. In Settings > Pages, set Source to "GitHub Actions".
4. Run Actions > "daily" > Run workflow by hand. This first Actions run writes the genesis rows of the log with the real `GITHUB_SHA`.
5. Protect `main`: Settings > Rules > Rulesets > New branch ruleset, target the default branch, empty bypass list, and turn on only "Restrict deletions" and "Block force pushes". Don't require pull requests or status checks: the daily job pushes straight to `main`, and these two rules don't block a normal push. Optionally add a tag ruleset for `record-*` with "Restrict updates" and "Restrict deletions" (leave "Restrict creations" off so the job can create tags).

Expected result: a green run, a `forecast: <date>` commit, and the dashboard live at the link above.

Outside CI, `git_sha` gets a `-dirty` suffix when the working tree has uncommitted or untracked changes.
