# Gold Price Predictor

[![ci](https://github.com/CongNguyen46/gold-price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/CongNguyen46/gold-price-predictor/actions/workflows/ci.yml)
[![daily](https://github.com/CongNguyen46/gold-price-predictor/actions/workflows/daily.yml/badge.svg)](https://github.com/CongNguyen46/gold-price-predictor/actions/workflows/daily.yml)

A next-day gold price forecaster, built to be checked rather than believed. It compares naive, drift, linear, ridge, LightGBM and LSTM models against honest baselines on daily gold futures data. Live dashboard: https://congnguyen46.github.io/gold-price-predictor/

Not financial advice.

## In short

- Every forecast is logged before its outcome is known, in a hash-chained log, then scored against the real close (see the live track record below).
- A walk-forward backtest from 2020 compares every model with naive using Diebold-Mariano tests.
- In the walk-forward backtest no candidate model beats the naive forecast with statistical significance; the drift baseline (average past return) does over the full period, by a tiny margin. See the Backtest section for the current figures.
- v1's 0.855% MAPE was 1.7% worse than the naive forecast on v1's own split (MAE 25.70 vs 25.28).

## Latest forecast

<!-- goldpred:latest:start -->
**2027-01-04: $3,594.25 (-0.07%)**

Model: lstm, from the 2026-12-31 close of $3,596.70.

Backtest: this model doesn't beat the naive "tomorrow = today" forecast; see the backtest section.

![Gold close over the last 6 months with the latest forecast](docs/forecast-chart.svg)

Updated automatically each weekday. Interactive version: https://congnguyen46.github.io/gold-price-predictor/

### Live track record

| Model | Scored | MAE | RMSE | MAPE | MAE vs naive | Direction hit rate |
|---|---:|---:|---:|---:|---:|---:|
| naive | 10 | 41.79 | 49.23 | 1.15% | 1.000 | — |
| drift | 10 | 42.20 | 49.43 | 1.16% | 1.010 | 30% |
| v1_linear | 10 | 42.67 | 49.65 | 1.17% | 1.021 | 60% |
| ridge | 10 | 42.75 | 49.16 | 1.18% | 1.023 | 50% |
| lstm | 8 | 35.17 | 41.07 | 0.98% | 1.023 | 62% |
| lgbm | 10 | 43.42 | 50.23 | 1.20% | 1.039 | 40% |
<!-- goldpred:latest:end -->

## Backtest

<!-- goldpred:backtest:start -->
Walk-forward backtest, refit every 21 trading days; predictions from 2020-01-02 to 2026-12-17.

**Last 2 years (2024-12-19 to 2026-12-17): the champion is chosen on this period.**

| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive | DM p-value vs naive (direction) |
|---|---:|---:|---:|---:|---:|---:|---:|
| drift | 502 | 46.47 | 68.25 | 1.15% | 54.6% | 0.999 | 0.224 (better) |
| naive | 502 | 46.54 | 68.25 | 1.16% | — | — | — |
| lstm | 502 | 46.62 | 68.33 | 1.16% | 52.0% | 1.002 | 0.803 (worse) |
| lgbm | 502 | 46.66 | 68.43 | 1.16% | 53.4% | 1.002 | 0.869 (worse) |
| ridge | 502 | 46.93 | 68.07 | 1.16% | 50.0% | 1.008 | 0.359 (worse) |
| v1_linear | 502 | 46.98 | 69.05 | 1.16% | 53.8% | 1.009 | 0.187 (worse) |

No eligible model beats the naive "tomorrow = today" forecast over the last 2 years of the backtest (naive and drift are baselines and can't be champion). The closest is **lstm** at 1.002× naive's MAE. Its forecasts should be read as no better than naive. The drift baseline (the average past daily return) does edge out naive over the same 2 years: 0.999× its MAE (DM p = 0.224, better).

**Full test period (2020-01-02 to 2026-12-17).**

| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive | DM p-value vs naive (direction) |
|---|---:|---:|---:|---:|---:|---:|---:|
| drift | 1753 | 23.63 | 40.28 | 0.86% | 54.3% | 0.998 | 0.024 (better) |
| naive | 1753 | 23.67 | 40.28 | 0.86% | — | — | — |
| lstm | 1753 | 23.75 | 40.33 | 0.87% | 52.1% | 1.004 | 0.404 (worse) |
| v1_linear | 1753 | 23.82 | 40.67 | 0.87% | 50.1% | 1.006 | 0.121 (worse) |
| ridge | 1753 | 23.95 | 40.25 | 0.88% | 50.7% | 1.012 | 0.053 (worse) |
| lgbm | 1753 | 24.10 | 40.54 | 0.89% | 52.7% | 1.018 | 0.050 (worse) |
<!-- goldpred:backtest:end -->

## v1 → v2

This project began as a university assignment (v1: a linear regression and an LSTM on gold prices). Re-running v1 against a naive baseline showed that its headline number was not better than "tomorrow = today". The five problems, and how v2 fixes each:

1. **No naive baseline.** v2 compares every model with naive and reports the MAE ratio.
2. **Leakage.** v1 fit its scaler on the full series before the split. v2 fits scaling only inside each training window.
3. **Non-stationary target.** v1 predicted the raw price, which gives the "lagged copy" plot. v2 predicts the next-day return and converts it back to a price.
4. **Not reproducible.** v1 had unseeded runs, Colab paths and no tests. v2 has fixed seeds, tests, CI and one command per job.
5. **One split only.** v2 uses a walk-forward backtest, refit on an expanding window.

v1's LSTM reported an MAE of 45.6 (notebook) and 51.4 (report), which is 1.79× and 2.01× naive's MAE over its test days. Yahoo has also revised the GC=F history since v1 downloaded it, so dollar errors are not comparable across the two datasets; the table compares each model with naive on the same data.

<!-- goldpred:v1:start -->
v1 (the 2025 assignment) reported MAE $25.70 and MAPE 0.85% for linear regression on the last 5 closes. Re-run on v1's own data and split (test 2024-08-01 to 2025-09-19, 287 days):

| Model | Days | MAE | RMSE | MAPE | MAE vs naive |
|---|---:|---:|---:|---:|---:|
| v1 linear regression (re-run) | 287 | 25.70 | 34.47 | 0.855% | 1.017 |
| naive (tomorrow = today) | 287 | 25.28 | 34.09 | 0.841% | 1.000 |

v1's model was 1.7% worse than simply repeating the previous close.

v1's LSTM reported MAE $45.6 (notebook) and $51.4 (report): 1.79× and 2.01× naive's MAE over its test window (2024-08-08 to 2025-09-19, 282 days). It was unseeded and is not re-run here.

v2 models on the same days, from the walk-forward backtest:

| Model | Days | MAE | RMSE | MAPE | MAE vs naive |
|---|---:|---:|---:|---:|---:|
| lstm | 287 | 25.61 | 34.99 | 0.847% | 0.990 |
| lgbm | 287 | 25.73 | 35.35 | 0.854% | 0.995 |
| drift | 287 | 25.76 | 35.00 | 0.852% | 0.996 |
| v1_linear | 287 | 25.79 | 34.99 | 0.853% | 0.997 |
| naive | 287 | 25.86 | 35.09 | 0.855% | 1.000 |
| ridge | 287 | 26.05 | 35.53 | 0.863% | 1.007 |

Yahoo has since revised its GC=F history (2024-08-01 close: $2,435.00 in v1's download, $2,480.80 today), so v2's dollar errors are on different prices; compare the "MAE vs naive" column, which each row computes against naive on the same data.
<!-- goldpred:v1:end -->

## How it works

- Fetch daily gold futures prices.
- Build features from the price history.
- Run 6 models (naive, drift, linear, ridge, LightGBM, LSTM) to forecast the next day. The LSTM reads the last 30 days of features; its scaler is fit on the training window only, its seeds are fixed, and it stops training early on the most recent tenth of the training windows.
- Append each forecast to a hash-chained log (`data/forecasts/forecasts.csv`).
- Score past forecasts against what actually happened (`data/forecasts/scores.csv`).
- Backtest every model with a walk-forward test from 2020 on: refit on an expanding window every 21 trading days, then predict the days until the next refit. Each model is compared with naive using a Diebold-Mariano test. Naive and drift are baselines, not eligible to be champion. The champion is the eligible model (linear, ridge, LightGBM or LSTM) with the lowest MAE ratio against naive over the last 2 years; if none beats naive, the report says so plainly, and also says whether a baseline does (`reports/backtest/`).
- Retrain the live models every Saturday (`retrain` workflow) and use the champion as the headline model.
- Render a static site from the log and scores, published with GitHub Pages, and refresh the "Latest forecast" section of this README with a static chart (`docs/forecast-chart.svg`).

```mermaid
flowchart LR
    A[Fetch prices] --> B[Features] --> C[Models] --> D[Hash-chained log] --> E[Score] --> F[Site and README]
    G[Walk-forward backtest] --> H[Champion] --> F
```

Dates and data handling:

- `as_of_date` is the latest completed gold session. A bar is complete once New York time passes 17:00 on its date; bars dated later (Globex reopens at 18:00 and starts the next day's bar) are dropped.
- `target_date` = next US exchange session (approximate calendar; scoring always uses the first actual close after `as_of_date`).
- A missing high or low on a bar is set to that bar's close (so its high-low range is 0), and a missing volume counts as no volume change; neither drops the day. A bar with a missing close is dropped. If the latest completed gold bar cannot be turned into features (for example, an exogenous series is more than 3 days stale), the daily run fails instead of silently skipping the day.

## Story notebook

[`notebooks/01_story.ipynb`](notebooks/01_story.ipynb) walks through the v1 re-run, the naive baseline and the walk-forward results from the committed files, with no network access.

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

The numbers should match `reports/backtest/results.json`, apart from `git_sha`. Measured: rerunning on the same machine gives byte-identical results. The committed results come from GitHub's `ubuntu-latest` runner; re-running the same snapshot on macOS arm64 gave predictions that differ by at most 0.000006 dollars (the LSTM; every other model matched exactly), and `results.md` was identical.

## Tamper evidence

Each row in the forecast log contains the hash of the previous row, so editing or deleting an old row breaks the chain and is detectable. Branch protection on `main` (no force-push, no deletion) and weekly `record-YYYY-Www` tags add public, dated checkpoints of the log, and the commit history shows when each forecast was added.

These prove that the log was not quietly edited after the fact and that forecasts were published before their target dates. They do not prove the forecasts are any good; that is what the scores are for. They also do not stop someone with admin rights on the repo from rewriting history and re-hashing the whole chain. Such a rewrite would be visible, though, to anyone who cloned earlier or noted a tag or commit, because their copy would no longer match.

The one-time launch checklist is in [`docs/going-live.md`](docs/going-live.md).
