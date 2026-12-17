# Gold Price Predictor v2 — Design

Date: 2026-12-17
Status: approved 2026-12-17

## 1. Intent and why

Rebuild last year's university assignment (Assignment 2, "Gold Price Forecasting using Linear Regression and LSTM", a single Google Colab notebook) as a public GitHub portfolio project. The audience is recruiters and interviewers. In under a minute they should be able to see that the author can do machine learning *properly*: clean data handling, honest evaluation against baselines, reproducible code, and a system that keeps running.

The project's centrepiece is a **live, verifiable track record**. Every weekday a scheduled job makes a next-day gold forecast and commits it to the repo *before* the outcome is known, then scores past forecasts against what actually happened. The public dashboard shows that record next to the backtest results. Git history, a hash chain over the forecast log, branch protection and weekly tags make any later tampering visible. The README states this precisely and does not claim more.

### What v1 did, and what v2 fixes

v1 used GC=F daily closes from 2020-01-02 to 2025-09-19 (1,439 rows), close price only, with a chronological 80/20 split:
- Linear Regression on 5 lagged closes: MAE $25.70, RMSE $34.47, MAPE 0.85%.
- A 2×LSTM(50) network on a 30-day window: MAE $45.6 in the notebook and $51.4 in the report. Runs were unseeded, so the numbers differed.

Problems v2 must fix:
1. **No naive baseline.** On price levels, lag regression mostly learns "tomorrow ≈ today", so 0.85% MAPE may be no better than persistence.
2. **Leakage.** The MinMaxScaler was fit on the full series before the split.
3. **Non-stationary target.** Predicting raw price produces the "lagged copy" plot.
4. **Not reproducible.** Unseeded runs, Colab/Drive paths, no tests, no runnable script.
5. **One split only**, with no walk-forward evaluation.

## 2. Goals, non-goals, anti-goals

**Goals**
- A reproducible pipeline: one command fetches data, runs the backtest and produces the published results.
- Honest evaluation: walk-forward backtest, preprocessing fit only on training data, fixed seeds, every model compared with a naive baseline.
- An automated daily next-day forecast that is logged, scored and published with no manual work.
- A public static dashboard on GitHub Pages.
- A README that tells the story: the problem, the v1 → v2 changes, results (including "how much better than naive, if at all"), the architecture, and how to run it.

**Non-goals (for now)**
- 5–10 day horizons (phase 2; the horizon is a setting from day one).
- A Streamlit or other interactive app (possible phase 2 on top of the same data files).
- News or sentiment features, intraday data, trading signals, a trading bot, user accounts.

**Anti-goals (failure even if it "works")**
- Claiming accuracy without showing the naive comparison, or hiding a result where the models don't beat naive.
- Any future information leaking into features, scaling or model selection.
- A dashboard that silently shows stale data after the pipeline breaks.
- Anything that needs paid services, API keys or secrets.
- Wording that reads as financial advice. The dashboard and README carry a clear "not financial advice" note.

## 3. Constraints

- Free only: a public GitHub repo, GitHub Actions (free for public repos) and GitHub Pages.
- The data source is Yahoo Finance via `yfinance`. It's unofficial and occasionally fails or changes, so the code must handle failures and keep that handling in one module so the source can be swapped.
- GitHub Actions cron runs can be delayed or skipped and are disabled after 60 days without repo activity. The daily commits count as activity.
- Markets have holidays, and exogenous series follow different calendars.
- The repo stays small. Only small model files and CSV logs are committed, never large binaries.

## 4. Approaches considered

1. **Static dashboard on GitHub Pages, built by GitHub Actions — CHOSEN.** A scheduled workflow fetches data, forecasts, scores, commits the log and rebuilds a static Plotly/HTML site. It's free, has no secrets, loads instantly and never sleeps, and git history serves as an audit trail. Trade-off: no live controls; everything is computed once a day.
2. **Same pipeline with a Streamlit Community Cloud dashboard.** It could have interactive controls, but free apps sleep (a recruiter may wait 30+ seconds) and it adds another service that can fail. Kept as a possible phase-2 add-on that reads the same files.
3. **FastAPI + Postgres (e.g. Supabase) on Render or Railway.** It looks the most "production", but free plans churn, it needs secrets and it has the most failure points. Too much upkeep for a once-a-day job.

The user picked approach 1 on 2026-12-17, along with scope "C" (study + dashboard + daily automation) and a next-day horizon first.

## 5. Decided design

### 5.1 Data
- **Primary:** GC=F (gold futures) daily OHLCV from **2010-01-01** to the latest close.
- **Exogenous (closes):** US dollar index `DX-Y.NYB`, US 10-year yield `^TNX`, S&P 500 `^GSPC`, VIX `^VIX`.
- **Calendar:** gold's trading days are the master index. Exogenous series are aligned to it and forward-filled by at most 3 days. Rows still missing are dropped.
- **Fetch:** the full history is refetched each run (it's cheap), with 3 retries and exponential backoff. Basic validation: a non-empty result, a latest date that hasn't moved backwards, positive prices, and no day-on-day move over 15% (flag rather than drop).
- **Reproducibility snapshot:** the data used for the *published* backtest is committed as `data/snapshots/<end-date>.csv` (<1 MB), and the backtest report records which snapshot it used. Daily runs don't commit raw prices.

### 5.2 Target
- **Target:** the next-day log return, `r_{t+1} = ln(Close_{t+1} / Close_t)`.
- **Price forecast:** `Close_t · exp(r̂_{t+1})`.
- **Horizon:** a config value (`horizon: 1`). Phase 2 changes it without restructuring.

### 5.3 Features
All features at row t use only information available at the close of day t. A dedicated test enforces this (§5.9).
- Gold: lagged log returns 1–10; rolling mean and std of returns over 5/10/20 days; RSI-14; close / SMA-20 and close / SMA-50; (High−Low)/Close; volume change.
- Exogenous: log returns lagged 1–5 for each series; for `^TNX`, the change in level instead of the log return.
- Features are defined in one module, so adding or removing one is a one-line change.

### 5.4 Models
Every model implements the same interface (`fit(train_df)`, `predict(df) -> predicted log return`, `save`/`load`):
1. **Naive (persistence):** predicts a return of 0, i.e. tomorrow = today. The reference every result is judged against.
2. **Drift:** the mean training return.
3. **v1 reproduction:** Linear Regression on 5 lagged *price levels* (as in v1), converted to an implied return. It exists so the README can show where v1 actually stood against naive.
4. **Ridge** on the feature set (standardised within each training window).
5. **LightGBM** on the feature set.
6. **LSTM (PyTorch, CPU):** a 30-day window of the feature set, scaler fit on the training window only, fixed seeds, early stopping on a time-ordered validation tail.

### 5.5 Evaluation (walk-forward backtest)
- An expanding training window. The test period runs from **2020-01-01** to the snapshot end. Models are refit every **21 trading days** and predict the days until the next refit.
- All preprocessing (scalers, feature selection, early stopping) uses only data inside the current training window.
- Seeds are fixed (Python, NumPy, PyTorch, LightGBM).
- **Metrics** on the price scale: MAE, RMSE and MAPE. Also directional accuracy, the MAE ratio against naive (below 1 means better than naive), and a Diebold–Mariano test against naive.
- **Output:** a results table (Markdown and JSON) plus charts. These feed the README and the dashboard.
- **Champion:** among the non-baseline models (naive and drift aren't eligible), the model with the lowest MAE ratio over the most recent 2 years of the backtest becomes the "champion" whose forecast leads the dashboard. If no model beats naive, the champion is still the best model, and the dashboard and README say plainly that it doesn't beat persistence.

### 5.6 Live pipeline (GitHub Actions)
- **Daily workflow (`daily.yml`)** runs Mon–Fri at 22:30 UTC (after the US close) and can also be triggered by hand:
  1. Fetch data. If the latest gold date hasn't advanced (a holiday), score, rebuild the site and stop without forecasting.
  2. Load the committed models and forecast the next trading day with **every** model, logging all of them.
  3. Append the rows to `data/forecasts/forecasts.csv`. This file is **append-only and never edited.** One row per (as_of_date, model); a rerun on the same day adds no duplicates.
  4. Score: join forecasts with the actual closes and write `data/forecasts/scores.csv`, which is fully recomputed on every run.
  5. Build the static site and deploy it to Pages. Commit the CSVs as `github-actions[bot]`.
- **Weekly retrain (`retrain.yml`)** runs on Saturday: refit every model on all data to date and commit the model files and their metadata.
- **Backtest (`backtest.yml`)** is manual only: refresh the snapshot, run the full walk-forward, pick the champion and commit the results.
- **CI (`ci.yml`)** runs on pushes and PRs: ruff and pytest.
- **Forecast log columns:** `run_utc, as_of_date, target_date, horizon, model, model_version, pred_return, pred_price, last_close, git_sha, prev_hash, row_hash`. `row_hash` is the SHA-256 of the row's fields plus `prev_hash`, so editing any past row breaks the chain. A test and the daily run both verify the chain.
- **Tamper evidence:** branch protection on `main` blocks force-pushes. A weekly git tag (`record-YYYY-Www`) pins the log's state.
- **Dates:** `target_date` is the next trading session, and horizons count trading days. Scoring uses the first actual close after `as_of_date`.
- **Partial bars:** if the run happens before the session has closed (a manual trigger or a late run), today's possibly incomplete bar is dropped, so forecasts use only completed closes.
- **Model files:** `models/<name>/` holds the weights plus `meta.json` (trained_through, features, hyperparameters, seed, git_sha).
- **Failure handling:** if fetching fails after retries, the workflow fails (a red run in Actions) and nothing is committed. The dashboard shows "last updated" and a visible **stale-data warning** when the newest forecast is more than 3 trading days old. Because a failed run doesn't rebuild the site, the browser checks this in JavaScript against the current date.

### 5.7 Dashboard (static, GitHub Pages)
Python renders a Jinja2 template with embedded Plotly charts into `site/`. Single page:

```
GOLD PRICE PREDICTOR                      Last updated 2026-12-17 22:41 UTC
-------------------------------------------------------------------------
Next-day forecast (Thu 18 Dec)   $4,212.30   ▲ +0.21%   model: LightGBM
Last close (Wed 17 Dec)          $4,203.50
[ price chart: last 6 months + forecast point ]

LIVE TRACK RECORD (since launch, out of sample)
[ cumulative MAE: each model vs naive ]   [ leaderboard: MAE, ratio vs naive, direction hit-rate, n ]

BACKTEST 2020–present (walk-forward)
[ results table ]   [ actual vs predicted chart, selectable model ]

How it works · v1 → v2 · Not financial advice · GitHub link
```

### 5.8 Repository layout and tooling
```
gold-price-predictor/
  pyproject.toml, uv.lock, README.md, LICENSE (MIT)
  config.yaml                 # tickers, dates, horizon, refit cadence, seeds
  src/goldpred/
    data.py  features.py  backtest.py  metrics.py  forecast.py  score.py  site.py  cli.py
    models/  base.py naive.py drift.py v1_linear.py ridge.py lgbm.py lstm.py
  templates/dashboard.html.j2
  data/snapshots/  data/forecasts/  models/  reports/
  notebooks/01_story.ipynb    # narrative walkthrough using the package
  tests/
  .github/workflows/  ci.yml daily.yml retrain.yml backtest.yml
  docs/superpowers/specs/
```
- Python 3.12, `uv`, `ruff`, `pytest`.
- Libraries: pandas, numpy, yfinance, scikit-learn, lightgbm, torch (CPU), plotly, jinja2, typer, pyyaml.
- CLI: `goldpred fetch | backtest | train | forecast | score | build-site | daily`.

### 5.9 Tests (minimum)
- **No look-ahead:** changing rows after t must not change the features at t.
- **Walk-forward splits** never overlap training and test periods.
- **Scaler/fit isolation:** the LSTM scaler sees only training-window data.
- **Forecast log** is append-only and idempotent (the same as_of_date doesn't add duplicates), and its hash chain verifies.
- **Scoring** joins the right actual to each target_date, including across holidays.
- **Metrics** match hand-computed values.
- **Fetching** is mocked in tests. No network in CI.

## 6. Build order: launch the live record early
The user approved the design without choosing between launching early and launching when complete, so this uses Claude's recommendation. It can be reversed before launch.
1. **Milestone 1, go live:** package skeleton, data fetch, features, the naive, drift, v1-reproduction, Ridge and LightGBM models, the hash-chained forecast log, scoring, the daily workflow and a minimal Pages site. Daily forecasting starts here.
2. **Milestone 2:** the walk-forward backtest, metrics with the Diebold–Mariano test, champion selection, the backtest and retrain workflows.
3. **Milestone 3:** the LSTM, joining the live log from the day it ships.
4. **Milestone 4:** the polished dashboard, the story notebook, and the README with results and the v1 → v2 comparison.

Until milestone 2 picks a champion, the dashboard leads with Ridge.

## 6. Phase 2 (explicitly later)
- 5–10 day horizons (`horizon` config, multi-horizon logging and scoring).
- An optional Streamlit app that reads the same CSVs.
- Extra data (e.g. real yields, CPI surprises, ETF flows).

## 7. Calls made during review (Claude's, not the user's; open to correction)
- Hash-chained forecast log, branch protection and weekly tags, plus precise README wording about what is provable.
- Naive and drift can't be champion.
- The stale-data check runs in the browser; partial-bar guard; trading-day dates.

## 8. Left to the builder
- Exact hyperparameters and small feature tweaks, as long as the no-leakage rules hold.
- Chart styling and page CSS.
- Exact cron minute, retry timings and log formatting.
- How the Diebold–Mariano test is implemented.
- README wording, within the honesty rules above.
