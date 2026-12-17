# Milestone 1 — Live Next-Day Forecasts: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Get a public repo that makes a hash-chained next-day gold forecast with five simple models every weekday, scores past forecasts and publishes a minimal GitHub Pages dashboard.

**Architecture:** A `goldpred` Python package. Each concern gets one module: config, data fetch, features, models, training, forecast log, forecasting, scoring, site, CLI. A GitHub Actions workflow runs `goldpred daily` every weekday, commits the CSV log and deploys `site/` to Pages. Models are trained locally (and later by the milestone-2 retrain workflow) and committed under `models/`.

**Tech Stack:** Python 3.12, uv, ruff, pytest, pandas, numpy, yfinance, scikit-learn, lightgbm, joblib, plotly, jinja2, typer, pyyaml.

**Spec:** `docs/superpowers/specs/2026-12-17-gold-price-predictor-design.md`. Read §5.1–5.3, §5.4 (models 1–5), §5.6, §5.7, §5.9 and §6. Milestone 1 only. Out of scope: the backtest, champion selection, the LSTM, the retrain/backtest workflows, the snapshot, the notebook and the polished README; these come in milestones 2–4.

## Global Constraints

- Python 3.12. Packages are managed with `uv`. Lint with `ruff`, test with `pytest`. No network access in tests: every fetch is injected or mocked.
- Free only: no API keys, no secrets beyond the built-in `GITHUB_TOKEN`.
- Primary ticker `GC=F` (OHLCV). Exogenous closes: `DX-Y.NYB` → `dxy`, `^TNX` → `tnx`, `^GSPC` → `spx`, `^VIX` → `vix`. History starts `2010-01-01`.
- Exogenous series are aligned to gold's trading days and forward-filled with `limit=3`. Rows still missing are dropped.
- Fetching retries 3 times with exponential backoff (1 s, 2 s, 4 s).
- Validation: the result is non-empty; the latest date is not before the latest `as_of_date` already in the log; all prices are > 0; day-on-day moves above 15% are *flagged* (logged), not dropped.
- Target is `ln(Close_{t+1}/Close_t)`. A price forecast is `last_close * exp(pred_return)`. `horizon: 1` lives in config.
- Every feature at row t uses only data up to and including the close of day t.
- Forecast log columns, in this order: `run_utc, as_of_date, target_date, horizon, model, model_version, pred_return, pred_price, last_close, git_sha, prev_hash, row_hash`. The log is append-only and has one row per (as_of_date, model, horizon).
- `target_date` = the next business day after `as_of_date` (pandas `BDay`). It's a label only: scoring always uses the first actual close *after* `as_of_date`, so exchange holidays are handled there.
- Partial-bar guard: if the run happens before 17:00 America/New_York on a date that is in the data, that date's bar is dropped.
- Until milestone 2 picks a champion, the dashboard headline model is `ridge`.
- The dashboard shows a stale warning when the newest `as_of_date` is more than 3 weekdays old. This is computed in browser JavaScript.
- The dashboard and README include "Not financial advice."
- Daily cron: `30 22 * * 1-5` (22:30 UTC, Mon–Fri), plus `workflow_dispatch`.

## Review Focus

1. **Exogenous data missing for the newest gold day** (e.g. VIX not updated yet). The gold row must survive through forward-fill so today's forecast still happens. Test in Task 2.
2. **A rerun on the same day or a holiday with no new bar.** No duplicate rows, no forecast, but scoring and the site still refresh. Tests in Tasks 6 and 9.
3. **The log was edited by hand or corrupted.** `verify_chain` fails, and `daily` exits non-zero *before* appending anything. Tests in Tasks 6 and 9.
4. **The run straddles a daylight-saving change** (22:30 UTC is 17:30 EST but 18:30 EDT). The partial-bar guard must keep the completed bar in both seasons and drop it at 16:00 NY. Test in Task 2.
5. **One ticker fails after all retries** (e.g. `^VIX` returns empty). The whole fetch raises `FetchError` and nothing is committed; features never use silently-missing columns. Test in Task 2.

---

### Task 1: Project scaffold and config

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `LICENSE` (MIT), `README.md` (a stub: title, one-paragraph summary, "Not financial advice."), `config.yaml`, `src/goldpred/__init__.py`, `src/goldpred/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Config` with fields: `gold_ticker: str`, `exog: dict[str, str]` (name → ticker), `start: str`, `horizon: int`, `seed: int`, `headline_model: str`, `models: list[str]`.
  - `load_config(path: Path = Path("config.yaml")) -> Config`.

- [ ] **Step 1: Initialise.** Run `git init`, then `uv init --package --name goldpred --python 3.12`. Add the dependencies from Tech Stack, plus dev dependencies `pytest` and `ruff`. Set the console script `goldpred = "goldpred.cli:app"`. `.gitignore` covers `.venv/`, `__pycache__/`, `site/`, `.pytest_cache/`.
- [ ] **Step 2: Write `config.yaml`** with: `gold_ticker: GC=F`; `exog: {dxy: DX-Y.NYB, tnx: ^TNX, spx: ^GSPC, vix: ^VIX}`; `start: "2010-01-01"`; `horizon: 1`; `seed: 42`; `headline_model: ridge`; `models: [naive, drift, v1_linear, ridge, lgbm]`.
- [ ] **Step 3: Write the failing test.** `test_load_config_reads_repo_config`: `cfg.gold_ticker == "GC=F"`, `cfg.exog["tnx"] == "^TNX"`, `cfg.horizon == 1`, `cfg.models == ["naive","drift","v1_linear","ridge","lgbm"]`, `cfg.headline_model == "ridge"`.
- [ ] **Step 4: Run** `uv run pytest tests/test_config.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 5: Implement `load_config`** with `yaml.safe_load`.
- [ ] **Step 6: Run** `uv run pytest -v && uv run ruff check .`. Expected: PASS, no lint errors.
- [ ] **Step 7: Commit** with `git add -A && git commit -m "scaffold goldpred package and config"`.

### Task 2: Data fetch, alignment, validation, partial-bar guard

**Files:**
- Create: `src/goldpred/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `Config` (Task 1).
- Produces:
  - `class FetchError(RuntimeError)`.
  - `Downloader = Callable[[str, str], pd.DataFrame]`: takes (ticker, start) and returns a frame with a DatetimeIndex and columns `Open, High, Low, Close, Volume`.
  - `yahoo_downloader(ticker: str, start: str) -> pd.DataFrame`: `yf.Ticker(ticker).history(start=start, interval="1d", auto_adjust=False, raise_errors=True)`, with the index normalised to tz-naive dates.
  - `fetch_prices(cfg: Config, downloader: Downloader = yahoo_downloader, now: datetime | None = None, sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame`: returns a frame indexed by tz-naive `Date`, with columns `open, high, low, close, volume, dxy, tnx, spx, vix`, sorted ascending.
  - `validate_prices(prices: pd.DataFrame, last_logged_as_of: date | None) -> list[date]`: raises `FetchError` on an empty frame, a non-positive price, or a latest date earlier than `last_logged_as_of`. Returns the dates whose `|close pct change| > 0.15`.

- [ ] **Step 1: Write failing tests.** Use a fake downloader built from small synthetic frames; `sleep` is a no-op recorder.
  - `test_aligns_exog_to_gold_days_with_ffill_limit_3`: an exog gap of 2 days is filled; a gap of 4 days leaves NaN rows that get dropped.
  - `test_keeps_latest_gold_row_when_exog_lags_one_day` (Review Focus 1).
  - `test_retries_then_raises_fetch_error_when_ticker_always_empty`: the downloader returns empty for `^VIX`. Assert `FetchError` is raised, the downloader is called 3 times for `^VIX`, and the sleeps are `[1, 2, 4]` (Review Focus 5).
  - `test_partial_bar_dropped_before_1700_new_york`: `now` = 2026-12-17 16:00 America/New_York with a 2026-12-17 row present → row dropped.
  - `test_partial_bar_kept_after_cron_in_winter_and_summer`: `now` = 2026-12-17 22:30 UTC (EST) and 2026-07-15 22:30 UTC (EDT) → that day's row kept (Review Focus 4).
  - `test_validate_flags_moves_over_15_percent` and `test_validate_raises_when_latest_date_moves_backwards`.
- [ ] **Step 2: Run** `uv run pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the signatures above. Retry each ticker separately. A downloader exception and an empty frame both count as a failed attempt. For the partial-bar guard, compare `now` converted to `ZoneInfo("America/New_York")` against the 17:00 cutoff on that date.
- [ ] **Step 4: Run** `uv run pytest tests/test_data.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** with message `"data fetch with retries, alignment, validation, partial-bar guard"`.

### Task 3: Features and target

**Files:**
- Create: `src/goldpred/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: the prices frame from Task 2.
- Produces:
  - `FEATURE_COLUMNS: list[str]`, exactly:
    - gold returns: `ret_lag_1..ret_lag_10`, where `ret_lag_k = ln(C_{t-k+1}/C_{t-k})`, so `ret_lag_1` is today's return;
    - rolling stats of `ret_lag_1`: `ret_mean_5/10/20` and `ret_std_5/10/20`;
    - indicators: `rsi_14`, `close_sma20_ratio`, `close_sma50_ratio`, `hl_range` (= (high−low)/close), `volume_change` (pct change, ±inf → NaN);
    - exogenous: `{dxy,spx,vix}_ret_lag_1..5` (log returns) and `tnx_diff_lag_1..5` (level differences).
  - `V1_COLUMNS = ["close_lag_0", ..., "close_lag_4"]`: `close.shift(k)`.
  - `build_features(prices: pd.DataFrame) -> pd.DataFrame`: same index. Columns are `FEATURE_COLUMNS + V1_COLUMNS + ["close", "target"]`, where `target = ln(close.shift(-1)/close)`. Rows with any NaN feature are dropped. The **last row keeps `target = NaN`**, because it's the row we forecast from.

- [ ] **Step 1: Write failing tests.**
  - `test_no_lookahead`: build features on 300 synthetic days. Multiply every price after day 200 by 1.5 and rebuild. All `FEATURE_COLUMNS + V1_COLUMNS` at day ≤ 200 are unchanged (`pd.testing.assert_frame_equal`).
  - `test_target_is_next_day_log_return`: on rows that have both, `target[t] == ln(close[t+1]/close[t])`.
  - `test_last_row_kept_with_nan_target`.
  - `test_ret_lag_1_is_todays_return`.
- [ ] **Step 2: Run** `uv run pytest tests/test_features.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `build_features`.** RSI-14 uses Wilder smoothing (`ewm(alpha=1/14, adjust=False)`).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** with message `"features and next-day log-return target"`.

### Task 4: Models (naive, drift, v1_linear, ridge, lgbm) and registry

**Files:**
- Create: `src/goldpred/models/__init__.py`, `base.py`, `naive.py`, `drift.py`, `v1_linear.py`, `ridge.py`, `lgbm.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: `build_features` output (Task 3).
- Produces:
  - `class Model(ABC)` with:
    - `name: ClassVar[str]`;
    - `fit(self, train: pd.DataFrame, seed: int) -> "Model"`: `train` rows all have a non-NaN `target`;
    - `predict(self, X: pd.DataFrame) -> np.ndarray`: predicted log returns, one per row;
    - `save(self, dir: Path) -> None` and `@classmethod load(cls, dir: Path) -> "Model"`.
  - `REGISTRY: dict[str, type[Model]]`, keyed `naive, drift, v1_linear, ridge, lgbm`.
  - The models:
    - `naive`: always 0.0.
    - `drift`: the mean training target.
    - `v1_linear`: sklearn `LinearRegression` from `V1_COLUMNS` to `close.shift(-1)` (the v1 setup). It predicts a price and returns `ln(pred/close_lag_0)`.
    - `ridge`: `Pipeline(StandardScaler(), Ridge(alpha=1.0))` on `FEATURE_COLUMNS`.
    - `lgbm`: `LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, random_state=seed, verbose=-1)` on `FEATURE_COLUMNS`.
  - Persistence: sklearn and lightgbm models are saved with `joblib` as `model.joblib`; naive and drift as `params.json`.

- [ ] **Step 1: Write failing tests**, parametrised over `REGISTRY`, on synthetic features.
  - `test_predict_shape_and_finite`.
  - `test_save_load_roundtrip_predicts_identically` (uses `tmp_path`).
  - `test_naive_predicts_zero`.
  - `test_v1_linear_returns_implied_log_return`: on a perfectly linear price path, the prediction equals `ln(next/close)`.
  - `test_lgbm_is_deterministic_for_seed`.
- [ ] **Step 2: Run** `uv run pytest tests/test_models.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the base class, the five models and the registry.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** with message `"five baseline/ML models behind a common interface"`.

### Task 5: Training and model metadata

**Files:**
- Create: `src/goldpred/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `Config`, `build_features`, `REGISTRY`.
- Produces:
  - `train_all(features: pd.DataFrame, cfg: Config, models_dir: Path, git_sha: str) -> dict[str, dict]`: fits every model in `cfg.models` on rows where `target` is not NaN. Writes `models_dir/<name>/` plus a `meta.json` with keys `name, trained_through (ISO date of last training row), features (list), hyperparameters (dict), seed, git_sha`. Returns name → meta.
  - `load_models(models_dir: Path, names: list[str]) -> dict[str, tuple[Model, dict]]`.
  - `current_git_sha() -> str`: `$GITHUB_SHA` if set, else `git rev-parse HEAD`, else `"unknown"`.

- [ ] **Step 1: Write failing tests.**
  - `test_train_all_writes_meta_and_excludes_nan_target_row`: `trained_through` is the second-to-last date.
  - `test_load_models_roundtrip`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** with message `"train all models and write metadata"`.

### Task 6: Hash-chained, append-only forecast log

**Files:**
- Create: `src/goldpred/forecast_log.py`
- Test: `tests/test_forecast_log.py`

**Interfaces:**
- Produces:
  - `LOG_COLUMNS` (the order from Global Constraints).
  - `GENESIS_HASH = "0" * 64`.
  - `class ChainError(RuntimeError)`.
  - `read_log(path: Path) -> pd.DataFrame`: `dtype=str`; an empty frame with `LOG_COLUMNS` if the file is missing.
  - `verify_chain(log: pd.DataFrame) -> None`: raises `ChainError` naming the first bad row.
  - `append_rows(path: Path, rows: list[dict[str, str]]) -> int`: verifies the chain first. Skips rows whose `(as_of_date, model, horizon)` already exist. Fills `prev_hash`/`row_hash` and appends. Returns the number of rows written. **It never rewrites existing lines** (open in append mode; write the header only when creating the file).
  - `last_as_of(log: pd.DataFrame) -> date | None`.
  - Hash rule: `row_hash = sha256("|".join(row[c] for c in LOG_COLUMNS[:-1]).encode()).hexdigest()`, where `prev_hash` is included and is the previous row's `row_hash` (the genesis hash for row 1). All values are the exact strings written. Formatting: `pred_return` `f"{x:.8f}"`, prices `f"{x:.4f}"`, dates ISO, `run_utc` ISO-8601 with `Z`.

- [ ] **Step 1: Write failing tests.**
  - `test_append_creates_file_and_valid_chain`.
  - `test_append_is_idempotent_for_same_key` (Review Focus 2): the second call returns 0 and the line count is unchanged.
  - `test_existing_bytes_are_never_rewritten`: the file's first N bytes are identical after an append.
  - `test_verify_chain_detects_edited_value` (Review Focus 3): change one `pred_price` in the CSV text → `ChainError`.
  - `test_append_refuses_when_chain_broken`: raises `ChainError` and leaves the file unchanged.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** with message `"hash-chained append-only forecast log"`.

### Task 7: Make forecasts

**Files:**
- Create: `src/goldpred/forecast.py`
- Test: `tests/test_forecast.py`

**Interfaces:**
- Consumes: `build_features` output, `load_models` output, `Config`.
- Produces: `make_forecast_rows(features: pd.DataFrame, models: dict[str, tuple[Model, dict]], cfg: Config, run_utc: datetime, git_sha: str) -> list[dict[str, str]]`. This makes one row per model from the **last** feature row. Fields:
  - `as_of_date`: that row's date;
  - `target_date`: `as_of_date + BDay(cfg.horizon)`;
  - `model_version`: `meta["trained_through"]`;
  - `last_close`: that row's `close`;
  - `pred_price`: `last_close * exp(pred_return)`.
  - The fields are formatted per Task 6. `prev_hash`/`row_hash` are left for `append_rows`.

- [ ] **Step 1: Write failing tests.**
  - `test_one_row_per_model_from_last_row`.
  - `test_friday_targets_monday`.
  - `test_pred_price_matches_return`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** with message `"forecast rows from trained models"`.

### Task 8: Scoring

**Files:**
- Create: `src/goldpred/score.py`
- Test: `tests/test_score.py`

**Interfaces:**
- Consumes: `read_log` output, the prices frame.
- Produces:
  - `score_forecasts(log: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame` with columns `as_of_date, target_date, model, pred_price, actual_date, actual_price, abs_error, pct_error, direction_hit`.
    - The actual is the **first close strictly after `as_of_date`**. Forecasts with no such close yet are excluded.
    - `direction_hit` is `sign(pred_return) == sign(actual_return)`, and NaN when `pred_return == 0`.
  - `summarise_scores(scores: pd.DataFrame) -> pd.DataFrame` with columns `model, n, mae, rmse, mape, mae_ratio_vs_naive, hit_rate`, sorted by `mae`. `mae_ratio_vs_naive` is computed only on as_of_dates the naive model also has.

- [ ] **Step 1: Write failing tests.**
  - `test_actual_is_first_close_after_as_of_across_holiday`: a forecast made Wed 2026-12-24 is scored on the Fri 12-26 close when Thu is missing.
  - `test_unscored_when_no_later_close`.
  - `test_naive_ratio_is_one_and_hit_rate_nan`.
  - `test_metrics_match_hand_computed`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** with message `"score forecasts against actual closes"`.

### Task 9: Minimal static site

**Files:**
- Create: `src/goldpred/site.py`, `src/goldpred/templates/dashboard.html.j2` (packaged as package data)
- Test: `tests/test_site.py`

**Interfaces:**
- Consumes: the prices frame, the log, scores, summary, `Config`.
- Produces: `build_site(prices, log, scores, summary, cfg: Config, out_dir: Path, built_utc: datetime) -> Path`. Writes `out_dir/index.html` (self-contained apart from the Plotly CDN script) and returns its path. The page contains:
  - a headline with `cfg.headline_model`'s latest forecast: target date, price, % change vs the last close, model name;
  - the last close;
  - a Plotly line chart of the last 6 months of closes plus the forecast point;
  - a "Live track record" leaderboard table from `summary` (or "No scored forecasts yet");
  - "Last updated <built_utc>";
  - a `<body data-latest-as-of="YYYY-MM-DD">` attribute and inline JS that counts weekdays from that date to today and un-hides `#stale-warning` when the count is > 3;
  - a footer with "Not financial advice." and the GitHub repo link (a `{{ repo_url }}` placeholder filled from `$GITHUB_REPOSITORY`).

- [ ] **Step 1: Write failing tests.**
  - `test_site_contains_headline_for_ridge_and_disclaimer`.
  - `test_site_marks_latest_as_of_for_stale_check`.
  - `test_site_renders_with_empty_scores`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with jinja2 `PackageLoader("goldpred", "templates")` and plotly `to_html(full_html=False, include_plotlyjs="cdn")`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** with message `"minimal static dashboard with stale-data warning"`.

### Task 10: CLI and the `daily` orchestration

**Files:**
- Create: `src/goldpred/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces: a typer `app` with these commands (all take `--config` and default to repo paths `data/forecasts/forecasts.csv`, `data/forecasts/scores.csv`, `models/`, `site/`):
  - `fetch`: prints the date range and flagged dates.
  - `train`: fetch, features, `train_all`.
  - `forecast`, `score`, `build-site`.
  - `daily`, in this order: fetch → validate (with `last_as_of(log)`) → `verify_chain`. If the latest feature date is greater than `last_as_of`, load models, make rows and append. Otherwise print `"No new trading day; skipping forecast."`. Then always score, write `scores.csv` and build the site. Exits non-zero on `FetchError` or `ChainError`, *before* writing anything.
  - Inject the downloader through a module-level `DOWNLOADER` that tests monkeypatch.

- [ ] **Step 1: Write failing tests** with typer's `CliRunner`, a fake downloader, and `tmp_path` for every path.
  - `test_daily_appends_then_rerun_skips` (Review Focus 2): the second run prints the skip message, the log is unchanged, and `site/index.html` is rebuilt (mtime updated).
  - `test_daily_exits_nonzero_on_broken_chain_without_writing` (Review Focus 3).
  - `test_daily_exits_nonzero_on_fetch_error_without_writing` (Review Focus 5).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -v && uv run ruff check .`. Expected: all PASS.
- [ ] **Step 5: Smoke test against real Yahoo data.** Run `uv run goldpred train`, then `uv run goldpred daily`. Expected: `models/*/meta.json` exist for the five models; `forecasts.csv` has 5 rows with a valid chain; open `site/index.html` and check that the headline shows ridge.
- [ ] **Step 6: Commit** the code, `models/` and the first log rows with message `"goldpred CLI, daily pipeline, initial trained models"`.

### Task 11: GitHub workflows and go-live

**Files:**
- Create: `.github/workflows/ci.yml`, `.github/workflows/daily.yml`
- Modify: `README.md` (add a "Live dashboard" link placeholder, how to run, and the tamper-evidence note: what the hash chain, branch protection and tags prove, and that they don't prove more)

**Interfaces:**
- Consumes: the `goldpred daily` CLI.

- [ ] **Step 1: Write `ci.yml`.** It runs on push and pull_request, uses `astral-sh/setup-uv`, and runs `uv sync --frozen`, `uv run ruff check .` and `uv run pytest -v`.
- [ ] **Step 2: Write `daily.yml`.**
  - Triggers: `schedule: cron "30 22 * * 1-5"` and `workflow_dispatch`.
  - Permissions: `contents: write`, `pages: write`, `id-token: write`.
  - Job steps:
    1. Checkout.
    2. Set up uv and run `uv sync --frozen`.
    3. `uv run goldpred daily`.
    4. Commit `data/forecasts/` as `github-actions[bot]` with message `"forecast: <as_of_date>"` (only if there are changes), then push.
    5. On Fridays, create and push tag `record-$(date -u +%G-W%V)` if it doesn't exist.
    6. `actions/upload-pages-artifact` with `path: site`, then `actions/deploy-pages`.
  - Use the current major versions of each action at build time.
- [ ] **Step 3: Validate the workflow syntax locally.** Run `uvx --from check-jsonschema check-jsonschema --builtin-schema vendor.github-workflows .github/workflows/*.yml`. Expected: `ok -- validation done`.
- [ ] **Step 4: Commit** with message `"CI and daily forecast workflow"`.
- [ ] **Step 5: Go-live (the user does these in the GitHub web UI; `gh` isn't installed here):**
  1. Create a public repo named `gold-price-predictor`, add it as `origin` and push `main`.
  2. Settings → Pages → Source: "GitHub Actions".
  3. Settings → Branches: protect `main` against force-pushes and deletion, and allow `github-actions[bot]` to push.
  4. Actions → "daily" → Run workflow.

  Expected: a green run, a `forecast: <date>` commit, and the dashboard live at `https://<user>.github.io/gold-price-predictor/`.
