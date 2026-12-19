# Milestone 4: Polished Dashboard, Story Notebook, v1 → v2 Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the project readable to a recruiter in under a minute. Measure v1's claim against naive, fix the post-M3 live-pipeline issues, and add the dashboard, notebook and README that spec 5.7 and milestone 4 describe.

**Architecture:**
- A new `goldpred.v1compare` module re-runs v1 on its own committed CSV and joins v2's walk-forward predictions on the same test days. It writes `reports/v1/`, and `backtest` and `v1-compare` refresh a README section for it.
- The site gains a cumulative "MAE vs naive" live chart, a backtest actual-vs-predicted chart with a dropdown, and a v1 → v2 section. All of it is read from committed files and degrades gracefully when one is missing.
- The notebook reads committed files only. CI executes it.

**Tech Stack:**
- Python 3.12, uv, ruff, pytest.
- Runtime: pandas, numpy, scikit-learn, plotly, jinja2, typer, torch (CPU).
- A new `notebook` dependency group: nbclient, nbformat, ipykernel, matplotlib.

**Spec:**
- `docs/superpowers/specs/2026-12-19-milestone-4-design.md`, the M4 design with the measured numbers.
- Its parent, `docs/superpowers/specs/2026-12-17-gold-price-predictor-design.md`.

## Global Constraints

- **Checks:** `uv run pytest -W error` passes and `uv run ruff check .` is clean after every task. `uv lock --check` passes whenever `pyproject.toml` changes.
- **Commits:**
  - Author is `congbao04062005@gmail.com` (already the repo-local `user.email`).
  - **No `Co-Authored-By` trailer and no Claude/AI attribution line** in any commit message or file.
  - Commit only the task's files, with `git add <paths>`, never `git add -A`. Run `ruff format` only on files the task touches.
- **Protected paths:** never run `goldpred` commands with default paths, and never modify these:
  - `data/forecasts/`, `data/snapshots/`, `models/`, `reports/backtest/`;
  - `README.md` sections between the `goldpred:latest` and `goldpred:backtest` markers.

  The only exception is Task 5, Step 3: `uv run goldpred v1-compare` with default paths. Passing committed files as **read-only inputs** is fine, for example `--log data/forecasts/forecasts.csv` to `build-site`, which only reads it, as long as every output path points to `/tmp`.
- **No network:** tests make no network calls, and the notebook never calls `fetch_prices` or `yfinance`.
- **Honesty rules (spec section 2):**
  - Never say a model "beats naive" unless its MAE ratio vs naive is < 1.
  - Say "significant" only for DM p < 0.05 with a negative statistic.
  - Every page keeps "Not financial advice".
- **Runtime dependencies stay unchanged.** Notebook tooling goes only in `[dependency-groups] notebook`.
- **`data/v1/gold_price.csv`** is byte-identical to the assignment file, SHA-256 `3296665e007275ff2faf46a6cdfbe5c9df04601d4146b14a543362db4d2de2e4`.
- **Numbers pinned by the spec** (v1 file, re-run):
  - v1 linear: MAE 25.7029, RMSE 34.4678, MAPE 0.8552%.
  - naive: MAE 25.2787, RMSE 34.0856, MAPE 0.8410%.
  - Test period 2024-08-01 → 2025-09-19, 287 days.
  - v1 LSTM window: 2024-08-08 → 2025-09-19, 282 days, naive MAE 25.5291.
  - v1 LSTM reported MAE: 45.6 (notebook), 51.4 (report).

## Review Focus

1. **The backtest champion has no row in the forecast log** (a newly added model). The README and the site headline must show the configured model's latest forecast, not "No forecast yet." Pinned by Task 1, `test_headline_model_falls_back_when_champion_not_logged` and `test_daily_headline_falls_back_to_logged_model`.
2. **`reports/backtest/predictions.csv` or `reports/v1/comparison.json` is missing or malformed.** `daily` and `build-site` must still succeed, with that chart or section simply absent. Pinned by Task 3, `test_daily_survives_bad_predictions_and_v1_files`.
3. **v2 predictions don't cover every v1 test day, or cover none.** Day counts must be the real overlap, ratios must use dates both the model and naive have, and an empty overlap must render the fallback sentence. Pinned by Task 2, `test_v2_rows_use_common_dates` and `test_section_without_v2_rows`.
4. **A model with only a few scored days has the lowest MAE.** It must not top the live leaderboard, and the live ratio chart must cope with naive missing. Pinned by Task 1, `test_summary_lists_short_records_last`, and Task 3, `test_live_ratio_series_without_naive_is_empty`.
5. **The notebook is opened from `notebooks/` or from the repo root.** It must find the committed files either way. Pinned by Task 4, `test_notebook_finds_repo_root_from_either_cwd` (a static check), plus the CI step that executes it.

---

### Task 1: Live-pipeline fixes (headline fallback, leaderboard order, tiny-LSTM backtest test, uv cache)

**Files:**
- Modify: `src/goldpred/report.py`, `src/goldpred/score.py`, `src/goldpred/cli.py`.
- Modify: `.github/workflows/ci.yml`, `daily.yml`, `retrain.yml`, `backtest.yml`.
- Test: `tests/test_report.py`, `tests/test_score.py`, `tests/test_cli.py`, `tests/test_backtest.py`.

**Interfaces:**
- Produces:
  - `report.headline_model(cfg: Config, results: dict | None, logged: Collection[str] | None = None) -> str`. It returns the champion only if the champion is in `cfg.models` **and** (`logged is None` or the champion is in `logged`); otherwise it returns `cfg.headline_model`.
  - `score.MIN_SCORED_DAYS = 20`.
  - `summarise_scores` keeps its columns and is ordered by the key `(n < MIN_SCORED_DAYS, isnan(ratio), ratio, model)`.
- Changes `cli._with_champion(cfg, reports_dir, log: pd.DataFrame)`, which passes `set(log["model"])` as `logged`. Callers: `build-site` (`existing`) and `daily` (`current`).

- [ ] **Step 1: Write failing tests**
  - `test_report.py::test_headline_model_falls_back_when_champion_not_logged`:

    ```python
    cfg = _cfg(headline="ridge")
    res = {"champion": {"model": "lstm"}}
    assert headline_model(cfg, res, logged={"naive", "ridge", "lgbm"}) == "ridge"
    assert headline_model(cfg, res, logged={"ridge", "lstm"}) == "lstm"
    assert headline_model(cfg, res) == "lstm"  # logged=None keeps old behaviour
    ```

    `_cfg` must include `lstm` in `models`; adjust the helper if it doesn't.
  - `test_score.py::test_summary_lists_short_records_last`: build scores where `naive` and `ridge` have 25 as_of_dates each, and `fresh` has only the last 2 dates with abs_error 0.1, the smallest. Assert that `list(summarise_scores(s)["model"])[-1] == "fresh"` and that the first two models appear in ascending `mae_ratio_vs_naive` order.
  - `test_score.py::test_summary_orders_by_ratio_not_mae`: with ≥ 20 days each, make model `a` have a lower overall MAE than `b` but a higher ratio on the dates shared with naive. Give `a` extra low-error dates that naive lacks. Assert `b` comes before `a`.
  - `test_cli.py::test_daily_headline_falls_back_to_logged_model`, using the existing `env` fixture:
    1. Write a config whose `models` leave out `lgbm` and whose `headline_model` is `ridge`.
    2. Run `train` and `daily`. The log now has no lgbm rows.
    3. Add `lgbm` to the config's `models`.
    4. Write the env's `results.json`, in the shape the existing champion CLI tests use, with champion `lgbm`.
    5. Run `daily` again. There's no new trading day, so it skips forecasting and loads no models, but it still rebuilds the README.

    Assert the README section contains `Model: ridge` and not `No forecast yet`.
  - `test_backtest.py::test_walk_forward_with_tiny_lstm`:
    - Registry `{"naive": REGISTRY["naive"], "lstm": Tiny}`, where `Tiny` subclasses `LstmModel` with `window=5, hidden=4, max_epochs=2, patience=1, batch_size=32`.
    - Use the module `features` fixture with `CFG` and `models=["naive", "lstm"]`.
    - Assert lstm row count == naive row count == `len(_test_dates(features))`, all `pred_return` finite, and that a second run gives an identical frame (`pd.testing.assert_frame_equal`).
- [ ] **Step 2: Run them and see them fail.** Run `uv run pytest tests/test_report.py tests/test_score.py tests/test_cli.py tests/test_backtest.py -W error -q`. Expect the new tests to fail: an unexpected `logged` keyword, a wrong order and a "No forecast yet" headline. The tiny-LSTM test may already pass; note it in the report.
- [ ] **Step 3: Implement** `headline_model(..., logged=None)`, the `summarise_scores` ordering (update its docstring), and `_with_champion(..., log)` with both call sites. Update any existing test that asserted MAE ordering so it asserts the new key.
- [ ] **Step 4: Add the cache settings to the workflows.** In all four workflows, add these under the `astral-sh/setup-uv@v7` `with:` block, next to `python-version`:

  ```yaml
  enable-cache: true
  prune-cache: false
  ```
- [ ] **Step 5: Run the whole suite and ruff.** Run `uv run pytest -W error -q && uv run ruff check .`. Expected: everything passes.
- [ ] **Step 6: Commit.**

  ```bash
  git add src/goldpred/report.py src/goldpred/score.py src/goldpred/cli.py .github/workflows tests/test_report.py tests/test_score.py tests/test_cli.py tests/test_backtest.py
  git commit -m "live: headline falls back when the champion has no forecast; fair leaderboard order; cache uv"
  ```

---

### Task 2: v1 → v2 comparison module, CLI and README section

**Files:**
- Create: `data/v1/gold_price.csv` (copied byte-for-byte from `/Users/baobao/Downloads/Ass_2_14479051_submission/Ass_2_14479051_submission/dataset/gold_price.csv`).
- Create: `data/v1/README.md`, with three lines on where the file comes from: the yfinance download from the 2025 assignment, unmodified, and its SHA-256.
- Create: `src/goldpred/v1compare.py`, `tests/test_v1compare.py`.
- Modify: `src/goldpred/readme.py` (marker constants), `src/goldpred/cli.py`, `.github/workflows/backtest.yml` (add `reports/v1` to `paths=`), `tests/test_cli.py`.

**Interfaces:**
- Produces, in `goldpred.v1compare`:
  - `V1_LINEAR_REPORTED = {"mae": 25.70, "rmse": 34.47, "mape": 0.85}`
  - `V1_LSTM_REPORTED = {"notebook": 45.6, "report": 51.4}`
  - `load_v1_close(path: Path) -> pd.Series`: float closes named `"close"` with a `DatetimeIndex`. It parses the 3-row yfinance header as v1 did: `skiprows=2`, columns `Date, Close, High, Low, Open, Volume`.
  - `v1_linear_split(close: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]`: `(X_train, X_test, y_train, y_test)`, with lag_1..lag_5, NaN rows dropped and `split = int(len(X) * 0.8)`.
  - `v1_lstm_test_dates(close: pd.Series, window: int = 30) -> pd.DatetimeIndex`: `n = len(close) - window`, `s = int(n * 0.8)`, giving the index positions `window + s … len(close) - 1`.
  - `compare_v1(close: pd.Series, preds: pd.DataFrame | None) -> dict`: the result dict below.
  - `render_v1_section(result: dict) -> str`: markdown, deterministic.
  - `write_v1_report(result: dict, out_dir: Path) -> None`: writes `comparison.json` (sorted keys, indent 2, non-finite → null) and `comparison.md` (`# v1 → v2 comparison` plus the section).
  - `load_v1_report(path: Path) -> dict | None`: `None` if the file is missing. A `ValueError` if it isn't JSON or lacks `test`, `v1_rows`, `v1_lstm` or `v2_rows`.
- Produces, in `goldpred.readme`: `V1_START = "<!-- goldpred:v1:start -->"`, `V1_END = "<!-- goldpred:v1:end -->"`.
- CLI:
  - New options `--v1-csv` (default `data/v1/gold_price.csv`) and `--v1-dir` (default `reports/v1`), added to `backtest` and the new `v1-compare` command.
  - `v1-compare` reads `<reports-dir>/predictions.csv` if it exists, then writes the report and updates the README between `V1_START` and `V1_END`.
  - `backtest` does the same after its own report, but only when `--v1-csv` exists; otherwise it prints a one-line skip.

Result dict (Task 3 and the notebook read these keys):

```
{"v1_data": {"start","end","rows"},
 "test": {"start","end","days"},
 "v1_rows": [{"model","label","days","mae","rmse","mape","ratio"}, ...],   # v1_linear then naive
 "v1_lstm": {"start","end","days","naive_mae","reported_notebook","reported_report",
             "ratio_notebook","ratio_report"},
 "v2_rows": [{"model","days","mae","rmse","mape","ratio"}, ...],          # sorted by ratio, then model
 "price_revision": {"date","v1_close","v2_close"} | null}
```

- The two `v1_rows` labels are `"v1 linear regression (re-run)"` and `"naive (tomorrow = today)"`.
- `mape` is in percent.
- `v2_rows`:
  - use only `preds` rows whose `date` is a v1 test date;
  - compute metrics on `actual_price` vs `pred_price`;
  - compute `ratio` against `naive` over the dates both have;
  - include `naive` itself with ratio 1.0;
  - are `[]` when `preds` is `None` or the overlap is empty.
- `price_revision` uses the first v1 test date present in the naive preds. It is null when `|v1_close − actual_price| < 0.005`.

Section copy is fixed by the spec. `{…}` are formatted values: MAE and RMSE to 2 dp, MAPE to 3 dp with `%`, ratios to 3 dp, prices as `$2,435.00`.

```
v1 (the 2025 assignment) reported MAE ${V1_LINEAR_REPORTED.mae:.2f} and MAPE {…:.2f}% for linear regression on the last 5 closes. Re-run on v1's own data and split (test {test.start} to {test.end}, {test.days} days):

| Model | Days | MAE | RMSE | MAPE | MAE vs naive |
|---|---:|---:|---:|---:|---:|
<one row per v1_rows, using label>

v1's model was {abs(r-1)*100:.1f}% {worse|better} than simply repeating the previous close.
v1's LSTM reported MAE ${notebook} (notebook) and ${report} (report): {ratio_notebook:.2f}× and {ratio_report:.2f}× naive's MAE over its test window ({start} to {end}, {days} days). It was unseeded and is not re-run here.

v2 models on the same days, from the walk-forward backtest:

| Model | Days | MAE | RMSE | MAPE | MAE vs naive |
|---|---:|---:|---:|---:|---:|
<one row per v2_rows>

Yahoo has since revised its GC=F history ({date} close: {v1_close} in v1's download, {v2_close} today), so v2's dollar errors are on different prices; compare the "MAE vs naive" column, which each row computes against naive on the same data.
```

- When `v2_rows` is empty, the v2 paragraph and table are replaced by `The v2 rows appear after the next backtest run.`
- When `price_revision` is null, the Yahoo sentence is omitted.
- `r` is the v1 linear row's ratio.

- [ ] **Step 1: Copy the CSV and check its hash.** `cp` the file, then confirm that `shasum -a 256 data/v1/gold_price.csv` prints the pinned hash.
- [ ] **Step 2: Write failing tests** in `tests/test_v1compare.py`:
  - `test_v1_file_is_unmodified`: the SHA-256 of `data/v1/gold_price.csv` equals the pinned value.
  - `test_load_v1_close`: 1439 rows, first date 2020-01-02, last 2025-09-19, no NaN.
  - `test_reproduces_v1_linear_and_naive`: on `compare_v1(load_v1_close(...), None)`:
    - `test == {"start": "2024-08-01", "end": "2025-09-19", "days": 287}`;
    - v1_linear mae/rmse/mape ≈ 25.7029 / 34.4678 / 0.8552 (abs 1e-3);
    - naive ≈ 25.2787 / 34.0856 / 0.8410;
    - v1_linear ratio ≈ 1.0168 (abs 1e-3).
  - `test_v1_lstm_window`: start 2024-08-08, 282 days, naive_mae ≈ 25.5291, ratio_notebook ≈ 1.786 and ratio_report ≈ 2.013 (abs 1e-3).
  - `test_v2_rows_use_common_dates`:
    - Synthetic close of 60 business days.
    - preds with `naive` on every v1 test date, and `m` missing the first test date and present on the rest.
    - Assert `m`'s `days` is `test.days - 1`, its ratio equals its MAE / naive's MAE over its own dates, and the rows are sorted by ratio.
  - `test_section_without_v2_rows`: with `preds=None`, the section contains `The v2 rows appear after the next backtest run.` and no second table.
  - `test_price_revision_sentence`: present, with both prices formatted, when the naive `actual_price` differs from the v1 close on the first test date; absent when they match.
  - `test_section_is_deterministic_and_worse_sentence`: rendering twice gives equal strings, and the real-file section contains `v1's model was 1.7% worse than simply repeating the previous close.`
  - `test_write_and_load_report(tmp_path)`: the round trip is equal. `load_v1_report` on a missing path returns `None`. On `"{"` or `{}` it raises `ValueError`.
- [ ] **Step 3: Run `uv run pytest tests/test_v1compare.py -W error -q`.** Expect a failure: module not found.
- [ ] **Step 4: Implement `src/goldpred/v1compare.py`.** It is pure functions with no I/O apart from load, write and load_report. Use `sklearn.linear_model.LinearRegression()` with default arguments, as v1 did.
- [ ] **Step 5: Add the CLI tests** in `tests/test_cli.py`:
  - `test_v1_compare_command`: write a small synthetic v1 CSV in the 3-row header format (40 rows) and a `predictions.csv` under the env's reports dir with naive rows on its test dates. Run `v1-compare --v1-csv … --v1-dir …` with the env args. Assert exit 0, both report files exist, and the tmp README's v1 markers now contain `MAE vs naive`.
  - `test_backtest_writes_v1_comparison_when_csv_exists`: extend the pattern of the existing backtest CLI test, passing `--v1-csv` to the synthetic file and `--v1-dir` to tmp. Assert `comparison.json` exists.
  - `test_backtest_skips_v1_when_csv_missing`: exit 0, no `comparison.json`.

  Then implement the CLI changes and add `reports/v1` to `backtest.yml`'s `paths=`.
- [ ] **Step 6: Run the whole suite and ruff.** Run `uv run pytest -W error -q && uv run ruff check .`. Expected: everything passes.
- [ ] **Step 7: Commit.**

  ```bash
  git add data/v1 src/goldpred/v1compare.py src/goldpred/readme.py src/goldpred/cli.py .github/workflows/backtest.yml tests/test_v1compare.py tests/test_cli.py
  git commit -m "v1compare: re-run v1 on its own data and split, against naive and v2"
  ```

---

### Task 3: Dashboard following spec 5.7

**Files:**
- Modify: `src/goldpred/site.py`, `src/goldpred/templates/dashboard.html.j2`, `src/goldpred/score.py`, `src/goldpred/cli.py`.
- Test: `tests/test_site.py`, `tests/test_score.py`, `tests/test_cli.py`.

**Interfaces:**
- Consumes:
  - Task 1's ordering of `summarise_scores`.
  - Task 2's result dict, `load_v1_report` and the `--v1-dir` option.
  - `reports/backtest/predictions.csv` columns `metrics.PRED_COLUMNS`.
- Produces:
  - `score.live_ratio_series(scores: pd.DataFrame) -> pd.DataFrame` with columns `["as_of_date", "model", "n", "ratio"]`. For each non-naive model, over as_of_dates that both it and naive have scored, in date order: `ratio = cumsum(model abs_error) / cumsum(naive abs_error)`, and `n` is the running count. It is empty, with those columns, when there are no scores or no naive rows.
  - `site.build_site(prices, log, scores, summary, cfg, out_dir, built_utc, backtest=None, backtest_preds: pd.DataFrame | None = None, v1: dict | None = None) -> Path`.
  - `cli._backtest_preds(reports_dir: Path) -> pd.DataFrame | None` and `cli._v1_report(v1_dir: Path) -> dict | None`. Each returns `None` if the file is missing. If the file is malformed, each writes `warning: ignoring <path>: <reason>` to stderr and returns `None`. Both feed `_site` in `daily` and `build-site`, and both commands gain `--v1-dir`.

Page contents, in order, with these element ids:
- **Header:** "Gold Price Predictor", with "Last updated …" on the right.
- **`#forecast`:**
  - `Next-day forecast ({target:%a %d %b})  ${pred:,.2f}  ▲ +x.xx%` (`▼` when the change is negative, `–` when it is 0), then `model: <name>`.
  - `Last close ({date:%a %d %b})  ${close:,.2f}`.
  - The caveat, if any.
  - Keep the existing "No forecast yet" branch.
- **`#price-chart`:** the existing 6-month chart.
- **`#live`:**
  - `#live-chart`: one line per model of `live_ratio_series` over `as_of_date`, with a dashed horizontal line at 1.0 labelled "naive". Omit it when the series is empty.
  - The leaderboard table follows.
- **`#backtest`:**
  - The existing tables.
  - `#backtest-chart`: an "Actual" trace plus one trace per model over the recent period. The period starts at `backtest["periods"]["recent"]["start"]`, or the last 2 years of preds dates if there are no results.
  - A Plotly `updatemenus` dropdown has one button per model, labelled with the model name. Each button shows Actual plus that model.
  - Initially visible: the champion, if it's in preds; otherwise the first model alphabetically.
  - Omit the chart when preds is `None`.
- **`#v1-v2`:** both tables and the sentences from Task 2's result. Render the markdown section as HTML by building the same content in Jinja, not by converting markdown. Omit the section when `v1` is `None`.
- **`#how`:** five short bullets from the README's "How it works", with the leakage rule and the walk-forward setup stated.
- **Footer:**
  - "Not financial advice.";
  - the GitHub link;
  - the notebook link `{repo_url}/blob/main/notebooks/01_story.ipynb`, shown only when `repo_url` is set;
  - the existing stale-data script.

Plotly is loaded once, by one `<script>` tag in `<head>`.
- Take that tag from `go.Figure().to_html(full_html=False, include_plotlyjs="cdn")`, which today emits `<script charset="utf-8" src="https://cdn.plot.ly/plotly-4.1.1.min.js" integrity="sha256-…" crossorigin="anonymous">`.
- Extract it with a regex, so the version and the Subresource Integrity hash always match the installed Plotly. **The tag must keep `integrity` and `crossorigin`.**
- Every figure uses `include_plotlyjs=False`. Styling is up to the builder, as long as it is readable on mobile at 375 px wide.

- [ ] **Step 1: Write failing tests**
  - `test_score.py::test_live_ratio_series`: on hand-built scores (naive errors 1, 1; model errors 2, 0), assert ratios `[2.0, 1.0]` and `n` `[1, 2]`.
  - `test_score.py::test_live_ratio_series_without_naive_is_empty`.
  - `test_site.py::test_forecast_card_and_last_close`: the HTML contains `Next-day forecast (`, `▲`, and `Last close (`.
  - `test_site.py::test_single_plotly_script`: `html.count("cdn.plot.ly/plotly-") == 1`, and that tag contains `integrity="sha` and `crossorigin="anonymous"`.
  - `test_site.py::test_live_chart_present_only_with_scores`.
  - `test_site.py::test_backtest_chart_dropdown_has_one_button_per_model`: with synthetic preds for naive, ridge and lgbm, each model name appears as a button label in the figure JSON, and `id="backtest-chart"` is present. Without preds the id is absent.
  - `test_site.py::test_v1_section_renders_and_escapes`: use a `v1` dict shaped like Task 2's result, with a model named `<b>x</b>`. The HTML contains `&lt;b&gt;` and `v1 linear regression (re-run)`. Without `v1` there is no `id="v1-v2"`.
  - `test_site.py::test_notebook_link_only_with_repo_url`.
  - `test_cli.py::test_daily_survives_bad_predictions_and_v1_files`: put `predictions.csv` containing `garbage` and a `comparison.json` containing `{` under the env's dirs. `daily` exits 0, stderr has two `warning: ignoring` lines, and the site has neither chart id.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** `live_ratio_series`, `_live_chart`, `_backtest_chart`, the new `build_site` parameters, the template sections and CSS, and the CLI loaders and options. Update existing site tests only where the markup they assert has deliberately changed, such as the headline text.
- [ ] **Step 4: Run the whole suite and ruff.** Expected: everything passes.
- [ ] **Step 5: Build the site and look at it.** This step fetches live prices over the network, which is fine outside tests. Run `uv run goldpred build-site --site-dir /tmp/goldpred/site --log data/forecasts/forecasts.csv --scores /tmp/goldpred/scores.csv` with `--reports-dir reports/backtest` and `--v1-dir /tmp/goldpred/v1`. Read-only inputs are fine; outputs go to `/tmp`. First generate `/tmp/goldpred/v1` with `uv run goldpred v1-compare --v1-dir /tmp/goldpred/v1 --readme /tmp/goldpred/README.md`.
  - Open `/tmp/goldpred/site/index.html` and check that every section renders.
  - Record in the report the size of `index.html`, which should be under 1.5 MB.
- [ ] **Step 6: Commit.**

  ```bash
  git add src/goldpred/site.py src/goldpred/templates/dashboard.html.j2 src/goldpred/score.py src/goldpred/cli.py tests/test_site.py tests/test_score.py tests/test_cli.py
  git commit -m "dashboard: forecast card, live vs-naive chart, backtest chart, v1 → v2 section"
  ```

---

### Task 4: Story notebook

**Files:**
- Create: `notebooks/01_story.ipynb`, `tests/test_notebook.py`.
- Modify: `pyproject.toml` (add `[dependency-groups] notebook = ["ipykernel", "matplotlib", "nbclient", "nbformat"]`, unpinned with lower bounds as `uv add --group notebook` writes them), `uv.lock`, `.github/workflows/ci.yml`.

**Interfaces:**
- Consumes these committed files:
  - `data/snapshots/*.csv` (newest by name, via `goldpred.data.load_snapshot`);
  - `reports/backtest/predictions.csv`, `results.json`;
  - `reports/v1/comparison.json`, if present;
  - `data/forecasts/forecasts.csv` (via `forecast_log.read_log` and `verify_chain`);
  - `data/forecasts/scores.csv`.
- Consumes the package functions `build_features`, `summarise_scores`, `live_ratio_series` and `v1compare.load_v1_report`.
- Produces a notebook committed **with outputs**.

Notebook outline, one markdown cell then code for each section; the prose is up to the builder:
1. **Setup.** `ROOT = Path.cwd() if (Path.cwd() / "pyproject.toml").exists() else Path.cwd().parent`. All paths derive from `ROOT`.
2. **The question, and what v1 did.** Give v1's numbers from the spec.
3. **Data.** Load the newest snapshot. Plot the close from 2010 to the present (matplotlib). Note the data end date.
4. **Why v2 predicts returns.** Show v1's lagged-copy effect: on the test period, plot the price next to the price shifted by one day. Print the lag-1 autocorrelation of daily log returns, which is near 0.
5. **Leak-free features.** List the feature columns. Show the no-look-ahead check: `build_features(prices.iloc[:k])` equals `build_features(prices).iloc[:k]` on its common index, for one k. Print `True`.
6. **Walk-forward backtest.** Load the results. Show the recent and full tables. Draw a bar chart of MAE vs naive per model with a line at 1.0.
7. **Diebold–Mariano.** Explain in one paragraph and show the p-values with their direction.
8. **v1 → v2.** Show the comparison tables from `comparison.json`, or a note if it's absent.
9. **Live record.** Verify the hash chain and print the confirmation. Show the leaderboard and the cumulative ratio chart.
10. **Conclusions.** Keep within the honesty rules, quoting the numbers computed above rather than retyping them.

- [ ] **Step 1: Write failing tests** in `tests/test_notebook.py`. These are static checks only, with no execution:
  - `test_notebook_has_outputs_and_no_errors`: `nbformat.read` would need the group, so use `json.load` instead. Every code cell has `execution_count` set. No output has `output_type == "error"`.
  - `test_notebook_does_not_fetch`: the notebook source contains neither `fetch_prices` nor `yfinance`.
  - `test_notebook_finds_repo_root_from_either_cwd`: the first code cell contains `pyproject.toml` and `Path.cwd().parent`.
- [ ] **Step 2: Run `uv run pytest tests/test_notebook.py -W error -q`.** Expect a failure: no file.
- [ ] **Step 3: Add the dependency group** with `uv add --group notebook ipykernel matplotlib nbclient nbformat`, then run `uv lock --check`.
- [ ] **Step 4: Write the notebook and execute it in place.**
  - Execute it with nbclient's Python API: `NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}).execute()`, then `nbformat.write`, via `uv run --group notebook python -c …`. Execution must take under 60 s.
  - Run `uv run ruff check notebooks` and fix any findings.
  - Strip execution timing metadata if nbclient adds it.
  - Also execute once from the repo root as the working directory to confirm that root detection works. Discard that copy's outputs.
- [ ] **Step 5: Add the CI step.** In `ci.yml`, after the pytest step:

  ```yaml
  - run: uv run --frozen --group notebook jupyter execute notebooks/01_story.ipynb
  ```

  Confirm locally that the same command exits 0.
- [ ] **Step 6: Run the whole suite and ruff.** Expected: everything passes.
- [ ] **Step 7: Commit.**

  ```bash
  git add notebooks/01_story.ipynb tests/test_notebook.py pyproject.toml uv.lock .github/workflows/ci.yml
  git commit -m "notebook: the story from v1's claim to the live record"
  ```

---

### Task 5: README story, v1 → v2 section, measured reproducibility

**Files:**
- Modify: `README.md` (outside the `latest` and `backtest` markers), `tests/test_readme.py`.
- Create: `docs/going-live.md`, `reports/v1/comparison.json`, `reports/v1/comparison.md` (generated).

**Interfaces:**
- Consumes Task 2's `v1-compare` command and `V1_START`/`V1_END`, Task 3's site and Task 4's notebook path.

- [ ] **Step 1: Write a failing test.** `test_readme.py::test_repo_readme_structure` reads the repo's `README.md` and asserts:
  - each of the three marker pairs (`latest`, `backtest`, `v1`) appears exactly once, in that order;
  - the text contains `notebooks/01_story.ipynb`, `docs/going-live.md` and `Not financial advice`;
  - it no longer contains `## Going live`.

  Run it and see it fail.
- [ ] **Step 2: Measure reproducibility.**
  - Run `uv run goldpred backtest --snapshot data/snapshots/2026-12-17.csv --reports-dir /tmp/goldpred/repro --snapshots-dir /tmp/goldpred/snaps --readme /tmp/goldpred/README.md --v1-dir /tmp/goldpred/v1repro`.
  - Compare `/tmp/goldpred/repro/predictions.csv` with the committed `reports/backtest/predictions.csv`, which GitHub's Linux runner produced: report the max absolute `pred_price` difference per model and whether the `results.md` tables are identical.
  - Record the numbers in the task report.
- [ ] **Step 3: Generate the committed v1 report.**
  1. Add an empty `## v1 → v2` heading followed by the `V1_START`/`V1_END` marker pair to `README.md`, directly after the backtest markers.
  2. Run `uv run goldpred v1-compare` with default paths, which this step permits. It writes `reports/v1/` and fills those markers.
  3. Check that the section contains `1.7% worse`.
- [ ] **Step 4: Restructure the README.**
  - The title becomes `# Gold Price Predictor`, with CI and daily workflow badges (`https://github.com/CongNguyen46/gold-price-predictor/actions/workflows/<file>.yml/badge.svg`), the dashboard link and "Not financial advice."
  - `## In short`: 3–5 bullets, each backed by a number already on the page:
    - forecasts are logged before the outcome and hash-chained;
    - a walk-forward backtest from 2020 with DM tests;
    - no model significantly beats naive;
    - v1's 0.85% MAPE was 1.7% worse than naive on its own split.
  - Then `## Latest forecast` (markers unchanged) and `## Backtest` (markers unchanged).
  - `## v1 → v2`: the five problems from spec 1.1, one line each with how v2 fixes it, followed by the `V1_START`/`V1_END` markers.
  - `## How it works`: keep the existing bullets and replace the one-line "v1 → v2" note, which the section above now covers. Add a small mermaid flowchart: fetch → features → models → log → score → site/README, with backtest → champion feeding the headline.
  - `## Story notebook`: a link plus one sentence.
  - `## Run it locally` and `## Running the backtest`. Replace the reproducibility sentence with what Step 2 measured: same machine gives byte-identical results; macOS arm64 vs GitHub's Linux runner differ by at most `<measured>`; and which tables, if any, differed.
  - `## Tamper evidence`, unchanged.
  - Move `## Going live` verbatim into `docs/going-live.md`, under a one-line intro saying it is the one-time launch checklist. Link to it from the README.
- [ ] **Step 5: Run the whole suite and ruff, and check what changed.** Expected: everything passes. Run `git diff --stat main -- data/forecasts data/snapshots models reports/backtest`, which must be empty.
- [ ] **Step 6: Commit.**

  ```bash
  git add README.md docs/going-live.md reports/v1 tests/test_readme.py
  git commit -m "README: lead with the result, v1 → v2 numbers, measured reproducibility"
  ```

---

## After all tasks

- **Push and open the PR.** Merge with a **merge commit**.
- **Let the next daily run rebuild the dashboard.** It needs no manual action, because `daily` reads `reports/v1/`. Then check every section on the Pages site.
- **Check the first CI run:**
  - "Cache restored" for uv;
  - the notebook step passes;
  - `uv sync` time compared with before.
