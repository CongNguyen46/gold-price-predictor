# Milestone 2: Walk-Forward Backtest and Champion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test every model honestly over 2020–present with a walk-forward backtest, compare each one against naive with a Diebold–Mariano test, pick a champion that leads the dashboard and README, and retrain the live models every Saturday.

**Architecture:**
- A new `backtest.py` refits each model on an expanding window every 21 trading days and predicts the days until the next refit.
- A new `metrics.py` turns those predictions into MAE/RMSE/MAPE, direction hit rate, the MAE ratio against naive, and a Diebold–Mariano test against naive.
- A new `report.py` writes the results (JSON, Markdown, per-day predictions) and picks the champion.
- The `backtest` CLI command runs it from a committed data snapshot.
- `daily` and `build-site` read the results to choose the headline model and to show the backtest table.
- Two new workflows: `backtest.yml` (manual) and `retrain.yml` (Saturdays).

Backtest charts (actual vs predicted, per model) wait for the milestone 4 dashboard. This milestone publishes tables, and `predictions.csv` keeps the per-day data those charts will need.

**Tech Stack:** Python 3.12, uv, pandas, numpy, scipy (t distribution for the Diebold–Mariano p-value), scikit-learn, lightgbm, typer, jinja2, pytest, ruff, GitHub Actions.

**Spec:** docs/superpowers/specs/2026-12-17-gold-price-predictor-design.md (sections 5.1 snapshot, 5.5 evaluation, 5.6 retrain/backtest workflows, 5.9 tests, 6 build order). Milestone 1 plan: docs/superpowers/plans/2026-12-17-milestone-1-live-forecasts.md.

## Global Constraints

- **Branch and commits:**
  - Work on branch `milestone-2-backtest`, created from `main`.
  - Commit with the repo-local git identity, which is already configured. Do NOT add any `Co-Authored-By` trailer or Claude attribution to commits or PRs.
  - Never push. Pushing and opening the PR are the controller's job.
- **Checks:** every commit keeps `uv run pytest -q -W error` and `uv run ruff check .` green. No network in tests: fetching is always faked.
- **Do not touch the live data:**
  - Never run `goldpred daily`, `forecast`, `score`, `train` or `backtest` against the repo's default paths. Use tmp paths for every option.
  - The committed forecast log `data/forecasts/forecasts.csv` and `models/` must not change on this branch.
  - The forecast-log format and `forecast_log.py` must not change.
- **Backtest config:**
  - `test_start: "2020-01-01"`, `refit_every: 21` (trading days), `recent_years: 2`, `min_train_rows: 252`.
  - These go in `config.yaml` under `backtest:`. Every field has this default when absent.
- **Walk-forward rules:**
  - Expanding window.
  - A block starting at date d trains only on feature rows dated strictly before d that have a non-NaN `target`.
  - A fresh model instance per block, `fit(train, cfg.seed)`.
  - All preprocessing happens inside the model's own `fit`. Ridge already scales inside its pipeline.
- **Metrics:**
  - Computed on the price scale.
  - `pred_price = last_close * exp(pred_return)`; `actual_price = last_close * exp(actual_return)`.
  - `mape` in percent.
  - `hit_rate` = share of rows where `sign(pred_return) == sign(actual_return)`. Rows with `pred_return == 0` are excluded, so naive's hit rate is NaN.
- **Diebold–Mariano:**
  - Loss is absolute price error. Differential `d = |e_model| - |e_naive|`, computed on dates both models have. h = 1, T = len(d).
  - `DM = mean(d) / sqrt(gamma0 / T)`, where `gamma0 = mean((d - mean(d))**2)`.
  - Harvey–Leybourne–Newbold correction: `DM* = DM * sqrt((T - 1) / T)`.
  - Two-sided p-value from Student t with `T - 1` degrees of freedom.
  - Returns `(nan, nan)` when T < 2 or gamma0 == 0.
  - Negative DM* means the model has lower error than naive.
- **Champion:**
  - Eligible models are those in `cfg.models` except `naive` and `drift`.
  - The champion is the eligible model with the lowest `mae_ratio_vs_naive` over the last `recent_years` years of the backtest (dates > `data_end - recent_years years`). Ties go to the alphabetically first name; NaN ratios are not eligible.
  - `beats_naive = ratio < 1`. `significant = dm_pvalue < 0.05 and dm_stat < 0`.
  - If no model beats naive, the champion is still the best model, and the README and dashboard must say plainly that it does not beat the naive forecast.
- **Headline model:**
  - The champion from `reports/backtest/results.json`, if that file exists and the champion is in `cfg.models`. Otherwise `cfg.headline_model`.
  - A malformed results file never fails `daily`. It prints a warning and falls back.
- **Snapshot:**
  - `data/snapshots/<data_end>.csv` holds the exact `fetch_prices` frame (index `Date`, columns `open high low close volume` plus the exog keys).
  - It must round-trip exactly: reloading gives a frame equal to the original, with float values bit-identical.
  - Results record the snapshot path.
- **Outputs:** `reports/backtest/results.json`, `reports/backtest/results.md` and `reports/backtest/predictions.csv`. NaN becomes JSON `null`. JSON is written with `indent=2, sort_keys=True`. Predictions use `float_format="%.8f"`.
- **README markers:**
  - New pair `<!-- goldpred:backtest:start -->` / `<!-- goldpred:backtest:end -->`, rewritten only by `goldpred backtest`.
  - The existing `goldpred:latest` pair stays owned by `daily`.
- **Workflows:**
  - `retrain.yml`: cron `0 6 * * 6` plus `workflow_dispatch`.
  - `backtest.yml`: `workflow_dispatch` only, `timeout-minutes: 60`.
  - `daily.yml`, `retrain.yml` and `backtest.yml` all share `concurrency: {group: writes, cancel-in-progress: false}`. Each has per-job `permissions: contents: write` only, and pulls with rebase before pushing as `github-actions[bot]`.
- **Copy:** keep "Not financial advice." Write plain, honest wording, with no claim that a model "beats" naive unless `beats_naive`, and no "significantly" unless `significant`.

## Review Focus

1. **Leakage at refit boundaries.** A model fit for a block must never see a row dated on or after the block's first prediction date. A reasonable person expects backtest numbers that could have been achieved live. Pinned by a spy-model test in Task 2.
2. **Nothing beats naive.** This is a likely real outcome for daily gold. The champion is still named, `beats_naive` is false, and both README and dashboard say so in words. Pinned in Tasks 3 and 5.
3. **Reproducing from the snapshot.** Running `backtest --snapshot <file>` twice gives byte-identical `results.json` and `predictions.csv` (apart from `git_sha`). Pinned in Task 4.
4. **Missing, stale or malformed results file during `daily`.** The forecast still runs and the headline falls back to `cfg.headline_model`. Pinned in Task 5.
5. **Too little history or an empty test period**, e.g. `test_start` after the data ends or fewer than `min_train_rows` training rows. Fails with a clear `ValueError`, not an index error or a silent empty report. Pinned in Task 2.

---

### Task 1: Metrics and the Diebold–Mariano test

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (`uv add scipy`)
- Create: `src/goldpred/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `PRED_COLUMNS = ["date", "model", "refit_date", "last_close", "pred_return", "actual_return", "pred_price", "actual_price"]`.
  - `METRIC_COLUMNS = ["model", "n", "mae", "rmse", "mape", "hit_rate", "mae_ratio_vs_naive", "dm_stat", "dm_pvalue"]`.
  - `diebold_mariano(loss_model: np.ndarray, loss_naive: np.ndarray) -> tuple[float, float]` returns `(stat, pvalue)`.
  - `metrics_table(preds: pd.DataFrame) -> pd.DataFrame`:
    - takes `PRED_COLUMNS` rows and returns `METRIC_COLUMNS`, one row per model, sorted by `mae` then `model`;
    - ratio and DM are computed on dates shared with `naive`, and are NaN for naive itself or if naive is absent.

- [ ] **Step 1: Write the failing tests** in `tests/test_metrics.py`:

```python
def test_dm_matches_hand_computation():
    lm = np.array([1.0, 2.0, 3.0, 4.0]); ln = np.array([2.0, 2.0, 2.0, 2.0])
    # d = [-1, 0, 1, 2], mean 0.5, gamma0 = 1.25, T = 4
    dm = 0.5 / np.sqrt(1.25 / 4)
    stat, p = diebold_mariano(lm, ln)
    assert stat == pytest.approx(dm * np.sqrt(3 / 4))
    assert p == pytest.approx(2 * (1 - scipy.stats.t.cdf(abs(dm * np.sqrt(3 / 4)), df=3)))

def test_dm_degenerate_cases_are_nan():
    assert all(np.isnan(diebold_mariano(np.ones(5), np.ones(5))))      # zero variance
    assert all(np.isnan(diebold_mariano(np.array([1.0]), np.array([2.0]))))  # T < 2

def test_metrics_table_hand_values():
    # two dates, last_close 100; naive predicts 0; "m" predicts +1% both days;
    # actual returns +2% then -1%.
    # Expect m: n=2, mae = mean(|100e^.01-100e^.02|, |100e^.01-100e^-.01|),
    # mape = mean(abs_err/actual)*100, hit_rate = 0.5, mae_ratio = m_mae/naive_mae.
    # naive: hit_rate NaN, ratio NaN, dm NaN.

def test_metrics_table_ratio_uses_only_dates_naive_has():
    # model has an extra date naive lacks; the ratio must ignore it, n counts all rows.

def test_metrics_table_sorted_by_mae_then_name():
    ...
```

Fill in the hand-computed numbers with `pytest.approx`.

- [ ] **Step 2:** Run `uv run pytest tests/test_metrics.py -q`. Expected: FAIL (module not found).
- [ ] **Step 3:** Run `uv add scipy`. Implement `metrics.py` following the Global Constraints formulas, using `scipy.stats.t.sf` for the p-value.
- [ ] **Step 4:** Run `uv run pytest -q -W error && uv run ruff check .`. Expected: PASS.
- [ ] **Step 5:** Commit: `git add pyproject.toml uv.lock src/goldpred/metrics.py tests/test_metrics.py && git commit -m "metrics: price-scale errors, hit rate, Diebold-Mariano vs naive"`.

### Task 2: Walk-forward backtest and its config

**Files:**
- Modify: `src/goldpred/config.py`, `config.yaml`
- Create: `src/goldpred/backtest.py`
- Test: `tests/test_backtest.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `build_features` output (`FEATURE_COLUMNS + V1_COLUMNS + ["target"]`, where `close_lag_0` is the close on that row), `REGISTRY`, and `PRED_COLUMNS` from Task 1.
- Produces:
  - In `config.py`:
    - `@dataclass(frozen=True) class BacktestConfig` with fields `test_start: str = "2020-01-01"`, `refit_every: int = 21`, `recent_years: int = 2` and `min_train_rows: int = 252`.
    - `Config` gains a last field `backtest: BacktestConfig = field(default_factory=BacktestConfig)`, so existing `Config(...)` calls keep working.
    - `load_config` reads an optional `backtest:` mapping.
  - In `backtest.py`: `walk_forward(features: pd.DataFrame, cfg: Config, registry: Mapping[str, type[Model]] = REGISTRY) -> pd.DataFrame`.
    - Covers the models in `cfg.models`.
    - Returns `PRED_COLUMNS`, one row per (test date, model), sorted by `date` then `model`.
    - `date` and `refit_date` are ISO strings.
    - Test dates are feature rows on or after `test_start` with a non-NaN target.
    - They're split into consecutive blocks of `refit_every`, and each block's `refit_date` is its first date.

- [ ] **Step 1: Write the failing tests:**

```python
CFG = Config(..., models=["naive", "drift", "ridge"],
             backtest=BacktestConfig(test_start="2022-09-01", refit_every=21, min_train_rows=100))
# features = build_features(make_prices(300))

def test_config_backtest_defaults_and_yaml(tmp_path):
    # no backtest key -> BacktestConfig() defaults; a partial mapping overrides only given keys

def test_blocks_and_rows():
    p = walk_forward(features, CFG)
    test_dates = features[(features.index >= "2022-09-01") & features["target"].notna()].index
    assert list(p["date"].unique()) == [d.date().isoformat() for d in test_dates]
    assert p.groupby("model").size().to_dict() == {m: len(test_dates) for m in CFG.models}
    refits = sorted(p["refit_date"].unique())
    assert refits == [d.date().isoformat() for d in test_dates[::21]]

def test_no_training_row_on_or_after_block_start():
    # SpyModel registered under "spy": fit() records train.index.max() and len(train);
    # predict() records X.index.min(). For every fit, max train date < min predicted date,
    # and every train row has a non-NaN target. Also: train sizes strictly increase (expanding).

def test_prices_and_returns_are_consistent():
    # actual_return == features.loc[date, "target"]; last_close == close_lag_0;
    # pred_price == last_close * exp(pred_return); naive pred_return == 0

def test_future_rows_do_not_change_earlier_predictions():
    # backtest on features vs features with every row after the 3rd refit_date altered (target, close
    # columns scaled): predictions for dates before the 3rd refit_date are identical.

def test_too_little_history_raises():
    # min_train_rows=10_000 -> ValueError mentioning "min_train_rows"

def test_empty_test_period_raises():
    # test_start="2030-01-01" -> ValueError mentioning "test_start"

def test_deterministic():
    pd.testing.assert_frame_equal(walk_forward(features, CFG), walk_forward(features, CFG))
```

- [ ] **Step 2:** Run `uv run pytest tests/test_backtest.py tests/test_config.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement the config changes, add the `backtest:` block with the defaults to `config.yaml`, and implement `walk_forward`.
- [ ] **Step 4:** Run the full suite and ruff. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "backtest: expanding-window walk-forward with 21-day refits"`.

### Task 3: Results, champion, report files

**Files:**
- Create: `src/goldpred/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `metrics_table`, `PRED_COLUMNS`, `METRIC_COLUMNS` and `Config`.
- Produces:
  - `pick_champion(table: pd.DataFrame, eligible: list[str]) -> dict | None`:
    - `table` uses `METRIC_COLUMNS`;
    - returns `{"model", "mae_ratio_vs_naive", "dm_stat", "dm_pvalue", "beats_naive", "significant"}`, or None if no eligible model has a finite ratio.
  - `build_results(preds, cfg, data_end: str, snapshot: str, git_sha: str) -> dict`. Keys:
    - `data_end`, `snapshot`, `git_sha`, `seed`;
    - `test_start`, `refit_every`, `recent_years`;
    - `models` (cfg.models);
    - `periods`, holding `full` and `recent` entries. Each is `{"start": iso, "end": iso, "rows": [records of METRIC_COLUMNS]}`. `recent` covers dates > `data_end - DateOffset(years=recent_years)`;
    - `champion` (`pick_champion(recent table, eligible)`).
  - `write_report(results: dict, preds: pd.DataFrame, out_dir: Path) -> None`:
    - writes `results.json` (NaN becomes null, `indent=2, sort_keys=True`, trailing newline);
    - writes `results.md`, which is `render_backtest_section(results)` under a `# Backtest results` title;
    - writes `predictions.csv` (`float_format="%.8f"`, no index).
  - `render_backtest_section(results: dict) -> str`, the Markdown used by both the README and `results.md`:
    - a title line `Walk-forward backtest, <test_start> to <data_end>, refit every <refit_every> trading days.`;
    - a full-period table: `| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive | DM p-value vs naive |`, where missing values are "—";
    - a champion paragraph, using one of the three templates below.
  - `load_results(path: Path) -> dict | None`. Returns None if the file is missing. Raises `ValueError` if the file is not valid JSON or has no `champion` key.
  - `headline_model(cfg: Config, results: dict | None) -> str`.

**Champion paragraph templates.** They are exact apart from the number formatting: ratios use `.2f`, p-values use `.3f`, and `pct` is `abs(1 - ratio) * 100` formatted with `.1f`.
- beats and significant: `Champion: **{m}**. Over the last {y} years of the backtest its MAE is {ratio}× the naive forecast's ({pct}% lower), and a Diebold–Mariano test says the difference is significant (p = {p}).`
- beats, not significant: `Champion: **{m}**. Over the last {y} years of the backtest its MAE is {ratio}× the naive forecast's ({pct}% lower), but a Diebold–Mariano test can't tell that apart from luck (p = {p}).`
- doesn't beat: `No model beats the naive "tomorrow = today" forecast over the last {y} years of the backtest. The closest is **{m}** at {ratio}× naive's MAE. It leads the dashboard anyway, but its forecasts should be read as no better than naive.`
- No champion: `No champion: no eligible model could be compared with naive.`

- [ ] **Step 1: Write the failing tests:**
  - `pick_champion`:
    - picks the lowest ratio among eligible models, even when naive or drift has a lower ratio;
    - breaks ties alphabetically;
    - skips NaN ratios;
    - returns None when nothing is eligible;
    - sets `beats_naive` and `significant` correctly at the boundaries (ratio exactly 1.0 means False; p = 0.04 with stat > 0 means not significant).
  - `build_results` on synthetic preds (two models plus naive over 3 years of dates, `recent_years=2`): the recent period starts after `data_end - 2 years`, the full period covers everything, and the champion comes from the recent table.
  - `render_backtest_section` produces each of the four champion texts word for word, and shows "—" for a missing value.
  - `write_report`: `results.json` reloads with `json.loads` (no NaN tokens, null in their place), and writing twice gives identical bytes.
  - `load_results`: a missing file gives None, and bad JSON gives `ValueError`.
  - `headline_model`: the champion wins when it's in `cfg.models`. It falls back to `cfg.headline_model` when results are None, the champion is None, or the champion isn't in `cfg.models`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement `report.py`.
- [ ] **Step 4:** Run the full suite and ruff. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "report: backtest results, champion selection, Markdown summary"`.

### Task 4: Snapshot and the `backtest` command

**Files:**
- Modify: `src/goldpred/data.py`, `src/goldpred/readme.py`, `src/goldpred/cli.py`, `README.md`, `.gitattributes`
- Test: `tests/test_data.py`, `tests/test_readme.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `walk_forward`, `build_results`, `write_report`, `render_backtest_section` and `current_git_sha`.
- Produces:
  - `save_snapshot(prices: pd.DataFrame, path: Path) -> None` and `load_snapshot(path: Path) -> pd.DataFrame`. CSV with an index column `Date`, written with `float_format="%.17g"` so the round-trip is exact; reloading gives float64 columns.
  - `readme.py`:
    - `update_readme(path, section, start=MARK_START, end=MARK_END) -> bool`, with keyword marker arguments defaulting to the existing pair;
    - new constants `BT_START = "<!-- goldpred:backtest:start -->"` and `BT_END = "<!-- goldpred:backtest:end -->"`.
  - CLI options, added to every command (the project convention is that all commands accept all options):
    - `--reports-dir`, default `reports/backtest`;
    - `--snapshots-dir`, default `data/snapshots`;
    - `--snapshot`, an optional path with default None.
  - `goldpred backtest` does this:
    1. With `--snapshot`, load it. Otherwise `fetch_prices` → `validate_prices(prices, None)` → `save_snapshot` to `<snapshots-dir>/<last price date>.csv`.
    2. `build_features`.
    3. `walk_forward`.
    4. `build_results`, with `data_end` = the last price date and `snapshot` = the snapshot path as given or written (POSIX).
    5. `write_report(<reports-dir>)`.
    6. `update_readme(readme, render_backtest_section(results), BT_START, BT_END)`.
    7. Print the champion line.
    8. Expected errors exit 1, the same as the other commands.
  - `README.md` gets a `## Backtest` section, placed after the `Latest forecast` section, holding the `BT_START`/`BT_END` markers with the text `Filled in by the backtest workflow.`.
  - `.gitattributes` gains `reports/**/*.csv text eol=lf`.

- [ ] **Step 1: Write the failing tests:**
  - snapshot round-trip on `make_prices(300)`: `pd.testing.assert_frame_equal(load_snapshot(p), prices, check_freq=False)`, with exact float equality;
  - `update_readme` with the backtest markers leaves the `latest` section untouched, and the reverse also holds;
  - CLI `backtest` on the fake downloader from `tests/test_cli.py` with every path in tmp and a config with `backtest: {test_start: "2022-09-01", min_train_rows: 100}`:
    - exit 0;
    - snapshot file `<snapshots-dir>/<last date>.csv` exists;
    - `results.json` has a champion;
    - the README backtest section is filled in.
  - Then `backtest --snapshot <that file>` with the downloader patched to raise: exit 0, no network used, and `results.json` and `predictions.csv` byte-identical to the first run except for `git_sha`. Monkeypatch `current_git_sha` to a constant.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement the changes.
- [ ] **Step 4:** Run the full suite and ruff. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "backtest command: data snapshot, report files, README section"`.

### Task 5: Champion leads the dashboard and README; backtest table on the dashboard

**Files:**
- Modify: `src/goldpred/cli.py`, `src/goldpred/site.py`, `src/goldpred/templates/dashboard.html.j2`
- Test: `tests/test_cli.py`, `tests/test_site.py`

**Interfaces:**
- Consumes: `load_results`, `headline_model` and `render_backtest_section` from Task 3, plus `--reports-dir` from Task 4.
- Produces:
  - `daily` and `build-site` load `<reports-dir>/results.json`:
    - a `ValueError` is caught, prints `warning: ignoring <path>: <reason>` and is treated as None;
    - they then pass `dataclasses.replace(cfg, headline_model=headline_model(cfg, results))` to `build_site` and to the README update.
  - `build_site(..., backtest: dict | None = None)`. When `backtest` is set, the page gains a "Backtest" section after the live track record. It shows the same full-period table as `render_backtest_section`, built from the same metric rows, plus the champion paragraph. The paragraph is HTML-escaped by autoescape; turn `**x**` into `<strong>`.
  - With no results the section is omitted entirely.

- [ ] **Step 1: Write the failing tests:**
  - site with a results dict whose champion is `lgbm` and `beats_naive` false:
    - the page contains the "No model beats the naive" sentence and a table row for each model;
    - the page has no `**` characters;
  - site without results: no "Backtest" heading;
  - CLI `daily` with a `results.json` naming champion `lgbm`: the headline and README section name `lgbm`. With the champion missing from `cfg.models`, they name `cfg.headline_model`;
  - CLI `daily` with a malformed `results.json` (`"{"`): exit 0, a forecast is appended, and the output contains `warning: ignoring`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement the changes.
- [ ] **Step 4:** Run the full suite and ruff. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "champion leads the dashboard and README; backtest table on the dashboard"`.

### Task 6: Workflows, docs, local smoke run

**Files:**
- Create: `.github/workflows/retrain.yml`, `.github/workflows/backtest.yml`
- Modify: `.github/workflows/daily.yml`, `README.md`

**Interfaces:**
- Consumes: the `train` and `backtest` commands.
- Produces:
  - `retrain.yml`:
    - cron `0 6 * * 6` plus `workflow_dispatch`; concurrency group `writes`; job permissions `contents: write`;
    - steps: checkout@v5, setup-uv@v7 (python 3.12), `uv sync --frozen`, `uv run goldpred train`;
    - if `git status --porcelain models` is non-empty, commit `models` as `github-actions[bot]` with the message `retrain: models through <trained_through>`. Read the date with `jq -r .trained_through models/ridge/meta.json`. Then `git pull --rebase`, then push.
  - `backtest.yml`:
    - `workflow_dispatch` only; `timeout-minutes: 60`; same concurrency and permissions;
    - steps: `uv run goldpred backtest`. Then `snap=$(jq -r .snapshot reports/backtest/results.json)`, and `git rm -q` every file under `data/snapshots/` other than `$snap` and `.gitkeep`;
    - commit `data/snapshots reports/backtest README.md` with the message `backtest: data through <data_end>`, then pull with rebase and push.
  - `daily.yml`: the concurrency group changes from `daily` to `writes`. Nothing else changes.
  - `README.md`:
    - "How it works" gains bullets for the backtest (walk-forward, refit every 21 trading days, Diebold–Mariano vs naive, champion rule) and the Saturday retrain;
    - "Run it locally" shows `uv run goldpred backtest --reports-dir /tmp/goldpred/reports --snapshots-dir /tmp/goldpred/snapshots --readme /tmp/goldpred/README.md`;
    - a short "Running the backtest" note says to use Actions > backtest > Run workflow, explains that the results and snapshot are committed, and that the dashboard picks up the champion on the next daily run.
  - `data/snapshots/.gitkeep` and `reports/backtest/.gitkeep` exist.

- [ ] **Step 1:** Write the workflows and README changes.
- [ ] **Step 2:** Validate: `uvx --from check-jsonschema check-jsonschema --builtin-schema vendor.github-workflows .github/workflows/*.yml`. Expected: `ok -- validation done`.
- [ ] **Step 3: Local smoke run on real data, all outputs in tmp:**

```
uv run goldpred backtest --snapshots-dir /tmp/goldpred-m2/snap --reports-dir /tmp/goldpred-m2/reports \
  --readme /tmp/goldpred-m2/README.md --log /tmp/goldpred-m2/f.csv --scores /tmp/goldpred-m2/s.csv \
  --models-dir /tmp/goldpred-m2/models --site-dir /tmp/goldpred-m2/site --chart /tmp/goldpred-m2/c.svg
```

Expected:
- exit 0, finishing in under 10 minutes;
- `results.md` has 5 rows per period and a champion paragraph;
- `git status` shows no change to `data/forecasts`, `models` or `README.md`.

Put the full-period table and champion paragraph in the report.

- [ ] **Step 4:** Run the full suite and ruff. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "workflows: Saturday retrain and manual backtest; shared write lock"`.

## After the plan (controller and user)

1. Push the branch and open the PR. Merge it after CI passes.
2. On GitHub, go to Actions > backtest > Run workflow. This commits the first real snapshot, results and README backtest section.
3. The next daily run moves the headline to the champion and adds the backtest table to the dashboard.
4. The first Saturday retrain refreshes `models/`.
