# Milestone 3: LSTM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a small PyTorch LSTM, done without v1's leaks. It takes the last 30 days of the feature set and predicts the next-day return. It runs in the walk-forward backtest, joins the live daily log, and is retrained on Saturdays. LightGBM also becomes fully deterministic.

**Architecture:**
- **Sequence context.** A sequence model needs the rows before the one it predicts. The model interface therefore gains an optional `history` argument to `predict`: feature rows dated before X. The backtest and the live forecast pass it, and the other models ignore it.
- **The model.** `models/lstm.py` holds a one-layer LSTM. Its scaler is fit only on the training window, its seeds are fixed, and it uses early stopping on the most recent tenth of the training windows.
- **Shipping.** It is registered as `lstm` and added to `config.yaml`. Its trained files are committed with the other models, so the first daily run after merge can load it.

**Tech Stack:** Python 3.12, uv, PyTorch from the CPU-only index (`https://download.pytorch.org/whl/cpu`), scikit-learn `StandardScaler`, pandas, numpy, pytest, ruff.

**Spec:** docs/superpowers/specs/2026-12-17-gold-price-predictor-design.md, sections 5.4 (model 6, LSTM), 5.5 (preprocessing only on the training window, fixed seeds), 5.9 (scaler isolation test) and 6 (milestone 3 joins the live log from the day it ships). Previous plans live in docs/superpowers/plans/.

## Global Constraints

- **Branch and commits.**
  - Work on branch `milestone-3-lstm`, created from `main`.
  - Commit with the repo-local git identity. Do NOT add any `Co-Authored-By` trailer or Claude attribution to commits or PRs.
  - Never push.
- **Tests.**
  - Every commit keeps `uv run pytest -q -W error` and `uv run ruff check .` green.
  - Tests never touch the network.
  - LSTM tests use tiny settings (for example `window=10, hidden=8, max_epochs=3`) so the suite stays fast.
- **Committed data.**
  - Never run `goldpred` commands against the repo's default paths, except the single `uv run goldpred train` in Task 4.
  - `data/forecasts/` and the forecast-log format must not change.
  - `models/` changes only in Task 4.
- **PyTorch install.**
  - Use `torch` from the CPU-only index on every platform, configured in `pyproject.toml` with `[[tool.uv.index]] name = "pytorch-cpu"`, `url = "https://download.pytorch.org/whl/cpu"`, `explicit = true`, and `[tool.uv.sources] torch = [{ index = "pytorch-cpu" }]`.
  - Commit `uv.lock`.
  - `uv sync --frozen` must still work on the ubuntu runners, which run the same commands as the workflows.
- **LSTM defaults.** `LstmModel(window=30, hidden=32, max_epochs=50, patience=5, batch_size=64, lr=1e-3, val_fraction=0.1)`.
  - **Network:** `nn.LSTM(n_features, hidden, batch_first=True)`, then the last time step, then `nn.Linear(hidden, 1)`.
  - **Loss and optimiser:** MSE loss, Adam.
- **Leakage rules.**
  - `fit(train, seed)` fits the `StandardScaler` (features) and the target mean/std on `train` rows only.
  - The window ending at row i uses rows i−window+1 … i and is labelled `target[i]`.
  - Validation is the LAST `ceil(val_fraction × n_windows)` windows in time order. Training uses only the earlier windows, which may be shuffled with a seeded generator.
  - The weights from the best validation epoch are restored.
  - `predict(X, history)` builds each window from `history`'s last `window − 1` rows followed by the X rows up to and including that row. It never looks at an X row after the one it predicts.
- **Determinism.**
  - Set `torch.manual_seed(seed)`, use a `torch.Generator` seeded with `seed` for shuffling, call `torch.use_deterministic_algorithms(True)` and `torch.set_num_threads(1)` inside fit and predict, and use float32.
  - Two fits with the same data and seed give bit-identical predictions.
  - LightGBM gains `deterministic=True, force_row_wise=True, n_jobs=1`, and these appear in its `hyperparameters()`.
- **Files.**
  - `models/lstm/` holds `model.pt` (the state_dict), `scaler.joblib` (the scaler plus target mean/std) and `params.json` (constructor args plus n_features), as well as `meta.json` as for every model.
  - Load the weights with `torch.load(..., weights_only=True)`.
  - Total size is under 1 MB.
- **Warnings.**
  - Fix the cause of any warning PyTorch emits under `-W error`.
  - If a warning comes from inside torch itself and can't be avoided, add a narrowly scoped entry to `[tool.pytest.ini_options] filterwarnings` with a comment explaining why.

## Review Focus

1. **The forecast must see only past rows.** The LSTM's forecast for day t must use rows ≤ t only. That covers X rows after t in the backtest, and the target column anywhere. This is pinned by the causality and spy tests in Tasks 1 and 2.
2. **Scaler isolation, which v1 got wrong.** The scaler and target statistics come only from the training window, and changing rows outside it doesn't change them. Pinned in Task 2.
3. **The first daily run after merge.** `config.yaml` lists `lstm`, so `models/lstm/` must be committed, or `daily` fails to load it and the day's forecast is lost. Pinned by the Task 3 CLI test and the Task 4 commit.
4. **Not enough history.** If `predict` gets too few history rows, or `fit` gets too few rows to form windows, it raises a clear `ValueError` instead of padding silently or crashing with an index error. Pinned in Task 2.
5. **Backtest runtime.** About 84 LSTM refits must fit inside `backtest.yml`'s 60-minute limit on a GitHub runner. This is measured in Task 4, and if the local real-data backtest takes more than 25 minutes the task stops and reports BLOCKED with the timings instead of changing the cadence on its own.

---

### Task 1: Prediction context (`history`) for sequence models

**Files:**
- Modify: `src/goldpred/models/base.py`, every model in `src/goldpred/models/`, `src/goldpred/backtest.py`, `src/goldpred/forecast.py`
- Test: `tests/test_backtest.py`, `tests/test_forecast.py`, `tests/test_models.py`

**Interfaces:**
- Consumes: the existing `Model`, `walk_forward` and `make_forecast_rows`.
- Produces:
  - The `Model.predict` signature becomes `predict(self, X: pd.DataFrame, history: pd.DataFrame | None = None) -> np.ndarray`. `history` holds feature rows (no `target` column) dated strictly before `X.index[0]`, in time order.
  - The existing models accept `history` and ignore it.
  - `walk_forward` passes `history = features before the block start` with `target` dropped.
  - `make_forecast_rows` passes `history = features.iloc[:-1]` with `target` dropped, and predicts on the last row with `target` dropped.

- [ ] **Step 1: Write the failing tests.**
  - In `test_backtest.py`, `SpyModel.predict(X, history)` records `history.index.max()`, asserts it is `< X.index.min()`, and asserts `"target" not in history.columns`. The spy test also asserts that history is non-empty for every block and ends at the row right before the block start.
  - In `test_forecast.py`, a stub model records `history`. The test asserts that history equals `features.iloc[:-1]` without `target`, and that X is the last row without `target`.
  - In `test_models.py`, every registered model's `predict` accepts `history=None` and `history=<frame>` and returns the same values either way.
- [ ] **Step 2:** Run `uv run pytest tests/test_backtest.py tests/test_forecast.py tests/test_models.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement the changes.
- [ ] **Step 4:** Run the full suite and ruff. Expected: PASS, with existing predictions unchanged.
- [ ] **Step 5:** Commit: `git commit -m "models: pass prior feature rows to predict as history"`.

### Task 2: The LSTM model

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (`torch` from the CPU index)
- Create: `src/goldpred/models/lstm.py`
- Test: `tests/test_lstm.py`

**Interfaces:**
- Consumes: `Model` with `history` from Task 1, and `FEATURE_COLUMNS`.
- Produces: `class LstmModel(Model)` with:
  - `name = "lstm"` and `feature_columns = FEATURE_COLUMNS`;
  - an `__init__(...)` taking the defaults from Global Constraints as keyword arguments, each stored on the instance;
  - `fit`, `predict`, `save` and `load`;
  - `hyperparameters()` returning the constructor args plus `epochs_trained` and `best_val_loss` (a float).
  - Fitted attributes:
    - `scaler` (StandardScaler) and `target_mean`/`target_std` (floats);
    - `n_train_windows` and `n_val_windows` (ints);
    - `train_end`, the end date of the last training window, and `val_start`, the end date of the first validation window (Timestamps);
    - `epochs_trained` (int) and `best_val_loss` (float).
  - `fit` raises `ValueError` mentioning "window" when `len(train) < window + 10`.
  - `predict` raises `ValueError` mentioning "history" when `history` is None or has fewer than `window − 1` rows.

- [ ] **Step 1: Write the failing tests** in `tests/test_lstm.py`. Set `F = build_features(make_prices(300))`, `train = F.iloc[:200]`, `small = dict(window=10, hidden=8, max_epochs=3)`.

```python
def test_fit_predict_shapes_and_finite():
    m = LstmModel(**small).fit(train, seed=1)
    X = F.iloc[200:220].drop(columns="target"); hist = F.iloc[:200].drop(columns="target")
    p = m.predict(X, history=hist)
    assert p.shape == (20,) and np.isfinite(p).all()

def test_scaler_and_target_stats_come_from_train_only():
    m = LstmModel(**small).fit(train, seed=1)
    np.testing.assert_allclose(m.scaler.mean_, train[FEATURE_COLUMNS].mean().to_numpy())
    assert m.target_mean == pytest.approx(train["target"].mean())
    before = (m.scaler.mean_.copy(), m.scaler.scale_.copy(), m.target_mean, m.target_std)
    # predicting on wildly shifted rows must not refit or move the scaler (v1's leak)
    shifted = F.drop(columns="target") * 1000
    m.predict(shifted.iloc[200:220], history=shifted.iloc[:200])
    np.testing.assert_array_equal(m.scaler.mean_, before[0])
    np.testing.assert_array_equal(m.scaler.scale_, before[1])
    assert (m.target_mean, m.target_std) == before[2:]

def test_same_seed_is_bit_identical_and_other_seed_differs(): ...

def test_predictions_are_causal():
    # predicting X[:k] gives the same first k values as predicting X; changing X rows after k
    # changes nothing before k
    ...

def test_validation_is_the_latest_windows():
    # n_val_windows == ceil(0.1 * (n_train_windows + n_val_windows)) and train_end < val_start
    ...

def test_early_stopping_restores_best_and_bounds_epochs(): # epochs_trained <= max_epochs

def test_save_load_round_trip_is_identical(tmp_path): ...

def test_too_little_history_or_train_raises(): ...
```

- [ ] **Step 2:** Run `uv run pytest tests/test_lstm.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Add `torch` via the CPU index as described in Global Constraints (`uv add torch` after adding the index and source), then implement `lstm.py`.
- [ ] **Step 4:** Run `uv run pytest -q -W error && uv run ruff check .`. Expected: PASS. Record how long `tests/test_lstm.py` takes.
- [ ] **Step 5:** Commit: `git commit -m "models: LSTM on 30-day feature windows, scaler fit on training window only"`.

### Task 3: Register the LSTM, deterministic LightGBM, docs

**Files:**
- Modify: `src/goldpred/models/__init__.py`, `src/goldpred/models/lgbm.py`, `config.yaml`, `README.md`
- Test: `tests/test_models.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `LstmModel` from Task 2.
- Produces:
  - `REGISTRY["lstm"]`.
  - `config.yaml` sets `models: [naive, drift, v1_linear, ridge, lgbm, lstm]`.
  - LightGBM is built with `deterministic=True, force_row_wise=True, n_jobs=1`, and these appear in its `hyperparameters()`.
  - README:
    - "How it works" lists six models and describes the LSTM in one line: 30-day window, scaler fit on the training window only, fixed seeds, early stopping.
    - A short "v1 → v2" note says v1's LSTM leaked by scaling on the full series before the split, and that v2 fits scaling only inside each training window.
    - The note that LightGBM may differ across machines is replaced by "results reproduce exactly from the snapshot".

- [ ] **Step 1: Write the failing tests:**
  - `REGISTRY` has `lstm`;
  - LightGBM's `hyperparameters()` includes `deterministic: True`;
  - two LightGBM fits are bit-identical;
  - CLI: `train` then `daily` with a config whose models include `lstm` exits 0 and appends 6 rows, including `lstm`, and the chain verifies.
    - Keep it fast with `class TinyLstm(LstmModel)`, whose `__init__(**kw)` calls `super().__init__(**{**small, **kw})`, and `monkeypatch.setitem(REGISTRY, "lstm", TinyLstm)`.
    - `load` builds `cls(**params)` from `params.json`, so the subclass round-trips.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement the changes.
- [ ] **Step 4:** Run the full suite and ruff. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "register LSTM; deterministic LightGBM; README"`.

### Task 4: Measure the backtest, retrain and commit the models

**Files:**
- Modify: `models/` (all six models retrained), `README.md` only if timings need a note

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `models/lstm/` and refreshed `models/*/meta.json`, trained from a clean HEAD, so `git_sha` has no `-dirty`.
  - A timing report.

- [ ] **Step 1: Run the backtest on real data with all outputs in tmp.**
  - Use the committed snapshot so the run is comparable with milestone 2:

```
time uv run goldpred backtest --snapshot data/snapshots/2026-12-16.csv \
  --reports-dir /tmp/goldpred-m3/reports --snapshots-dir /tmp/goldpred-m3/snap \
  --readme /tmp/goldpred-m3/README.md --log /tmp/goldpred-m3/f.csv --scores /tmp/goldpred-m3/s.csv \
  --models-dir /tmp/goldpred-m3/models --site-dir /tmp/goldpred-m3/site --chart /tmp/goldpred-m3/c.svg
```

  - Expected: exit 0, and `results.md` has six model rows per table.
  - If the wall time is over 25 minutes, STOP and report BLOCKED with the timing. Do not change refit cadence or model size on your own.
  - Put both tables and the champion paragraph in the report, and note whether the lgbm/ridge/v1/drift numbers differ from milestone 2 (only lgbm's should, from the determinism flags).
- [ ] **Step 2: Check reproducibility.** Rerun the same command into `/tmp/goldpred-m3b/`. `predictions.csv` must be byte-identical between the two runs.
- [ ] **Step 3: Retrain the live models from a clean tree.**
  - `git status` must be clean.
  - Run `uv run goldpred train`, which writes the repo's `models/`.
  - Expected: six model directories, each `meta.json` has a `git_sha` without `-dirty`, and `models/lstm` is under 1 MB.
  - `git status` shows changes only under `models/`.
- [ ] **Step 4:** Run the full suite and ruff. Expected: PASS.
- [ ] **Step 5:** Commit: `git add models && git commit -m "retrain all models including the LSTM"`.

## After the plan (controller and user)

1. Push the branch and open the PR, then merge with a **merge commit** (not squash), so the `git_sha` in `models/*/meta.json` stays a real commit on `main`.
2. Run Actions > backtest > Run workflow. The LSTM joins the published backtest, and the champion may change.
3. The next daily run logs six forecasts per day. The LSTM's live track record starts that day.
