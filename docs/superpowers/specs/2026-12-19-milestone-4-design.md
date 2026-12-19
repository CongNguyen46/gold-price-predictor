# Milestone 4: polished dashboard, story notebook, v1 → v2 comparison — Design

Date: 2026-12-19
Status: approved 2026-12-19 (the user chose option A for the v1 → v2 comparison and the design below)
Parent spec: `2026-12-17-gold-price-predictor-design.md` (section 5.7 dashboard, 5.8 layout, section 6 milestone 4)

## Intent

Milestone 4 turns the working system into something a recruiter understands in under a minute. It adds three things:

- a dashboard laid out as in spec 5.7;
- a narrative notebook;
- a README that tells the v1 → v2 story with numbers.

It also fixes the live-pipeline issues found after milestone 3.

## Approaches for the v1 → v2 comparison

- **A — chosen:** re-run v1 on v1's own data and its own 80/20 split, then add naive and the v2 models scored on the same test days. The comparison is measured, not just described.
- **B — rejected:** describe the v1 → v2 changes in prose only. It's cheaper, but v1's headline number (MAPE 0.85%) would never be tested.

## Findings this design rests on (measured 2026-12-19)

**v1's data.** v1's dataset is `~/Downloads/Ass_2_14479051_submission/.../dataset/gold_price.csv`:
- a yfinance download with a 3-row header, 1,439 rows from 2020-01-02 to 2025-09-19;
- SHA-256 `3296665e007275ff2faf46a6cdfbe5c9df04601d4146b14a543362db4d2de2e4`.

**v1's linear regression, re-run.** The setup is v1's: `LinearRegression` on lag_1..lag_5 of close, rows with NaN dropped, and the first `int(0.8·n)` rows used for training. The re-run reproduces v1's reported numbers exactly:

| Model | Test days | MAE | RMSE | MAPE |
|---|---:|---:|---:|---:|
| v1 linear regression | 287 | 25.7029 | 34.4678 | 0.8552% |
| naive, same split | 287 | 25.2787 | 34.0856 | 0.8410% |

The test period runs from 2024-08-01 to 2025-09-19. v1's model was 1.7% worse than naive.

**v1's LSTM.** It used a 30-day window and an 80/20 split of the windows, and was never seeded. It reported MAE $45.6 in the notebook and $51.4 in the report. Its test targets run from 2024-08-08 to 2025-09-19 (282 days), and naive's MAE over those days is 25.5291. That puts the LSTM at 1.79× and 2.01× naive. It is not re-run, because it needs TensorFlow and was unseeded.

**Yahoo has revised GC=F history.**
- 2020 closes match v1's download exactly.
- By the v1 test period they differ by tens of dollars a day. On 2024-08-01, v1 has $2,435.00 and today's data has $2,480.80.
- So v2's dollar errors on those days are on different prices. The comparison's main column is each model's **MAE vs naive on the same data**, and the page says why.

**v2 on v1's test days.** These come from the committed walk-forward predictions, rounded:

| Model | MAE vs naive |
|---|---:|
| lstm | 0.990 |
| lgbm | 0.996 |
| drift | 0.996 |
| v1_linear | 0.997 |
| ridge | 1.008 |

None of these is tested for significance here. The full-period DM tests already live in the backtest report.

## Decided design

1. **The comparison module.**
   - The v1 CSV is committed unchanged as `data/v1/gold_price.csv`.
   - A module re-runs v1's linear regression and naive on it.
   - It adds v1's reported LSTM numbers, which are not re-run, against naive on the LSTM's test window.
   - It adds v2's walk-forward predictions on v1's test days.
   - It writes `reports/v1/comparison.json` and `comparison.md`, plus a README section between markers.
   - The backtest command refreshes it, because the v2 rows depend on the backtest. A `v1-compare` command regenerates it alone.
2. **The dashboard follows spec 5.7.** It has:
   - a forecast card with the last close;
   - the price chart;
   - the live track record, with a cumulative "MAE vs naive" chart and the leaderboard;
   - the backtest, with its tables and an actual-vs-predicted chart where you pick the model (last 2 years);
   - a v1 → v2 section;
   - "How it works";
   - a footer with the disclaimer, a repo link and a notebook link.

   Plotly loads once from the CDN.
3. **The story notebook.** `notebooks/01_story.ipynb` reads only committed files and uses the package's functions. It has no network access and does no training. It's committed with its outputs, uses matplotlib so it renders on GitHub, and CI executes it. Its dependencies go in a `notebook` dependency group, not the runtime dependencies.
4. **The README.** It leads with a short "in short" summary for recruiters and gets the v1 → v2 section. The reproducibility wording is changed to say what was actually measured. The historical "Going live" checklist moves to `docs/going-live.md`.
5. **Live-pipeline fixes.**
   - If the champion has no logged forecast yet, the headline falls back to the configured model instead of showing "No forecast yet."
   - The live leaderboard is ordered by MAE vs naive (computed on common dates). Models with fewer than 20 scored days are listed after those with 20 or more.
   - Every workflow sets `enable-cache: true, prune-cache: false` on setup-uv, so the torch wheel is restored from the cache.
   - An automated walk-forward test runs a tiny LSTM.

## Non-goals

- Re-running v1's LSTM.
- Interactive controls beyond Plotly's own: a dropdown and the legend.
- 5–10 day horizons; that's phase 2.
- The cosmetic M3 deferred minors: the per-block history copy, the `ceil` edge, `_x_val` retention, global torch state, and the LightGBM flags.

## Left to the builder

- CSS and chart styling.
- Exact notebook prose within the honesty rules.
- README wording within the honesty rules, apart from the fixed sentences in the plan.
