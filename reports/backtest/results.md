# Backtest results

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
