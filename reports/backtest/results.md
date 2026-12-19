# Backtest results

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
