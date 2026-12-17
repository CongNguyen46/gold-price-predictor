# Backtest results

Walk-forward backtest, refit every 21 trading days; predictions from 2020-01-02 to 2026-12-15.

**Last 2 years (2024-12-17 to 2026-12-15): the champion is chosen on this period.**

| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive | DM p-value vs naive (direction) |
|---|---:|---:|---:|---:|---:|---:|---:|
| drift | 502 | 46.27 | 68.10 | 1.15% | 54.4% | 0.999 | 0.240 (better) |
| naive | 502 | 46.34 | 68.10 | 1.15% | — | — | — |
| lgbm | 502 | 46.40 | 68.27 | 1.15% | 53.4% | 1.001 | 0.930 (worse) |
| ridge | 502 | 46.71 | 67.92 | 1.16% | 50.2% | 1.008 | 0.388 (worse) |
| v1_linear | 502 | 46.78 | 68.89 | 1.16% | 53.6% | 1.009 | 0.186 (worse) |

No eligible model beats the naive "tomorrow = today" forecast over the last 2 years of the backtest (naive and drift are baselines and can't be champion). The closest is **lgbm** at 1.001× naive's MAE. It leads the dashboard anyway, but its forecasts should be read as no better than naive. The drift baseline (the average past daily return) does edge out naive over the same 2 years: 0.999× its MAE (DM p = 0.240, better).

**Full test period (2020-01-02 to 2026-12-15).**

| Model | Days | MAE | RMSE | MAPE | Direction hit rate | MAE vs naive | DM p-value vs naive (direction) |
|---|---:|---:|---:|---:|---:|---:|---:|
| drift | 1751 | 23.57 | 40.21 | 0.86% | 54.3% | 0.998 | 0.023 (better) |
| naive | 1751 | 23.61 | 40.21 | 0.86% | — | — | — |
| v1_linear | 1751 | 23.75 | 40.61 | 0.87% | 50.1% | 1.006 | 0.124 (worse) |
| ridge | 1751 | 23.89 | 40.19 | 0.87% | 50.7% | 1.012 | 0.051 (worse) |
| lgbm | 1751 | 24.04 | 40.48 | 0.88% | 52.7% | 1.019 | 0.047 (worse) |
