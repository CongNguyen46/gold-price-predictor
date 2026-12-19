# v1 → v2 comparison

v1 (the 2025 assignment) reported MAE $25.70 and MAPE 0.85% for linear regression on the last 5 closes. Re-run on v1's own data and split (test 2024-08-01 to 2025-09-19, 287 days):

| Model | Days | MAE | RMSE | MAPE | MAE vs naive |
|---|---:|---:|---:|---:|---:|
| v1 linear regression (re-run) | 287 | 25.70 | 34.47 | 0.855% | 1.017 |
| naive (tomorrow = today) | 287 | 25.28 | 34.09 | 0.841% | 1.000 |

v1's model was 1.7% worse than simply repeating the previous close.

v1's LSTM reported MAE $45.6 (notebook) and $51.4 (report): 1.79× and 2.01× naive's MAE over its test window (2024-08-08 to 2025-09-19, 282 days). It was unseeded and is not re-run here.

The v2 rows appear after the next backtest run.
