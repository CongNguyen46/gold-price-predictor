# v1 → v2 comparison

v1 (the 2025 assignment) reported MAE $25.70 and MAPE 0.85% for linear regression on the last 5 closes. Re-run on v1's own data and split (test 2024-08-01 to 2025-09-19, 287 days):

| Model | Days | MAE | RMSE | MAPE | MAE vs naive |
|---|---:|---:|---:|---:|---:|
| v1 linear regression (re-run) | 287 | 25.70 | 34.47 | 0.855% | 1.017 |
| naive (tomorrow = today) | 287 | 25.28 | 34.09 | 0.841% | 1.000 |

v1's model was 1.7% worse than simply repeating the previous close.

v1's LSTM reported MAE $45.6 (notebook) and $51.4 (report): 1.79× and 2.01× naive's MAE over its test window (2024-08-08 to 2025-09-19, 282 days). It was unseeded and is not re-run here.

v2 models on the same days, from the walk-forward backtest:

| Model | Days | MAE | RMSE | MAPE | MAE vs naive |
|---|---:|---:|---:|---:|---:|
| lstm | 287 | 25.67 | 35.09 | 0.846% | 0.990 |
| lgbm | 287 | 25.80 | 35.48 | 0.853% | 0.996 |
| drift | 287 | 25.81 | 35.09 | 0.850% | 0.996 |
| v1_linear | 287 | 25.83 | 35.06 | 0.852% | 0.997 |
| naive | 287 | 25.91 | 35.18 | 0.854% | 1.000 |
| ridge | 287 | 26.11 | 35.64 | 0.862% | 1.008 |

Yahoo has since revised its GC=F history (2024-08-01 close: $2,435.00 in v1's download, $2,469.80 today), so v2's dollar errors are on different prices; compare the "MAE vs naive" column, which each row computes against naive on the same data.
