# Official test comparison

All numbers come from [`08_CMAPSS_Official_Test_Comparison.ipynb`](08_CMAPSS_Official_Test_Comparison.ipynb), which loads the saved models and scores them on the official C-MAPSS test set. Best value in each column is in bold.

**Test RMSE**

| Model | FD001 | FD002 | FD003 | FD004 | Average |
|---|---:|---:|---:|---:|---:|
| Linear (OLS) | 19.05 | 19.76 | 20.26 | 20.78 | 19.96 |
| Random Forest | 16.43 | 17.68 | 19.85 | 19.50 | 18.36 |
| XGBoost | 16.58 | 17.51 | 20.14 | 19.44 | 18.42 |
| MLP | 17.21 | 17.25 | 19.78 | 19.56 | 18.45 |
| LSTM | 14.09 | **13.03** | **11.61** | **13.13** | **12.96** |
| Transformer | **13.51** | 14.27 | 14.10 | 13.14 | 13.76 |

**Test NASA score**

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| Linear (OLS) | 1510.14 | 2857.64 | 1515.61 | 3255.23 |
| Random Forest | 718.57 | 4180.49 | 1830.78 | 3419.69 |
| XGBoost | 842.25 | 3174.67 | 1910.26 | 3488.13 |
| MLP | 934.58 | 2570.20 | 1503.25 | 3971.59 |
| LSTM | 360.47 | **740.06** | **253.22** | **812.71** |
| Transformer | **307.79** | 911.87 | 429.47 | 817.76 |

## Key findings

- **LSTM is the strongest model overall**, with about 35% lower average RMSE than the linear baseline. It is best on FD002, FD003 and FD004.
- **Transformer is best on FD001.** On FD004 it is effectively tied with LSTM.
- **Sequence models beat the single-cycle models on every subset**, likely because they see a window of past cycles.
- **Random Forest, XGBoost and MLP perform about the same** on average RMSE.

## Notes on the comparison

- RUL labels are clipped at 125. Lower is better for both metrics. The NASA score penalises late predictions more heavily.
- LSTM and Transformer are tested on each engine's last window; the other models on its last cycle.
- Linear (OLS) was trained on all training engines, while the other models used the training split, so its comparison is not strictly like-for-like.

## Saved variant per dataset

| Model | Dataset | Variant | Test RMSE | Test NASA |
|---|---|---|---:|---:|
| Linear (OLS) | FD001 | OLS with interactions, 33 features | 19.05 | 1510.14 |
| Linear (OLS) | FD002 | OLS with interactions, 57 features | 19.76 | 2857.64 |
| Linear (OLS) | FD003 | OLS with interactions, 56 features | 20.26 | 1515.61 |
| Linear (OLS) | FD004 | OLS with interactions, 82 features | 20.78 | 3255.23 |
| Random Forest | FD001 | Selected config | 16.43 | 718.57 |
| Random Forest | FD002 | Selected config | 17.68 | 4180.49 |
| Random Forest | FD003 | Selected config | 19.85 | 1830.78 |
| Random Forest | FD004 | Selected config | 19.50 | 3419.69 |
| XGBoost | FD001 | Rank-1 config | 16.58 | 842.25 |
| XGBoost | FD002 | Rank-1 config | 17.51 | 3174.67 |
| XGBoost | FD003 | Rank-1 config | 20.14 | 1910.26 |
| XGBoost | FD004 | Rank-1 config | 19.44 | 3488.13 |
| MLP | FD001 | SGD | 17.21 | 934.58 |
| MLP | FD002 | AdamW | 17.25 | 2570.20 |
| MLP | FD003 | AdamW | 19.78 | 1503.25 |
| MLP | FD004 | Adam | 19.56 | 3971.59 |
| LSTM | FD001 | Adam | 14.09 | 360.47 |
| LSTM | FD002 | SGD | 13.03 | 740.06 |
| LSTM | FD003 | AdamW | 11.61 | 253.22 |
| LSTM | FD004 | Adam | 13.13 | 812.71 |
| Transformer | FD001 | AdamW | 13.51 | 307.79 |
| Transformer | FD002 | AdamW | 14.27 | 911.87 |
| Transformer | FD003 | AdamW | 14.10 | 429.47 |
| Transformer | FD004 | AdamW | 13.14 | 817.76 |
