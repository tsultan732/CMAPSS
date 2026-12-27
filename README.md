# NASA C-MAPSS — Remaining Useful Life

Predict remaining useful life (RUL) on NASA’s C-MAPSS turbofan run-to-failure data (FD001–FD004). Each subset is treated as its own project: lock preprocessing on a validation split of engines, then tune and test.


## Datasets

Place the C-MAPSS text files in `Data/`:

```
Data/train_FD00x.txt
Data/test_FD00x.txt
Data/RUL_FD00x.txt
```

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 (sea level) | HPC |
| FD002 | 260 | 259 | 6 | HPC |
| FD003 | 100 | 100 | 1 (sea level) | HPC + fan |
| FD004 | 248 | 249 | 6 | HPC + fan |

RUL is clipped at 125 for modelling. Official test uses the last cycle of each test engine (last window for LSTM and Transformer).

## Notebooks

Run in this order:

| # | Notebook | Model |
|---|---|---|
| 1 | `01_CMAPSS_Exploratory_Data_Analysis.ipynb` | EDA only |
| 2 | `02_CMAPSS_Linear_Models.ipynb` | Linear (OLS / Ridge / Lasso / Elastic Net) |
| 3 | `03_CMAPSS_Random_Forest.ipynb` | Random Forest |
| 4 | `04_CMAPSS_XGBoost.ipynb` | XGBoost |
| 5 | `05_CMAPSS_MLP.ipynb` | MLP (PyTorch) |
| 6 | `06_CMAPSS_LSTM.ipynb` | LSTM (PyTorch) |
| 7 | `07_CMAPSS_Transformer.ipynb` | Transformer (PyTorch) |
| 8 | `08_CMAPSS_Official_Test_Comparison.ipynb` | Load saved models and compare them (RMSE + NASA) |

Shared code is in `utils/`. Model-specific helpers stay in `mlp_utils.py`, `lstm_utils.py`, `transformer_utils.py`, `linear_models_utils.py`, `random_forest_utils.py`, and `xgboost_utils.py`.

## Setup

Python 3.10+ recommended. From the `CMAPSS` folder:

```bash
pip install -r requirements.txt
```

**GPU (MLP, LSTM, Transformer).** A GPU is recommended for training. Install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org) if needed (Colab: Runtime → Change runtime type → GPU).

**Paths.** Run notebooks from the `CMAPSS` folder so `Data/` and `utils/` resolve. On Colab, the folder is expected at `/content/drive/MyDrive/CMAPSS`.

**Saved models.** Notebook 08 loads models from `artifacts/models/` without retraining. Saved `.joblib` and `.pkl` files can be sensitive to library versions, so retrain if loading fails.

## Results

Official test set. Full details are in [`RESULTS.md`](RESULTS.md).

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

## Citation

A. Saxena, K. Goebel, D. Simon, and N. Eklund, “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” *PHM08*, Denver, CO, Oct 2008.
