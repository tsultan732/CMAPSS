"""
Project-wide constants for the NASA C-MAPSS RUL modelling stage.

Single source of truth for column schemas and the **dataset-specific**
feature decisions that were established (with evidence) in the EDA notebook
``01_CMAPSS_Exploratory_Data_Analysis.ipynb``.

Design principle
----------------
Only facts that are *model-agnostic* live here. Concretely:

* ``CONSTANT_COLUMNS`` — columns with **zero variance** in a given dataset.
  A feature that never changes cannot correlate with any target, so it is
  useless for *every* model (linear, tree, neural net alike). These are safe
  to remove up-front and are therefore treated as the canonical "remove"
  list (see ``eda_removal_columns``).

* ``NEAR_CONSTANT_COLUMNS`` — columns that barely vary (one value dominates,
  near-zero correlation with RUL in the EDA). These are **NOT** placed in the
  removal list on purpose: near-constant does *not* mean useless for all
  models. A rare deviation can still be exploited by a non-linear model, and
  even for linear models the EDA explicitly recommended *"verify first"*.
  They are exposed separately so each model can decide via validation
  (train-with vs train-without) rather than being dropped globally.

Everything here is derived from the EDA conclusions (Sections 3.2, 4.3, 5.2,
6.x and Part III) — it is *not* recomputed, exactly as the workflow requires.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Column schema (utils/data.py re-exports COLUMN_NAMES from here)
# ----------------------------------------------------------------------
COLUMN_NAMES = (
    ["unit", "cycle", "op1", "op2", "op3"]
    + [f"sensor{i}" for i in range(1, 22)]
)

INDEX_COLS = ["unit", "cycle"]
OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"sensor{i}" for i in range(1, 22)]
TARGET_COL = "RUL"

# Columns that must never be treated as predictive features.
NON_FEATURE_COLS = ["unit", "cycle", TARGET_COL]

DATASETS = ["FD001", "FD002", "FD003", "FD004"]

# ----------------------------------------------------------------------
# Dataset design (from readme.txt / EDA Part I) — context, not a feature list
# ----------------------------------------------------------------------
DATASET_META = {
    "FD001": {"conditions": 1, "fault_modes": 1, "train_engines": 100,
              "note": "1 regime, 1 fault (HPC). Cleanest / easiest."},
    "FD002": {"conditions": 6, "fault_modes": 1, "train_engines": 260,
              "note": "6 regimes, 1 fault (HPC). Regime confounding."},
    "FD003": {"conditions": 1, "fault_modes": 2, "train_engines": 100,
              "note": "1 regime, 2 faults (HPC + Fan)."},
    "FD004": {"conditions": 6, "fault_modes": 2, "train_engines": 248,
              "note": "6 regimes, 2 faults. Hardest."},
}

# ----------------------------------------------------------------------
# EDA-derived feature decisions (see docstring for the reasoning).
# ----------------------------------------------------------------------

# Exactly-constant columns (zero variance) per dataset — model-agnostic dead
# weight. Source: EDA Sections 3.2 (FD001), 4.3 (FD002), 5.2 (FD003), 6.x.
CONSTANT_SENSORS = {
    "FD001": ["sensor1", "sensor5", "sensor10", "sensor16", "sensor18", "sensor19"],
    "FD002": [],
    "FD003": ["sensor1", "sensor5", "sensor16", "sensor18", "sensor19"],
    "FD004": [],
}

# Operating settings that are constant per dataset (op3 == 100.0 in the
# single-regime datasets). In multi-regime data all three settings vary and
# are *essential* regime encoders, so nothing is listed there.
CONSTANT_OPS = {
    "FD001": ["op3"],
    "FD002": [],
    "FD003": ["op3"],
    "FD004": [],
}

# Full canonical removal list = constant sensors + constant op settings.
# This is what "remove only the columns recommended by the EDA" refers to.
CONSTANT_COLUMNS = {
    ds: CONSTANT_SENSORS[ds] + CONSTANT_OPS[ds] for ds in DATASETS
}

# Near-constant columns (barely vary; EDA verdict "verify before removing").
# Deliberately kept OUT of the removal list so each model validates them.
NEAR_CONSTANT_COLUMNS = {
    "FD001": ["sensor6"],
    "FD002": [],
    "FD003": ["sensor6", "sensor10"],
    "FD004": [],
}

# Columns the EDA flagged for validation ("Investigate further"): the
# near-constant sensors plus the noise-only operating settings in the
# single-regime datasets. Decided by ``investigate_flagged_features``
# (0.2% val-RMSE parsimony: drop if within tol, else keep).
INVESTIGATE_COLUMNS = {
    "FD001": ["sensor6", "op1", "op2"],
    "FD002": [],
    "FD003": ["sensor6", "sensor10", "op1", "op2"],
    "FD004": [],
}

# Multi-regime datasets: no global removal is defensible (variance is
# regime-driven). Flag so the notebook can branch its strategy explicitly.
MULTI_REGIME = {"FD001": False, "FD002": True, "FD003": False, "FD004": True}

# ----------------------------------------------------------------------
# Target handling (EDA Part III, Section 7)
# ----------------------------------------------------------------------
# Piecewise-linear RUL cap. Strongly recommended by the EDA for all datasets
# as a tunable hyper-parameter; 125 is the community standard on C-MAPSS.
RUL_CLIP_DEFAULT = 125

# ----------------------------------------------------------------------
# Reproducibility / experiment defaults
# ----------------------------------------------------------------------
RANDOM_SEED = 42
VALIDATION_FRACTION = 0.2  # fraction of *engines* held out for validation


def get_eda_removal_columns(dataset: str) -> list:
    """
    Return the model-agnostic columns to drop for ``dataset`` (constant only).

    Near-constant columns are intentionally excluded — retrieve them via
    ``NEAR_CONSTANT_COLUMNS`` and decide per model through validation.
    """
    if dataset not in CONSTANT_COLUMNS:
        raise KeyError(f"Unknown dataset '{dataset}'. Choose from {DATASETS}.")
    return list(CONSTANT_COLUMNS[dataset])


def get_feature_columns(dataset: str, drop_constant: bool = True) -> list:
    """
    Candidate feature columns for ``dataset`` (op settings + sensors),
    optionally excluding the EDA constant columns.
    """
    feats = [c for c in (OP_COLS + SENSOR_COLS)]
    if drop_constant:
        remove = set(get_eda_removal_columns(dataset))
        feats = [c for c in feats if c not in remove]
    return feats
