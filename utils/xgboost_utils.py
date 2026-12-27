"""
Reusable helpers for XGBoost RUL experiments on C-MAPSS.

Model-specific only. Shared prep lives elsewhere:
* ``utils.preprocessing`` — RUL / clip / ``get_scaler`` / ``RegimeStandardizer``
* ``utils.dataset`` — engine-grouped train/val split
* ``utils.evaluation`` — metrics + ``ExperimentTracker`` + shared
  parsimony / scaling helpers
* ``utils.constants`` — EDA column decisions

Do **not** import from ``linear_models_utils`` or ``random_forest_utils``.
"""

from __future__ import annotations

import time
import random
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
import xgboost as _xgboost

from utils import evaluation as ev
from utils.constants import RANDOM_SEED
from utils.preprocessing import get_scaler

# Explicit baseline settings — not tuned. Remaining hyperparameters stay at
# the XGBoost sklearn/C++ defaults (``n_estimators=None`` → 100 rounds, etc.).
BASELINE_EXPLICIT_XGB = {
    "booster": "gbtree",
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
}

# Diagnostic-only candidate thresholds for later min_delta choice.
# Never passed into XGBRegressor / fit (no early stopping in this checkpoint).
CANDIDATE_MIN_DELTAS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50)

# First HP experiment: commonly used learning_rate range. Only this value
# changes between runs. Other constructor args stay at the HP-tuning set.
LEARNING_RATE_GRID = (0.01, 0.03, 0.05, 0.1, 0.2, 0.3)
# Commonly used first gamma (min_split_loss) range. Default is 0.
GAMMA_GRID = (0, 0.1, 0.5, 1, 5)
# Commonly used first max_depth range. XGBoost default is 6.
MAX_DEPTH_GRID = (3, 4, 5, 6, 8, 10)
# Commonly used first min_child_weight range. XGBoost default is 1.
MIN_CHILD_WEIGHT_GRID = (1, 3, 5, 7, 10)
# Commonly used first subsample (row sampling) range. XGBoost default is 1.0.
SUBSAMPLE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# Commonly used first colsample_bytree range. XGBoost default is 1.0.
COLSAMPLE_BYTREE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# Commonly used first reg_lambda (L2) range. XGBoost default is 1.0.
REG_LAMBDA_GRID = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
# Commonly used first reg_alpha (L1) range. XGBoost default is 0.
REG_ALPHA_GRID = (0, 0.1, 0.5, 1.0, 5.0, 10.0)
EARLY_STOPPING_KWARGS = {"rounds": 50, "min_delta": 0.05, "save_best": True}
N_ESTIMATORS_HP = 1000


def xgb_lib_version() -> str:
    """Installed ``xgboost`` package version."""
    return str(_xgboost.__version__)


def describe_baseline_params(random_state=42, n_jobs=-1) -> dict:
    """
    Full sklearn-API param dict for the baseline constructor.

    Explicit: ``booster``, ``objective``, ``eval_metric``, plus ``random_state``
    / ``n_jobs`` for reproducibility and the RF parallel-fit convention.
    Everything else is whatever ``XGBRegressor`` currently defaults to.
    """
    return XGBRegressor(
        **BASELINE_EXPLICIT_XGB, random_state=random_state, n_jobs=n_jobs
    ).get_params()


def make_xy(df, feature_cols, target="RUL"):
    """Return (X DataFrame, y ndarray) for the given feature columns."""
    return ev.make_xy(df, feature_cols, target=target)


def build_pipeline(method=None, random_state=42, n_jobs=-1, **xgb_kwargs):
    """
    Optional shared scaler -> ``XGBRegressor``.

    ``method`` is forwarded to ``get_scaler`` (``None`` / ``"none"`` = no scaling).

    Explicit constructor args: ``booster="gbtree"``,
    ``objective="reg:squarederror"``, ``eval_metric="rmse"``, plus
    ``random_state`` / ``n_jobs`` for reproducibility / parallel fit.
    All other hyperparameters stay at the sklearn ``XGBRegressor`` defaults
    unless the caller passes them in ``**xgb_kwargs``.

    In XGBoost 3.x the sklearn default ``n_estimators=None`` trains **100**
    boosting rounds (``Booster.num_boosted_rounds()``). We do not override it.
    """
    params = {
        **BASELINE_EXPLICIT_XGB,
        "random_state": random_state,
        "n_jobs": n_jobs,
        **xgb_kwargs,
    }
    model = XGBRegressor(**params)

    steps = []
    scaler = get_scaler(method)
    if scaler is not None:
        steps.append(("scaler", scaler))
    steps.append(("xgb", model))
    return Pipeline(steps)


def _xgb_estimator(pipe):
    """Unwrap ``XGBRegressor`` from a Pipeline (or return the estimator)."""
    if hasattr(pipe, "named_steps") and "xgb" in pipe.named_steps:
        return pipe.named_steps["xgb"]
    return pipe


def _fit_with_eval_set(pipe, X_tr, y_tr, X_va, y_va):
    """
    Fit pipeline steps so ``eval_set`` lives in the same feature space.

    Scaler (if any) is fit on train only, then train *and* val are transformed
    before ``XGBRegressor.fit``. No early stopping, no callbacks: ``eval_set``
    is used only to record per-round metrics.
    """
    scaler = None
    if hasattr(pipe, "named_steps"):
        scaler = pipe.named_steps.get("scaler")
    xgb = _xgb_estimator(pipe)

    if scaler is not None:
        X_tr_f = scaler.fit_transform(X_tr)
        X_va_f = scaler.transform(X_va)
    else:
        X_tr_f, X_va_f = X_tr, X_va

    xgb.fit(
        X_tr_f,
        y_tr,
        eval_set=[(X_tr_f, y_tr), (X_va_f, y_va)],
        verbose=False,
    )
    return pipe


def fit_eval(
    train_df,
    val_df,
    feature_cols,
    target="RUL",
    method=None,
    random_state=42,
    n_jobs=-1,
    record_rounds=False,
    **xgb_kwargs,
):
    """
    Fit XGBoost (optional scaler) on ``feature_cols`` and score train + validation.

    Parameters
    ----------
    record_rounds : bool
        If True, pass ``eval_set`` (train + val) so per-boosting-round RMSE is
        stored on the estimator. Does **not** enable early stopping.

    Returns
    -------
    pipe : fitted Pipeline
    metrics : dict
    train_time_s : float
    """
    X_tr, y_tr = make_xy(train_df, feature_cols, target)
    X_va, y_va = make_xy(val_df, feature_cols, target)
    pipe = build_pipeline(
        method=method, random_state=random_state, n_jobs=n_jobs, **xgb_kwargs
    )
    t0 = time.perf_counter()
    if record_rounds:
        _fit_with_eval_set(pipe, X_tr, y_tr, X_va, y_va)
    else:
        pipe.fit(X_tr, y_tr)
    train_time = time.perf_counter() - t0
    metrics = ev.evaluate_split(
        pipe, X_tr, y_tr, X_va, y_va, n_features=len(feature_cols)
    )
    return pipe, metrics, train_time


def get_eval_history(pipe) -> pd.DataFrame:
    """
    Per-boosting-round train/val RMSE from a fit with ``record_rounds=True``.

    ``boosting_round`` is 1-based (first tree = 1). ``iteration_0based`` matches
    XGBoost's usual 0-based indexing.
    """
    est = _xgb_estimator(pipe)
    res = getattr(est, "evals_result_", None)
    if not res:
        raise ValueError(
            "No evals_result_. Fit with record_rounds=True so eval_set is passed."
        )

    keys = list(res.keys())
    train_key = keys[0]
    val_key = keys[1] if len(keys) > 1 else keys[0]
    metric_keys = list(res[val_key].keys())
    metric = "rmse" if "rmse" in metric_keys else metric_keys[0]
    if metric.lower() != "rmse":
        raise ValueError(
            f"Expected RMSE in evals_result_, found {metric_keys!r}."
        )

    val_m = res[val_key][metric]
    train_m = res[train_key][metric]
    n = len(val_m)
    return pd.DataFrame({
        "boosting_round": np.arange(1, n + 1),
        "iteration_0based": np.arange(n),
        "train_RMSE": np.asarray(train_m, dtype=float),
        "val_RMSE": np.asarray(val_m, dtype=float),
    })


def best_round_from_history(history: pd.DataFrame) -> dict:
    """Round (1-based) at which validation RMSE was lowest, plus end-of-run values."""
    if history is None or len(history) == 0:
        raise ValueError("empty boosting history")
    idx = int(history["val_RMSE"].idxmin())
    row = history.loc[idx]
    return {
        "best_boosting_round": int(row["boosting_round"]),
        "best_iteration_0based": int(row["iteration_0based"]),
        "best_val_RMSE": float(row["val_RMSE"]),
        "best_train_RMSE": float(row["train_RMSE"]),
        "n_rounds": int(len(history)),
        "final_val_RMSE": float(history["val_RMSE"].iloc[-1]),
        "final_train_RMSE": float(history["train_RMSE"].iloc[-1]),
    }


def boosting_curve_stats(history: pd.DataFrame, patience: int = 50) -> dict:
    """
    Descriptive stats for later ``min_delta`` / patience choices.

    This does **not** stop training. ``patience`` is only used to describe
    how the observed curve would look under a 50-round window.
    """
    info = best_round_from_history(history)
    val = history["val_RMSE"].to_numpy(dtype=float)
    deltas = np.diff(val)
    best_i = int(history["val_RMSE"].to_numpy().argmin())
    after = val[best_i:]
    rounds_after_best = int(len(history) - (best_i + 1))
    # Non-negative round-to-round RMSE improvements (0 if RMSE did not fall)
    improvements = np.maximum(0.0, -deltas)

    info.update({
        "val_RMSE_rise_after_best": float(val[-1] - val[best_i]),
        "rounds_after_best": rounds_after_best,
        "median_abs_delta": float(np.median(np.abs(deltas))) if len(deltas) else np.nan,
        "median_improvement": float(np.median(improvements)) if len(improvements) else np.nan,
        "p90_improvement": float(np.quantile(improvements, 0.90)) if len(improvements) else np.nan,
        "p10_improvement": float(np.quantile(improvements, 0.10)) if len(improvements) else np.nan,
        "n_improving_rounds": int((deltas < 0).sum()),
        "patience_window": int(patience),
        "patience_exceeds_tail": bool(rounds_after_best < patience),
    })
    if len(after) > 1:
        tail_imp = np.maximum(0.0, -np.diff(after))
        info["median_improvement_after_best"] = float(np.median(tail_imp))
    else:
        info["median_improvement_after_best"] = np.nan
    return info


def plot_boosting_curve(history, name="", best_round=None, ax=None, figsize=(8, 4)):
    """Train vs validation RMSE across boosting rounds."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax.plot(history["boosting_round"], history["train_RMSE"],
            color="#2f855a", label="train RMSE")
    ax.plot(history["boosting_round"], history["val_RMSE"],
            color="#2b6cb0", label="val RMSE")
    if best_round is None:
        best_round = int(history.loc[history["val_RMSE"].idxmin(), "boosting_round"])
    ax.axvline(best_round, color="#c53030", ls="--", lw=1.2,
               label=f"best val @ round {best_round}")
    ax.set_xlabel("boosting round")
    ax.set_ylabel("RMSE")
    ax.set_title(f"{name}: XGBoost RMSE by boosting round" if name else
                 "XGBoost RMSE by boosting round")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def current_best_frame(history: pd.DataFrame) -> pd.DataFrame:
    """
    Per-round validation RMSE against the **current best so far**, not the
    previous round.

    ``improvement_vs_best`` = ``best_before − val_RMSE``.
    Positive means this round beats the running best (a new record).
    Round 1 establishes the first best (no prior reference).
    """
    if history is None or len(history) == 0:
        raise ValueError("empty boosting history")
    df = history.copy().reset_index(drop=True)
    val = df["val_RMSE"].to_numpy(dtype=float)
    n = len(val)
    best_before = np.full(n, np.nan, dtype=float)
    if n > 1:
        best_before[1:] = np.minimum.accumulate(val)[:-1]
    improvement = best_before - val
    current_best = np.minimum.accumulate(val)
    is_new_best = np.zeros(n, dtype=bool)
    is_new_best[0] = True
    if n > 1:
        is_new_best[1:] = val[1:] < best_before[1:]

    rounds_since = np.zeros(n, dtype=int)
    last_new = 0
    for i in range(n):
        if is_new_best[i]:
            last_new = i
        rounds_since[i] = i - last_new

    df["best_before"] = best_before
    df["current_best"] = current_best
    df["improvement_vs_best"] = improvement
    df["is_new_best"] = is_new_best
    df["rounds_since_last_new_best"] = rounds_since
    return df


def min_delta_scan(
    history: pd.DataFrame,
    min_deltas=CANDIDATE_MIN_DELTAS,
) -> pd.DataFrame:
    """
    Diagnostic scan of candidate ``min_delta`` values.

    A round is a *meaningful improvement* if it beats the **current
    meaningful best** by at least ``min_delta``. Sub-threshold numeric
    dips do **not** move that reference. Round 1 only establishes the
    first meaningful best.

    Does **not** stop training.
    """
    rows = []
    n = int(len(history))
    for d in min_deltas:
        events = meaningful_improvement_events(history, min_delta=d)
        if len(events):
            last = events.iloc[-1]
            last_round = int(last["boosting_round"])
            last_val = float(last["val_RMSE"])
            last_imp = float(last["improvement_vs_best"])
            n_meaningful = int(len(events))
        else:
            last_round = int(history["boosting_round"].iloc[0])
            last_val = float(history["val_RMSE"].iloc[0])
            last_imp = np.nan
            n_meaningful = 0
        rows.append({
            "min_delta": float(d),
            "n_meaningful_improvements": n_meaningful,
            "last_meaningful_round": last_round,
            "val_RMSE_at_last_meaningful": last_val,
            "improvement_at_last_meaningful": last_imp,
            "n_nonmeaningful_after": int(n - last_round),
        })
    return pd.DataFrame(rows)


def meaningful_best_frame(
    history: pd.DataFrame,
    min_delta: float = 0.05,
) -> pd.DataFrame:
    """
    Per-round walk against the **current meaningful best**, not the previous
    round and not the unrestricted numeric running min.

    ``improvement = meaningful_best_before − val_RMSE``.
    The meaningful best updates **only** when ``improvement >= min_delta``.
    A numeric dip smaller than ``min_delta`` does not move the reference.
    Round 1 establishes the first meaningful best (not an improvement).
    """
    if history is None or len(history) == 0:
        raise ValueError("empty boosting history")
    df = history.copy().reset_index(drop=True)
    val = df["val_RMSE"].to_numpy(dtype=float)
    n = len(val)
    min_delta = float(min_delta)

    best_before = np.full(n, np.nan, dtype=float)
    meaningful_best = np.empty(n, dtype=float)
    improvement = np.full(n, np.nan, dtype=float)
    is_meaningful = np.zeros(n, dtype=bool)
    rounds_since = np.zeros(n, dtype=int)

    running_best = float(val[0])
    meaningful_best[0] = running_best
    since = 0
    for i in range(1, n):
        best_before[i] = running_best
        improvement[i] = running_best - float(val[i])
        if improvement[i] >= min_delta:
            is_meaningful[i] = True
            running_best = float(val[i])
            since = 0
        else:
            since += 1
        meaningful_best[i] = running_best
        rounds_since[i] = since

    df["meaningful_best_before"] = best_before
    df["meaningful_best"] = meaningful_best
    df["improvement_vs_meaningful_best"] = improvement
    df["is_meaningful"] = is_meaningful
    df["rounds_since_last_meaningful_best"] = rounds_since
    return df


def meaningful_improvement_events(
    history: pd.DataFrame,
    min_delta: float = 0.05,
) -> pd.DataFrame:
    """
    Every round that beats the **current meaningful best** by ``min_delta``.

    Round 1 only establishes the first meaningful best and is not listed.
    ``gap_from_prev`` is the wait since the previous meaningful event, or
    since round 1 for the first event.

    Diagnostic only — does not stop training.
    """
    empty_cols = [
        "boosting_round", "val_RMSE", "best_before", "current_best",
        "improvement_vs_best", "gap_from_prev",
        "rounds_since_last_meaningful_best",
    ]
    if history is None or len(history) < 2:
        return pd.DataFrame(columns=empty_cols)

    frame = meaningful_best_frame(history, min_delta=min_delta)
    hit = frame.loc[frame["is_meaningful"]].copy()
    if len(hit) == 0:
        return pd.DataFrame(columns=empty_cols)

    hit = hit.reset_index(drop=True)
    rounds = hit["boosting_round"].to_numpy(dtype=int)
    prev = np.concatenate([[1], rounds[:-1]])
    out = pd.DataFrame({
        "boosting_round": rounds,
        "val_RMSE": hit["val_RMSE"].to_numpy(dtype=float),
        "best_before": hit["meaningful_best_before"].to_numpy(dtype=float),
        "current_best": hit["meaningful_best"].to_numpy(dtype=float),
        "improvement_vs_best": hit["improvement_vs_meaningful_best"].to_numpy(
            dtype=float
        ),
        "gap_from_prev": rounds - prev,
        "rounds_since_last_meaningful_best": hit[
            "rounds_since_last_meaningful_best"
        ].to_numpy(dtype=int),
    })
    return out


def improvement_gap_stats(
    history: pd.DataFrame,
    min_delta: float = 0.05,
) -> dict:
    """
    Gap distribution between consecutive meaningful improvements.

    Used to judge whether a patience of 50 rounds would cut off a later
    meaningful gain. Does **not** apply early stopping.
    """
    events = meaningful_improvement_events(history, min_delta=min_delta)
    n_rounds = int(len(history))
    if len(events) == 0:
        last_round = 1
        gaps = np.array([], dtype=float)
        last_since = int(
            meaningful_best_frame(history, min_delta=min_delta)[
                "rounds_since_last_meaningful_best"
            ].iloc[-1]
        )
    else:
        last_round = int(events["boosting_round"].iloc[-1])
        gaps = events["gap_from_prev"].to_numpy(dtype=float)
        last_since = int(n_rounds - last_round)

    def _q(p):
        return float(np.quantile(gaps, p)) if len(gaps) else np.nan

    return {
        "min_delta": float(min_delta),
        "n_rounds": n_rounds,
        "n_meaningful": int(len(events)),
        "last_meaningful_round": last_round,
        "n_nonmeaningful_after": last_since,
        "max_gap": float(np.max(gaps)) if len(gaps) else np.nan,
        "median_gap": float(np.median(gaps)) if len(gaps) else np.nan,
        "p75_gap": _q(0.75),
        "p90_gap": _q(0.90),
        "p95_gap": _q(0.95),
        "any_gap_gt_50": bool(len(gaps) and np.max(gaps) > 50),
        "patience_50_would_stop": bool(last_since >= 50),
    }


def patience_gap_scan(
    history: pd.DataFrame,
    min_deltas=CANDIDATE_MIN_DELTAS,
) -> pd.DataFrame:
    """Gap stats for every candidate ``min_delta``. Diagnostic only."""
    return pd.DataFrame([
        improvement_gap_stats(history, min_delta=d) for d in min_deltas
    ])


def plot_meaningful_improvements(
    history,
    min_delta: float = 0.05,
    name="",
    figsize=(12, 4.2),
):
    """Val RMSE curve with meaningful-best step line and event markers."""
    import matplotlib.pyplot as plt

    frame = meaningful_best_frame(history, min_delta=min_delta)
    events = meaningful_improvement_events(history, min_delta=min_delta)
    best_round = int(frame.loc[frame["val_RMSE"].idxmin(), "boosting_round"])
    n = int(frame["boosting_round"].max())
    last_evt = int(events["boosting_round"].iloc[-1]) if len(events) else 1
    late_from = max(1, min(last_evt - 20, n // 2))

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    prefix = f"{name}: " if name else ""
    for ax, start, title in (
        (axes[0], 1, f"{prefix}val RMSE (n={n}), min_delta={min_delta:g}"),
        (axes[1], late_from, f"{prefix}later rounds (from {late_from})"),
    ):
        sub = frame.loc[frame["boosting_round"] >= start]
        ax.plot(sub["boosting_round"], sub["val_RMSE"],
                color="#2b6cb0", lw=1.4, label="val RMSE")
        ax.plot(sub["boosting_round"], sub["meaningful_best"],
                color="#c53030", ls="--", lw=1.2, label="meaningful best")
        evts = events.loc[events["boosting_round"] >= start]
        if len(evts):
            ax.scatter(
                evts["boosting_round"], evts["val_RMSE"],
                color="#2f855a", s=28, zorder=3,
                label=f"meaningful (≥{min_delta:g})",
            )
        if start <= best_round:
            ax.axvline(best_round, color="#c05621", ls=":", lw=1.1,
                       label=f"numeric best @ {best_round}")
        ax.set_xlabel("boosting round")
        ax.set_ylabel("val RMSE")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, axes


def _improvement_stats(improvements: np.ndarray) -> dict:
    x = np.asarray(improvements, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {
            "n": 0, "min": np.nan, "median": np.nan, "mean": np.nan,
            "p10": np.nan, "p90": np.nan, "max": np.nan,
        }
    return {
        "n": int(len(x)),
        "min": float(np.min(x)),
        "median": float(np.median(x)),
        "mean": float(np.mean(x)),
        "p10": float(np.quantile(x, 0.10)),
        "p90": float(np.quantile(x, 0.90)),
        "max": float(np.max(x)),
    }


def boosting_diagnostics(history: pd.DataFrame) -> dict:
    """
    Current-best diagnostics for choosing ``min_delta`` / patience later.

    Reference is running best validation RMSE, never the previous round.
    """
    frame = current_best_frame(history)
    best = best_round_from_history(history)
    val = frame["val_RMSE"].to_numpy(dtype=float)
    new_best_imp = frame.loc[
        frame["is_new_best"] & frame["improvement_vs_best"].notna(),
        "improvement_vs_best",
    ].to_numpy(dtype=float)

    best_i = int(frame["val_RMSE"].to_numpy().argmin())
    after = val[best_i:]
    late_start = max(best_i, len(val) // 2)
    late = val[late_start:]

    return {
        "best": best,
        "frame": frame,
        "n_new_bests": int(frame["is_new_best"].sum()),
        "rounds_since_last_new_best": int(frame["rounds_since_last_new_best"].iloc[-1]),
        "new_best_improvement_stats": _improvement_stats(new_best_imp),
        "late_stage": {
            "from_round": int(frame["boosting_round"].iloc[late_start]),
            "n_rounds": int(len(late)),
            "val_RMSE_min": float(np.min(late)),
            "val_RMSE_max": float(np.max(late)),
            "val_RMSE_mean": float(np.mean(late)),
            "val_RMSE_last": float(late[-1]),
            "rise_from_best": float(val[-1] - val[best_i]),
            "still_improving_vs_best": bool(val[-1] < val[best_i]),
        },
        "after_best": {
            "n_rounds": int(len(after) - 1),
            "val_RMSE_min": float(np.min(after)),
            "val_RMSE_max": float(np.max(after)),
            "val_RMSE_mean": float(np.mean(after)),
        },
        "min_delta_table": min_delta_scan(history),
    }


def plot_val_rmse_diagnostics(
    history,
    name="",
    late_from_round=None,
    ax_full=None,
    ax_zoom=None,
    figsize=(12, 4.2),
):
    """
    Validation RMSE vs boosting round, plus a zoom of later rounds.

    The running current-best is drawn as a step line (the diagnostic reference).
    """
    import matplotlib.pyplot as plt

    frame = current_best_frame(history)
    best_round = int(frame.loc[frame["val_RMSE"].idxmin(), "boosting_round"])
    n = int(frame["boosting_round"].max())
    if late_from_round is None:
        late_from_round = max(int(best_round) - 5, n // 2, 1)

    created_fig = ax_full is None
    if created_fig:
        fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=figsize)
    else:
        fig = ax_full.figure

    def _draw(ax, start_round, title):
        sub = frame.loc[frame["boosting_round"] >= start_round]
        ax.plot(sub["boosting_round"], sub["val_RMSE"],
                color="#2b6cb0", lw=1.6, label="val RMSE")
        ax.plot(sub["boosting_round"], sub["current_best"],
                color="#c53030", ls="--", lw=1.3, label="current best")
        if start_round <= best_round:
            ax.axvline(best_round, color="#c05621", ls=":", lw=1.2,
                       label=f"best @ {best_round}")
        ax.set_xlabel("boosting round")
        ax.set_ylabel("val RMSE")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    prefix = f"{name}: " if name else ""
    _draw(ax_full, 1, f"{prefix}val RMSE vs boosting round")
    _draw(ax_zoom, late_from_round,
          f"{prefix}later rounds (from {late_from_round})")
    if created_fig:
        fig.tight_layout()
    return fig, ax_full, ax_zoom


def print_boosting_diagnostics(diag: dict, name="") -> None:
    """Pretty-print :func:`boosting_diagnostics` (no early stopping)."""
    best = diag["best"]
    late = diag["late_stage"]
    stats = diag["new_best_improvement_stats"]
    tag = f"{name} " if name else ""
    print(f"{tag}best val RMSE={best['best_val_RMSE']:.4f} "
          f"at boosting_round={best['best_boosting_round']} "
          f"(0-based {best['best_iteration_0based']})")
    print(f"{tag}final val RMSE={best['final_val_RMSE']:.4f}  "
          f"n_rounds={best['n_rounds']}  "
          f"n_new_bests={diag['n_new_bests']}  "
          f"rounds_since_last_new_best={diag['rounds_since_last_new_best']}")
    print(f"{tag}new-best improvement vs then-current best "
          f"(n={stats['n']}): "
          f"min={stats['min']:.4f}  p10={stats['p10']:.4f}  "
          f"median={stats['median']:.4f}  mean={stats['mean']:.4f}  "
          f"p90={stats['p90']:.4f}  max={stats['max']:.4f}")
    print(f"{tag}late-stage from round {late['from_round']}: "
          f"min={late['val_RMSE_min']:.4f}  mean={late['val_RMSE_mean']:.4f}  "
          f"max={late['val_RMSE_max']:.4f}  last={late['val_RMSE_last']:.4f}  "
          f"rise_from_best={late['rise_from_best']:+.4f}")


def prefer_simpler(rmse_before, rmse_after, tol_frac=0.002):
    """True if ``rmse_after`` is not meaningfully worse than ``rmse_before``."""
    return ev.prefer_simpler(rmse_before, rmse_after, tol_frac=tol_frac)


def investigate_flagged_features(
    train_df,
    val_df,
    feature_cols,
    candidates,
    tol_frac=0.002,
    target="RUL",
    method=None,
    random_state=42,
    verbose=True,
    **xgb_kwargs,
):
    """
    Drop EDA-flagged columns one at a time under a parsimony rule.

    Drop if val RMSE stays within ``tol_frac`` of the current working RMSE;
    otherwise keep. Sequential — each decision updates the working set.
    """
    return ev.investigate_flagged_features(
        train_df, val_df, feature_cols, candidates,
        fit_fn=fit_eval, tol_frac=tol_frac, target=target, verbose=verbose,
        method=method, random_state=random_state, **xgb_kwargs,
    )


def forward_validation(
    train_df,
    val_df,
    kept_features,
    removed_features,
    target="RUL",
    tol_frac=0.002,
    method=None,
    random_state=42,
    verbose=True,
    **xgb_kwargs,
):
    """
    Try adding each removed feature back; keep only if val RMSE improves
    by more than ``tol_frac`` relative (same rule as RF / LR forward validation).
    """
    return ev.forward_validation(
        train_df, val_df, kept_features, removed_features,
        fit_fn=fit_eval, target=target, tol_frac=tol_frac, verbose=verbose,
        method=method, random_state=random_state, **xgb_kwargs,
    )


def scaling_sweep(
    train_df,
    val_df,
    feature_cols,
    methods=None,
    target="RUL",
    random_state=42,
    **xgb_kwargs,
):
    """
    Compare scaling strategies with otherwise-identical default XGBoost.

    ``methods`` defaults to all shared scalers plus no scaling.
    On an effective tie (within 0.2% of best val RMSE), prefer no scaling.
    """
    return ev.scaling_sweep(
        train_df, val_df, feature_cols,
        fit_fn=fit_eval, methods=methods, target=target,
        prefer_method="none", random_state=random_state, **xgb_kwargs,
    )


def run_experiment(
    tracker,
    dataset,
    name,
    train_df,
    val_df,
    feature_cols,
    hypothesis="",
    decision="",
    notes="",
    method=None,
    target="RUL",
    random_state=42,
    record_rounds=False,
    **xgb_kwargs,
):
    """Fit + evaluate + log one XGBoost experiment."""
    pipe, metrics, t = fit_eval(
        train_df, val_df, feature_cols, target=target, method=method,
        random_state=random_state, record_rounds=record_rounds, **xgb_kwargs,
    )
    rec = tracker.log(
        dataset, name, metrics, hypothesis=hypothesis,
        decision=decision, notes=notes, train_time_s=t,
    )
    return pipe, metrics, rec


# ----------------------------------------------------------------------
# HP1 — learning_rate only (does not change the default-baseline path)
# ----------------------------------------------------------------------

def project_xgb_device() -> str:
    """
    Device currently intended by this project.

    The baseline constructor left ``device`` unset (sklearn ``None`` → CPU).
    """
    return "cpu"


def make_early_stopping_callback():
    """EarlyStopping used for HP experiments: patience=50, min_delta=0.05."""
    return _xgboost.callback.EarlyStopping(**EARLY_STOPPING_KWARGS)


def hp_tuning_params(
    seed=None,
    learning_rate=None,
    gamma=None,
    max_depth=None,
    min_child_weight=None,
    subsample=None,
    colsample_bytree=None,
    reg_lambda=None,
    reg_alpha=None,
    device=None,
) -> dict:
    """
    Explicit constructor args for HP experiments.

    Only intentional / non-default settings. ``colsample_bylevel``,
    ``colsample_bynode``, ``grow_policy``, ``max_bin`` are omitted
    (XGBoost defaults). ``gamma``, ``max_depth``, ``min_child_weight``,
    ``subsample``, ``colsample_bytree``, ``reg_lambda``, and ``reg_alpha``
    are omitted unless the caller passes them (do not pass default
    ``gamma=0``, ``max_depth=6``, ``min_child_weight=1``, ``subsample=1``,
    ``colsample_bytree=1``, ``reg_lambda=1``, or ``reg_alpha=0``).
    Does **not** include ``random_state`` or ``n_jobs``.
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()
    params = {
        "booster": "gbtree",
        "device": device,
        "verbosity": 0,
        "validate_parameters": True,
        "tree_method": "hist",
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "seed": int(seed),
        "n_estimators": int(N_ESTIMATORS_HP),
    }
    if learning_rate is not None:
        params["learning_rate"] = float(learning_rate)
    if gamma is not None:
        params["gamma"] = float(gamma)
    if max_depth is not None:
        params["max_depth"] = int(max_depth)
    if min_child_weight is not None:
        params["min_child_weight"] = float(min_child_weight)
    if subsample is not None:
        params["subsample"] = float(subsample)
    if colsample_bytree is not None:
        params["colsample_bytree"] = float(colsample_bytree)
    if reg_lambda is not None:
        params["reg_lambda"] = float(reg_lambda)
    if reg_alpha is not None:
        params["reg_alpha"] = float(reg_alpha)
    return params


def _hp_pipeline(method=None, **xgb_kwargs):
    """Scaler (optional) + ``XGBRegressor`` with *exactly* ``xgb_kwargs``."""
    model = XGBRegressor(**xgb_kwargs)
    steps = []
    scaler = get_scaler(method)
    if scaler is not None:
        steps.append(("scaler", scaler))
    steps.append(("xgb", model))
    return Pipeline(steps)


def _early_stop_record(est, history: pd.DataFrame) -> dict:
    """Best round / stopping iteration from a fit that used EarlyStopping."""
    n_trained = int(len(history)) if history is not None and len(history) else 0
    best_iter = getattr(est, "best_iteration", None)
    best_score = getattr(est, "best_score", None)
    if best_iter is None and n_trained:
        best_iter = int(history.loc[history["val_RMSE"].idxmin(), "iteration_0based"])
    if best_score is None and n_trained:
        best_score = float(history["val_RMSE"].min())
    best_round = (int(best_iter) + 1) if best_iter is not None else None
    return {
        "best_boosting_round": best_round,
        "best_iteration": int(best_iter) if best_iter is not None else None,
        "best_val_RMSE": float(best_score) if best_score is not None else float("nan"),
        "stopping_iteration": n_trained,
        "stopped_early": bool(n_trained > 0 and n_trained < N_ESTIMATORS_HP),
        "n_estimators_cap": int(N_ESTIMATORS_HP),
    }


def _fit_hp_run(
    train_df,
    val_df,
    feature_cols,
    method,
    target,
    seed,
    device,
    learning_rate,
    extra_params=None,
    extra_row=None,
):
    """One HP fit with EarlyStopping. Returns (row dict, fitted pipeline)."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    X_tr, y_tr = make_xy(train_df, feature_cols, target)
    X_va, y_va = make_xy(val_df, feature_cols, target)
    params = hp_tuning_params(
        seed=seed, learning_rate=learning_rate, device=device,
        **(extra_params or {}),
    )
    params["callbacks"] = [make_early_stopping_callback()]
    pipe = _hp_pipeline(method=method, **params)

    t0 = time.perf_counter()
    _fit_with_eval_set(pipe, X_tr, y_tr, X_va, y_va)
    train_time = time.perf_counter() - t0

    metrics = ev.evaluate_split(
        pipe, X_tr, y_tr, X_va, y_va, n_features=len(feature_cols)
    )
    history = get_eval_history(pipe)
    stop = _early_stop_record(_xgb_estimator(pipe), history)
    row = {
        "learning_rate": float(learning_rate),
        "train_time_s": train_time,
        **metrics,
        **stop,
        **(extra_row or {}),
    }
    return row, pipe


def learning_rate_sweep(
    train_df,
    val_df,
    feature_cols,
    learning_rate_grid=LEARNING_RATE_GRID,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """
    One-parameter sweep: vary ``learning_rate`` only.

    Every other explicit XGBoost setting is fixed (``n_estimators=1000``,
    ``tree_method="hist"``, EarlyStopping rounds=50 / min_delta=0.05 /
    save_best=True, project seed, project device). Same train/val frames
    and scaler as the baseline.

    Returns
    -------
    report : DataFrame sorted by val_RMSE then learning_rate
    best_lr : float
    best_pipe : fitted Pipeline at best_lr
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()

    rows = []
    fitted = {}
    for lr in learning_rate_grid:
        row, pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(lr),
        )
        rows.append(row)
        fitted[float(lr)] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "learning_rate"], ascending=[True, True]
    ).reset_index(drop=True)
    best_lr = float(report.iloc[0]["learning_rate"])
    return report, best_lr, fitted[best_lr]


def gamma_sweep(
    train_df,
    val_df,
    feature_cols,
    learning_rate,
    gamma_grid=GAMMA_GRID,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """
    One-parameter sweep: vary ``gamma`` only.

    ``learning_rate`` is locked from HP1. Every other explicit XGBoost
    setting stays fixed (same constructor / EarlyStopping as HP1).

    Returns
    -------
    report : DataFrame sorted by val_RMSE then gamma
    best_gamma : float
    best_pipe : fitted Pipeline at best_gamma
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()

    rows = []
    fitted = {}
    for g in gamma_grid:
        g = float(g)
        row, pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(learning_rate),
            extra_params={"gamma": g},
            extra_row={"gamma": g},
        )
        rows.append(row)
        fitted[g] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "gamma"], ascending=[True, True]
    ).reset_index(drop=True)
    best_gamma = float(report.iloc[0]["gamma"])
    return report, best_gamma, fitted[best_gamma]


def max_depth_sweep(
    train_df,
    val_df,
    feature_cols,
    learning_rate,
    max_depth_grid=MAX_DEPTH_GRID,
    gamma=None,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """
    One-parameter sweep: vary ``max_depth`` only.

    ``learning_rate`` is locked from HP1. ``gamma`` is passed only when it is
    a non-default assignment (FD003); otherwise it is omitted so XGBoost
    keeps the default. Every other explicit setting stays fixed (same
    constructor / EarlyStopping as HP1 / HP2).

    Returns
    -------
    report : DataFrame sorted by val_RMSE then max_depth
    best_max_depth : int
    best_pipe : fitted Pipeline at best_max_depth
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()

    extra_locked = {}
    if gamma is not None:
        extra_locked["gamma"] = float(gamma)

    rows = []
    fitted = {}
    for d in max_depth_grid:
        d = int(d)
        extra_params = {**extra_locked, "max_depth": d}
        extra_row = {"max_depth": d}
        if gamma is not None:
            extra_row["gamma"] = float(gamma)
        row, pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(learning_rate),
            extra_params=extra_params,
            extra_row=extra_row,
        )
        rows.append(row)
        fitted[d] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "max_depth"], ascending=[True, True]
    ).reset_index(drop=True)
    best_max_depth = int(report.iloc[0]["max_depth"])
    return report, best_max_depth, fitted[best_max_depth]


def min_child_weight_sweep(
    train_df,
    val_df,
    feature_cols,
    learning_rate,
    min_child_weight_grid=MIN_CHILD_WEIGHT_GRID,
    gamma=None,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """
    One-parameter sweep: vary ``min_child_weight`` only.

    ``learning_rate`` is locked from HP1. ``max_depth`` is omitted (XGBoost
    default 6). ``gamma`` is passed only when it is a non-default assignment
    (FD003); otherwise it is omitted. Same constructor / EarlyStopping as
    HP1–HP3.

    Returns
    -------
    report : DataFrame sorted by val_RMSE then min_child_weight
    best_min_child_weight : float
    best_pipe : fitted Pipeline at best_min_child_weight
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()

    extra_locked = {}
    if gamma is not None:
        extra_locked["gamma"] = float(gamma)

    rows = []
    fitted = {}
    for w in min_child_weight_grid:
        w = float(w)
        extra_params = {**extra_locked, "min_child_weight": w}
        extra_row = {"min_child_weight": w}
        if gamma is not None:
            extra_row["gamma"] = float(gamma)
        row, pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(learning_rate),
            extra_params=extra_params,
            extra_row=extra_row,
        )
        rows.append(row)
        fitted[w] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "min_child_weight"], ascending=[True, True]
    ).reset_index(drop=True)
    best_w = float(report.iloc[0]["min_child_weight"])
    return report, best_w, fitted[best_w]


def subsample_sweep(
    train_df,
    val_df,
    feature_cols,
    learning_rate,
    subsample_grid=SUBSAMPLE_GRID,
    gamma=None,
    min_child_weight=None,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """
    One-parameter sweep: vary ``subsample`` only.

    ``learning_rate`` is locked from HP1. ``max_depth`` is omitted (XGBoost
    default 6). ``gamma`` and ``min_child_weight`` are passed only when they
    are non-default assignments; otherwise they are omitted. Same constructor
    / EarlyStopping as HP1–HP4.

    Returns
    -------
    report : DataFrame sorted by val_RMSE then subsample (higher subsample
             preferred on ties, i.e. closer to the default 1.0)
    best_subsample : float
    best_pipe : fitted Pipeline at best_subsample
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()

    extra_locked = {}
    extra_row_locked = {}
    if gamma is not None:
        extra_locked["gamma"] = float(gamma)
        extra_row_locked["gamma"] = float(gamma)
    if min_child_weight is not None:
        extra_locked["min_child_weight"] = float(min_child_weight)
        extra_row_locked["min_child_weight"] = float(min_child_weight)

    rows = []
    fitted = {}
    for s in subsample_grid:
        s = float(s)
        extra_params = {**extra_locked, "subsample": s}
        extra_row = {**extra_row_locked, "subsample": s}
        row, pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(learning_rate),
            extra_params=extra_params,
            extra_row=extra_row,
        )
        rows.append(row)
        fitted[s] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "subsample"], ascending=[True, False]
    ).reset_index(drop=True)
    best_s = float(report.iloc[0]["subsample"])
    return report, best_s, fitted[best_s]


def colsample_bytree_sweep(
    train_df,
    val_df,
    feature_cols,
    learning_rate,
    colsample_bytree_grid=COLSAMPLE_BYTREE_GRID,
    gamma=None,
    min_child_weight=None,
    subsample=None,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """
    One-parameter sweep: vary ``colsample_bytree`` only.

    ``learning_rate`` is locked from HP1. ``max_depth`` is omitted (XGBoost
    default 6). ``gamma``, ``min_child_weight``, and ``subsample`` are passed
    only when they are non-default assignments; otherwise they are omitted.
    ``colsample_bylevel`` / ``colsample_bynode`` stay at defaults. Same
    constructor / EarlyStopping as HP1–HP5.

    Returns
    -------
    report : DataFrame sorted by val_RMSE then colsample_bytree (higher
             preferred on ties, i.e. closer to the default 1.0)
    best_colsample_bytree : float
    best_pipe : fitted Pipeline at best_colsample_bytree
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()

    extra_locked = {}
    extra_row_locked = {}
    if gamma is not None:
        extra_locked["gamma"] = float(gamma)
        extra_row_locked["gamma"] = float(gamma)
    if min_child_weight is not None:
        extra_locked["min_child_weight"] = float(min_child_weight)
        extra_row_locked["min_child_weight"] = float(min_child_weight)
    if subsample is not None:
        extra_locked["subsample"] = float(subsample)
        extra_row_locked["subsample"] = float(subsample)

    rows = []
    fitted = {}
    for c in colsample_bytree_grid:
        c = float(c)
        extra_params = {**extra_locked, "colsample_bytree": c}
        extra_row = {**extra_row_locked, "colsample_bytree": c}
        row, pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(learning_rate),
            extra_params=extra_params,
            extra_row=extra_row,
        )
        rows.append(row)
        fitted[c] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "colsample_bytree"], ascending=[True, False]
    ).reset_index(drop=True)
    best_c = float(report.iloc[0]["colsample_bytree"])
    return report, best_c, fitted[best_c]


def reg_lambda_sweep(
    train_df,
    val_df,
    feature_cols,
    learning_rate,
    reg_lambda_grid=REG_LAMBDA_GRID,
    gamma=None,
    min_child_weight=None,
    subsample=None,
    colsample_bytree=None,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """
    One-parameter sweep: vary ``reg_lambda`` only.

    ``learning_rate`` is locked from HP1. ``max_depth`` is omitted (XGBoost
    default 6). ``gamma``, ``min_child_weight``, ``subsample``, and
    ``colsample_bytree`` are passed only when they are non-default
    assignments; otherwise they are omitted. ``reg_alpha`` stays at default.
    Same constructor / EarlyStopping as HP1–HP6.

    Returns
    -------
    report : DataFrame sorted by val_RMSE then closeness to default 1.0
    best_reg_lambda : float
    best_pipe : fitted Pipeline at best_reg_lambda
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()

    extra_locked = {}
    extra_row_locked = {}
    if gamma is not None:
        extra_locked["gamma"] = float(gamma)
        extra_row_locked["gamma"] = float(gamma)
    if min_child_weight is not None:
        extra_locked["min_child_weight"] = float(min_child_weight)
        extra_row_locked["min_child_weight"] = float(min_child_weight)
    if subsample is not None:
        extra_locked["subsample"] = float(subsample)
        extra_row_locked["subsample"] = float(subsample)
    if colsample_bytree is not None:
        extra_locked["colsample_bytree"] = float(colsample_bytree)
        extra_row_locked["colsample_bytree"] = float(colsample_bytree)

    rows = []
    fitted = {}
    for lam in reg_lambda_grid:
        lam = float(lam)
        extra_params = {**extra_locked, "reg_lambda": lam}
        extra_row = {**extra_row_locked, "reg_lambda": lam}
        row, pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(learning_rate),
            extra_params=extra_params,
            extra_row=extra_row,
        )
        rows.append(row)
        fitted[lam] = pipe

    report = pd.DataFrame(rows)
    report["_tie"] = (report["reg_lambda"] - 1.0).abs()
    report = report.sort_values(
        ["val_RMSE", "_tie", "reg_lambda"], ascending=[True, True, True]
    ).drop(columns=["_tie"]).reset_index(drop=True)
    best_lam = float(report.iloc[0]["reg_lambda"])
    return report, best_lam, fitted[best_lam]


def reg_alpha_sweep(
    train_df,
    val_df,
    feature_cols,
    learning_rate,
    reg_alpha_grid=REG_ALPHA_GRID,
    gamma=None,
    min_child_weight=None,
    subsample=None,
    colsample_bytree=None,
    reg_lambda=None,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """
    One-parameter sweep: vary ``reg_alpha`` only.

    ``learning_rate`` is locked from HP1. ``max_depth`` is omitted (XGBoost
    default 6). ``gamma``, ``min_child_weight``, ``subsample``,
    ``colsample_bytree``, and ``reg_lambda`` are passed only when they are
    non-default assignments; otherwise they are omitted. Same constructor /
    EarlyStopping as HP1–HP7.

    Returns
    -------
    report : DataFrame sorted by val_RMSE then reg_alpha (prefer default 0)
    best_reg_alpha : float
    best_pipe : fitted Pipeline at best_reg_alpha
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()

    extra_locked = {}
    extra_row_locked = {}
    if gamma is not None:
        extra_locked["gamma"] = float(gamma)
        extra_row_locked["gamma"] = float(gamma)
    if min_child_weight is not None:
        extra_locked["min_child_weight"] = float(min_child_weight)
        extra_row_locked["min_child_weight"] = float(min_child_weight)
    if subsample is not None:
        extra_locked["subsample"] = float(subsample)
        extra_row_locked["subsample"] = float(subsample)
    if colsample_bytree is not None:
        extra_locked["colsample_bytree"] = float(colsample_bytree)
        extra_row_locked["colsample_bytree"] = float(colsample_bytree)
    if reg_lambda is not None:
        extra_locked["reg_lambda"] = float(reg_lambda)
        extra_row_locked["reg_lambda"] = float(reg_lambda)

    rows = []
    fitted = {}
    for a in reg_alpha_grid:
        a = float(a)
        extra_params = {**extra_locked, "reg_alpha": a}
        extra_row = {**extra_row_locked, "reg_alpha": a}
        row, pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(learning_rate),
            extra_params=extra_params,
            extra_row=extra_row,
        )
        rows.append(row)
        fitted[a] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "reg_alpha"], ascending=[True, True]
    ).reset_index(drop=True)
    best_a = float(report.iloc[0]["reg_alpha"])
    return report, best_a, fitted[best_a]


# Constructor values that stay omitted (XGBoost defaults).
_HP_OMIT_DEFAULTS = {
    "max_depth": 6,
    "min_child_weight": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
}


def _is_xgb_default(name, value) -> bool:
    """True when ``value`` is the XGBoost default for ``name``."""
    if name not in _HP_OMIT_DEFAULTS:
        return False
    default = _HP_OMIT_DEFAULTS[name]
    if name == "max_depth":
        return int(value) == int(default)
    return abs(float(value) - float(default)) < 1e-12


def _combo_constructor_params(combo: dict) -> dict:
    """Non-default HP kwargs for ``hp_tuning_params`` (no ``learning_rate``)."""
    extra = {}
    for name, value in combo.items():
        if name == "learning_rate":
            continue
        if _is_xgb_default(name, value):
            continue
        extra[name] = int(value) if name == "max_depth" else float(value)
    return extra


def _combo_row(combo: dict) -> dict:
    """Table columns for one grid point, including default-valued keys."""
    row = {}
    for name, value in combo.items():
        if name == "max_depth":
            row[name] = int(value)
        else:
            row[name] = float(value)
    return row


def expand_param_grid(param_grid: dict) -> list:
    """Cartesian product of ``param_grid`` values, preserving key order."""
    keys = list(param_grid)
    out = []
    for values in product(*(param_grid[k] for k in keys)):
        out.append(dict(zip(keys, values)))
    return out


def joint_grid_search(
    train_df,
    val_df,
    feature_cols,
    param_grid,
    method=None,
    target="RUL",
    seed=None,
    device=None,
    progress_every=25,
):
    """
    Full factorial grid over ``param_grid``.

    Keys not listed stay at XGBoost defaults (omitted from the constructor).
    Grid points equal to a default are also omitted from the constructor but
    still recorded in the table. Same HP constructor / EarlyStopping as
    HP1–HP8. Fitted models are not kept.

    Returns
    -------
    report : DataFrame sorted by val_RMSE then train_RMSE
    """
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()
    if "learning_rate" not in param_grid:
        raise ValueError("param_grid must include learning_rate")

    combos = expand_param_grid(param_grid)
    n = len(combos)
    print(f"Joint grid: {n} combinations  keys={list(param_grid)}", flush=True)

    rows = []
    best_val = None
    for i, combo in enumerate(combos, start=1):
        extra_params = _combo_constructor_params(combo)
        extra_row = _combo_row(combo)
        row, _pipe = _fit_hp_run(
            train_df, val_df, feature_cols, method, target, seed, device,
            learning_rate=float(combo["learning_rate"]),
            extra_params=extra_params,
            extra_row=extra_row,
        )
        del _pipe
        row["combo_id"] = i
        rows.append(row)
        val = float(row["val_RMSE"])
        if best_val is None or val < best_val:
            best_val = val
        if progress_every and (i % int(progress_every) == 0 or i == n):
            print(
                f"  {i}/{n}  running_best_val_RMSE={best_val:.4f}  "
                f"last_val_RMSE={val:.4f}",
                flush=True,
            )

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "train_RMSE"], ascending=[True, True]
    ).reset_index(drop=True)
    report.insert(0, "rank", np.arange(1, len(report) + 1))
    return report


GRID_HP_KEYS = (
    "learning_rate",
    "max_depth",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
)


def combo_from_grid_row(row) -> dict:
    """Build a constructor combo from a joint-grid table row.

    Missing / NaN keys are omitted (XGBoost defaults).
    """
    combo = {}
    for key in GRID_HP_KEYS:
        if key not in row:
            continue
        value = row[key]
        if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
            continue
        combo[key] = int(value) if key == "max_depth" else float(value)
    return combo


def last_cycle_rows(df):
    """One row per engine: the last observed cycle (official C-MAPSS test)."""
    idx = df.groupby("unit", sort=True)["cycle"].idxmax()
    return df.loc[idx].sort_values("unit").reset_index(drop=True)


def fit_grid_combo(
    train_df,
    val_df,
    feature_cols,
    combo,
    method=None,
    target="RUL",
    seed=None,
    device=None,
):
    """Fit one grid combo with the same constructor / EarlyStopping as the joint grid."""
    if seed is None:
        seed = RANDOM_SEED
    if device is None:
        device = project_xgb_device()
    extra_params = _combo_constructor_params(combo)
    extra_row = _combo_row(combo)
    return _fit_hp_run(
        train_df, val_df, feature_cols, method, target, seed, device,
        learning_rate=float(combo["learning_rate"]),
        extra_params=extra_params,
        extra_row=extra_row,
    )


def save_top1_model(path, pipe, feature_cols, combo, regime_std=None):
    """Save booster JSON + metadata (features, combo, optional regime std)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    est = _xgb_estimator(pipe)
    est.save_model(str(path / "model.json"))
    meta = {
        "feature_cols": list(feature_cols),
        "combo": {k: (int(v) if k == "max_depth" else float(v)) for k, v in combo.items()},
        "best_iteration": getattr(est, "best_iteration", None),
        "best_score": getattr(est, "best_score", None),
        "regime_std": regime_std,
    }
    joblib.dump(meta, path / "meta.joblib")
    return path


def load_top1_model(path):
    """Load a bundle from ``save_top1_model``. Returns ``(pipeline, meta)``."""
    path = Path(path)
    meta = joblib.load(path / "meta.joblib")
    est = XGBRegressor()
    est.load_model(str(path / "model.json"))
    pipe = Pipeline([("xgb", est)])
    return pipe, meta


def test_rmse_last_cycle(pipe, test_df, feature_cols, target="RUL") -> float:
    """Official-test RMSE: last cycle per engine vs the RUL column."""
    last = last_cycle_rows(test_df)
    X, y = make_xy(last, feature_cols, target)
    pred = pipe.predict(X)
    return ev.rmse(y, pred)

