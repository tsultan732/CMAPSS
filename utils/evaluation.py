"""
Reusable model-evaluation utilities for the C-MAPSS RUL project.

Deliberately model-agnostic: the same functions score a linear model
(OLS / Ridge / Lasso / Elastic Net), a tree model, or a neural net, so
results stay comparable across the whole project.

Contents
--------
* ``regression_metrics`` : RMSE, MAE, R2, Adjusted R2 in one call.
* ``nasa_score``         : PHM08 / C-MAPSS score (sum over engines).
* ``ExperimentTracker``  : lightweight, structured experiment log with the
  Hypothesis -> Results -> Decision fields the workflow mandates.
* Plot helpers           : predicted-vs-actual, residuals, metric bars.
* Shared selection helpers: ``prefer_simpler``, ``make_xy``,
  ``investigate_flagged_features``, ``forward_validation``, ``scaling_sweep``.
  Each takes a model ``fit_fn`` (or is a pure RMSE rule). Model utils keep
  thin wrappers so notebooks keep calling ``lm.`` / ``rf.`` / ``xgb.`` /
  ``mlp.`` / ``lstm.``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ----------------------------------------------------------------------
# Core metrics
# ----------------------------------------------------------------------
def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error."""
    return float(mean_absolute_error(y_true, y_pred))


def nasa_score(y_true, y_pred, a1: float = 13.0, a2: float = 10.0) -> float:
    """
    PHM08 / C-MAPSS scoring function (Saxena et al.).

    ``d = y_pred - y_true``. Early predictions (``d < 0``) use
    ``exp(-d / a1) - 1``; late predictions use ``exp(d / a2) - 1``.
    The score is the **sum** over engines. Lower is better. Late estimates
    are penalised more (``a2=10`` vs ``a1=13``).
    """
    d = np.asarray(y_pred, dtype=float).ravel() - np.asarray(y_true, dtype=float).ravel()
    s = np.where(d < 0.0, np.exp(-d / a1) - 1.0, np.exp(d / a2) - 1.0)
    return float(np.sum(s))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination R^2."""
    return float(r2_score(y_true, y_pred))


def adjusted_r2(y_true, y_pred, n_features: int) -> float:
    """
    Adjusted R^2 = 1 - (1 - R^2) * (n - 1) / (n - p - 1).

    Penalises adding features that do not improve fit. Falls back to plain
    R^2 when the sample size is too small relative to ``n_features``.
    """
    n = len(y_true)
    if n - n_features - 1 <= 0:
        return r2(y_true, y_pred)
    r2_val = r2(y_true, y_pred)
    return float(1.0 - (1.0 - r2_val) * (n - 1) / (n - n_features - 1))


def regression_metrics(y_true, y_pred, n_features: int | None = None,
                       prefix: str = "") -> dict:
    """
    Return a dict of {RMSE, MAE, R2, Adj_R2} for one prediction set.

    ``n_features`` is required for Adjusted R2; if omitted, Adj_R2 is NaN.
    ``prefix`` (e.g. "train_" / "val_") namespaces the keys so train and
    validation metrics can be merged into a single flat record.
    """
    m = {
        f"{prefix}RMSE": rmse(y_true, y_pred),
        f"{prefix}MAE": mae(y_true, y_pred),
        f"{prefix}R2": r2(y_true, y_pred),
    }
    if n_features is not None:
        m[f"{prefix}Adj_R2"] = adjusted_r2(y_true, y_pred, n_features)
    else:
        m[f"{prefix}Adj_R2"] = np.nan
    return m


def evaluate_split(model, X_train, y_train, X_val, y_val,
                   n_features: int | None = None) -> dict:
    """
    Score a fitted ``model`` on both train and validation splits.

    Returns a flat record with train_* and val_* metrics plus n_features,
    ready to be appended to an experiment log.
    """
    if n_features is None:
        n_features = X_train.shape[1]
    rec = {}
    rec.update(regression_metrics(y_train, model.predict(X_train),
                                  n_features, prefix="train_"))
    rec.update(regression_metrics(y_val, model.predict(X_val),
                                  n_features, prefix="val_"))
    rec["n_features"] = int(n_features)
    return rec


def format_metrics(rec: dict) -> str:
    """Compact one-line string of the key validation metrics."""
    return (f"val_RMSE={rec.get('val_RMSE', float('nan')):.3f} | "
            f"val_MAE={rec.get('val_MAE', float('nan')):.3f} | "
            f"val_R2={rec.get('val_R2', float('nan')):.4f} | "
            f"val_Adj_R2={rec.get('val_Adj_R2', float('nan')):.4f} | "
            f"p={rec.get('n_features', '?')}")


# ----------------------------------------------------------------------
# Experiment tracking
# ----------------------------------------------------------------------
class ExperimentTracker:
    """
    Structured, append-only log of controlled experiments.

    Each row captures the scientific fields the project requires
    (hypothesis, decision, ...) alongside the numeric metrics, so the final
    comparison table is a faithful record of the reasoning — not just a list
    of scores.
    """

    FIELDS = [
        "dataset", "experiment", "hypothesis",
        "train_RMSE", "val_RMSE", "train_MAE", "val_MAE",
        "train_R2", "val_R2", "val_Adj_R2",
        "n_features", "train_time_s", "decision", "notes",
    ]

    def __init__(self):
        self.records: list[dict] = []

    def log(self, dataset: str, experiment: str, metrics: dict,
            hypothesis: str = "", decision: str = "", notes: str = "",
            train_time_s: float | None = None) -> dict:
        """Append one experiment record and return it."""
        rec = {
            "dataset": dataset,
            "experiment": experiment,
            "hypothesis": hypothesis,
            "train_RMSE": metrics.get("train_RMSE", np.nan),
            "val_RMSE": metrics.get("val_RMSE", np.nan),
            "train_MAE": metrics.get("train_MAE", np.nan),
            "val_MAE": metrics.get("val_MAE", np.nan),
            "train_R2": metrics.get("train_R2", np.nan),
            "val_R2": metrics.get("val_R2", np.nan),
            "val_Adj_R2": metrics.get("val_Adj_R2", np.nan),
            "n_features": metrics.get("n_features", np.nan),
            "train_time_s": train_time_s if train_time_s is not None else np.nan,
            "decision": decision,
            "notes": notes,
        }
        self.records.append(rec)
        return rec

    def to_frame(self, dataset: str | None = None) -> pd.DataFrame:
        """Return the log as a DataFrame, optionally filtered by dataset."""
        df = pd.DataFrame(self.records, columns=self.FIELDS)
        if dataset is not None:
            df = df[df["dataset"] == dataset].reset_index(drop=True)
        return df

    def summary(self, dataset: str | None = None,
                cols=("dataset", "experiment", "val_RMSE", "val_MAE",
                      "val_R2", "val_Adj_R2", "n_features", "decision")
                ) -> pd.DataFrame:
        """Compact view with the columns that matter for decisions."""
        return self.to_frame(dataset)[list(cols)]


def delta_report(prev: dict, curr: dict) -> dict:
    """
    Change in the headline metrics from ``prev`` to ``curr`` experiment.

    Positive ``val_RMSE`` delta means RMSE went **up** (worse). Useful for
    the "explain WHY performance changed" narrative between experiments.
    """
    keys = ["val_RMSE", "val_MAE", "val_R2", "val_Adj_R2", "n_features"]
    return {k: (curr.get(k, np.nan) - prev.get(k, np.nan)) for k in keys}


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def plot_pred_vs_actual(y_true, y_pred, name="", ax=None):
    """Scatter of predictions vs ground truth with the ideal y=x line."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 5))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ax.scatter(y_true, y_pred, s=8, alpha=0.25, color="#2b6cb0")
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="ideal (y = x)")
    ax.set_xlabel("Actual RUL")
    ax.set_ylabel("Predicted RUL")
    ax.set_title(f"{name}: Predicted vs Actual")
    ax.legend()
    return ax


def plot_residuals(y_true, y_pred, name="", ax=None):
    """Residuals (actual - predicted) against predicted value."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    resid = y_true - y_pred
    ax.scatter(y_pred, resid, s=8, alpha=0.25, color="#c05621")
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("Predicted RUL")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(f"{name}: Residuals")
    return ax


def plot_experiment_progress(summary_df: pd.DataFrame, metric="val_RMSE",
                             name="", ax=None):
    """Line/bar of a metric across the experiment sequence for one dataset."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    x = range(len(summary_df))
    ax.plot(x, summary_df[metric], marker="o", color="#2b6cb0")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary_df["experiment"], rotation=45, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"{name}: {metric} across experiments")
    ax.grid(True, alpha=0.3)
    return ax


def plot_param_sweep(
    x,
    y,
    xlabel: str,
    ylabel: str = "val_RMSE",
    title: str = "",
    x_labels=None,
    ax=None,
    figsize=(7, 4),
):
    """
    Line plot of a metric vs a hyperparameter (model-agnostic).

    Parameters
    ----------
    x, y : array-like
        Parallel sequences (already sorted in the desired x order).
    xlabel, ylabel, title : str
        Axis / figure labels.
    x_labels : sequence or None
        Optional tick labels (e.g. ``["5", "10", "unlimited"]`` when ``x``
        holds numeric stand-ins for categorical / special values).
    ax : matplotlib Axes or None
    figsize : tuple
        Used only when ``ax`` is None.

    Returns
    -------
    ax : matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    ax.plot(x, y, marker="o", color="#2b6cb0")
    if x_labels is not None:
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(lbl) for lbl in x_labels])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax


# ----------------------------------------------------------------------
# Shared feature-matrix / parsimony / scaling (model via fit_fn)
# ----------------------------------------------------------------------
_SCALER_SWEEP_METHODS = (
    ("no scaling", "none"),
    ("StandardScaler", "standard"),
    ("MinMaxScaler", "minmax"),
    ("RobustScaler", "robust"),
    ("MaxAbsScaler", "maxabs"),
    ("Normalizer", "normalize"),
)


def last_cycle_rows(df):
    """One row per engine: the last observed cycle (official C-MAPSS test)."""
    idx = df.groupby("unit", sort=True)["cycle"].idxmax()
    return df.loc[idx].sort_values("unit").reset_index(drop=True)


def make_xy(df, feature_cols, target="RUL", dtype=None):
    """Return (X DataFrame, y ndarray) for the given feature columns."""
    y = df[target].to_numpy() if dtype is None else df[target].to_numpy(dtype=dtype)
    return df[feature_cols].copy(), y


def prefer_simpler(rmse_before, rmse_after, tol_frac=0.002):
    """
    Return True if ``rmse_after`` is not meaningfully worse than ``rmse_before``.

    Used to prefer a simpler model when the validation hit is within
    ``tol_frac`` (default 0.2%) of the previous RMSE.
    """
    return float(rmse_after) <= float(rmse_before) * (1.0 + tol_frac)


def investigate_flagged_features(
    train_df,
    val_df,
    feature_cols,
    candidates,
    *,
    fit_fn,
    tol_frac=0.002,
    target="RUL",
    verbose=True,
    **fit_kwargs,
):
    """
    Drop EDA-flagged columns one at a time under a parsimony rule.

    Drop if val RMSE stays within ``tol_frac`` of the current working RMSE;
    otherwise keep. Sequential — each decision updates the working set.
    ``fit_fn`` is that model's ``fit_eval`` (same return: bundle, metrics, time).
    """
    features = list(feature_cols)
    cand = [c for c in candidates if c in features]
    _, m0, _ = fit_fn(
        train_df, val_df, features, target=target, **fit_kwargs,
    )
    current_rmse = m0["val_RMSE"]
    rows, dropped = [], []

    if verbose:
        print(
            f"  start: p={len(features)}  val_RMSE={current_rmse:.4f}  "
            f"tol={tol_frac:.3%}"
        )

    for c in cand:
        trial = [f for f in features if f != c]
        _, m, _ = fit_fn(
            train_df, val_df, trial, target=target, **fit_kwargs,
        )
        trial_rmse = m["val_RMSE"]
        delta = trial_rmse - current_rmse
        drop = prefer_simpler(current_rmse, trial_rmse, tol_frac)
        decision = "drop (parsimony)" if drop else "keep (beyond tol)"
        rows.append({
            "column": c,
            "val_RMSE_with": current_rmse,
            "val_RMSE_without": trial_rmse,
            "delta_if_removed": delta,
            "tol_abs": current_rmse * tol_frac,
            "decision": decision,
        })
        if drop:
            features = trial
            dropped.append(c)
            current_rmse = trial_rmse
            if verbose:
                print(
                    f"  drop {c:<12} delta={delta:+.4f}  "
                    f"val_RMSE={trial_rmse:.4f}  [{decision}]"
                )
        elif verbose:
            print(
                f"  keep {c:<12} delta={delta:+.4f}  "
                f"val_RMSE={trial_rmse:.4f}  [{decision}]"
            )

    return pd.DataFrame(rows), features, dropped


def forward_validation(
    train_df,
    val_df,
    kept_features,
    removed_features,
    *,
    fit_fn,
    target="RUL",
    tol_frac=0.002,
    verbose=True,
    **fit_kwargs,
):
    """
    Try adding each removed feature back; keep only if val RMSE improves
    by more than ``tol_frac`` relative.
    """
    features = list(kept_features)
    readded, history = [], []

    _, metrics, _ = fit_fn(
        train_df, val_df, features, target=target, **fit_kwargs,
    )
    current_rmse = metrics["val_RMSE"]

    if verbose:
        print(
            f"  start: p={len(features)}  val_RMSE={current_rmse:.4f}  "
            f"candidates={removed_features}"
        )

    for i, f in enumerate(removed_features, start=1):
        if f in features:
            continue
        trial = features + [f]
        _, m, _ = fit_fn(
            train_df, val_df, trial, target=target, **fit_kwargs,
        )
        trial_rmse = m["val_RMSE"]
        delta = trial_rmse - current_rmse
        improved = trial_rmse < current_rmse * (1.0 - tol_frac)
        decision = "re-added" if improved else "reverted"
        history.append({
            "iteration": i,
            "feature": f,
            "val_RMSE_before": current_rmse,
            "val_RMSE_after": trial_rmse,
            "delta_RMSE": delta,
            "decision": decision,
        })
        if improved:
            features = trial
            readded.append(f)
            current_rmse = trial_rmse
            if verbose:
                print(
                    f"  re-add {f:<12} delta={delta:+.4f}  "
                    f"val_RMSE={trial_rmse:.4f}  [{decision}]"
                )
        elif verbose:
            print(
                f"  skip  {f:<12} delta={delta:+.4f}  "
                f"val_RMSE={trial_rmse:.4f}  [{decision}]"
            )

    _, final_metrics, _ = fit_fn(
        train_df, val_df, features, target=target, **fit_kwargs,
    )
    return features, readded, history, final_metrics


def scaling_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    fit_fn,
    methods=None,
    target="RUL",
    prefer_method=None,
    **fit_kwargs,
):
    """
    Compare scaling strategies with an otherwise-identical ``fit_fn``.

    ``prefer_method`` (e.g. ``"none"`` for trees, ``"standard"`` for NNs)
    wins on an effective tie (within 0.2% of best val RMSE).
    """
    if methods is None:
        methods = list(_SCALER_SWEEP_METHODS)

    rows = []
    for label, method in methods:
        _, m, t = fit_fn(
            train_df, val_df, feature_cols, target=target, method=method,
            **fit_kwargs,
        )
        rows.append({
            "strategy": label,
            "method": method,
            "val_RMSE": m["val_RMSE"],
            "val_MAE": m["val_MAE"],
            "val_R2": m["val_R2"],
            "train_RMSE": m["train_RMSE"],
            "train_time_s": t,
            "n_features": m["n_features"],
        })
    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "strategy"], ascending=[True, True]
    ).reset_index(drop=True)
    best_method = report.iloc[0]["method"]
    if prefer_method is not None:
        best_rmse = float(report.iloc[0]["val_RMSE"])
        pref_row = report.loc[report["method"] == prefer_method]
        if len(pref_row) and float(pref_row.iloc[0]["val_RMSE"]) <= best_rmse * 1.002:
            best_method = prefer_method
    return report, best_method
