"""
Reusable helpers for Random Forest RUL experiments on C-MAPSS.

Model-specific only. Shared prep lives elsewhere:
* ``utils.preprocessing`` — RUL / clip / ``get_scaler`` / ``RegimeStandardizer``
* ``utils.dataset`` — engine-grouped train/val split
* ``utils.evaluation`` — metrics + ``ExperimentTracker`` + shared
  parsimony / scaling helpers
* ``utils.constants`` — EDA column decisions

Do **not** import from ``linear_models_utils``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from utils import evaluation as ev
from utils.preprocessing import get_scaler

# Sklearn RF defaults we keep fixed unless a later experiment tunes them.
DEFAULT_RF_PARAMS = {
    "n_estimators": 100,
    "criterion": "squared_error",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "min_weight_fraction_leaf": 0.0,
    "max_features": 1.0,
    "max_leaf_nodes": None,
    "min_impurity_decrease": 0.0,
    "bootstrap": True,
    "oob_score": False,
    "ccp_alpha": 0.0,
    "max_samples": None,
}


def make_xy(df, feature_cols, target="RUL"):
    """Return (X DataFrame, y ndarray) for the given feature columns."""
    return ev.make_xy(df, feature_cols, target=target)


def build_pipeline(method=None, random_state=42, n_jobs=-1, **rf_kwargs):
    """
    Optional shared scaler -> ``RandomForestRegressor``.

    ``method`` is forwarded to ``get_scaler`` (``None`` / ``"none"`` = no scaling).
    ``**rf_kwargs`` override ``DEFAULT_RF_PARAMS``.
    """
    params = {**DEFAULT_RF_PARAMS, **rf_kwargs}
    params["random_state"] = random_state
    params["n_jobs"] = n_jobs
    rf = RandomForestRegressor(**params)

    steps = []
    scaler = get_scaler(method)
    if scaler is not None:
        steps.append(("scaler", scaler))
    steps.append(("rf", rf))
    return Pipeline(steps)


def fit_eval(
    train_df,
    val_df,
    feature_cols,
    target="RUL",
    method=None,
    random_state=42,
    n_jobs=-1,
    **rf_kwargs,
):
    """
    Fit RF (optional scaler) on ``feature_cols`` and score train + validation.

    Returns
    -------
    pipe : fitted Pipeline
    metrics : dict
    train_time_s : float
    """
    X_tr, y_tr = make_xy(train_df, feature_cols, target)
    X_va, y_va = make_xy(val_df, feature_cols, target)
    pipe = build_pipeline(
        method=method, random_state=random_state, n_jobs=n_jobs, **rf_kwargs
    )
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    train_time = time.perf_counter() - t0
    metrics = ev.evaluate_split(
        pipe, X_tr, y_tr, X_va, y_va, n_features=len(feature_cols)
    )
    return pipe, metrics, train_time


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
    **rf_kwargs,
):
    """
    Drop EDA-flagged columns one at a time under a parsimony rule.

    Drop if val RMSE stays within ``tol_frac`` of the current working RMSE;
    otherwise keep. Sequential — each decision updates the working set.
    """
    return ev.investigate_flagged_features(
        train_df, val_df, feature_cols, candidates,
        fit_fn=fit_eval, tol_frac=tol_frac, target=target, verbose=verbose,
        method=method, random_state=random_state, **rf_kwargs,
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
    **rf_kwargs,
):
    """
    Try adding each removed feature back; keep only if val RMSE improves
    by more than ``tol_frac`` relative (same rule as LR forward validation).
    """
    return ev.forward_validation(
        train_df, val_df, kept_features, removed_features,
        fit_fn=fit_eval, target=target, tol_frac=tol_frac, verbose=verbose,
        method=method, random_state=random_state, **rf_kwargs,
    )


def scaling_sweep(
    train_df,
    val_df,
    feature_cols,
    methods=None,
    target="RUL",
    random_state=42,
    **rf_kwargs,
):
    """
    Compare scaling strategies with otherwise-identical default RF.

    ``methods`` defaults to all shared scalers plus no scaling.
    """
    return ev.scaling_sweep(
        train_df, val_df, feature_cols,
        fit_fn=fit_eval, methods=methods, target=target,
        prefer_method="none", random_state=random_state, **rf_kwargs,
    )


def n_estimators_sweep(
    train_df,
    val_df,
    feature_cols,
    n_estimators_grid,
    method=None,
    target="RUL",
    random_state=42,
    **rf_kwargs,
):
    """
    One-parameter sweep: vary ``n_estimators``, keep other RF kwargs fixed.

    Returns
    -------
    report : DataFrame sorted by val_RMSE then n_estimators
    best_n : int
    best_pipe : fitted Pipeline at best_n
    """
    rows = []
    fitted = {}
    for n in n_estimators_grid:
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state, n_estimators=int(n), **rf_kwargs,
        )
        rows.append({
            "n_estimators": int(n),
            "train_time_s": t,
            **m,
        })
        fitted[int(n)] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "n_estimators"], ascending=[True, True]
    ).reset_index(drop=True)
    best_n = int(report.iloc[0]["n_estimators"])
    return report, best_n, fitted[best_n]


def max_depth_sweep(
    train_df,
    val_df,
    feature_cols,
    max_depth_grid,
    method=None,
    target="RUL",
    random_state=42,
    n_estimators=300,
    **rf_kwargs,
):
    """
    One-parameter sweep: vary ``max_depth``, keep other RF kwargs fixed.

    ``max_depth_grid`` may include ``None`` (unlimited depth).
    """
    rows = []
    fitted = {}
    for d in max_depth_grid:
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state, n_estimators=int(n_estimators),
            max_depth=d, **rf_kwargs,
        )
        # Use "unlimited" (not "None") so CSV round-trips don't become NaN in pandas.
        key = "unlimited" if d is None else int(d)
        rows.append({
            "max_depth": key,
            "max_depth_raw": d,
            "n_estimators": int(n_estimators),
            "train_time_s": t,
            **m,
        })
        fitted[key] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "max_depth"], ascending=[True, True]
    ).reset_index(drop=True)
    best_key = report.iloc[0]["max_depth"]
    best_depth = None if best_key == "unlimited" else int(best_key)
    return report, best_depth, fitted[best_key]


def min_samples_leaf_sweep(
    train_df,
    val_df,
    feature_cols,
    leaf_grid,
    method=None,
    target="RUL",
    random_state=42,
    n_estimators=300,
    max_depth=None,
    **rf_kwargs,
):
    """
    One-parameter sweep: vary ``min_samples_leaf``, keep other RF kwargs fixed.
    """
    rows = []
    fitted = {}
    for leaf in leaf_grid:
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state,
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(leaf),
            **rf_kwargs,
        )
        key = int(leaf)
        depth_label = "unlimited" if max_depth is None else int(max_depth)
        rows.append({
            "min_samples_leaf": key,
            "max_depth": depth_label,
            "n_estimators": int(n_estimators),
            "train_time_s": t,
            **m,
        })
        fitted[key] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "min_samples_leaf"], ascending=[True, True]
    ).reset_index(drop=True)
    best_leaf = int(report.iloc[0]["min_samples_leaf"])
    return report, best_leaf, fitted[best_leaf]


def min_samples_split_sweep(
    train_df,
    val_df,
    feature_cols,
    split_grid,
    method=None,
    target="RUL",
    random_state=42,
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    **rf_kwargs,
):
    """
    One-parameter sweep: vary ``min_samples_split``, keep other RF kwargs fixed.
    """
    rows = []
    fitted = {}
    for split in split_grid:
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state,
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(min_samples_leaf),
            min_samples_split=int(split),
            **rf_kwargs,
        )
        key = int(split)
        depth_label = "unlimited" if max_depth is None else int(max_depth)
        rows.append({
            "min_samples_split": key,
            "min_samples_leaf": int(min_samples_leaf),
            "max_depth": depth_label,
            "n_estimators": int(n_estimators),
            "train_time_s": t,
            **m,
        })
        fitted[key] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "min_samples_split"], ascending=[True, True]
    ).reset_index(drop=True)
    best_split = int(report.iloc[0]["min_samples_split"])
    return report, best_split, fitted[best_split]


def _max_features_label(mf):
    """Stable CSV / table label for a max_features value."""
    if mf is None:
        return "None"
    if isinstance(mf, str):
        return mf
    # floats like 1.0 -> "1.0" for readability
    return str(mf)


def max_features_sweep(
    train_df,
    val_df,
    feature_cols,
    max_features_grid,
    method=None,
    target="RUL",
    random_state=42,
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    min_samples_split=2,
    **rf_kwargs,
):
    """
    One-parameter sweep: vary ``max_features``, keep other RF kwargs fixed.

    ``max_features_grid`` entries may be str (``"sqrt"``, ``"log2"``), float
    fraction, int, or ``None``.
    """
    rows = []
    fitted = {}
    for mf in max_features_grid:
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state,
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(min_samples_leaf),
            min_samples_split=int(min_samples_split),
            max_features=mf,
            **rf_kwargs,
        )
        key = _max_features_label(mf)
        depth_label = "unlimited" if max_depth is None else int(max_depth)
        rows.append({
            "max_features": key,
            "max_features_raw": mf,
            "min_samples_split": int(min_samples_split),
            "min_samples_leaf": int(min_samples_leaf),
            "max_depth": depth_label,
            "n_estimators": int(n_estimators),
            "train_time_s": t,
            **m,
        })
        fitted[key] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "max_features"], ascending=[True, True]
    ).reset_index(drop=True)
    best_key = report.iloc[0]["max_features"]
    best_raw = report.iloc[0]["max_features_raw"]
    return report, best_raw, fitted[best_key]


def _max_samples_label(ms):
    """Stable CSV / table label for a max_samples value."""
    if ms is None:
        return "all"  # sklearn default: draw n_samples (avoid pandas NaN for None)
    return str(ms)


def max_samples_sweep(
    train_df,
    val_df,
    feature_cols,
    max_samples_grid,
    method=None,
    target="RUL",
    random_state=42,
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    min_samples_split=2,
    max_features=1.0,
    bootstrap=True,
    **rf_kwargs,
):
    """
    One-parameter sweep: vary ``max_samples`` (requires ``bootstrap=True``).

    Grid entries may be ``None`` (all rows), a float in (0, 1], or an int.
    """
    if not bootstrap:
        raise ValueError("max_samples only applies when bootstrap=True")

    rows = []
    fitted = {}
    for ms in max_samples_grid:
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state,
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(min_samples_leaf),
            min_samples_split=int(min_samples_split),
            max_features=max_features,
            bootstrap=True,
            max_samples=ms,
            **rf_kwargs,
        )
        key = _max_samples_label(ms)
        depth_label = "unlimited" if max_depth is None else int(max_depth)
        rows.append({
            "max_samples": key,
            "max_samples_raw": ms,
            "max_features": _max_features_label(max_features),
            "min_samples_split": int(min_samples_split),
            "min_samples_leaf": int(min_samples_leaf),
            "max_depth": depth_label,
            "n_estimators": int(n_estimators),
            "train_time_s": t,
            **m,
        })
        fitted[key] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "max_samples"], ascending=[True, True]
    ).reset_index(drop=True)
    best_key = str(report.iloc[0]["max_samples"])
    # Reconstruct raw value (None becomes NaN inside DataFrame)
    if best_key == "all":
        best_raw = None
    else:
        best_raw = float(best_key) if "." in best_key else int(best_key)
    return report, best_raw, fitted[best_key]


def bootstrap_sweep(
    train_df,
    val_df,
    feature_cols,
    bootstrap_grid=(True, False),
    method=None,
    target="RUL",
    random_state=42,
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    min_samples_split=2,
    max_features=1.0,
    max_samples=None,
    **rf_kwargs,
):
    """
    Sweep ``bootstrap`` in {{True, False}}.

    When ``bootstrap=False``, sklearn forbids ``max_samples`` — it is forced
    to ``None``. When ``bootstrap=True``, ``max_samples`` from the caller is used.
    """
    rows = []
    fitted = {}
    for boot in bootstrap_grid:
        ms = max_samples if boot else None
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state,
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(min_samples_leaf),
            min_samples_split=int(min_samples_split),
            max_features=max_features,
            bootstrap=bool(boot),
            max_samples=ms,
            **rf_kwargs,
        )
        key = bool(boot)
        depth_label = "unlimited" if max_depth is None else int(max_depth)
        rows.append({
            "bootstrap": key,
            "max_samples_used": _max_samples_label(ms),
            "max_features": _max_features_label(max_features),
            "min_samples_split": int(min_samples_split),
            "min_samples_leaf": int(min_samples_leaf),
            "max_depth": depth_label,
            "n_estimators": int(n_estimators),
            "train_time_s": t,
            **m,
        })
        fitted[key] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "bootstrap"], ascending=[True, False]
    ).reset_index(drop=True)
    best_boot = bool(report.iloc[0]["bootstrap"])
    return report, best_boot, fitted[best_boot]


def criterion_sweep(
    train_df,
    val_df,
    feature_cols,
    criterion_grid,
    method=None,
    target="RUL",
    random_state=42,
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    min_samples_split=2,
    max_features=1.0,
    max_samples=None,
    bootstrap=True,
    **rf_kwargs,
):
    """
    One-parameter sweep: vary ``criterion`` for ``RandomForestRegressor``.

    Typical regression options: ``squared_error``, ``absolute_error``,
    ``friedman_mse`` (and optionally ``poisson`` for non-negative targets).
    """
    rows = []
    fitted = {}
    for crit in criterion_grid:
        # max_samples only valid with bootstrap=True
        ms = max_samples if bootstrap else None
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state,
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(min_samples_leaf),
            min_samples_split=int(min_samples_split),
            max_features=max_features,
            bootstrap=bool(bootstrap),
            max_samples=ms,
            criterion=str(crit),
            **rf_kwargs,
        )
        key = str(crit)
        depth_label = "unlimited" if max_depth is None else int(max_depth)
        rows.append({
            "criterion": key,
            "bootstrap": bool(bootstrap),
            "max_samples_used": _max_samples_label(ms),
            "max_features": _max_features_label(max_features),
            "min_samples_split": int(min_samples_split),
            "min_samples_leaf": int(min_samples_leaf),
            "max_depth": depth_label,
            "n_estimators": int(n_estimators),
            "train_time_s": t,
            **m,
        })
        fitted[key] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "criterion"], ascending=[True, True]
    ).reset_index(drop=True)
    best_crit = str(report.iloc[0]["criterion"])
    return report, best_crit, fitted[best_crit]


def ccp_alpha_sweep(
    train_df,
    val_df,
    feature_cols,
    ccp_alpha_grid,
    method=None,
    target="RUL",
    random_state=42,
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    min_samples_split=2,
    max_features=1.0,
    max_samples=None,
    bootstrap=True,
    criterion="squared_error",
    **rf_kwargs,
):
    """
    One-parameter sweep: vary ``ccp_alpha`` (Minimal Cost-Complexity Pruning).
    """
    rows = []
    fitted = {}
    for alpha in ccp_alpha_grid:
        ms = max_samples if bootstrap else None
        pipe, m, t = fit_eval(
            train_df, val_df, feature_cols, target=target, method=method,
            random_state=random_state,
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(min_samples_leaf),
            min_samples_split=int(min_samples_split),
            max_features=max_features,
            bootstrap=bool(bootstrap),
            max_samples=ms,
            criterion=str(criterion),
            ccp_alpha=float(alpha),
            **rf_kwargs,
        )
        key = float(alpha)
        depth_label = "unlimited" if max_depth is None else int(max_depth)
        rows.append({
            "ccp_alpha": key,
            "criterion": str(criterion),
            "bootstrap": bool(bootstrap),
            "max_samples_used": _max_samples_label(ms),
            "max_features": _max_features_label(max_features),
            "min_samples_split": int(min_samples_split),
            "min_samples_leaf": int(min_samples_leaf),
            "max_depth": depth_label,
            "n_estimators": int(n_estimators),
            "train_time_s": t,
            **m,
        })
        fitted[key] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "ccp_alpha"], ascending=[True, True]
    ).reset_index(drop=True)
    best_alpha = float(report.iloc[0]["ccp_alpha"])
    return report, best_alpha, fitted[best_alpha]


def rank_param_candidates(
    report: pd.DataFrame,
    top_k: int | None = None,
    val_tol_frac: float = 0.015,
) -> pd.DataFrame:
    """
    Rank hyperparameter candidates with **val_RMSE first**, then overfit gap.

    ``gap = val_RMSE - train_RMSE``. Among configs within ``val_tol_frac`` of
    the best val_RMSE, smaller gap ranks higher (less overfit). Also flags
    high-val, large-gap, and underfit-ish rows for inspection.

    Returns a copy sorted best→worst with ``rank``, ``gap``, ``competitive``,
    ``flag``. If ``top_k`` is set, only the first ``top_k`` rows are returned.
    """
    if report is None or len(report) == 0:
        return pd.DataFrame()

    df = report.copy()
    df["gap"] = df["val_RMSE"].astype(float) - df["train_RMSE"].astype(float)
    best_val = float(df["val_RMSE"].min())
    df["competitive"] = df["val_RMSE"].astype(float) <= best_val * (1.0 + val_tol_frac)

    df = df.sort_values(
        ["competitive", "val_RMSE", "gap", "train_RMSE"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    comp = df.loc[df["competitive"]]
    gap_ref = float(comp["gap"].median()) if len(comp) else float(df["gap"].median())

    def _flag(r):
        val = float(r["val_RMSE"])
        gap = float(r["gap"])
        tr = float(r["train_RMSE"])
        if val > best_val * (1.0 + 2.0 * val_tol_frac):
            return "high_val"
        if gap > max(2.0, gap_ref * 1.5):
            return "overfit_gap"
        if tr > best_val * 0.95 and val > best_val * (1.0 + val_tol_frac):
            return "underfit_ish"
        return "ok"

    df["flag"] = df.apply(_flag, axis=1)
    if top_k is not None:
        df = df.head(int(top_k)).copy()
    return df


def pick_balanced_best(report: pd.DataFrame, val_tol_frac: float = 0.015) -> pd.Series:
    """
    Return the top-ranked row from :func:`rank_param_candidates`.

    Prefers ``flag == "ok"`` (not high_val / overfit_gap / underfit_ish) when
    any such row exists; otherwise falls back to the overall top rank.
    """
    ranked = rank_param_candidates(report, val_tol_frac=val_tol_frac)
    if len(ranked) == 0:
        raise ValueError("empty report")
    ok = ranked.loc[ranked["flag"] == "ok"]
    return (ok if len(ok) else ranked).iloc[0]


def refined_grid_search(
    train_df,
    val_df,
    feature_cols,
    param_grid: dict,
    method=None,
    target="RUL",
    random_state=42,
    top_k: int = 10,
    val_tol_frac: float = 0.015,
    **fixed_rf_kwargs,
):
    """
    Cartesian product over refined ``param_grid`` lists, then rank by val_RMSE
    + overfit gap.

    Expected keys (any subset; missing keys use ``fixed_rf_kwargs`` / defaults):
    ``n_estimators``, ``max_depth``, ``min_samples_leaf``, ``min_samples_split``,
    ``max_features``, ``max_samples``, ``bootstrap``, ``criterion``, ``ccp_alpha``.

    Returns
    -------
    report : DataFrame of all combos (unsorted raw metrics)
    ranked : DataFrame from :func:`rank_param_candidates` (optionally top_k)
    best_params : dict of RF kwargs for the balanced best row
    best_pipe : fitted Pipeline at best_params
    """
    from itertools import product

    keys = list(param_grid.keys())
    if not keys:
        raise ValueError("param_grid is empty")

    combos = list(product(*[list(param_grid[k]) for k in keys]))
    rows = []
    fitted = {}

    for i, vals in enumerate(combos):
        params = dict(zip(keys, vals))
        kwargs = {**fixed_rf_kwargs, **params}
        boot = bool(kwargs.get("bootstrap", True))
        if not boot:
            kwargs["max_samples"] = None

        pipe, m, t = fit_eval(
            train_df,
            val_df,
            feature_cols,
            target=target,
            method=method,
            random_state=random_state,
            **kwargs,
        )

        rows.append({
            "combo_id": i,
            "n_estimators": int(kwargs.get("n_estimators", DEFAULT_RF_PARAMS["n_estimators"])),
            "max_depth": (
                "unlimited"
                if kwargs.get("max_depth", None) is None
                else int(kwargs["max_depth"])
            ),
            "min_samples_leaf": int(kwargs.get("min_samples_leaf", 1)),
            "min_samples_split": int(kwargs.get("min_samples_split", 2)),
            "max_features": _max_features_label(kwargs.get("max_features", 1.0)),
            "max_samples": _max_samples_label(
                None if not boot else kwargs.get("max_samples", None)
            ),
            "bootstrap": boot,
            "criterion": str(kwargs.get("criterion", "squared_error")),
            "ccp_alpha": float(kwargs.get("ccp_alpha", 0.0)),
            "train_time_s": t,
            **m,
        })
        fitted[i] = (pipe, params)

    report = pd.DataFrame(rows)
    ranked = rank_param_candidates(report, top_k=None, val_tol_frac=val_tol_frac)
    best_row = pick_balanced_best(report, val_tol_frac=val_tol_frac)
    best_id = int(best_row["combo_id"])
    best_pipe, best_params = fitted[best_id]

    # Top table: ok rows first (same selection rule), then fill to top_k
    ok = ranked.loc[ranked["flag"] == "ok"]
    preferred = ok if len(ok) else ranked
    if top_k is not None:
        ranked_out = preferred.head(int(top_k)).copy()
        if len(ranked_out) < int(top_k):
            extra = ranked.loc[~ranked.index.isin(ranked_out.index)].head(
                int(top_k) - len(ranked_out)
            )
            ranked_out = pd.concat([ranked_out, extra], axis=0)
    else:
        ranked_out = preferred
    return report, ranked_out, dict(best_params), best_pipe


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
    **rf_kwargs,
):
    """Fit + evaluate + log one RF experiment."""
    pipe, metrics, t = fit_eval(
        train_df, val_df, feature_cols, target=target, method=method,
        random_state=random_state, **rf_kwargs,
    )
    rec = tracker.log(
        dataset, name, metrics, hypothesis=hypothesis,
        decision=decision, notes=notes, train_time_s=t,
    )
    return pipe, metrics, rec


# ---------------------------------------------------------------------------
# Save / load / official-test helpers.
# Added at the end of the module; nothing above this line was changed.
# ---------------------------------------------------------------------------

def normalize_rf_params(params: dict) -> dict:
    """Clean a hand-written (or report-row) dict of RF constructor kwargs.

    * ``...`` (Ellipsis) means "not filled in yet" -> ``ValueError``.
    * ``max_depth`` of ``"unlimited"`` / ``"None"`` -> ``None``.
    * ``max_samples`` / ``max_features`` of ``"all"`` / ``"None"`` -> ``None``;
      numeric strings such as ``"0.5"`` -> numbers; ``"sqrt"`` / ``"log2"`` kept.
    * Whole-number floats (``300.0``) -> ``int`` for count-like params.
    * ``bootstrap=False`` forces ``max_samples=None`` (sklearn rejects both).
    """
    out = dict(params)
    unfilled = [k for k, v in out.items() if v is ...]
    if unfilled:
        raise ValueError(f"fill these RF params first: {unfilled}")

    if out.get("max_depth") in ("unlimited", "None"):
        out["max_depth"] = None
    for key in ("max_samples", "max_features"):
        v = out.get(key)
        if isinstance(v, str):
            if v in ("all", "None"):
                out[key] = None
            elif v not in ("sqrt", "log2"):
                out[key] = float(v)
    for key in ("n_estimators", "max_depth", "min_samples_leaf",
                "min_samples_split", "max_leaf_nodes"):
        v = out.get(key)
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            out[key] = int(v)
    if "bootstrap" in out:
        out["bootstrap"] = bool(out["bootstrap"])
        if not out["bootstrap"]:
            out["max_samples"] = None
    return out


def fit_top1_model(
    train_df,
    val_df,
    feature_cols,
    params,
    method=None,
    target="RUL",
    random_state=42,
    n_jobs=-1,
):
    """Fit one chosen RF config (``params`` dict) and score train + val.

    Same as :func:`fit_eval`, but ``params`` is cleaned by
    :func:`normalize_rf_params` first. Returns ``(pipe, metrics, train_time_s)``.
    """
    p = normalize_rf_params(params)
    return fit_eval(
        train_df, val_df, feature_cols, target=target, method=method,
        random_state=random_state, n_jobs=n_jobs, **p,
    )


def save_top1_model(path, pipe, feature_cols, params, regime_std=None,
                    method=None, metrics=None):
    """Save the whole fitted pipeline + metadata into the folder ``path``.

    * ``model.joblib`` - the full Pipeline (so a scaler step, if any, is kept).
    * ``meta.joblib``  - feature_cols, params, scaling method, regime_std
      (``None`` for single-regime datasets) and optional val metrics.
    """
    from pathlib import Path
    import joblib

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path / "model.joblib", compress=3)
    meta = {
        "feature_cols": list(feature_cols),
        "params": normalize_rf_params(params),
        "method": method,
        "regime_std": regime_std,
        "val_metrics": metrics,
    }
    joblib.dump(meta, path / "meta.joblib")
    return path


def load_top1_model(path):
    """Load a folder written by :func:`save_top1_model`. Returns ``(pipe, meta)``."""
    from pathlib import Path
    import joblib

    path = Path(path)
    pipe = joblib.load(path / "model.joblib")
    meta = joblib.load(path / "meta.joblib")
    return pipe, meta


def last_cycle_rows(df):
    """One row per engine: the last observed cycle (official C-MAPSS test)."""
    idx = df.groupby("unit", sort=True)["cycle"].idxmax()
    return df.loc[idx].sort_values("unit").reset_index(drop=True)


def test_last_cycle(pipe, test_df, feature_cols, target="RUL") -> dict:
    """Official test: last cycle per engine. Returns ``{"RMSE", "NASA"}``.

    ``test_df`` must already have the same preprocessing as training
    (clipped RUL, and ``regime_std.transform`` if the model used one).
    """
    last = last_cycle_rows(test_df)
    X, y = make_xy(last, feature_cols, target)
    pred = pipe.predict(X)
    return {"RMSE": float(ev.rmse(y, pred)), "NASA": float(ev.nasa_score(y, pred))}


def test_rmse_last_cycle(pipe, test_df, feature_cols, target="RUL") -> float:
    """Official-test RMSE only (same as the XGBoost helper of the same name)."""
    return test_last_cycle(pipe, test_df, feature_cols, target)["RMSE"]
