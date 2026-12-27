"""
Reusable helpers for the Linear Models experimentation workflow on
C-MAPSS RUL.

These functions encapsulate the *repeatable* mechanics of the controlled
experiments (diagnostics, backward elimination, forward validation, and
polynomial feature generation) so the notebook stays focused on hypotheses,
results and decisions rather than boilerplate.

Shared prep lives elsewhere:
* ``utils.preprocessing`` — RUL / clip / scaling / regime
* ``utils.dataset`` — engine-grouped train/val split
* ``utils.evaluation`` — metrics + shared parsimony helpers

Design notes
------------
* Scaling is fit on the training split only (via the shared preprocessing
  scaler inside the sklearn Pipeline).
* **Fast, exact VIF.** VIF is computed from the inverse of the predictor
  correlation matrix (VIF_i = (R^-1)_ii). This is exact and orders of
  magnitude faster than one OLS-per-feature, which matters once interaction
  terms explode the feature count.
* **p-values via statsmodels OLS**, always used *together* with VIF and
  validation performance — never in isolation.
"""

from __future__ import annotations

import time
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from sklearn.pipeline import Pipeline

from utils import evaluation as ev
from utils.preprocessing import get_scaler


def make_xy(df, feature_cols, target="RUL"):
    """Return (X DataFrame, y ndarray) for the given feature columns."""
    return ev.make_xy(df, feature_cols, target=target)


# ----------------------------------------------------------------------
# Model fitting / evaluation
# ----------------------------------------------------------------------
def _with_scaler(estimator, method="standard", step_name=None):
    """Shared scaler (``get_scaler``) + estimator. Internal glue only."""
    steps = []
    scaler = get_scaler(method)
    if scaler is not None:
        steps.append(("scaler", scaler))
    name = step_name or type(estimator).__name__.lower()
    steps.append((name, estimator))
    return Pipeline(steps)


def build_pipeline(method="standard", **kwargs):
    """
    OLS: shared scaler -> ``LinearRegression``.

    ``**kwargs`` forwarded to ``LinearRegression`` (future-proof).
    """
    return _with_scaler(
        LinearRegression(**kwargs), method=method, step_name="lr"
    )


def build_ridge_pipeline(method="standard", alpha=1.0, **kwargs):
    """
    Ridge: shared scaler -> ``Ridge(alpha=..., **kwargs)``.

    Tune ``alpha`` now; pass any other Ridge kwargs later (``tol``,
    ``solver``, ``random_state``, …).
    """
    return _with_scaler(
        Ridge(alpha=float(alpha), **kwargs), method=method, step_name="ridge"
    )


def build_lasso_pipeline(method="standard", alpha=1.0, max_iter=5000, **kwargs):
    """
    Lasso: shared scaler -> ``Lasso(alpha=..., **kwargs)``.

    Tune ``alpha`` now; pass any other Lasso kwargs later (``tol``,
    ``selection``, ``random_state``, …).
    """
    return _with_scaler(
        Lasso(alpha=float(alpha), max_iter=int(max_iter), **kwargs),
        method=method,
        step_name="lasso",
    )


def build_elasticnet_pipeline(
    method="standard",
    alpha=1.0,
    l1_ratio=0.5,
    max_iter=5000,
    **kwargs,
):
    """
    Elastic Net: shared scaler -> ``ElasticNet(alpha=..., l1_ratio=..., **kwargs)``.

    Tune ``alpha`` / ``l1_ratio`` now; pass any other ElasticNet kwargs later.
    """
    return _with_scaler(
        ElasticNet(
            alpha=float(alpha),
            l1_ratio=float(l1_ratio),
            max_iter=int(max_iter),
            **kwargs,
        ),
        method=method,
        step_name="elasticnet",
    )


def fit_eval(train_df, val_df, feature_cols, target="RUL", method="standard"):
    """
    Fit a Linear Regression pipeline on ``feature_cols`` and score both splits.

    Parameters
    ----------
    method : str or None
        Scaling method for ``build_pipeline`` (default ``"standard"``).

    Returns
    -------
    pipe : fitted sklearn Pipeline
    metrics : dict  (train_*/val_* RMSE, MAE, R2, Adj_R2, n_features)
    train_time_s : float
    """
    X_tr, y_tr = make_xy(train_df, feature_cols, target)
    X_va, y_va = make_xy(val_df, feature_cols, target)
    pipe = build_pipeline(method=method)
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    train_time = time.perf_counter() - t0
    metrics = ev.evaluate_split(pipe, X_tr, y_tr, X_va, y_va,
                                n_features=len(feature_cols))
    return pipe, metrics, train_time


# ----------------------------------------------------------------------
# Multicollinearity & significance diagnostics
# ----------------------------------------------------------------------
def _scaled_matrix(train_df, feature_cols):
    """Standardised training design matrix via shared ``get_scaler``."""
    scaler = get_scaler("standard").fit(train_df[feature_cols])
    return pd.DataFrame(scaler.transform(train_df[feature_cols]),
                        columns=feature_cols, index=train_df.index)


def compute_vif(train_df, feature_cols):
    """
    Variance Inflation Factor per feature, computed exactly from the inverse
    of the predictor correlation matrix (fast even for 100+ features).

    Returns a DataFrame sorted by descending VIF. A pseudo-inverse is used so
    perfectly collinear feature sets degrade gracefully instead of raising.
    """
    Xs = _scaled_matrix(train_df, feature_cols).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(Xs, rowvar=False)
    corr = np.atleast_2d(np.nan_to_num(corr, nan=0.0))
    try:
        inv = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(corr)
    vif = np.diag(inv)
    out = (pd.DataFrame({"feature": feature_cols, "VIF": vif})
           .sort_values("VIF", ascending=False)
           .reset_index(drop=True))
    return out


def ols_pvalues(train_df, feature_cols, target="RUL"):
    """
    OLS p-value per feature (on the standardised design, with intercept).

    Returned as a Series indexed by feature (intercept dropped), so callers
    can pick the least-significant term directly.
    """
    Xs = _scaled_matrix(train_df, feature_cols)
    Xc = sm.add_constant(Xs, has_constant="add")
    y = train_df[target].to_numpy()
    model = sm.OLS(y, Xc).fit()
    pvals = model.pvalues.drop(labels=["const"], errors="ignore")
    return pvals


def high_correlation_pairs(train_df, feature_cols, threshold=0.9):
    """
    List feature pairs whose |Pearson correlation| exceeds ``threshold``.

    Flags redundancy that VIF then quantifies. Returns a DataFrame sorted by
    descending |correlation|.
    """
    corr = train_df[feature_cols].corr().abs()
    rows = []
    for a, b in combinations(feature_cols, 2):
        c = corr.loc[a, b]
        if c >= threshold:
            rows.append({"feature_a": a, "feature_b": b, "abs_corr": c})
    return (pd.DataFrame(rows)
            .sort_values("abs_corr", ascending=False)
            .reset_index(drop=True))


# ----------------------------------------------------------------------
# Flagged-feature investigation (parsimony rule)
# ----------------------------------------------------------------------
def prefer_simpler(rmse_before, rmse_after, tol_frac=0.002):
    """
    Return True if ``rmse_after`` is not meaningfully worse than ``rmse_before``.

    Used to prefer a simpler model when the validation hit is within
    ``tol_frac`` (default 0.2%) of the previous RMSE.
    """
    return ev.prefer_simpler(rmse_before, rmse_after, tol_frac=tol_frac)


def investigate_flagged_features(
    train_df,
    val_df,
    feature_cols,
    candidates,
    tol_frac=0.002,
    target="RUL",
    verbose=True,
):
    """
    Validate EDA-flagged columns one at a time with a parsimony rule.

    For each candidate still in the working set: fit without it and **drop**
    it if val RMSE does not get meaningfully worse (within ``tol_frac`` of the
    *current* working RMSE). Otherwise keep it. Sequential updates so each
    decision is compared to the previous accepted feature set.

    Returns
    -------
    report : pandas.DataFrame
        Per-candidate with/without RMSE, delta, decision.
    kept_features : list[str]
        Feature list after applying accepted removals.
    dropped : list[str]
        Columns removed under the parsimony rule.
    """
    return ev.investigate_flagged_features(
        train_df, val_df, feature_cols, candidates,
        fit_fn=fit_eval, tol_frac=tol_frac, target=target, verbose=verbose,
    )


# ----------------------------------------------------------------------
# Backward elimination
# ----------------------------------------------------------------------
def backward_elimination(train_df, val_df, feature_cols, target="RUL",
                         p_threshold=0.05, tol_frac=0.002, verbose=False):
    """
    p-value-driven backward elimination with a validation-performance guard.

    At each step the least-significant feature (highest p-value above
    ``p_threshold``) is *tentatively* removed and the model refit:

    * if validation RMSE does not get meaningfully worse
      (``prefer_simpler`` / ``tol_frac``) the removal is **accepted**;
    * otherwise the feature is **protected** and the search continues.

    Per-iteration actions are returned in ``history`` (no duplicate console
    report). ``verbose`` is kept for API compatibility and is ignored.

    Returns
    -------
    kept : list[str]
    removed : list[str]
    history : list[dict]
        Columns: iteration, feature, p_value, val_RMSE_before,
        val_RMSE_after, delta_RMSE, decision (``removed`` / ``protected``).
    final_metrics : dict
    """
    features = list(feature_cols)
    removed, protected, history = [], set(), []

    _, metrics, _ = fit_eval(train_df, val_df, features, target)
    current_rmse = metrics["val_RMSE"]
    step = 0

    while True:
        pvals = ols_pvalues(train_df, features, target)
        candidates = pvals[[f for f in features if f not in protected]]
        candidates = candidates[candidates > p_threshold]
        if candidates.empty:
            break
        worst = candidates.idxmax()
        worst_p = float(candidates.max())

        trial = [f for f in features if f != worst]
        _, m, _ = fit_eval(train_df, val_df, trial, target)
        trial_rmse = m["val_RMSE"]

        accept = prefer_simpler(current_rmse, trial_rmse, tol_frac)
        step += 1
        history.append({
            "iteration": step,
            "feature": worst,
            "p_value": worst_p,
            "val_RMSE_before": current_rmse,
            "val_RMSE_after": trial_rmse,
            "delta_RMSE": trial_rmse - current_rmse,
            "decision": "removed" if accept else "protected",
        })
        if accept:
            features = trial
            removed.append(worst)
            current_rmse = trial_rmse
        else:
            protected.add(worst)

    _, final_metrics, _ = fit_eval(train_df, val_df, features, target)
    return features, removed, history, final_metrics


# ----------------------------------------------------------------------
# Forward validation (re-test removed features one at a time)
# ----------------------------------------------------------------------
def forward_validation(train_df, val_df, kept_features, removed_features,
                       target="RUL", tol_frac=0.002, verbose=False):
    """
    Add each removed feature back one at a time; keep it only if it yields a
    meaningful validation-RMSE improvement (> ``tol_frac`` relative).

    Per-iteration actions are returned in ``history`` (no duplicate console
    report). ``verbose`` is kept for API compatibility and is ignored.

    Returns
    -------
    features : list[str]
    readded : list[str]
    history : list[dict]
        Columns: iteration, feature, val_RMSE_before, val_RMSE_after,
        delta_RMSE, decision (``re-added`` / ``reverted``).
    final_metrics : dict
    """
    return ev.forward_validation(
        train_df, val_df, kept_features, removed_features,
        fit_fn=fit_eval, target=target, tol_frac=tol_frac, verbose=False,
    )


# ----------------------------------------------------------------------
# Feature engineering (generated on raw features; the pipeline scales later)
# ----------------------------------------------------------------------
def _augment(train_df, val_df, new_train_cols, new_val_cols):
    """Concatenate generated columns in one shot (avoids fragmentation)."""
    tr = pd.concat([train_df, pd.DataFrame(new_train_cols,
                                           index=train_df.index)], axis=1)
    va = pd.concat([val_df, pd.DataFrame(new_val_cols,
                                         index=val_df.index)], axis=1)
    return tr, va


def add_interaction_features(train_df, val_df, base_features):
    """
    Add pairwise interaction terms (a*b) for every pair in ``base_features``.

    Products are row-wise (no fitting) so applying the identical transform to
    train and validation introduces no leakage. Returns new frames and the
    list of created column names.
    """
    tr_new, va_new, new_cols = {}, {}, []
    for a, b in combinations(base_features, 2):
        name = f"{a}*{b}"
        tr_new[name] = train_df[a].to_numpy() * train_df[b].to_numpy()
        va_new[name] = val_df[a].to_numpy() * val_df[b].to_numpy()
        new_cols.append(name)
    tr, va = _augment(train_df, val_df, tr_new, va_new)
    return tr, va, new_cols


def add_squared_features(train_df, val_df, base_features):
    """Add squared terms (a^2) for every feature in ``base_features``."""
    tr_new, va_new, new_cols = {}, {}, []
    for a in base_features:
        name = f"{a}^2"
        tr_new[name] = train_df[a].to_numpy() ** 2
        va_new[name] = val_df[a].to_numpy() ** 2
        new_cols.append(name)
    tr, va = _augment(train_df, val_df, tr_new, va_new)
    return tr, va, new_cols


def add_cubic_features(train_df, val_df, base_features):
    """Add cubic terms (a^3) for every feature in ``base_features``."""
    tr_new, va_new, new_cols = {}, {}, []
    for a in base_features:
        name = f"{a}^3"
        tr_new[name] = train_df[a].to_numpy() ** 3
        va_new[name] = val_df[a].to_numpy() ** 3
        new_cols.append(name)
    tr, va = _augment(train_df, val_df, tr_new, va_new)
    return tr, va, new_cols


# ----------------------------------------------------------------------
# One-call experiment convenience
# ----------------------------------------------------------------------
def build_design_from_names(df, feature_names):
    """
    Reconstruct a design matrix from feature *names*, supporting engineered
    terms encoded in the name:

    * ``"a*b"``  -> interaction (product of columns a and b)
    * ``"a^2"``  -> squared term
    * ``"a^3"``  -> cubic term
    * ``"a"``    -> raw column

    All base columns referenced must already exist in ``df`` (e.g. after any
    regime standardisation). This is the single source of truth used both
    during experimentation and at inference time, guaranteeing the saved
    model sees exactly the features it was trained on.
    """
    cols = {}
    for name in feature_names:
        if "*" in name:
            a, b = name.split("*")
            cols[name] = df[a].to_numpy() * df[b].to_numpy()
        elif name.endswith("^2"):
            a = name[:-2]
            cols[name] = df[a].to_numpy() ** 2
        elif name.endswith("^3"):
            a = name[:-2]
            cols[name] = df[a].to_numpy() ** 3
        else:
            cols[name] = df[name].to_numpy()
    return pd.DataFrame(cols, index=df.index)


class LinearRULModel:
    """
    Self-contained, saveable RUL model bundle.

    Encapsulates every decision made during experimentation so the artefact
    can score raw C-MAPSS frames end-to-end:

    * ``clip_value``       — RUL cap used for the target (context only).
    * ``regime_std``       — fitted RegimeStandardizer or None.
    * ``final_features``   — selected feature names (may include a*b, a^2).
    * ``pipeline``         — ``build_pipeline(method=...)`` (default standard).

    Use :meth:`fit` to train on a labelled frame and :meth:`predict` on any
    frame with the raw sensor/op columns.
    """

    def __init__(self, final_features, regime_std=None, clip_value=None):
        self.final_features = list(final_features)
        self.regime_std = regime_std
        self.clip_value = clip_value
        self.pipeline = build_pipeline()

    def _design(self, df):
        base = self.regime_std.transform(df) if self.regime_std is not None else df
        return build_design_from_names(base, self.final_features)

    def fit(self, df, target="RUL"):
        X = self._design(df)
        y = df[target].to_numpy()
        self.pipeline.fit(X, y)
        return self

    def predict(self, df):
        return self.pipeline.predict(self._design(df))


def run_experiment(tracker, dataset, name, train_df, val_df, feature_cols,
                   hypothesis="", decision="", notes="", target="RUL"):
    """
    Fit + evaluate + log one experiment in a single call.

    Returns (pipe, metrics, record) so the caller can inspect coefficients
    and deltas immediately.
    """
    pipe, metrics, t = fit_eval(train_df, val_df, feature_cols, target)
    rec = tracker.log(dataset, name, metrics, hypothesis=hypothesis,
                      decision=decision, notes=notes, train_time_s=t)
    return pipe, metrics, rec


# ----------------------------------------------------------------------
# Ridge (alpha sweep)
# ----------------------------------------------------------------------
def ridge_alpha_sweep(
    train_df,
    val_df,
    feature_names,
    alphas,
    target="RUL",
    method="standard",
):
    """
    Fit Ridge for each ``alpha`` on engineered feature names and score both splits.

    Feature columns may include interaction / polynomial names; they are
    reconstructed with ``build_design_from_names`` (same as the LR final model).

    Returns
    -------
    report : pandas.DataFrame
        One row per alpha with train_*/val_* metrics and n_features.
    best_alpha : float
        Alpha with lowest validation RMSE (ties -> smaller alpha).
    best_pipe : fitted Pipeline
        Pipeline trained at ``best_alpha``.
    """
    X_tr = build_design_from_names(train_df, feature_names)
    y_tr = train_df[target].to_numpy()
    X_va = build_design_from_names(val_df, feature_names)
    y_va = val_df[target].to_numpy()
    n_features = len(feature_names)

    rows = []
    fitted = {}
    for a in alphas:
        pipe = build_ridge_pipeline(method=method, alpha=a)
        pipe.fit(X_tr, y_tr)
        m = ev.evaluate_split(pipe, X_tr, y_tr, X_va, y_va,
                              n_features=n_features)
        rows.append({"alpha": float(a), **m})
        fitted[float(a)] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "alpha"], ascending=[True, True]
    ).reset_index(drop=True)
    best_alpha = float(report.iloc[0]["alpha"])
    return report, best_alpha, fitted[best_alpha]


# ----------------------------------------------------------------------
# Lasso (alpha sweep)
# ----------------------------------------------------------------------

def lasso_alpha_sweep(
    train_df,
    val_df,
    feature_names,
    alphas,
    target="RUL",
    method="standard",
):
    """
    Fit Lasso for each ``alpha`` on engineered feature names and score both splits.

    Feature columns may include interaction / polynomial names; they are
    reconstructed with ``build_design_from_names`` (same as the LR final model).

    Returns
    -------
    report : pandas.DataFrame
        One row per alpha with train_*/val_* metrics and n_features.
    best_alpha : float
        Alpha with lowest validation RMSE (ties -> smaller alpha).
    best_pipe : fitted Pipeline
        Pipeline trained at ``best_alpha``.
    """
    X_tr = build_design_from_names(train_df, feature_names)
    y_tr = train_df[target].to_numpy()
    X_va = build_design_from_names(val_df, feature_names)
    y_va = val_df[target].to_numpy()
    n_features = len(feature_names)

    rows = []
    fitted = {}
    for a in alphas:
        pipe = build_lasso_pipeline(method=method, alpha=a)
        pipe.fit(X_tr, y_tr)
        m = ev.evaluate_split(pipe, X_tr, y_tr, X_va, y_va,
                              n_features=n_features)
        rows.append({"alpha": float(a), **m})
        fitted[float(a)] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "alpha"], ascending=[True, True]
    ).reset_index(drop=True)
    best_alpha = float(report.iloc[0]["alpha"])
    return report, best_alpha, fitted[best_alpha]


# ----------------------------------------------------------------------
# Elastic Net (alpha sweep; l1_ratio fixed for coarse pass)
# ----------------------------------------------------------------------

def elasticnet_alpha_sweep(
    train_df,
    val_df,
    feature_names,
    alphas,
    target="RUL",
    method="standard",
    l1_ratio=0.5,
):
    """
    Fit Elastic Net for each ``alpha`` (fixed ``l1_ratio``) on engineered
    feature names and score both splits.

    Feature columns may include interaction / polynomial names; they are
    reconstructed with ``build_design_from_names`` (same as the LR final model).

    Returns
    -------
    report : pandas.DataFrame
        One row per alpha with train_*/val_* metrics and n_features.
    best_alpha : float
        Alpha with lowest validation RMSE (ties -> smaller alpha).
    best_pipe : fitted Pipeline
        Pipeline trained at ``best_alpha``.
    """
    X_tr = build_design_from_names(train_df, feature_names)
    y_tr = train_df[target].to_numpy()
    X_va = build_design_from_names(val_df, feature_names)
    y_va = val_df[target].to_numpy()
    n_features = len(feature_names)

    rows = []
    fitted = {}
    for a in alphas:
        pipe = build_elasticnet_pipeline(
            method=method, alpha=a, l1_ratio=l1_ratio
        )
        pipe.fit(X_tr, y_tr)
        m = ev.evaluate_split(pipe, X_tr, y_tr, X_va, y_va,
                              n_features=n_features)
        rows.append({"alpha": float(a), "l1_ratio": float(l1_ratio), **m})
        fitted[float(a)] = pipe

    report = pd.DataFrame(rows).sort_values(
        ["val_RMSE", "alpha"], ascending=[True, True]
    ).reset_index(drop=True)
    best_alpha = float(report.iloc[0]["alpha"])
    return report, best_alpha, fitted[best_alpha]
