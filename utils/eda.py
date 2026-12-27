"""
Reusable Exploratory Data Analysis (EDA) helpers for the NASA C-MAPSS
Turbofan Engine Degradation dataset.

This module is intentionally free of any modelling code. It only provides
analysis and visualisation utilities so that the same, consistent analysis
can be applied independently to FD001, FD002, FD003 and FD004 without
duplicating logic in the notebook.

Column convention (kept identical to ``utils/data.py`` for pipeline
compatibility):

    unit, cycle, op1, op2, op3, sensor1 ... sensor21
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# Column groups (single source of truth)
# ----------------------------------------------------------------------
INDEX_COLS = ["unit", "cycle"]
OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"sensor{i}" for i in range(1, 22)]

# Standard C-MAPSS sensor dictionary (symbol + physical meaning).
# Source: Saxena et al., "Damage Propagation Modeling for Aircraft Engine
# Run-to-Failure Simulation", PHM08. Widely reproduced in the literature.
SENSOR_META = {
    "sensor1":  ("T2",        "Total temperature at fan inlet (deg R)"),
    "sensor2":  ("T24",       "Total temperature at LPC outlet (deg R)"),
    "sensor3":  ("T30",       "Total temperature at HPC outlet (deg R)"),
    "sensor4":  ("T50",       "Total temperature at LPT outlet (deg R)"),
    "sensor5":  ("P2",        "Pressure at fan inlet (psia)"),
    "sensor6":  ("P15",       "Total pressure in bypass-duct (psia)"),
    "sensor7":  ("P30",       "Total pressure at HPC outlet (psia)"),
    "sensor8":  ("Nf",        "Physical fan speed (rpm)"),
    "sensor9":  ("Nc",        "Physical core speed (rpm)"),
    "sensor10": ("epr",       "Engine pressure ratio P50/P2"),
    "sensor11": ("Ps30",      "Static pressure at HPC outlet (psia)"),
    "sensor12": ("phi",       "Ratio of fuel flow to Ps30 (pps/psi)"),
    "sensor13": ("NRf",       "Corrected fan speed (rpm)"),
    "sensor14": ("NRc",       "Corrected core speed (rpm)"),
    "sensor15": ("BPR",       "Bypass ratio"),
    "sensor16": ("farB",      "Burner fuel-air ratio"),
    "sensor17": ("htBleed",   "Bleed enthalpy"),
    "sensor18": ("Nf_dmd",    "Demanded fan speed (rpm)"),
    "sensor19": ("PCNfR_dmd", "Demanded corrected fan speed (rpm)"),
    "sensor20": ("W31",       "HPT coolant bleed (lbm/s)"),
    "sensor21": ("W32",       "LPT coolant bleed (lbm/s)"),
}


def sensor_label(col: str) -> str:
    """Return a compact 'sensorN (SYM)' label for plots and tables."""
    sym = SENSOR_META.get(col, (col, ""))[0]
    return f"{col} ({sym})"


# ----------------------------------------------------------------------
# Plot styling
# ----------------------------------------------------------------------
def set_plot_style() -> None:
    """Apply a consistent, publication-quality Matplotlib/Seaborn style."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "figure.autolayout": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.facecolor": "white",
    })


# ----------------------------------------------------------------------
# Basic inspection
# ----------------------------------------------------------------------
def dataset_overview(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """One-row structural summary of a dataset (shape, engines, memory)."""
    life = df.groupby("unit")["cycle"].max()
    return pd.DataFrame([{
        "dataset": name,
        "rows": len(df),
        "columns": df.shape[1],
        "engines": df["unit"].nunique(),
        "min_life": int(life.min()),
        "max_life": int(life.max()),
        "mean_life": round(float(life.mean()), 1),
        "memory_MB": round(df.memory_usage(deep=True).sum() / 1e6, 2),
    }])


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing / infinite counts plus dtype (compact table)."""
    num = df.select_dtypes(include=[np.number])
    rep = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_missing": df.isna().sum(),
        "n_infinite": np.isinf(num).sum().reindex(df.columns).fillna(0).astype(int),
        "n_unique": df.nunique(),
    })
    return rep


def quality_headline(df: pd.DataFrame) -> dict:
    """Scalar data-quality facts useful for a one-line narrative."""
    num = df.select_dtypes(include=[np.number])
    return {
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(df.isna().sum().sum()),
        "total_infinite": int(np.isinf(num).to_numpy().sum()),
    }


# ----------------------------------------------------------------------
# Feature variance / constancy analysis
# ----------------------------------------------------------------------
def feature_variance_table(
    df: pd.DataFrame,
    cols=SENSOR_COLS,
    near_const_dominant=0.95,
    high_var_cv=0.10,
) -> pd.DataFrame:
    """
    Classify each feature as Constant / Nearly Constant / Useful / Highly Variable.

    - Constant        : a single unique value (no information).
    - Nearly Constant : one value covers >= ``near_const_dominant`` of rows.
    - Highly Variable : |coefficient of variation| > ``high_var_cv``. In a
                        single-regime dataset this flags strong dynamic range;
                        in a multi-regime dataset it usually flags sensors that
                        are dominated by the operating condition.
    - Useful          : everything else (typically the degradation-bearing
                        sensors whose modest, monotone drift carries the signal).

    The coefficient of variation (std / |mean|) is scale-free, which lets us
    compare sensors that live on very different physical ranges. ``variance``
    and ``cv`` are also returned so low-variance sensors can be ranked directly.
    """
    rows = []
    for c in cols:
        s = df[c]
        n_unique = s.nunique()
        var = float(s.var())
        std = float(s.std())
        mean = float(s.mean())
        cv = abs(std / mean) if mean != 0 else np.nan
        dominant = float(s.value_counts(normalize=True).iloc[0])

        if n_unique <= 1:
            cls = "Constant"
        elif dominant >= near_const_dominant:
            cls = "Nearly Constant"
        elif pd.notna(cv) and cv > high_var_cv:
            cls = "Highly Variable"
        else:
            cls = "Useful"

        rows.append({
            "sensor": c,
            "symbol": SENSOR_META.get(c, (c, ""))[0],
            "n_unique": n_unique,
            "variance": var,
            "cv": cv,
            "dominant_value_pct": round(dominant * 100, 2),
            "class": cls,
        })
    out = pd.DataFrame(rows).set_index("sensor")
    return out


def constant_features(df: pd.DataFrame, cols=SENSOR_COLS) -> list:
    """Return list of columns with a single unique value."""
    return [c for c in cols if df[c].nunique() <= 1]


# ----------------------------------------------------------------------
# Engine life & RUL
# ----------------------------------------------------------------------
def engine_life(df: pd.DataFrame) -> pd.Series:
    """Series of per-engine total operating cycles (lifespan)."""
    return df.groupby("unit")["cycle"].max().rename("life")


def compute_training_rul(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a training RUL column (RUL = max_cycle_of_engine - current_cycle).

    This is the standard, un-clipped training label. It mirrors the logic in
    ``utils.preprocessing.calculate_rul`` but operates on the training frame
    only (test RUL requires the external RUL file and is out of scope here).
    """
    out = df.copy()
    out["RUL"] = out.groupby("unit")["cycle"].transform("max") - out["cycle"]
    return out


def distribution_stats(s: pd.Series) -> dict:
    """Summary statistics including skewness and (excess) kurtosis."""
    s = s.dropna()
    return {
        "count": int(s.size),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "q25": float(s.quantile(0.25)),
        "median": float(s.median()),
        "q75": float(s.quantile(0.75)),
        "max": float(s.max()),
        "skew": float(s.skew()),
        "kurtosis": float(s.kurt()),
    }


# ----------------------------------------------------------------------
# Operating regimes
# ----------------------------------------------------------------------
def detect_operating_regimes(
    df: pd.DataFrame,
    op_cols=OP_COLS,
    round_dec=0,
) -> pd.DataFrame:
    """
    Discretise operating settings by rounding, then count distinct regimes.

    Returns a table of regime centroids with row counts / share. Rounding is
    a transparent, assumption-light alternative to clustering and is adequate
    because C-MAPSS operating conditions sit on well-separated set-points.
    """
    key = df[op_cols].round(round_dec)
    grp = (
        key.value_counts()
        .rename("n_rows")
        .reset_index()
        .sort_values("n_rows", ascending=False)
        .reset_index(drop=True)
    )
    grp["share_pct"] = (grp["n_rows"] / len(df) * 100).round(2)
    grp.index.name = "regime"
    return grp


# ----------------------------------------------------------------------
# Correlation
# ----------------------------------------------------------------------
def correlation_with_target(
    df_with_rul: pd.DataFrame,
    cols=SENSOR_COLS,
    target="RUL",
) -> pd.DataFrame:
    """Pearson and Spearman correlation of each feature with the target."""
    rows = []
    for c in cols:
        x, y = df_with_rul[c], df_with_rul[target]
        if x.nunique() <= 1:
            pear = spear = np.nan
        else:
            pear = float(x.corr(y, method="pearson"))
            spear = float(x.corr(y, method="spearman"))
        rows.append({
            "sensor": c,
            "symbol": SENSOR_META.get(c, (c, ""))[0],
            "pearson": pear,
            "spearman": spear,
            "abs_pearson": abs(pear) if pd.notna(pear) else np.nan,
        })
    return (
        pd.DataFrame(rows)
        .set_index("sensor")
        .sort_values("abs_pearson", ascending=False)
    )


# ----------------------------------------------------------------------
# Outliers
# ----------------------------------------------------------------------
def outlier_report(df: pd.DataFrame, cols, z_thresh=3.0) -> pd.DataFrame:
    """Count outliers per feature using both the IQR rule and z-score."""
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_iqr = int(((s < lo) | (s > hi)).sum())
        std = s.std(ddof=0)
        if std < 1e-12:
            n_z = 0
        else:
            n_z = int((((s - s.mean()).abs() / std) > z_thresh).sum())
        rows.append({
            "sensor": c,
            "symbol": SENSOR_META.get(c, (c, ""))[0],
            "n_iqr_outliers": n_iqr,
            "pct_iqr": round(n_iqr / len(s) * 100, 2),
            "n_zscore_outliers": n_z,
            "pct_zscore": round(n_z / len(s) * 100, 2),
        })
    return pd.DataFrame(rows).set_index("sensor")


# ======================================================================
# Plotting
# ======================================================================
def plot_feature_grid(
    df: pd.DataFrame,
    cols,
    kind="hist",
    ncols=4,
    title=None,
    color="#2b6cb0",
):
    """Grid of per-feature distributions (histogram or boxplot)."""
    n = len(cols)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 2.4))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        if kind == "hist":
            sns.histplot(df[c], bins=40, kde=True, ax=ax, color=color)
            ax.set_ylabel("")
        else:
            sns.boxplot(x=df[c], ax=ax, color=color)
        ax.set_title(sensor_label(c), fontsize=10)
        ax.set_xlabel("")
    for ax in axes[n:]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97 if title else 1))
    return fig


def plot_rul_distribution(rul: pd.Series, name: str):
    """Histogram + boxplot + violin of the (un-clipped) training RUL."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    sns.histplot(rul, bins=50, kde=True, ax=axes[0], color="#c05621")
    axes[0].set_title(f"{name}: RUL histogram")
    axes[0].set_xlabel("RUL (cycles)")
    sns.boxplot(x=rul, ax=axes[1], color="#c05621")
    axes[1].set_title(f"{name}: RUL boxplot")
    axes[1].set_xlabel("RUL (cycles)")
    sns.violinplot(x=rul, ax=axes[2], color="#c05621")
    axes[2].set_title(f"{name}: RUL violin")
    axes[2].set_xlabel("RUL (cycles)")
    fig.tight_layout()
    return fig


def plot_engine_life_distribution(life: pd.Series, name: str):
    """Histogram + boxplot of per-engine lifespan with mean/median markers."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(life, bins=30, kde=True, ax=axes[0], color="#2f855a")
    axes[0].axvline(life.mean(), color="black", ls="--", lw=1.2,
                    label=f"mean = {life.mean():.0f}")
    axes[0].axvline(life.median(), color="crimson", ls=":", lw=1.2,
                    label=f"median = {life.median():.0f}")
    axes[0].set_title(f"{name}: engine lifespan distribution")
    axes[0].set_xlabel("Total operating cycles")
    axes[0].legend()
    sns.boxplot(x=life, ax=axes[1], color="#2f855a")
    axes[1].set_title(f"{name}: engine lifespan boxplot")
    axes[1].set_xlabel("Total operating cycles")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df, cols, method="pearson", name=""):
    """Correlation heatmap for the given feature columns."""
    corr = df[cols].corr(method=method)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title(f"{name}: {method.capitalize()} correlation matrix",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_correlation_with_rul(corr_table: pd.DataFrame, name=""):
    """Horizontal bar chart of Pearson correlation of each sensor with RUL."""
    data = corr_table.dropna(subset=["pearson"]).sort_values("pearson")
    labels = [f"{i} ({r.symbol})" for i, r in data.iterrows()]
    colors = ["#c53030" if v < 0 else "#2b6cb0" for v in data["pearson"]]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(labels, data["pearson"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Pearson correlation with RUL")
    ax.set_title(f"{name}: sensor correlation with RUL", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_sensor_trajectories(
    df: pd.DataFrame,
    sensors,
    engine_ids,
    ncols=3,
    rolling=1,
    name="",
):
    """
    Overlay sensor-vs-cycle trajectories for several engines.

    ``rolling`` > 1 draws a moving average purely for visual smoothing
    (no data is modified or persisted).
    """
    n = len(sensors)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.2, nrows * 3.0))
    axes = np.atleast_1d(axes).ravel()
    palette = sns.color_palette("viridis", len(engine_ids))
    for ax, s in zip(axes, sensors):
        for color, eid in zip(palette, engine_ids):
            e = df[df["unit"] == eid].sort_values("cycle")
            y = e[s].rolling(rolling, min_periods=1).mean() if rolling > 1 else e[s]
            ax.plot(e["cycle"], y, color=color, lw=1.1, alpha=0.9,
                    label=f"engine {eid}")
        ax.set_title(sensor_label(s), fontsize=10)
        ax.set_xlabel("cycle")
    for ax in axes[n:]:
        ax.set_visible(False)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=min(len(engine_ids), 6),
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    suffix = f" (rolling mean, window={rolling})" if rolling > 1 else ""
    fig.suptitle(f"{name}: sensor trajectories over engine life{suffix}",
                 fontsize=14, fontweight="bold", y=1.06)
    fig.tight_layout()
    return fig


def plot_operating_settings(df: pd.DataFrame, name=""):
    """Scatter of op1 vs op2 coloured by op3 to reveal operating regimes."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sc = axes[0].scatter(df["op1"], df["op2"], c=df["op3"], cmap="viridis",
                         s=6, alpha=0.4)
    axes[0].set_xlabel("op_setting_1")
    axes[0].set_ylabel("op_setting_2")
    axes[0].set_title(f"{name}: op1 vs op2 (colour = op3)")
    fig.colorbar(sc, ax=axes[0], label="op_setting_3")
    for c, color in zip(OP_COLS, ["#2b6cb0", "#c05621", "#2f855a"]):
        if df[c].nunique() > 1:
            sns.kdeplot(df[c], ax=axes[1], label=c, fill=True, alpha=0.25,
                        color=color, warn_singular=False)
        else:
            axes[1].axvline(df[c].iloc[0], color=color, ls="--",
                            label=f"{c} (constant={df[c].iloc[0]:g})")
    axes[1].set_title(f"{name}: operating-setting densities")
    axes[1].set_xlabel("value")
    axes[1].legend()
    fig.tight_layout()
    return fig


def plot_pca_explore(df, cols, color_by, name="", cbar_label="RUL"):
    """
    2-D PCA scatter for *visual exploration only*.

    Standardisation here is local to the plot; it does not alter the dataset
    and is not a modelling recommendation.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    X = StandardScaler().fit_transform(df[cols].values)
    pcs = PCA(n_components=2, random_state=42).fit(X)
    proj = pcs.transform(X)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(proj[:, 0], proj[:, 1], c=color_by, cmap="viridis",
                    s=6, alpha=0.4)
    ax.set_xlabel(f"PC1 ({pcs.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pcs.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title(f"{name}: PCA of sensors (exploration only)", fontweight="bold")
    fig.colorbar(sc, ax=ax, label=cbar_label)
    fig.tight_layout()
    return fig, pcs.explained_variance_ratio_
