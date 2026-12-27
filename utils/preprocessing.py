import numpy as np


def calculate_rul(train, test, rul):
    """
    Calculate the Remaining Useful Life (RUL) for the
    training and test datasets.

    Parameters
    ----------
    train : pandas.DataFrame
        Training dataset.

    test : pandas.DataFrame
        Test dataset.

    rul : pandas.DataFrame
        True RUL values for the test engines.

    Returns
    -------
    train : pandas.DataFrame
        Training dataset with an added 'RUL' column.

    test : pandas.DataFrame
        Test dataset with an added 'RUL' column.
    """

    # -----------------------------
    # Training RUL
    # -----------------------------

    train["max_cycle"] = (
        train.groupby("unit")["cycle"]
             .transform("max")
    )

    train["RUL"] = (
        train["max_cycle"] -
        train["cycle"]
    )

    train.drop(
        columns="max_cycle",
        inplace=True
    )

    # -----------------------------
    # Test RUL
    # -----------------------------

    test_last = (
        test.groupby("unit")["cycle"]
            .max()
            .reset_index()
    )

    test_last.columns = [
        "unit",
        "max_cycle"
    ]

    test_last["RUL_true"] = rul["RUL"]

    test = test.merge(
        test_last,
        on="unit",
        how="left"
    )

    test["RUL"] = (
        test["RUL_true"] +
        (test["max_cycle"] - test["cycle"])
    )

    test.drop(
        columns=["max_cycle", "RUL_true"],
        inplace=True
    )

    return train, test


def clip_rul(train, test, clip_value):
    """
    Clip the Remaining Useful Life (RUL) values to an upper limit.

    Parameters
    ----------
    train : pandas.DataFrame
        Training dataset.

    test : pandas.DataFrame
        Test dataset.

    clip_value : int or None
        Maximum allowed RUL value.
        If None, no clipping is applied.

    Returns
    -------
    train : pandas.DataFrame
        Training dataset with clipped RUL.

    test : pandas.DataFrame
        Test dataset with clipped RUL.
    """

    if clip_value is None:
        return train, test

    train["RUL"] = train["RUL"].clip(upper=clip_value)
    test["RUL"] = test["RUL"].clip(upper=clip_value)

    return train, test


def build_rul(train, test, rul, clip_value=None):
    """
    Attach RUL labels (and optionally clip them) without mutating inputs.

    Shared entry point for every model: ``calculate_rul`` then optional
    ``clip_rul``. Callers get fresh copies; raw train/test/rul are unchanged.

    Parameters
    ----------
    train, test, rul : pandas.DataFrame
        Raw C-MAPSS frames (no RUL column on train/test yet).
    clip_value : int or None
        If set, upper-clip RUL after computing it. If None, leave raw RUL.

    Returns
    -------
    train, test : pandas.DataFrame
        Copies with an ``RUL`` column (clipped if requested).
    """
    tr, te = calculate_rul(train.copy(), test.copy(), rul.copy())
    if clip_value is not None:
        tr, te = clip_rul(tr, te, clip_value)
    return tr, te


def labelled_splits(ds, data_dir, clip_value=125, val_fraction=None, seed=None):
    """Load a dataset, attach RUL, clip, and split train by engine.

    Returns ``train, test, rul, trd, vad, te`` where ``te`` is the labelled
    official test frame (same clip as training).
    """
    from utils.data import load_dataset
    from utils import constants as C
    from utils.dataset import split_by_engine

    if val_fraction is None:
        val_fraction = C.VALIDATION_FRACTION
    if seed is None:
        seed = C.RANDOM_SEED
    train, test, rul = load_dataset(data_dir, ds)
    tr, te = build_rul(train, test, rul, clip_value=clip_value)
    trd, vad = split_by_engine(tr, val_fraction, seed)
    return train, test, rul, trd, vad, te


from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    Normalizer
)


# Single source of truth for scaler construction. All models / notebooks
# that need scaling should call ``get_scaler`` or ``scale_features`` — do not
# re-instantiate sklearn scalers elsewhere.
_SCALER_CLASSES = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "maxabs": MaxAbsScaler,
    "normalize": Normalizer,
}


def get_scaler(method="standard"):
    """
    Return a fresh, unfitted scaler for ``method``.

    Parameters
    ----------
    method : str or None
        One of the keys in ``_SCALER_CLASSES``, or ``None`` / ``"none"``
        to skip scaling (returns ``None``).

    Returns
    -------
    scaler : sklearn transformer or None
    """
    if method is None or method == "none":
        return None
    if method not in _SCALER_CLASSES:
        raise ValueError(
            f"Unknown scaling method '{method}'. "
            f"Choose from {list(_SCALER_CLASSES.keys())} or None/'none'."
        )
    return _SCALER_CLASSES[method]()


def scale_features(train, test, method="standard", feature_cols=None):
    """
    Scale numerical features (fit on train, apply to test).

    Parameters
    ----------
    train : pd.DataFrame
    test : pd.DataFrame
    method : str or None
        "standard" : StandardScaler
        "minmax"   : MinMaxScaler
        "robust"   : RobustScaler
        "maxabs"   : MaxAbsScaler
        "normalize": Normalizer
        None / "none": no scaling (returns frames unchanged, scaler=None)
    feature_cols : list of str or None
        Columns to scale. If None, every column except unit / cycle / RUL.

    Returns
    -------
    train, test, scaler
    """
    if feature_cols is None:
        feature_cols = [
            c for c in train.columns
            if c not in ["unit", "cycle", "RUL"]
        ]

    scaler = get_scaler(method)
    if scaler is None:
        return train, test, None

    train = train.copy()
    test = test.copy()
    train[feature_cols] = scaler.fit_transform(train[feature_cols])
    test[feature_cols] = scaler.transform(test[feature_cols])

    return train, test, scaler


# ======================================================================
# Operating-regime handling (multi-condition datasets: FD002 / FD004)
# ======================================================================
# The EDA (Part III) found that in the six-regime datasets the operating
# condition controls sensor variance so completely that the raw sensor -> RUL
# signal collapses to ~0, and that "regime-wise standardisation" (normalising
# each sensor *within* its operating condition) is the single highest-leverage
# preprocessing step. The helpers below implement that, model-agnostically, so
# any downstream model (linear models today, others later) can reuse them.
from sklearn.cluster import KMeans


class RegimeStandardizer:
    """
    Assign each row to an operating regime (KMeans on the op settings) and
    standardise every feature *within* its regime.

    Fit statistics (cluster centres, per-regime mean/std) are learned on the
    training data only and applied identically to validation/test, so the
    transform is leakage-free. This converts multi-regime sensors from
    "regime-dominated" back to "health-dominated", mirroring the EDA finding
    that within a single regime the degradation signal re-emerges (|r| ~ 0.4-0.7).
    """

    def __init__(self, op_cols=("op1", "op2", "op3"), n_regimes=6, seed=42):
        self.op_cols = list(op_cols)
        self.n_regimes = n_regimes
        self.seed = seed
        self.kmeans_ = None
        self.stats_ = {}          # regime -> (mean Series, std Series)
        self.feature_cols_ = None

    def _assign(self, df):
        return self.kmeans_.predict(df[self.op_cols].to_numpy())

    def fit(self, train, feature_cols):
        """Learn regimes and per-regime feature statistics from ``train``."""
        self.feature_cols_ = list(feature_cols)
        self.kmeans_ = KMeans(n_clusters=self.n_regimes, n_init=10,
                              random_state=self.seed)
        self.kmeans_.fit(train[self.op_cols].to_numpy())
        regimes = self._assign(train)
        tmp = train[self.feature_cols_].copy()
        tmp["_regime"] = regimes
        for r, grp in tmp.groupby("_regime"):
            mean = grp[self.feature_cols_].mean()
            std = grp[self.feature_cols_].std().replace(0, 1.0)
            self.stats_[int(r)] = (mean, std)
        return self

    def transform(self, df):
        """Return a copy of ``df`` with features standardised within regime."""
        out = df.copy()
        out[self.feature_cols_] = out[self.feature_cols_].astype(float)
        regimes = self._assign(df)
        out["_regime"] = regimes
        for r in np.unique(regimes):
            mean, std = self.stats_.get(int(r))
            mask = out["_regime"] == r
            out.loc[mask, self.feature_cols_] = (
                (out.loc[mask, self.feature_cols_] - mean) / std
            )
        out = out.drop(columns="_regime")
        return out

    def fit_transform(self, train, feature_cols):
        return self.fit(train, feature_cols).transform(train)