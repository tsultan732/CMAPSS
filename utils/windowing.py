import numpy as np


def create_windows(data, window_size, target_col="RUL"):
    """
    Create sliding windows for sequential models.

    Parameters
    ----------
    data : pd.DataFrame
    window_size : int
    target_col : str, default="RUL"

    Returns
    -------
    X : np.ndarray
        Shape: (samples, window_size, features)

    y : np.ndarray
        Shape: (samples,)
    """

    X = []
    y = []

    feature_cols = [
        col for col in data.columns
        if col not in ["unit", "cycle", target_col]
    ]

    for unit_id in data["unit"].unique():

        engine = data[data["unit"] == unit_id].sort_values("cycle")

        features = engine[feature_cols].values
        targets = engine[target_col].values

        for i in range(len(engine) - window_size + 1):

            X.append(features[i:i + window_size])

            y.append(targets[i + window_size - 1])

    return np.array(X), np.array(y)


def window_xy(df, feature_cols, window_size, target="RUL"):
    """Sliding windows for the given feature columns (LSTM / Transformers).

    Restricts ``df`` to ``unit``, ``cycle``, ``feature_cols``, and ``target``,
    then calls ``create_windows``. Returns float32 arrays.
    """
    keep = ["unit", "cycle", *list(feature_cols), target]
    X, y = create_windows(df[keep], window_size, target_col=target)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def last_window_xy(df, feature_cols, window_size, target="RUL"):
    """One window per engine: the last ``window_size`` cycles (official test).

    Engines shorter than ``window_size`` are left-padded by repeating the
    first cycle. ``y`` is the last-cycle target (the official RUL).
    """
    w = int(window_size)
    Xs, ys = [], []
    for unit_id in df["unit"].unique():
        engine = df.loc[df["unit"] == unit_id].sort_values("cycle")
        feats = engine[list(feature_cols)].to_numpy(dtype=np.float32)
        t = engine[target].to_numpy(dtype=np.float32)
        n = len(engine)
        if n >= w:
            X = feats[-w:]
        else:
            pad = np.repeat(feats[:1], w - n, axis=0)
            X = np.concatenate([pad, feats], axis=0)
        Xs.append(X)
        ys.append(t[-1])
    return np.stack(Xs, axis=0), np.asarray(ys, dtype=np.float32)