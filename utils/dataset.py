from sklearn.model_selection import GroupShuffleSplit


def split_by_engine(df, val_fraction=0.2, seed=42):
    """
    Split a labelled training frame into train / validation **by engine**.

    Grouping by ``unit`` prevents temporal leakage: an engine's early and late
    cycles never straddle the split. Shared across all models (LR, trees,
    neural nets, ...).

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain a ``unit`` column.
    val_fraction : float
        Fraction of *engines* held out for validation.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    train_df, val_df : pandas.DataFrame
    """
    gss = GroupShuffleSplit(
        n_splits=1, test_size=val_fraction, random_state=seed
    )
    train_idx, val_idx = next(gss.split(df, groups=df["unit"]))
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
    )


def create_dataloader(
    X,
    y,
    batch_size,
    shuffle=True,
    seed=42
):
    """
    Create a PyTorch DataLoader from NumPy arrays.

    Torch is imported lazily so sklearn-only workflows can use
    ``split_by_engine`` without requiring a torch install.
    """
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    generator = torch.Generator()
    generator.manual_seed(seed)

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    dataset = TensorDataset(X, y)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None
    )

    return dataloader, X, y
