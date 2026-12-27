import os
import pandas as pd

from utils.constants import COLUMN_NAMES


def load_dataset(data_path, dataset):
    """
    Load a CMAPSS dataset.

    Parameters
    ----------
    data_path : str
        Folder containing the CMAPSS files.

    dataset : str
        Dataset name: "FD001", "FD002", "FD003", or "FD004".

    Returns
    -------
    train : pandas.DataFrame
    test : pandas.DataFrame
    rul : pandas.DataFrame
    """

    train = pd.read_csv(
        os.path.join(data_path, f"train_{dataset}.txt"),
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES
    )

    test = pd.read_csv(
        os.path.join(data_path, f"test_{dataset}.txt"),
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES
    )

    rul = pd.read_csv(
        os.path.join(data_path, f"RUL_{dataset}.txt"),
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    return train, test, rul