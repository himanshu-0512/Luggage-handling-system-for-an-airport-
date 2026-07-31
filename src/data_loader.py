"""
data_loader.py
--------------
Loads the raw luggage handling dataset from disk.
"""

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """
    Load the luggage_dataset.csv file into a pandas DataFrame.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataset.
    """
    df = pd.read_csv(path)

    # Parse timestamp column to datetime for later feature engineering
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    print(f"[data_loader] Loaded dataset with shape {df.shape} from '{path}'")
    return df
