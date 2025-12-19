import numpy as np
import pandas as pd
from typing import Optional


def load_synthetic_series(n_series=1, n_steps=200, seed: Optional[int] = 42):
    """Create a synthetic seasonal + trend time series for quick testing.

    Returns a pandas.DataFrame with datetime index and a column `price` (or multiple series).
    """
    rng = np.random.RandomState(seed)
    idx = pd.date_range("2010-01-01", periods=n_steps, freq="W")
    data = []
    for s in range(n_series):
        trend = 0.05 * np.arange(n_steps)
        seasonal = 2.0 * np.sin(2 * np.pi * (np.arange(n_steps) / 52.0))
        noise = rng.normal(scale=0.5, size=n_steps)
        series = 10.0 + trend + seasonal + noise
        data.append(series)
    df = pd.DataFrame(np.array(data).T, index=idx, columns=[f"series_{i}" for i in range(n_series)])
    return df


def load_csv(path: str, date_col: str = "date", value_col: str = "price"):
    """Load a CSV file from `path` and ensure a datetime index.

    This is a thin wrapper; real dataset cleanup and resampling should be added by the user.
    """
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    return df[[value_col]]
