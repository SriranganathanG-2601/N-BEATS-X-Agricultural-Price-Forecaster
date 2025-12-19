"""Data pipeline: ingestion, cleaning, feature engineering, train/val/test split."""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from sklearn.preprocessing import StandardScaler
import os


class DataPipeline:
    """Full data pipeline for agricultural price forecasting."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
        self.scaler = StandardScaler()
        self.train_mean = None
        self.train_std = None

    def load_csv(self, path: str, date_col: str = "date", value_col: str = "price") -> pd.DataFrame:
        """Load CSV with date index and single price column."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"CSV file not found: {path}")
        df = pd.read_csv(path)
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col).sort_index()
        if value_col not in df.columns:
            raise ValueError(f"Column '{value_col}' not found in CSV. Available: {df.columns.tolist()}")
        return df[[value_col]].astype(np.float32)

    def resample_to_weekly(self, df: pd.DataFrame, method: str = "mean") -> pd.DataFrame:
        """Resample daily data to weekly (or any freq). Options: mean, last."""
        if method == "mean":
            return df.resample("W").mean()
        elif method == "last":
            return df.resample("W").last()
        else:
            raise ValueError(f"Unknown resample method: {method}")

    def forward_fill_missing(self, df: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
        """Fill missing values forward, then backward."""
        df = df.ffill(limit=limit)
        df = df.bfill(limit=limit)
        if df.isna().sum().sum() > 0:
            df = df.dropna()
        return df

    def add_lags(self, df: pd.DataFrame, lags: list = None) -> pd.DataFrame:
        """Add lagged features (e.g., [1, 2, 4, 8] for price(t-1), price(t-2), ...)."""
        if lags is None:
            lags = [1, 2, 4, 8]
        for lag in lags:
            df[f"lag_{lag}"] = df.iloc[:, 0].shift(lag)
        return df

    def add_rolling_stats(self, df: pd.DataFrame, windows: list = None) -> pd.DataFrame:
        """Add rolling mean, std, min, max."""
        if windows is None:
            windows = [4, 12]  # 4-week and 12-week rolling stats
        col = df.columns[0]
        for w in windows:
            df[f"rolling_mean_{w}"] = df[col].rolling(window=w).mean()
            df[f"rolling_std_{w}"] = df[col].rolling(window=w).std()
            df[f"rolling_min_{w}"] = df[col].rolling(window=w).min()
            df[f"rolling_max_{w}"] = df[col].rolling(window=w).max()
        return df

    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add month, quarter, day_of_year (seasonality indicators)."""
        df["month"] = df.index.month
        df["quarter"] = df.index.quarter
        df["day_of_year"] = df.index.dayofyear
        return df

    def normalize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Normalize features to mean=0, std=1. If fit=True, fit scaler on training data."""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.train_mean = self.scaler.mean_
            self.train_std = self.scaler.scale_
        else:
            X_scaled = self.scaler.transform(X)
        return X_scaled.astype(np.float32)

    def create_sequences(
        self,
        data: np.ndarray,
        input_size: int = 12,
        output_size: int = 4,
        stride: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sliding windows for time series.
        
        Args:
            data: 1D or 2D array of shape (n_steps,) or (n_steps, n_features)
            input_size: lookback window
            output_size: forecast horizon
            stride: step size for sliding window
        
        Returns:
            X, y: (n_samples, input_size, n_features) and (n_samples, output_size)
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        
        X, y = [], []
        for i in range(0, len(data) - input_size - output_size + 1, stride):
            X.append(data[i : i + input_size])
            y.append(data[i + input_size : i + input_size + output_size, 0])  # target is first col
        
        X = np.stack(X).astype(np.float32)
        y = np.stack(y).astype(np.float32)
        return X, y

    def split_train_val_test(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Temporal split (no shuffling to preserve order)."""
        n = len(X)
        train_idx = int(n * train_ratio)
        val_idx = int(n * (train_ratio + val_ratio))
        
        return {
            "train": (X[:train_idx], y[:train_idx]),
            "val": (X[train_idx:val_idx], y[train_idx:val_idx]),
            "test": (X[val_idx:], y[val_idx:]),
        }

    def process(
        self,
        csv_path: str,
        input_size: int = 12,
        output_size: int = 4,
        resample_method: str = "mean",
        add_lag_features: bool = True,
        add_rolling_features: bool = True,
        add_temporal_features: bool = True,
        normalize_data: bool = True,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> Dict[str, Any]:
        """End-to-end pipeline: load → clean → engineer → normalize → split.
        
        Returns dict with keys: train, val, test (each has X, y), metadata.
        """
        # 1. Load
        df = self.load_csv(csv_path)
        price_col = df.columns[0]
        
        # 2. Clean & resample
        df = self.forward_fill_missing(df)
        df = self.resample_to_weekly(df, method=resample_method)
        
        # 3. Feature engineering
        if add_lag_features:
            df = self.add_lags(df, lags=[1, 2, 4, 8])
        if add_rolling_features:
            df = self.add_rolling_stats(df, windows=[4, 12])
        if add_temporal_features:
            df = self.add_temporal_features(df)
        
        # 4. Drop NaN rows (from lags/rolling)
        df = df.dropna()
        
        if len(df) < input_size + output_size + 10:
            raise ValueError(
                f"Not enough samples after feature engineering: {len(df)}. "
                f"Need at least {input_size + output_size + 10}"
            )
        
        # 5. Normalize (all features)
        data_normalized = self.normalize(df.values, fit=True)
        
        # 6. Create sequences (use only price column as target)
        X, y = self.create_sequences(
            data_normalized[:, :1],  # use only price column
            input_size=input_size,
            output_size=output_size,
        )
        
        # 7. Split
        splits = self.split_train_val_test(X, y, train_ratio=train_ratio, val_ratio=val_ratio)
        
        return {
            "train_X": splits["train"][0],
            "train_y": splits["train"][1],
            "val_X": splits["val"][0],
            "val_y": splits["val"][1],
            "test_X": splits["test"][0],
            "test_y": splits["test"][1],
            "metadata": {
                "n_samples": len(X),
                "input_size": input_size,
                "output_size": output_size,
                "n_features": data_normalized.shape[1],
                "train_mean": float(self.train_mean[0]),
                "train_std": float(self.train_std[0]),
            },
        }
