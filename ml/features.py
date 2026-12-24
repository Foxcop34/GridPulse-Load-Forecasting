"""Feature engineering, leakage-free scaling, and sequence dataset builders
for multi-horizon (24h) electricity load forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

TARGET_COL = "power"
WEATHER_COLS = ["temperature1", "humidity1", "rain1", "weather1"]
CALENDAR_RAW_COLS = ["week", "holiday"]


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load hourly load + weather dataset and ensure strict hourly ordering."""
    df = pd.read_csv(
        csv_path,
        header=0,
        encoding="latin1",
        parse_dates=["datetime"],
        index_col="datetime",
    )
    df = df.sort_index()
    # Interpolate any unexpected missing values cleanly along time axis
    if df.isnull().any().any():
        df = df.interpolate(method="time").bfill().ffill()
    return df


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, list[str], list[str]]:
    """Construct domain-specific electricity load forecasting features.

    Returns:
        feat_df: DataFrame with engineered features (target column first).
        past_feature_cols: All columns available for historical lookback window.
        future_known_cols: Columns known in advance for the forecast horizon
            (calendar cyclical encodings + holiday + weather forecast).
    """
    feat = df.copy()

    # 1. Cyclical calendar encodings (avoid discontinuous jumps like 23->0 or 7->1)
    hour = feat.index.hour
    dow = feat.index.dayofweek  # 0=Mon .. 6=Sun
    month = feat.index.month

    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)
    feat["is_weekend"] = (dow >= 5).astype(np.float32)

    # 2. Nonlinear temperature effect (U-shaped HVAC cooling/heating load curve)
    # temperature1 is already normalized in [0, 1]; ~0.55 corresponds to comfort zone
    comfort_temp = 0.55
    feat["temp_cooling_deg"] = np.maximum(0.0, feat["temperature1"] - comfort_temp)
    feat["temp_heating_deg"] = np.maximum(0.0, comfort_temp - feat["temperature1"])
    feat["temp_dev_sq"] = (feat["temperature1"] - comfort_temp) ** 2
    feat["temp_x_humidity"] = feat["temperature1"] * feat["humidity1"]

    # 3. Historical load lags & rolling statistics (all strictly causal)
    feat["power_lag_24"] = feat[TARGET_COL].shift(24)
    feat["power_lag_48"] = feat[TARGET_COL].shift(48)
    feat["power_lag_168"] = feat[TARGET_COL].shift(168)  # same hour last week

    past_power = feat[TARGET_COL].shift(1)
    feat["power_roll_mean_24"] = past_power.rolling(24).mean()
    feat["power_roll_std_24"] = past_power.rolling(24).std()
    feat["power_roll_max_24"] = past_power.rolling(24).max()
    feat["power_roll_min_24"] = past_power.rolling(24).min()
    feat["power_roll_range_24"] = feat["power_roll_max_24"] - feat["power_roll_min_24"]
    feat["power_roll_mean_168"] = past_power.rolling(168).mean()

    # Drop initial rows with NaN due to 168h lag
    feat = feat.dropna().copy()

    future_known_cols = [
        "temperature1",
        "humidity1",
        "rain1",
        "weather1",
        "holiday",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "temp_cooling_deg",
        "temp_heating_deg",
        "temp_dev_sq",
        "temp_x_humidity",
    ]

    past_only_cols = [
        TARGET_COL,
        "power_lag_24",
        "power_lag_48",
        "power_lag_168",
        "power_roll_mean_24",
        "power_roll_std_24",
        "power_roll_range_24",
        "power_roll_mean_168",
    ]

    past_feature_cols = past_only_cols + future_known_cols
    return feat[past_feature_cols], past_feature_cols, future_known_cols


@dataclass
class TemporalSplits:
    """Chronological train / val / test / show splits without data leakage."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    show_df: pd.DataFrame


def split_chronologically(
    feat_df: pd.DataFrame,
    val_days: int = 30,
    test_days: int = 30,
    show_days: int = 30,
) -> TemporalSplits:
    """Split hourly DataFrame chronologically into train / val / test / show sets.

    The last `show_days` (default 30d = 720h) matches the original desktop UI's
    `showit.csv` export window.
    """
    h_show = show_days * 24
    h_test = test_days * 24
    h_val = val_days * 24

    total = len(feat_df)
    train_end = total - (h_val + h_test + h_show)
    val_end = train_end + h_val
    test_end = val_end + h_test

    if train_end <= 168:
        raise ValueError(f"Not enough training rows ({train_end}) for given split sizes.")

    return TemporalSplits(
        train_df=feat_df.iloc[:train_end],
        val_df=feat_df.iloc[train_end:val_end],
        test_df=feat_df.iloc[val_end:test_end],
        show_df=feat_df.iloc[test_end:],
    )


class LeakageFreeScaler:
    """Fit scalers strictly on training split to prevent lookahead leakage."""

    def __init__(self, past_cols: list[str], future_cols: list[str], target_col: str = TARGET_COL):
        self.past_cols = past_cols
        self.future_cols = future_cols
        self.target_col = target_col
        self.past_scaler = StandardScaler()
        self.future_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

    def fit(self, train_df: pd.DataFrame) -> "LeakageFreeScaler":
        self.past_scaler.fit(train_df[self.past_cols].values)
        self.future_scaler.fit(train_df[self.future_cols].values)
        self.target_scaler.fit(train_df[[self.target_col]].values)
        return self

    def transform_past(self, df: pd.DataFrame) -> np.ndarray:
        return self.past_scaler.transform(df[self.past_cols].values).astype(np.float32)

    def transform_future(self, df: pd.DataFrame) -> np.ndarray:
        return self.future_scaler.transform(df[self.future_cols].values).astype(np.float32)

    def transform_target(self, df: pd.DataFrame) -> np.ndarray:
        return self.target_scaler.transform(df[[self.target_col]].values).ravel().astype(np.float32)

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        orig_shape = values.shape
        inv = self.target_scaler.inverse_transform(values.reshape(-1, 1))
        return inv.reshape(orig_shape)


def make_seq2seq_windows(
    past_arr: np.ndarray,
    future_arr: np.ndarray,
    target_arr: np.ndarray,
    lookback: int = 168,
    horizon: int = 24,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding windows for Encoder-Decoder models with known future covariates.

    Returns:
        X_past:   (N, lookback, n_past_features)
        X_future: (N, horizon, n_future_features)
        y:        (N, horizon)
    """
    x_past, x_future, y_out = [], [], []
    max_start = len(past_arr) - lookback - horizon + 1
    for start in range(0, max_start, stride):
        mid = start + lookback
        end = mid + horizon
        x_past.append(past_arr[start:mid])
        x_future.append(future_arr[mid:end])
        y_out.append(target_arr[mid:end])

    return (
        np.asarray(x_past, dtype=np.float32),
        np.asarray(x_future, dtype=np.float32),
        np.asarray(y_out, dtype=np.float32),
    )


def make_daily_rollout_windows(
    full_df: pd.DataFrame,
    target_slice_start: int,
    target_slice_len: int,
    scaler: LeakageFreeScaler,
    lookback: int = 168,
    horizon: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Build strictly causal non-overlapping daily (24h) evaluation windows.

    Unlike the original `test_weather.py` bug where `val` stayed at the tail of
    the concatenated array, this slices the true immediately preceding `lookback`
    hours before each forecast day.
    """
    past_all = scaler.transform_past(full_df)
    future_all = scaler.transform_future(full_df)
    raw_target = full_df[TARGET_COL].values.astype(np.float32)

    n_days = target_slice_len // horizon
    x_past, x_future, y_true = [], [], []
    timestamps = []

    for day in range(n_days):
        day_start = target_slice_start + day * horizon
        day_end = day_start + horizon
        if day_start < lookback:
            raise ValueError(f"Insufficient history ({day_start}h) for lookback={lookback}h.")
        x_past.append(past_all[day_start - lookback : day_start])
        x_future.append(future_all[day_start:day_end])
        y_true.append(raw_target[day_start:day_end])
        timestamps.extend(full_df.index[day_start:day_end])

    return (
        np.asarray(x_past, dtype=np.float32),
        np.asarray(x_future, dtype=np.float32),
        np.asarray(y_true, dtype=np.float32),
        pd.DatetimeIndex(timestamps),
    )
