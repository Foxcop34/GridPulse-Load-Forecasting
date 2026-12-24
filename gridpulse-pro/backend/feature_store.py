"""Domain-specific strictly causal feature engineering (V2) for 24h-ahead load forecasting.

Key upgrades over V1:
1. Removes OOD annual `doy_sin/doy_cos` features when dataset span < 1.5 years
   (prevents catastrophic OOD extrapolation in linear/neural models).
2. Adds delta-weather covariates (`temp_diff_24`, `temp_diff_168`, `hum_diff_24`)
   and anchor day-type flags (`lag24_is_weekend`, `lag24_holiday`, `lag168_holiday`)
   specifically designed to explain residual load changes Δy_t = y_t - y_{t-168}.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data_pipeline import TARGET_COL

FEATURE_LABELS_ZH: Dict[str, str] = {
    "lag_24": "前1日同时刻负荷 (t-24h)",
    "lag_48": "前2日同时刻负荷 (t-48h)",
    "lag_72": "前3日同时刻负荷 (t-72h)",
    "lag_168": "上周同时刻负荷 (t-168h)",
    "lag_336": "两周前同时刻负荷 (t-336h)",
    "lag_diff_24_168": "日环比-周同比负荷差",
    "lag_diff_24_48": "前两日负荷变化趋势",
    "roll24_mean": "前1日24h平均负荷",
    "roll24_std": "前1日24h负荷波动率",
    "roll24_max": "前1日日峰值负荷",
    "roll24_min": "前1日日谷值负荷",
    "roll24_load_factor": "前1日负荷率 (均值/峰值)",
    "roll168_mean": "前7日平均负荷基线",
    "ratio_24_168_mean": "近期负荷抬升比 (24h/168h)",
    "hour_sin": "小时周期 (sin)",
    "hour_cos": "小时周期 (cos)",
    "dow_sin": "星期周期 (sin)",
    "dow_cos": "星期周期 (cos)",
    "doy_sin": "季节/年周期 (sin)",
    "doy_cos": "季节/年周期 (cos)",
    "is_weekend": "周末标志",
    "is_monday": "周一复工效应",
    "is_friday": "周五效应",
    "lag24_is_weekend": "前1日是否周末 (锚点修正)",
    "holiday": "法定节假日",
    "lag24_holiday": "前1日是否节假日 (锚点修正)",
    "lag168_holiday": "上周同日是否节假日 (锚点修正)",
    "temperature1": "归一化温度",
    "humidity1": "归一化湿度",
    "rain1": "降雨强度",
    "weather1": "综合天气指数",
    "temp_cooling_deg": "制冷度数 CDD (空调负荷)",
    "temp_heating_deg": "制热度数 HDD (采暖负荷)",
    "temp_dev_sq": "温度偏离平方 (U型响应)",
    "heat_humidity_idx": "温湿体感负荷指数",
    "temp_diff_24": "24h温度变化 ΔT(t-24h)",
    "temp_diff_168": "周同比温差 ΔT(t-168h)",
    "hum_diff_24": "24h湿度变化 ΔH(t-24h)",
    "temp_roll24_mean": "24h平均温度 (建筑蓄热)",
}


def build_causal_features(
    raw_df: pd.DataFrame,
    is_multivariate: bool,
    weather_overrides: Dict[str, float] | None = None,
    override_slice: slice | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build strictly 24h-ahead causal features.

    When `override_slice` is provided, weather/holiday perturbations are applied
    only to the simulated future horizon so historical lags remain physically intact.
    """
    df = raw_df.copy()
    if is_multivariate and weather_overrides:
        target_idx = df.index[override_slice] if override_slice is not None else df.index
        if "temp_delta" in weather_overrides and weather_overrides["temp_delta"] != 0:
            df.loc[target_idx, "temperature1"] = np.clip(
                df.loc[target_idx, "temperature1"] + weather_overrides["temp_delta"], 0.0, 1.0
            )
        if "humidity_delta" in weather_overrides and weather_overrides["humidity_delta"] != 0:
            df.loc[target_idx, "humidity1"] = np.clip(
                df.loc[target_idx, "humidity1"] + weather_overrides["humidity_delta"], 0.0, 1.0
            )
        if weather_overrides.get("rain_override") is not None:
            df.loc[target_idx, "rain1"] = float(weather_overrides["rain_override"])
        if weather_overrides.get("holiday_override") is not None:
            df.loc[target_idx, "holiday"] = float(weather_overrides["holiday_override"])

    feat = pd.DataFrame(index=df.index)

    # 1. Cyclical calendar features (avoid OOD doy_sin/cos on <= 1.5-year datasets)
    hour = df.index.hour
    dow = df.index.day_of_week
    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["is_weekend"] = (dow >= 5).astype(np.float32)
    feat["is_monday"] = (dow == 0).astype(np.float32)
    feat["is_friday"] = (dow == 4).astype(np.float32)
    feat["lag24_is_weekend"] = feat["is_weekend"].shift(24)

    span_days = (df.index[-1] - df.index[0]).days
    if span_days >= 540:
        doy = df.index.day_of_year
        feat["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        feat["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # 2. Weather, U-shaped HVAC response & delta-weather residual drivers
    if is_multivariate:
        feat["holiday"] = df["holiday"].astype(np.float32)
        feat["lag24_holiday"] = feat["holiday"].shift(24)
        feat["lag168_holiday"] = feat["holiday"].shift(168)

        feat["temperature1"] = df["temperature1"].astype(np.float32)
        feat["humidity1"] = df["humidity1"].astype(np.float32)
        feat["rain1"] = df["rain1"].astype(np.float32)
        feat["weather1"] = df["weather1"].astype(np.float32)

        comfort = 0.55
        feat["temp_cooling_deg"] = np.maximum(0.0, feat["temperature1"] - comfort)
        feat["temp_heating_deg"] = np.maximum(0.0, comfort - feat["temperature1"])
        feat["temp_dev_sq"] = (feat["temperature1"] - comfort) ** 2
        feat["heat_humidity_idx"] = feat["temperature1"] * feat["humidity1"]

        # Delta-weather & thermal inertia directly explain residual load Δy_t
        feat["temp_diff_24"] = feat["temperature1"] - feat["temperature1"].shift(24)
        feat["temp_diff_168"] = feat["temperature1"] - feat["temperature1"].shift(168)
        feat["hum_diff_24"] = feat["humidity1"] - feat["humidity1"].shift(24)
        feat["temp_roll24_mean"] = feat["temperature1"].rolling(24).mean()

    # 3. Strictly causal load lags (>= 24h) and rolling statistics
    power = df[TARGET_COL].astype(np.float64)
    for lag in (24, 48, 72, 168, 336):
        feat[f"lag_{lag}"] = power.shift(lag)

    feat["lag_diff_24_168"] = feat["lag_24"] - feat["lag_168"]
    feat["lag_diff_24_48"] = feat["lag_24"] - feat["lag_48"]

    p24 = power.shift(24)
    feat["roll24_mean"] = p24.rolling(24).mean()
    feat["roll24_std"] = p24.rolling(24).std()
    feat["roll24_max"] = p24.rolling(24).max()
    feat["roll24_min"] = p24.rolling(24).min()
    feat["roll24_load_factor"] = feat["roll24_mean"] / np.maximum(feat["roll24_max"], 1e-6)
    feat["roll168_mean"] = p24.rolling(168).mean()
    feat["ratio_24_168_mean"] = feat["roll24_mean"] / np.maximum(feat["roll168_mean"], 1e-6)

    feat[TARGET_COL] = power
    feat = feat.dropna().copy()
    feature_cols = [c for c in feat.columns if c != TARGET_COL]
    return feat, feature_cols
