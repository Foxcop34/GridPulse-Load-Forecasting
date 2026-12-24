"""Data ingestion, schema detection, and quality profiling for GridPulse Pro."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

TARGET_COL = "power"
WEATHER_COLS = ("temperature1", "humidity1", "rain1", "weather1")
CALENDAR_COLS = ("week", "holiday")


def load_dataset(csv_path: Path) -> Tuple[pd.DataFrame, bool, Dict[str, Any]]:
    """Load multivariate or univariate load CSV and compute a data quality profile."""
    with csv_path.open("r", encoding="latin1", errors="ignore") as f:
        first_line = f.readline().strip()

    first_cols = [c.strip() for c in first_line.split(",")]
    has_time_header = any(c.lower() in ("datetime", "time", "date", "timestamp") for c in first_cols)

    if has_time_header:
        df = pd.read_csv(csv_path, header=0, encoding="latin1")
        time_col = next(c for c in df.columns if c.strip().lower() in ("datetime", "time", "date", "timestamp"))
        df[time_col] = pd.to_datetime(df[time_col], format="mixed")
        df = df.set_index(time_col).sort_index()
        df.index.name = "datetime"
        if TARGET_COL not in df.columns:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                raise ValueError("未找到数值类型的电力负荷列。")
            df = df.rename(columns={num_cols[0]: TARGET_COL})
    else:
        df = pd.read_csv(csv_path, header=None, encoding="latin1")
        if df.shape[1] < 2:
            raise ValueError("CSV 至少需要 2 列（时间列与负荷列）。")
        df = df.iloc[:, :2].copy()
        df.columns = ["datetime", TARGET_COL]
        df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
        df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
        df = df.set_index("datetime").sort_index()

    missing_before = int(df.isnull().sum().sum())
    dup_count = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")]
    if missing_before > 0:
        df = df.interpolate(method="time").bfill().ffill()

    is_multi = all(c in df.columns for c in (*WEATHER_COLS, *CALENDAR_COLS))

    power = df[TARGET_COL].values.astype(np.float64)
    q1, q3 = np.percentile(power, [25, 75])
    iqr = q3 - q1
    outliers = int(np.sum((power < q1 - 1.5 * iqr) | (power > q3 + 1.5 * iqr)))

    # Typical daily load factor = mean / max
    mean_load = float(np.mean(power))
    peak_load = float(np.max(power))
    valley_load = float(np.min(power))

    profile = {
        "fileName": csv_path.name,
        "rows": int(len(df)),
        "days": int(len(df) // 24),
        "isMultivariate": is_multi,
        "columns": list(df.columns),
        "startTime": df.index[0].strftime("%Y-%m-%d %H:%M"),
        "endTime": df.index[-1].strftime("%Y-%m-%d %H:%M"),
        "missingFixed": missing_before,
        "duplicatesRemoved": dup_count,
        "outlierPoints": outliers,
        "meanLoad": round(mean_load, 2),
        "peakLoad": round(peak_load, 2),
        "valleyLoad": round(valley_load, 2),
        "peakValleyRatio": round(peak_load / max(valley_load, 1e-6), 2),
        "loadFactor": round(mean_load / max(peak_load, 1e-6), 3),
    }
    return df, is_multi, profile


def list_available_datasets(raw_dir: Path) -> List[Dict[str, Any]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(raw_dir.glob("*.csv"), key=lambda x: x.name.lower()):
        try:
            _, _, prof = load_dataset(p)
            items.append(prof)
        except Exception:
            continue
    return items
