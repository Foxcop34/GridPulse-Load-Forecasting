"""Comprehensive evaluation metrics for power system load forecasting."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_load_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard & power-grid-specific load forecasting metrics.

    Args:
        y_true: Ground truth load array of shape (n_days, 24) or (N,).
        y_pred: Predicted load array of the same shape.

    Returns:
        Dictionary containing RMSE, MAE, MAPE (%), R2, and Daily Peak Load MAPE (%).
    """
    yt_flat = np.asarray(y_true, dtype=np.float64).ravel()
    yp_flat = np.asarray(y_pred, dtype=np.float64).ravel()

    rmse = float(np.sqrt(mean_squared_error(yt_flat, yp_flat)))
    mae = float(mean_absolute_error(yt_flat, yp_flat))
    eps = 1e-6
    mape = float(np.mean(np.abs((yt_flat - yp_flat) / np.maximum(np.abs(yt_flat), eps))) * 100.0)
    r2 = float(r2_score(yt_flat, yp_flat))

    metrics = {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE(%)": mape,
        "R2": r2,
    }

    # Daily peak load error (crucial for power grid spinning reserve & dispatch)
    if y_true.ndim == 2 and y_true.shape[1] == 24:
        true_peaks = np.max(y_true, axis=1)
        pred_peaks = np.max(y_pred, axis=1)
        peak_mae = float(np.mean(np.abs(true_peaks - pred_peaks)))
        peak_mape = float(np.mean(np.abs((true_peaks - pred_peaks) / np.maximum(true_peaks, eps))) * 100.0)
        metrics["Peak_MAE"] = peak_mae
        metrics["Peak_MAPE(%)"] = peak_mape

    return metrics


def per_hour_rmse(y_true_2d: np.ndarray, y_pred_2d: np.ndarray) -> np.ndarray:
    """Compute RMSE for each of the 24 forecast hours."""
    return np.sqrt(np.mean((y_true_2d - y_pred_2d) ** 2, axis=0))


def format_metrics(name: str, metrics: Dict[str, float]) -> str:
    parts = [f"{k}={v:.3f}" for k, v in metrics.items()]
    return f"[{name}] " + " | ".join(parts)
