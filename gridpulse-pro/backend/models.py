"""GridPulse Pro V2 Engine:
- Residual Modeling (Δy_t = y_t - y_{t-168}) enabling tree extrapolation & neural stability
- 6-Model Arena: Seasonal Naive, Residual Ridge, Residual MLP, Residual HistGBR,
  Residual ExtraTrees, and Simplex-Optimized Stacking Ensemble
- Conformalized Quantile Regression (CQR) + Online Adaptive Conformal Inference (ACI)
- Expanding-Window Walk-Forward Cross-Validation across seasons
- Multi-season What-If Scenario Simulator (Summer Peak / Autumn / Winter Cold)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from data_pipeline import TARGET_COL
from feature_store import FEATURE_LABELS_ZH, build_causal_features


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    p10: np.ndarray | None = None,
    p90: np.ndarray | None = None,
) -> Dict[str, float]:
    n_days = len(y_true) // 24
    yt = np.asarray(y_true[: n_days * 24], dtype=np.float64)
    yp = np.asarray(y_pred[: n_days * 24], dtype=np.float64)

    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    mape = float(np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1e-6))) * 100.0)
    r2 = float(r2_score(yt, yp))

    yt_2d = yt.reshape(n_days, 24)
    yp_2d = yp.reshape(n_days, 24)
    true_peaks = np.max(yt_2d, axis=1)
    pred_peaks = np.max(yp_2d, axis=1)
    peak_mape = float(np.mean(np.abs((true_peaks - pred_peaks) / np.maximum(true_peaks, 1e-6))) * 100.0)
    peak_mae = float(np.mean(np.abs(true_peaks - pred_peaks)))

    res = {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MAPE": round(mape, 2),
        "R2": round(r2, 4),
        "Peak_MAE": round(peak_mae, 2),
        "Peak_MAPE": round(peak_mape, 2),
    }

    if p10 is not None and p90 is not None:
        lo = np.asarray(p10[: n_days * 24], dtype=np.float64)
        hi = np.asarray(p90[: n_days * 24], dtype=np.float64)
        picp = float(np.mean((yt >= lo) & (yt <= hi)) * 100.0)
        mpiw = float(np.mean(np.maximum(0.0, hi - lo)))
        res["PICP_80"] = round(picp, 1)
        res["MPIW"] = round(mpiw, 1)

    return res


def hourly_rmse_profile(y_true: np.ndarray, y_pred: np.ndarray) -> List[float]:
    n_days = len(y_true) // 24
    yt = y_true[: n_days * 24].reshape(n_days, 24)
    yp = y_pred[: n_days * 24].reshape(n_days, 24)
    return [round(float(v), 2) for v in np.sqrt(np.mean((yt - yp) ** 2, axis=0))]


def aci_daily_rollout(
    lo_raw: np.ndarray,
    hi_raw: np.ndarray,
    y_true: np.ndarray,
    q_init: float,
    alpha: float = 0.20,
    gamma: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray, float, List[float]]:
    """Online Adaptive Conformal Inference (ACI, Gibbs & Candès NeurIPS 2021).

    Updates the conformal margin `q_t` once per day after observing that day's
    empirical miscoverage rate, maintaining ~80% coverage under seasonal shift.
    """
    q = float(q_init)
    lo_out = np.empty_like(lo_raw, dtype=np.float64)
    hi_out = np.empty_like(hi_raw, dtype=np.float64)
    q_trace: List[float] = []
    n_days = len(y_true) // 24
    for day in range(n_days):
        s, e = day * 24, (day + 1) * 24
        lo_out[s:e] = lo_raw[s:e] - q
        hi_out[s:e] = hi_raw[s:e] + q
        q_trace.append(round(q, 1))
        miss_rate = float(np.mean((y_true[s:e] < lo_out[s:e]) | (y_true[s:e] > hi_out[s:e])))
        q = max(-200.0, q + gamma * (miss_rate - alpha))
    return lo_out, hi_out, q, q_trace


def run_walk_forward_cv(feat_df: pd.DataFrame, feature_cols: List[str], n_folds: int = 5) -> Dict[str, Any]:
    """Expanding-Window Walk-Forward CV across multiple months/seasons."""
    total_days = len(feat_df) // 24
    fold_days = 30 if total_days >= 240 else max(10, total_days // 10)
    min_train_days = max(60, total_days - n_folds * fold_days)
    actual_folds = max(2, min(n_folds, (total_days - min_train_days) // fold_days))

    folds_out = []
    agg: Dict[str, List[float]] = {k: [] for k in ("naive", "ridge", "gbdt", "et", "ens")}

    for f in range(actual_folds):
        tr_end = (min_train_days + f * fold_days) * 24
        te_end = tr_end + fold_days * 24
        tr_df = feat_df.iloc[:tr_end]
        te_df = feat_df.iloc[tr_end:te_end]

        anc_tr = tr_df["lag_168"].values
        anc_te = te_df["lag_168"].values
        X_tr, y_tr_res = tr_df[feature_cols].values, tr_df[TARGET_COL].values - anc_tr
        X_te, y_te_raw = te_df[feature_cols].values, te_df[TARGET_COL].values

        xs = StandardScaler().fit(X_tr)
        ridge = Ridge(alpha=30.0).fit(xs.transform(X_tr), y_tr_res)
        gbdt = HistGradientBoostingRegressor(
            max_iter=220, learning_rate=0.05, max_leaf_nodes=45, l2_regularization=2.0,
            early_stopping=True, random_state=42
        ).fit(X_tr, y_tr_res)
        et = ExtraTreesRegressor(
            n_estimators=70, max_depth=15, min_samples_leaf=3, n_jobs=-1, random_state=42
        ).fit(X_tr, y_tr_res)

        p_naive = anc_te
        p_ridge = ridge.predict(xs.transform(X_te)) + anc_te
        p_gbdt = gbdt.predict(X_te) + anc_te
        p_et = et.predict(X_te) + anc_te
        p_ens = 0.55 * p_et + 0.35 * p_gbdt + 0.10 * p_ridge

        m_naive = evaluate_predictions(y_te_raw, p_naive)
        m_ridge = evaluate_predictions(y_te_raw, p_ridge)
        m_gbdt = evaluate_predictions(y_te_raw, p_gbdt)
        m_et = evaluate_predictions(y_te_raw, p_et)
        m_ens = evaluate_predictions(y_te_raw, p_ens)

        for k, m in (("naive", m_naive), ("ridge", m_ridge), ("gbdt", m_gbdt), ("et", m_et), ("ens", m_ens)):
            agg[k].append(m["MAPE"])

        period_label = f"{te_df.index[0].strftime('%Y-%m-%d')} ~ {te_df.index[-1].strftime('%m-%d')}"
        folds_out.append(
            {
                "fold": f + 1,
                "period": period_label,
                "trainDays": tr_end // 24,
                "naiveMape": m_naive["MAPE"],
                "ridgeMape": m_ridge["MAPE"],
                "gbdtMape": m_gbdt["MAPE"],
                "etMape": m_et["MAPE"],
                "ensMape": m_ens["MAPE"],
                "ensRmse": m_ens["RMSE"],
                "ensPeakMape": m_ens["Peak_MAPE"],
            }
        )

    return {
        "nFolds": actual_folds,
        "foldDays": fold_days,
        "meanMape": {k: round(float(np.mean(v)), 2) for k, v in agg.items()},
        "folds": folds_out,
    }


@dataclass
class TrainedArena:
    dataset_name: str
    is_multivariate: bool
    feature_cols: List[str]
    raw_df: pd.DataFrame
    show_index: pd.DatetimeIndex
    gbdt_p50: HistGradientBoostingRegressor
    gbdt_p10: HistGradientBoostingRegressor
    gbdt_p90: HistGradientBoostingRegressor
    et_model: ExtraTreesRegressor
    mlp_model: MLPRegressor
    ridge_model: Ridge
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    blend_weights: Tuple[float, float, float, float]  # (gbdt, et, mlp, ridge)
    summary_payload: Dict[str, Any]


def train_model_arena(
    dataset_name: str,
    raw_df: pd.DataFrame,
    is_multivariate: bool,
    profile: Dict[str, Any],
    show_days: int = 30,
) -> TrainedArena:
    """Train 6 models with Residual Learning (Δy = y - lag_168), CQR+ACI, and Walk-Forward CV."""
    t_all = time.perf_counter()
    feat_df, feature_cols = build_causal_features(raw_df, is_multivariate)

    total_days = len(feat_df) // 24
    if total_days < 45:
        raise ValueError(f"有效数据不足（{total_days} 天），至少需要 45 天小时级数据。")

    show_days = max(7, min(60, int(show_days)))
    if total_days < (30 + 30 + show_days + 30):
        show_days = min(show_days, max(7, total_days // 5))
        val_days = max(7, total_days // 6)
        test_days = max(7, total_days // 6)
    else:
        val_days, test_days = 30, 30

    h_show, h_test, h_val = show_days * 24, test_days * 24, val_days * 24
    tr_end = len(feat_df) - (h_val + h_test + h_show)
    va_end = tr_end + h_val
    te_end = va_end + h_test

    tr_df = feat_df.iloc[:tr_end]
    va_df = feat_df.iloc[tr_end:va_end]
    te_df = feat_df.iloc[va_end:te_end]
    sh_df = feat_df.iloc[te_end:]

    # Residual anchor: y_{t-168} (enables tree extrapolation + stabilizes MLP/Ridge)
    anc_tr = tr_df["lag_168"].values
    anc_va = va_df["lag_168"].values
    anc_te = te_df["lag_168"].values
    anc_sh = sh_df["lag_168"].values

    X_tr, y_tr_res = tr_df[feature_cols].values, tr_df[TARGET_COL].values - anc_tr
    X_va, y_va_raw = va_df[feature_cols].values, va_df[TARGET_COL].values
    X_te, y_te_raw = te_df[feature_cols].values, te_df[TARGET_COL].values
    X_sh, y_sh_raw = sh_df[feature_cols].values, sh_df[TARGET_COL].values

    arena_rows: List[Dict[str, Any]] = []

    # 1. Seasonal Naive Baseline (t-168h)
    t0 = time.perf_counter()
    naive_te, naive_sh = anc_te.copy(), anc_sh.copy()
    naive_metrics = evaluate_predictions(y_te_raw, naive_te)
    arena_rows.append(
        {
            "id": "seasonal_naive",
            "name": "上周同期基线 (Seasonal Naive)",
            "type": "统计基线",
            "trainSec": round(time.perf_counter() - t0, 3),
            "metrics": naive_metrics,
        }
    )

    # Leakage-free standardization on residual target
    x_scaler = StandardScaler().fit(X_tr)
    y_scaler = StandardScaler().fit(y_tr_res.reshape(-1, 1))
    X_tr_s, X_va_s, X_te_s, X_sh_s = (
        x_scaler.transform(X_tr),
        x_scaler.transform(X_va),
        x_scaler.transform(X_te),
        x_scaler.transform(X_sh),
    )

    # 2. Residual Ridge Regression
    t0 = time.perf_counter()
    ridge = Ridge(alpha=30.0).fit(X_tr_s, y_tr_res)
    ridge_va = ridge.predict(X_va_s) + anc_va
    ridge_te = ridge.predict(X_te_s) + anc_te
    ridge_sh = ridge.predict(X_sh_s) + anc_sh
    arena_rows.append(
        {
            "id": "ridge",
            "name": "残差岭回归 (Residual Ridge)",
            "type": "线性模型",
            "trainSec": round(time.perf_counter() - t0, 3),
            "metrics": evaluate_predictions(y_te_raw, ridge_te),
        }
    )

    # 3. Residual MLP Neural Network
    t0 = time.perf_counter()
    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=5e-2,
        batch_size=64,
        learning_rate_init=1e-3,
        max_iter=150,
        early_stopping=True,
        n_iter_no_change=12,
        random_state=42,
    )
    mlp.fit(X_tr_s, y_scaler.transform(y_tr_res.reshape(-1, 1)).ravel())
    mlp_va = y_scaler.inverse_transform(mlp.predict(X_va_s).reshape(-1, 1)).ravel() + anc_va
    mlp_te = y_scaler.inverse_transform(mlp.predict(X_te_s).reshape(-1, 1)).ravel() + anc_te
    mlp_sh = y_scaler.inverse_transform(mlp.predict(X_sh_s).reshape(-1, 1)).ravel() + anc_sh
    arena_rows.append(
        {
            "id": "mlp",
            "name": "残差神经网络 (Residual MLP)",
            "type": "神经网络",
            "trainSec": round(time.perf_counter() - t0, 3),
            "metrics": evaluate_predictions(y_te_raw, mlp_te),
        }
    )

    # 4. Residual ExtraTreesRegressor (low-variance bagging tree ensemble)
    t0 = time.perf_counter()
    et_model = ExtraTreesRegressor(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42,
    ).fit(X_tr, y_tr_res)
    et_va = et_model.predict(X_va) + anc_va
    et_te = et_model.predict(X_te) + anc_te
    et_sh = et_model.predict(X_sh) + anc_sh
    arena_rows.append(
        {
            "id": "extratrees",
            "name": "残差极端随机树 (Residual ExtraTrees)",
            "type": "Bagging 树",
            "trainSec": round(time.perf_counter() - t0, 3),
            "metrics": evaluate_predictions(y_te_raw, et_te),
        }
    )

    # 5. Residual HistGradientBoosting + Raw Quantile P10/P90
    t0 = time.perf_counter()
    gbdt_p50 = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.035, max_leaf_nodes=45, l2_regularization=2.0,
        early_stopping=True, random_state=42
    ).fit(X_tr, y_tr_res)

    gbdt_p10 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.10, max_iter=250, learning_rate=0.04,
        max_leaf_nodes=31, l2_regularization=2.0, early_stopping=True, random_state=42
    ).fit(X_tr, y_tr_res)

    gbdt_p90 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.90, max_iter=250, learning_rate=0.04,
        max_leaf_nodes=31, l2_regularization=2.0, early_stopping=True, random_state=42
    ).fit(X_tr, y_tr_res)

    gbdt_va, gbdt_te, gbdt_sh = gbdt_p50.predict(X_va) + anc_va, gbdt_p50.predict(X_te) + anc_te, gbdt_p50.predict(X_sh) + anc_sh
    raw_p10_va, raw_p90_va = gbdt_p10.predict(X_va) + anc_va, gbdt_p90.predict(X_va) + anc_va
    raw_p10_te, raw_p90_te = gbdt_p10.predict(X_te) + anc_te, gbdt_p90.predict(X_te) + anc_te
    raw_p10_sh, raw_p90_sh = gbdt_p10.predict(X_sh) + anc_sh, gbdt_p90.predict(X_sh) + anc_sh

    raw_quantile_metrics = evaluate_predictions(y_te_raw, gbdt_te, raw_p10_te, raw_p90_te)
    arena_rows.append(
        {
            "id": "gbdt",
            "name": "残差梯度提升树 (Residual HistGBR)",
            "type": "Boosting 树",
            "trainSec": round(time.perf_counter() - t0, 3),
            "metrics": raw_quantile_metrics,
        }
    )

    # 6. Simplex-Optimized Heterogeneous Stacking Ensemble + CQR-ACI Uncertainty
    t0 = time.perf_counter()
    P_va = np.column_stack([gbdt_va, et_va, mlp_va, ridge_va])
    P_te = np.column_stack([gbdt_te, et_te, mlp_te, ridge_te])
    P_sh = np.column_stack([gbdt_sh, et_sh, mlp_sh, ridge_sh])
    opt = minimize(
        lambda w: float(np.mean((y_va_raw - P_va @ w) ** 2)),
        x0=[0.25, 0.45, 0.20, 0.10],
        bounds=[(0.0, 1.0)] * 4,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = tuple(float(x) for x in opt.x)
    ens_va = P_va @ np.array(w)
    ens_te = P_te @ np.array(w)
    ens_sh = P_sh @ np.array(w)

    # Center raw quantile half-widths around ensemble center, then apply CQR + Online ACI
    half_lo_va = np.maximum(0.0, gbdt_va - raw_p10_va)
    half_hi_va = np.maximum(0.0, raw_p90_va - gbdt_va)
    ens_lo_va_raw, ens_hi_va_raw = ens_va - half_lo_va, ens_va + half_hi_va

    half_lo_te = np.maximum(0.0, gbdt_te - raw_p10_te)
    half_hi_te = np.maximum(0.0, raw_p90_te - gbdt_te)
    ens_lo_te_raw, ens_hi_te_raw = ens_te - half_lo_te, ens_te + half_hi_te

    half_lo_sh = np.maximum(0.0, gbdt_sh - raw_p10_sh)
    half_hi_sh = np.maximum(0.0, raw_p90_sh - gbdt_sh)
    ens_lo_sh_raw, ens_hi_sh_raw = ens_sh - half_lo_sh, ens_sh + half_hi_sh

    # CQR finite-sample quantile calibration on validation set
    cal_scores = np.maximum(ens_lo_va_raw - y_va_raw, y_va_raw - ens_hi_va_raw)
    q_level = min(1.0, np.ceil((len(cal_scores) + 1) * 0.80) / len(cal_scores))
    cqr_q0 = float(np.quantile(cal_scores, q_level))

    # Adaptive Conformal Inference (ACI) daily rollout through test -> show
    gamma_step = float(max(30.0, np.std(y_va_raw) * 0.12))
    cqr_lo_te, cqr_hi_te, q_after_te, _ = aci_daily_rollout(
        ens_lo_te_raw, ens_hi_te_raw, y_te_raw, cqr_q0, alpha=0.20, gamma=gamma_step
    )
    cqr_lo_sh, cqr_hi_sh, q_after_sh, show_q_trace = aci_daily_rollout(
        ens_lo_sh_raw, ens_hi_sh_raw, y_sh_raw, q_after_te, alpha=0.20, gamma=gamma_step
    )
    # Guarantee monotonic P10 <= P50 <= P90
    cqr_lo_te = np.minimum(cqr_lo_te, ens_te)
    cqr_hi_te = np.maximum(cqr_hi_te, ens_te)
    cqr_lo_sh = np.minimum(cqr_lo_sh, ens_sh)
    cqr_hi_sh = np.maximum(cqr_hi_sh, ens_sh)

    ens_metrics = evaluate_predictions(y_te_raw, ens_te, cqr_lo_te, cqr_hi_te)
    ens_raw_picp = evaluate_predictions(y_te_raw, ens_te, ens_lo_te_raw, ens_hi_te_raw)["PICP_80"]
    show_metrics = evaluate_predictions(y_sh_raw, ens_sh, cqr_lo_sh, cqr_hi_sh)
    show_raw_picp = evaluate_predictions(y_sh_raw, ens_sh, ens_lo_sh_raw, ens_hi_sh_raw)["PICP_80"]

    arena_rows.append(
        {
            "id": "ensemble",
            "name": f"异构 Stacking + CQR-ACI (ET:{w[1]:.2f}/M:{w[2]:.2f}/G:{w[0]:.2f}/R:{w[3]:.2f})",
            "type": "融合+共形校准",
            "trainSec": round(time.perf_counter() - t0, 3),
            "metrics": ens_metrics,
        }
    )

    arena_rows.sort(key=lambda r: r["metrics"]["RMSE"])
    champion_id = arena_rows[0]["id"]
    for row in arena_rows:
        row["isChampion"] = row["id"] == champion_id

    # Permutation Importance on validation set (using ExtraTrees / GBDT)
    perm = permutation_importance(
        gbdt_p50, X_va, y_va_raw - anc_va, n_repeats=3, random_state=42, scoring="neg_root_mean_squared_error"
    )
    imp_pairs = sorted(zip(feature_cols, perm.importances_mean), key=lambda x: x[1], reverse=True)[:10]
    max_imp = max((v for _, v in imp_pairs), default=1.0) or 1.0
    feature_importance = [
        {
            "feature": col,
            "label": FEATURE_LABELS_ZH.get(col, col),
            "importance": round(max(0.0, float(val)), 2),
            "pct": round(max(0.0, float(val)) / max_imp * 100.0, 1),
        }
        for col, val in imp_pairs
    ]

    # Multi-fold Expanding-Window Walk-Forward CV across seasons
    walk_forward = run_walk_forward_cv(feat_df, feature_cols, n_folds=5)

    # Available What-If seasonal windows in the dataset
    seasons_available = []
    if is_multivariate:
        for sid, label, month_num in (
            ("summer", "☀️ 夏季高峰典型段 (7月)", 7),
            ("autumn", "🍂 秋季过渡典型段 (10月)", 10),
            ("winter", "❄️ 冬季寒潮典型段 (12月)", 12),
        ):
            m_mask = raw_df.index.month == month_num
            if int(m_mask.sum()) >= 72:
                seasons_available.append({"id": sid, "label": label, "month": month_num})
    if not seasons_available:
        seasons_available.append({"id": "latest", "label": "最近 72 小时", "month": int(raw_df.index[-1].month)})

    # Build hourly records for show split
    n_sh = (len(y_sh_raw) // 24) * 24
    records = []
    for i in range(n_sh):
        act = float(y_sh_raw[i])
        pred = float(ens_sh[i])
        err = pred - act
        records.append(
            {
                "time": sh_df.index[i].strftime("%Y-%m-%d %H:%M:%S"),
                "actual": round(act, 2),
                "ensemble": round(pred, 2),
                "extratrees": round(float(et_sh[i]), 2),
                "gbdt": round(float(gbdt_sh[i]), 2),
                "mlp": round(float(mlp_sh[i]), 2),
                "ridge": round(float(ridge_sh[i]), 2),
                "seasonal_naive": round(float(naive_sh[i]), 2),
                "p10": round(float(cqr_lo_sh[i]), 2),
                "p90": round(float(cqr_hi_sh[i]), 2),
                "error": round(err, 2),
                "ape": round(abs(err) / max(abs(act), 1e-6) * 100.0, 2),
            }
        )

    mape_gain_pct = round(
        (naive_metrics["MAPE"] - ens_metrics["MAPE"]) / max(naive_metrics["MAPE"], 1e-6) * 100.0, 1
    )

    payload = {
        "dataset": dataset_name,
        "profile": profile,
        "elapsedSec": round(time.perf_counter() - t_all, 2),
        "showDays": n_sh // 24,
        "championId": champion_id,
        "mapeGainVsNaive": mape_gain_pct,
        "totalPredictedMWh": round(float(np.sum(ens_sh[:n_sh])) / 1000.0, 1),
        "peakPredictedKW": round(float(np.max(ens_sh[:n_sh])), 1),
        "valleyPredictedKW": round(float(np.min(ens_sh[:n_sh])), 1),
        "ensembleMetrics": ens_metrics,
        "showMetrics": show_metrics,
        "cqrAudit": {
            "cqrInitMargin": round(cqr_q0, 1),
            "testRawPicp": ens_raw_picp,
            "testCalibratedPicp": ens_metrics["PICP_80"],
            "showRawPicp": show_raw_picp,
            "showCalibratedPicp": show_metrics["PICP_80"],
            "aciMarginTrace": show_q_trace,
        },
        "walkForwardCV": walk_forward,
        "availableSeasons": seasons_available,
        "hourlyRmse": hourly_rmse_profile(y_sh_raw[:n_sh], ens_sh[:n_sh]),
        "arena": arena_rows,
        "featureImportance": feature_importance,
        "records": records,
    }

    return TrainedArena(
        dataset_name=dataset_name,
        is_multivariate=is_multivariate,
        feature_cols=feature_cols,
        raw_df=raw_df,
        show_index=sh_df.index[:n_sh],
        gbdt_p50=gbdt_p50,
        gbdt_p10=gbdt_p10,
        gbdt_p90=gbdt_p90,
        et_model=et_model,
        mlp_model=mlp,
        ridge_model=ridge,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        blend_weights=w,
        summary_payload=payload,
    )


def run_whatif_scenario(
    arena: TrainedArena,
    temp_delta: float = 0.0,
    humidity_delta: float = 0.0,
    rain_override: float | None = None,
    holiday_override: float | None = None,
    season: str = "summer",
    horizon_hours: int = 72,
) -> Dict[str, Any]:
    """Perturb weather/holiday covariates on a selected seasonal 72h window."""
    if not arena.is_multivariate:
        raise ValueError("当前所选数据集为单变量数据（不含气象/节假日列），请切换至多变量数据集进行极端天气推演。")

    month_map = {"summer": 7, "autumn": 10, "winter": 12}
    target_month = month_map.get(season, 12)
    horizon_hours = max(24, min(168, int(horizon_hours)))

    # Locate target window inside raw_df
    month_positions = np.where(arena.raw_df.index.month == target_month)[0]
    if len(month_positions) >= horizon_hours and month_positions[0] >= 400:
        # Pick mid-month 72h window so lags are fully valid
        mid = len(month_positions) // 2
        end_pos = int(min(month_positions[-1] + 1, month_positions[mid] + horizon_hours // 2))
        start_pos = end_pos - horizon_hours
    else:
        end_pos = len(arena.raw_df)
        start_pos = end_pos - horizon_hours

    target_times = arena.raw_df.index[start_pos:end_pos]
    overrides = {
        "temp_delta": float(temp_delta),
        "humidity_delta": float(humidity_delta),
        "rain_override": rain_override,
        "holiday_override": holiday_override,
    }

    base_df, _ = build_causal_features(arena.raw_df, True)
    sim_df, _ = build_causal_features(
        arena.raw_df, True, weather_overrides=overrides, override_slice=slice(start_pos, end_pos)
    )

    base_slice = base_df.loc[base_df.index.isin(target_times)]
    sim_slice = sim_df.loc[sim_df.index.isin(target_times)]

    def predict_blend(df_slice: pd.DataFrame) -> np.ndarray:
        anc = df_slice["lag_168"].values
        X = df_slice[arena.feature_cols].values
        Xs = arena.x_scaler.transform(X)
        p_g = arena.gbdt_p50.predict(X) + anc
        p_e = arena.et_model.predict(X) + anc
        p_m = arena.y_scaler.inverse_transform(arena.mlp_model.predict(Xs).reshape(-1, 1)).ravel() + anc
        p_r = arena.ridge_model.predict(Xs) + anc
        w_g, w_e, w_m, w_r = arena.blend_weights
        return w_g * p_g + w_e * p_e + w_m * p_m + w_r * p_r

    base_pred = predict_blend(base_slice)
    sim_pred = predict_blend(sim_slice)
    delta = sim_pred - base_pred

    base_peak = float(np.max(base_pred))
    sim_peak = float(np.max(sim_pred))
    peak_delta_kw = sim_peak - base_peak
    peak_delta_pct = (peak_delta_kw / max(base_peak, 1e-6)) * 100.0
    total_delta_mwh = float(np.sum(delta)) / 1000.0
    base_temp_avg = float(arena.raw_df.iloc[start_pos:end_pos]["temperature1"].mean())
    sim_temp_avg = float(np.clip(base_temp_avg + temp_delta, 0.0, 1.0))

    if peak_delta_pct >= 5.0:
        alert_level = "高危预警"
        advice = "峰值负荷显著激增（≥5%），建议提前启备燃气/抽水蓄能调峰机组，启动工商业需求侧响应。"
    elif peak_delta_pct >= 2.0:
        alert_level = "中度关注"
        advice = "峰值负荷明显抬升，建议增加 3%~5% 旋转备用容量，重点盯防晚高峰关键断面潮流。"
    elif peak_delta_pct <= -2.0:
        alert_level = "低谷消纳提醒"
        advice = "情景扰动使负荷回落（如冬季回暖采暖减少或节假日停工），需关注新能源消纳与低谷调压。"
    else:
        alert_level = "运行平稳"
        advice = "负荷波动处于常规安全裕度内，按常规日前调度计划执行即可。"

    points = [
        {
            "time": ts.strftime("%m-%d %H:00"),
            "baseline": round(float(b), 2),
            "scenario": round(float(s), 2),
            "delta": round(float(s - b), 2),
        }
        for ts, b, s in zip(base_slice.index, base_pred, sim_pred)
    ]

    return {
        "season": season,
        "windowRange": f"{target_times[0].strftime('%Y-%m-%d')} ~ {target_times[-1].strftime('%Y-%m-%d')}",
        "baseTempAvg": round(base_temp_avg, 3),
        "simTempAvg": round(sim_temp_avg, 3),
        "basePeakKW": round(base_peak, 1),
        "scenarioPeakKW": round(sim_peak, 1),
        "peakDeltaKW": round(peak_delta_kw, 1),
        "peakDeltaPct": round(peak_delta_pct, 2),
        "totalDeltaMWh": round(total_delta_mwh, 2),
        "alertLevel": alert_level,
        "dispatchAdvice": advice,
        "points": points,
    }
