"""Upgraded multi-horizon (24h) electricity load forecasting pipeline.

Improvements over the original `conv_lstm_forecast.py`:
1. Fixes the critical `showit` sliding-window bug (strictly causal daily rollout).
2. Leakage-free standardization fit strictly on the training split.
3. Domain feature engineering: cyclical calendar encodings, U-shaped HVAC
   temperature deviations, historical lags (24h/48h/168h), and rolling stats.
4. Upgraded architectures:
   - `conv1d_bigru_attn`: Multi-scale Conv1D + BiGRU Encoder + Cross-Attention
     Decoder conditioned on known future covariates (weather & calendar).
   - `conv_lstm`: Stabilized ConvLSTM2D + future-covariate Decoder.
   - `gbdt`: Causal 24h-ahead LightGBM (falls back to sklearn HistGBR).
   - `ensemble`: Validation-optimized blend of Deep Learning + GBDT.
5. Full evaluation suite (RMSE, MAE, MAPE, R2, Daily Peak Load Error) and
   JavaFX-compatible CSV export (`data/outputs/showit.csv`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import (
    TARGET_COL,
    LeakageFreeScaler,
    build_features,
    load_raw_dataset,
    make_daily_rollout_windows,
    make_seq2seq_windows,
    split_chronologically,
)
from metrics import compute_load_metrics, format_metrics, per_hour_rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "household_power_consumption_days.csv"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"


def build_conv1d_bigru_attention_model(
    lookback: int,
    horizon: int,
    n_past_features: int,
    n_future_features: int,
    learning_rate: float = 1e-3,
):
    """Multi-scale Conv1D + BiGRU Encoder with Cross-Attention Future Decoder."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    past_in = layers.Input(shape=(lookback, n_past_features), name="past_seq")
    future_in = layers.Input(shape=(horizon, n_future_features), name="future_cov")

    # Multi-scale temporal convolutions (local 3h & broader 7h patterns)
    c3 = layers.Conv1D(64, kernel_size=3, padding="same", activation="gelu")(past_in)
    c7 = layers.Conv1D(64, kernel_size=7, padding="same", activation="gelu")(past_in)
    enc = layers.Concatenate()([c3, c7])
    enc = layers.LayerNormalization()(enc)
    enc = layers.Dropout(0.15)(enc)

    # Bidirectional GRU encoder over full lookback sequence
    enc_seq = layers.Bidirectional(
        layers.GRU(64, return_sequences=True, dropout=0.15)
    )(enc)
    enc_seq = layers.LayerNormalization()(enc_seq)

    # Project future known covariates into decoder queries
    dec_q = layers.Dense(128, activation="gelu")(future_in)
    dec_q = layers.LayerNormalization()(dec_q)

    # Cross-attention: each future hour attends to relevant historical hours
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.1)(
        query=dec_q, value=enc_seq, key=enc_seq
    )
    dec = layers.Add()([dec_q, attn_out])
    dec = layers.LayerNormalization()(dec)

    # Sequence refinement over the 24h forecast horizon
    dec = layers.GRU(64, return_sequences=True, dropout=0.15)(dec)
    dec = layers.TimeDistributed(layers.Dense(64, activation="gelu"))(dec)
    dec = layers.Dropout(0.1)(dec)
    out = layers.TimeDistributed(layers.Dense(1))(dec)
    out = layers.Reshape((horizon,))(out)

    model = models.Model(inputs=[past_in, future_in], outputs=out, name="Conv1D_BiGRU_Attention")
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    model.compile(loss=tf.keras.losses.Huber(delta=1.0), optimizer=optimizer, metrics=["mae"])
    return model


def build_improved_conv_lstm_model(
    n_steps: int,
    n_length: int,
    horizon: int,
    n_past_features: int,
    n_future_features: int,
    learning_rate: float = 1e-3,
):
    """Stabilized ConvLSTM2D Encoder + Future-Covariate LSTM Decoder."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    lookback = n_steps * n_length
    past_in = layers.Input(shape=(lookback, n_past_features), name="past_seq")
    future_in = layers.Input(shape=(horizon, n_future_features), name="future_cov")

    x = layers.Reshape((n_steps, 1, n_length, n_past_features))(past_in)
    x = layers.ConvLSTM2D(
        filters=64,
        kernel_size=(1, 3),
        padding="same",
        activation="tanh",
        dropout=0.15,
    )(x)
    x = layers.LayerNormalization()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.Dropout(0.2)(x)

    # Repeat encoded context and fuse with known future covariates
    ctx = layers.RepeatVector(horizon)(x)
    dec = layers.Concatenate()([ctx, future_in])
    dec = layers.LSTM(128, return_sequences=True, dropout=0.15)(dec)
    dec = layers.TimeDistributed(layers.Dense(64, activation="gelu"))(dec)
    out = layers.TimeDistributed(layers.Dense(1))(dec)
    out = layers.Reshape((horizon,))(out)

    model = models.Model(inputs=[past_in, future_in], outputs=out, name="Improved_ConvLSTM2D")
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    model.compile(loss=tf.keras.losses.Huber(delta=1.0), optimizer=optimizer, metrics=["mae"])
    return model


def build_causal_tabular_features(raw_df: pd.DataFrame, future_cols: list[str]) -> Tuple[pd.DataFrame, list[str]]:
    """Build strictly 24h-ahead causal tabular features for GBDT models.

    Every load lag and rolling window is shifted by at least 24 hours so that
    predicting any hour in day D only uses load observations from day <= D-1.
    """
    feat_df, _, _ = build_features(raw_df)
    tab = feat_df[future_cols].copy()
    power = raw_df[TARGET_COL].reindex(feat_df.index)

    # Strictly causal lags >= 24h
    for lag in (24, 48, 72, 168, 336):
        tab[f"lag_{lag}"] = raw_df[TARGET_COL].shift(lag).reindex(feat_df.index)

    # Rolling statistics shifted by 24h
    p24 = raw_df[TARGET_COL].shift(24)
    tab["roll24_mean_d1"] = p24.rolling(24).mean().reindex(feat_df.index)
    tab["roll24_std_d1"] = p24.rolling(24).std().reindex(feat_df.index)
    tab["roll24_max_d1"] = p24.rolling(24).max().reindex(feat_df.index)
    tab["roll24_min_d1"] = p24.rolling(24).min().reindex(feat_df.index)
    tab["roll168_mean_d1"] = p24.rolling(168).mean().reindex(feat_df.index)

    tab[TARGET_COL] = power
    tab = tab.dropna().copy()
    tab_cols = [c for c in tab.columns if c != TARGET_COL]
    return tab, tab_cols


def fit_gbdt_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
):
    """Train LightGBM regressor (or sklearn HistGradientBoostingRegressor fallback)."""
    try:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        return model, "LightGBM"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_iter=600,
            learning_rate=0.04,
            max_leaf_nodes=63,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=None,
            random_state=42,
        )
        model.fit(X_train, y_train)
        return model, "HistGBR"


def find_best_blend_weight(y_val: np.ndarray, pred_dl: np.ndarray, pred_gbdt: np.ndarray) -> float:
    """Grid-search optimal DL weight w in [0, 1] minimizing validation RMSE."""
    best_w, best_rmse = 0.5, float("inf")
    for w in np.linspace(0.0, 1.0, 101):
        blend = w * pred_dl + (1.0 - w) * pred_gbdt
        rmse = float(np.sqrt(np.mean((y_val - blend) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_w = float(w)
    return best_w


def plot_results(
    timestamps: pd.DatetimeIndex,
    y_true_2d: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """Save 2-panel diagnostic plot: 30-day load trajectory & 24h RMSE profile."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), dpi=150)

    # Panel 1: Hourly trajectory (last 7 days zoomed for readability)
    zoom = min(168, y_true_2d.size)
    axes[0].plot(timestamps[-zoom:], y_true_2d.ravel()[-zoom:], label="Actual", color="black", linewidth=1.8)
    colors = ["#1f77b4", "#ff7f0e", "#d62728"]
    for idx, (name, pred_2d) in enumerate(preds_dict.items()):
        axes[0].plot(
            timestamps[-zoom:],
            pred_2d.ravel()[-zoom:],
            label=name,
            color=colors[idx % len(colors)],
            alpha=0.85,
            linestyle="--" if idx < len(preds_dict) - 1 else "-",
        )
    axes[0].set_title("7-Day Load Forecast Comparison (Test Set Tail)")
    axes[0].set_ylabel("Power Load")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.4)

    # Panel 2: Per-hour RMSE across the 24h forecast horizon
    hours = np.arange(24)
    for idx, (name, pred_2d) in enumerate(preds_dict.items()):
        axes[1].plot(
            hours,
            per_hour_rmse(y_true_2d, pred_2d),
            marker="o",
            label=name,
            color=colors[idx % len(colors)],
        )
    axes[1].set_title("Per-Hour RMSE Profile (0h - 23h)")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("RMSE")
    axes[1].set_xticks(hours)
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(
    arch: str = "conv1d_bigru_attn",
    lookback: int = 168,
    horizon: int = 24,
    epochs: int = 40,
    batch_size: int = 32,
    use_gbdt: bool = True,
    seed: int = 42,
) -> None:
    import tensorflow as tf

    np.random.seed(seed)
    tf.random.set_seed(seed)

    raw_df = load_raw_dataset(DATA_PATH)
    feat_df, past_cols, future_cols = build_features(raw_df)
    splits = split_chronologically(feat_df, val_days=30, test_days=30, show_days=30)

    # 1. Fit scalers strictly on training split
    scaler = LeakageFreeScaler(past_cols, future_cols).fit(splits.train_df)

    # 2. Build sliding windows for training & validation
    X_tr_p, X_tr_f, y_tr = make_seq2seq_windows(
        scaler.transform_past(splits.train_df),
        scaler.transform_future(splits.train_df),
        scaler.transform_target(splits.train_df),
        lookback=lookback,
        horizon=horizon,
    )

    val_with_ctx = pd.concat([splits.train_df.iloc[-lookback:], splits.val_df])
    X_va_p, X_va_f, y_va = make_seq2seq_windows(
        scaler.transform_past(val_with_ctx),
        scaler.transform_future(val_with_ctx),
        scaler.transform_target(val_with_ctx),
        lookback=lookback,
        horizon=horizon,
        stride=24,  # daily validation windows
    )

    # 3. Build & train Deep Learning model
    if arch == "conv1d_bigru_attn":
        dl_model = build_conv1d_bigru_attention_model(
            lookback, horizon, len(past_cols), len(future_cols)
        )
    elif arch == "conv_lstm":
        n_steps = lookback // 24
        dl_model = build_improved_conv_lstm_model(
            n_steps, 24, horizon, len(past_cols), len(future_cols)
        )
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODEL_DIR / f"{arch}_best.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path), monitor="val_loss", save_best_only=True, verbose=0
        ),
    ]

    print(f"Training {dl_model.name} | train windows={len(X_tr_p)}, val windows={len(X_va_p)}")
    dl_model.fit(
        [X_tr_p, X_tr_f],
        y_tr,
        validation_data=([X_va_p, X_va_f], y_va),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # 4. Strictly causal daily rollout evaluation on val / test / show splits
    val_start = len(splits.train_df)
    test_start = val_start + len(splits.val_df)
    show_start = test_start + len(splits.test_df)

    val_p, val_f, val_y_true, _ = make_daily_rollout_windows(
        feat_df, val_start, len(splits.val_df), scaler, lookback, horizon
    )
    test_p, test_f, test_y_true, test_ts = make_daily_rollout_windows(
        feat_df, test_start, len(splits.test_df), scaler, lookback, horizon
    )
    show_p, show_f, show_y_true, show_ts = make_daily_rollout_windows(
        feat_df, show_start, len(splits.show_df), scaler, lookback, horizon
    )

    dl_val_pred = scaler.inverse_target(dl_model.predict([val_p, val_f], verbose=0))
    dl_test_pred = scaler.inverse_target(dl_model.predict([test_p, test_f], verbose=0))
    dl_show_pred = scaler.inverse_target(dl_model.predict([show_p, show_f], verbose=0))

    print("\n=== Test Set (30-Day Daily 24h Rollout) Evaluation ===")
    print(format_metrics(dl_model.name, compute_load_metrics(test_y_true, dl_test_pred)))

    preds_for_plot: Dict[str, np.ndarray] = {dl_model.name: dl_test_pred}
    final_show_pred = dl_show_pred

    # 5. Optional Causal GBDT + Validation-Weighted Ensemble
    if use_gbdt:
        tab_df, tab_cols = build_causal_tabular_features(raw_df, future_cols)
        tr_mask = tab_df.index.isin(splits.train_df.index)
        va_mask = tab_df.index.isin(splits.val_df.index)
        te_mask = tab_df.index.isin(splits.test_df.index)
        sh_mask = tab_df.index.isin(splits.show_df.index)

        gbdt_model, gbdt_name = fit_gbdt_model(
            tab_df.loc[tr_mask, tab_cols].values,
            tab_df.loc[tr_mask, TARGET_COL].values,
            tab_df.loc[va_mask, tab_cols].values,
            tab_df.loc[va_mask, TARGET_COL].values,
        )

        gbdt_val_pred = gbdt_model.predict(tab_df.loc[va_mask, tab_cols].values).reshape(-1, horizon)
        gbdt_test_pred = gbdt_model.predict(tab_df.loc[te_mask, tab_cols].values).reshape(-1, horizon)
        gbdt_show_pred = gbdt_model.predict(tab_df.loc[sh_mask, tab_cols].values).reshape(-1, horizon)

        print(format_metrics(gbdt_name, compute_load_metrics(test_y_true, gbdt_test_pred)))

        w_dl = find_best_blend_weight(val_y_true, dl_val_pred, gbdt_val_pred)
        ens_test_pred = w_dl * dl_test_pred + (1.0 - w_dl) * gbdt_test_pred
        ens_show_pred = w_dl * dl_show_pred + (1.0 - w_dl) * gbdt_show_pred

        print(
            format_metrics(
                f"Ensemble (DL={w_dl:.2f}, {gbdt_name}={1 - w_dl:.2f})",
                compute_load_metrics(test_y_true, ens_test_pred),
            )
        )
        preds_for_plot[gbdt_name] = gbdt_test_pred
        preds_for_plot["Ensemble"] = ens_test_pred
        final_show_pred = ens_show_pred

    # 6. Export JavaFX-compatible showit.csv and diagnostic plot
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    show_out_path = OUTPUT_DIR / "showit.csv"
    out_df = pd.DataFrame(
        {
            "Time": show_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "Power1": final_show_pred.ravel(),
        }
    )
    out_df.to_csv(show_out_path, index=False)
    print(f"\nSaved 30-day forecast ({len(out_df)} rows) to {show_out_path}")
    print(format_metrics("Final Show Set", compute_load_metrics(show_y_true, final_show_pred)))

    plot_path = OUTPUT_DIR / "forecast_comparison.png"
    plot_results(test_ts, test_y_true, preds_for_plot, plot_path)
    print(f"Saved comparison plot to {plot_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upgraded 24h Power Load Forecasting Pipeline")
    parser.add_argument(
        "--arch",
        choices=["conv1d_bigru_attn", "conv_lstm"],
        default="conv1d_bigru_attn",
        help="Deep learning architecture to train.",
    )
    parser.add_argument("--lookback", type=int, default=168, help="Historical lookback hours (default: 168 = 7d).")
    parser.add_argument("--epochs", type=int, default=40, help="Max training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--no-gbdt", action="store_true", help="Disable GBDT & ensemble blending.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        arch=args.arch,
        lookback=args.lookback,
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_gbdt=not args.no_gbdt,
    )
