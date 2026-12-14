"""Leakage-free walk-forward training pipeline for crude oil shock & volatility forecasting."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from xgboost import XGBClassifier, XGBRegressor

from src.evaluate import (
    classification_metrics,
    evaluate_anomaly_proxy,
    evaluate_gmm_diagnostics,
    regression_metrics,
    summarize_crises,
)
from src.features import (
    ANOMALY_COLS,
    FEATURE_COLS,
    HAR_COLS,
    HORIZON,
    LSTM_COLS,
    REGIME_COLS,
    TAIL_CRASH_THRESHOLD_PCT,
    load_modeling_frame,
)
from src.ingest import RAW_MARKET_PATH

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("PETROLEUM_MODEL_DIR", PROJECT_DIR / "saved_models"))
SEQ_LEN = 20
SEED = 42


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def fit_chronological_calibrated_lr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    embargo: int = HORIZON,
):
    """Fit StandardScaler + LogisticRegression on earlier 80%, then Platt sigmoid on later 20% after embargo."""
    cal_split = int(len(X_train) * 0.80)
    cal_start = cal_split + embargo
    X_base, y_base = X_train[:cal_split], y_train[:cal_split]
    X_cal, y_cal = X_train[cal_start:], y_train[cal_start:]

    cal_scaler = StandardScaler()
    X_base_s = cal_scaler.fit_transform(X_base)
    base_lr = LogisticRegression(max_iter=1000, random_state=SEED)
    base_lr.fit(X_base_s, y_base)

    X_cal_s = cal_scaler.transform(X_cal)
    cal_lr = CalibratedClassifierCV(base_lr, method="sigmoid", cv="prefit")
    cal_lr.fit(X_cal_s, y_cal)
    return cal_lr, base_lr, cal_scaler


def fit_gmm_regimes(X_train_regime: np.ndarray, X_eval_regime: np.ndarray | None = None):
    """Fit 3-state GMM on training slice only; label states by rv_21 centroid rank."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train_regime)
    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=SEED, n_init=5)
    gmm.fit(X_tr_s)

    centers = scaler.inverse_transform(gmm.means_)
    # REGIME_COLS = ["brent_ret", "rv_21", "vix"] -> index 1 is rv_21
    order = np.argsort(centers[:, 1])
    names = ["Low-Vol", "Elevated-Stress", "Crisis"]
    mapping = {int(comp_idx): names[rank] for rank, comp_idx in enumerate(order)}

    if X_eval_regime is None:
        return gmm, scaler, mapping
    preds = gmm.predict(scaler.transform(X_eval_regime))
    return gmm, scaler, mapping, [mapping[int(c)] for c in preds]


def build_sequences(
    X_2d: np.ndarray,
    y: np.ndarray,
    seq_len: int = SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build causal 3D sequences (n_samples, seq_len, n_features) aligned to target y[i]."""
    Xs, ys = [], []
    for i in range(seq_len - 1, len(X_2d)):
        Xs.append(X_2d[i - seq_len + 1 : i + 1])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def train_lstm_fold(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_test_df: pd.DataFrame,
    y_test: np.ndarray,
    epochs: int = 25,
) -> np.ndarray:
    """Train LSTM strictly on training fold using training-only scalers."""
    set_seeds(SEED)
    scaler_X = StandardScaler()
    X_tr_scaled = scaler_X.fit_transform(X_train_df[LSTM_COLS].values)
    X_te_scaled = scaler_X.transform(X_test_df[LSTM_COLS].values)

    X_tr_seq, y_tr_seq = build_sequences(X_tr_scaled, y_train, SEQ_LEN)
    # Prepend last (SEQ_LEN - 1) scaled training rows so every test row has a full window
    combo_X = np.vstack([X_tr_scaled[-(SEQ_LEN - 1) :], X_te_scaled])
    combo_y = np.concatenate([y_train[-(SEQ_LEN - 1) :], y_test])
    X_te_seq, _ = build_sequences(combo_X, combo_y, SEQ_LEN)

    scaler_y = StandardScaler()
    y_tr_s = scaler_y.fit_transform(y_tr_seq.reshape(-1, 1)).ravel()

    model = Sequential([
        LSTM(64, input_shape=(SEQ_LEN, len(LSTM_COLS)), return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    es = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    model.fit(
        X_tr_seq,
        y_tr_s,
        epochs=epochs,
        batch_size=128,
        validation_split=0.15,
        shuffle=False,
        callbacks=[es],
        verbose=0,
    )
    preds_s = model.predict(X_te_seq, verbose=0).ravel()
    preds = scaler_y.inverse_transform(preds_s.reshape(-1, 1)).ravel()
    return np.maximum(preds, 0.0)


def run_walk_forward(df_sup: pd.DataFrame, n_folds: int = 5) -> Dict[str, object]:
    """Run expanding-window walk-forward validation with 5-day embargo."""
    n = len(df_sup)
    fold_size = n // (n_folds + 1)
    folds_out: List[Dict[str, object]] = []

    oos_dates: List[str] = []
    oos_regimes: List[str] = []
    oos_anomalies: List[int] = []

    for fold in range(n_folds):
        train_end = fold_size * (fold + 1)
        test_start = train_end + HORIZON  # embargo prevents 5-day target overlap
        test_end = min(test_start + fold_size, n)
        if test_end <= test_start + 30:
            continue

        tr = df_sup.iloc[:train_end]
        te = df_sup.iloc[test_start:test_end]

        # 1. Isolation Forest fit strictly on train fold
        iso_scaler = StandardScaler()
        X_tr_iso = iso_scaler.fit_transform(tr[ANOMALY_COLS].values)
        X_te_iso = iso_scaler.transform(te[ANOMALY_COLS].values)
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED, n_jobs=-1)
        iso.fit(X_tr_iso)
        te_anom = (iso.predict(X_te_iso) == -1).astype(int)

        # 2. GMM regimes fit strictly on train fold
        _, _, _, te_regimes = fit_gmm_regimes(tr[REGIME_COLS].values, te[REGIME_COLS].values)
        oos_dates.extend(te["date"].dt.strftime("%Y-%m-%d").tolist())
        oos_regimes.extend(te_regimes)
        oos_anomalies.extend(te_anom.tolist())

        # 3. Tail-shock classification (forward 5-day crash <= -4.5%)
        X_tr = tr[FEATURE_COLS].values
        X_te = te[FEATURE_COLS].values
        y_tr_cls = tr["fwd_tail_shock"].values
        y_te_cls = te["fwd_tail_shock"].values

        cls_scaler = StandardScaler()
        X_tr_s = cls_scaler.fit_transform(X_tr)
        X_te_s = cls_scaler.transform(X_te)

        lr_bal = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
        lr_bal.fit(X_tr_s, y_tr_cls)
        prob_lr_bal = lr_bal.predict_proba(X_te_s)[:, 1]

        lr_cal, _, cal_scaler = fit_chronological_calibrated_lr(X_tr, y_tr_cls, embargo=HORIZON)
        prob_lr_cal = lr_cal.predict_proba(cal_scaler.transform(X_te))[:, 1]

        rf_cls = RandomForestClassifier(
            n_estimators=250, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )
        rf_cls.fit(X_tr, y_tr_cls)
        prob_rf = rf_cls.predict_proba(X_te)[:, 1]

        pos = max(int(y_tr_cls.sum()), 1)
        neg = max(int((y_tr_cls == 0).sum()), 1)
        xgb_cls = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=neg / pos,
            random_state=SEED, eval_metric="logloss", n_jobs=-1,
        )
        xgb_cls.fit(X_tr, y_tr_cls)
        prob_xgb = xgb_cls.predict_proba(X_te)[:, 1]

        # 4. Realized volatility forecasting (fwd_vol_5)
        y_tr_vol = tr["fwd_vol_5"].values
        y_te_vol = te["fwd_vol_5"].values

        pred_persist = te["rv_5"].values

        har = LinearRegression()
        har.fit(tr[HAR_COLS].values, y_tr_vol)
        pred_har = np.maximum(har.predict(te[HAR_COLS].values), 0.0)

        xgb_reg = XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
        )
        xgb_reg.fit(X_tr, y_tr_vol)
        pred_xgb_vol = np.maximum(xgb_reg.predict(X_te), 0.0)

        pred_lstm_vol = train_lstm_fold(tr, y_tr_vol, te, y_te_vol, epochs=15)

        folds_out.append({
            "fold": fold + 1,
            "train_start": tr["date"].iloc[0].strftime("%Y-%m-%d"),
            "train_end": tr["date"].iloc[-1].strftime("%Y-%m-%d"),
            "test_start": te["date"].iloc[0].strftime("%Y-%m-%d"),
            "test_end": te["date"].iloc[-1].strftime("%Y-%m-%d"),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "anomaly_rate_pct": round(float(te_anom.mean() * 100.0), 2),
            "tail_shock": {
                "logistic_balanced": classification_metrics(y_te_cls, prob_lr_bal),
                "logistic_calibrated": classification_metrics(y_te_cls, prob_lr_cal, threshold=0.30),
                "random_forest": classification_metrics(y_te_cls, prob_rf),
                "xgboost": classification_metrics(y_te_cls, prob_xgb),
            },
            "volatility_forecast": {
                "persistence_baseline": regression_metrics(y_te_vol, pred_persist),
                "har_rv_baseline": regression_metrics(y_te_vol, pred_har),
                "xgboost": regression_metrics(y_te_vol, pred_xgb_vol),
                "lstm": regression_metrics(y_te_vol, pred_lstm_vol),
            },
        })

    # Aggregate walk-forward averages
    def mean_metric(section: str, model: str, metric: str) -> float:
        return round(float(np.mean([f[section][model][metric] for f in folds_out])), 4)

    summary = {
        "tail_shock_avg": {
            m: {
                k: mean_metric("tail_shock", m, k)
                for k in ("roc_auc", "pr_auc", "f1", "brier")
            }
            for m in ("logistic_balanced", "logistic_calibrated", "random_forest", "xgboost")
        },
        "volatility_avg": {
            m: {
                k: mean_metric("volatility_forecast", m, k)
                for k in ("mae", "rmse", "r2")
            }
            for m in ("persistence_baseline", "har_rv_baseline", "xgboost", "lstm")
        },
    }

    oos_df = pd.DataFrame({
        "date": pd.to_datetime(oos_dates),
        "regime": oos_regimes,
        "is_anomaly": oos_anomalies,
    }).merge(df_sup[["date", "brent_ret", "rv_21", "vix"]], on="date", how="left")

    return {"folds": folds_out, "summary": summary, "oos_df": oos_df}


def train_and_save_all(raw_path: Path = RAW_MARKET_PATH) -> Dict[str, object]:
    """Run full walk-forward evaluation, train final deployable models, and save artifacts."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    set_seeds(SEED)

    df_latest, df_sup = load_modeling_frame(raw_path)
    wf = run_walk_forward(df_sup, n_folds=5)

    # Final deployable models fit on full supervised history
    iso_scaler = StandardScaler()
    X_iso_s = iso_scaler.fit_transform(df_sup[ANOMALY_COLS].values)
    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=SEED, n_jobs=-1)
    iso.fit(X_iso_s)

    gmm, gmm_scaler, gmm_mapping, all_regimes = fit_gmm_regimes(
        df_sup[REGIME_COLS].values, df_latest[REGIME_COLS].values
    )
    gmm_diag = evaluate_gmm_diagnostics(
        gmm_scaler.transform(df_sup[REGIME_COLS].values),
        gmm.predict(gmm_scaler.transform(df_sup[REGIME_COLS].values)),
    )

    X_all = df_sup[FEATURE_COLS].values
    y_cls = df_sup["fwd_tail_shock"].values
    y_vol = df_sup["fwd_vol_5"].values

    pos = max(int(y_cls.sum()), 1)
    neg = max(int((y_cls == 0).sum()), 1)
    xgb_cls = XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=neg / pos,
        random_state=SEED, eval_metric="logloss", n_jobs=-1,
    )
    xgb_cls.fit(X_all, y_cls)

    lr_cal, lr_base, cls_scaler = fit_chronological_calibrated_lr(X_all, y_cls, embargo=HORIZON)
    X_all_s = cls_scaler.transform(X_all)

    xgb_vol = XGBRegressor(
        n_estimators=250, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
    )
    xgb_vol.fit(X_all, y_vol)

    har = LinearRegression()
    har.fit(df_sup[HAR_COLS].values, y_vol)

    # SHAP global importance on primary LogisticRegression model (LinearExplainer)
    explainer = shap.LinearExplainer(lr_base, X_all_s[-1000:])
    shap_vals = explainer.shap_values(X_all_s[-1000:])
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_importance = {
        col: round(float(val), 5)
        for col, val in sorted(zip(FEATURE_COLS, mean_abs_shap), key=lambda x: -x[1])
    }

    # Live reading on latest available trading day
    latest_row = df_latest.iloc[-1]
    latest_X = df_latest[FEATURE_COLS].iloc[[-1]].values
    latest_X_s = cls_scaler.transform(latest_X)
    latest_iso_s = iso_scaler.transform(df_latest[ANOMALY_COLS].iloc[[-1]].values)
    latest_anom_score = float(-iso.score_samples(latest_iso_s)[0])
    latest_is_anom = bool(iso.predict(latest_iso_s)[0] == -1)
    latest_tail_prob = float(lr_cal.predict_proba(latest_X_s)[0, 1])
    latest_vol_xgb = float(max(xgb_vol.predict(latest_X)[0], 0.0))
    latest_vol_har = float(max(har.predict(df_latest[HAR_COLS].iloc[[-1]].values)[0], 0.0))

    # Recent 60 trading days for dashboard chart & table
    recent_df = df_latest.tail(60).copy()
    recent_df["regime"] = all_regimes[-len(recent_df) :]
    recent_df["tail_shock_prob"] = lr_cal.predict_proba(cls_scaler.transform(recent_df[FEATURE_COLS].values))[:, 1]
    recent_df["pred_fwd_vol_5"] = np.maximum(har.predict(recent_df[HAR_COLS].values), 0.0)
    recent_records = [
        {
            "date": r["date"].strftime("%Y-%m-%d"),
            "brent_usd": round(float(r["brent_usd"]), 2),
            "brent_ret": round(float(r["brent_ret"]), 3),
            "rv_21": round(float(r["rv_21"]), 3),
            "vix": round(float(r["vix"]), 2),
            "regime": r["regime"],
            "tail_shock_prob": round(float(r["tail_shock_prob"]), 4),
            "pred_fwd_vol_5": round(float(r["pred_fwd_vol_5"]), 4),
        }
        for _, r in recent_df.iterrows()
    ]

    # Save model bundles
    joblib.dump({"model": iso, "scaler": iso_scaler, "features": ANOMALY_COLS}, MODEL_DIR / "isolation_forest.pkl")
    joblib.dump({"model": gmm, "scaler": gmm_scaler, "features": REGIME_COLS, "mapping": gmm_mapping, "diagnostics": gmm_diag}, MODEL_DIR / "gmm_regime.pkl")
    joblib.dump({"model": xgb_cls, "features": FEATURE_COLS, "threshold_pct": TAIL_CRASH_THRESHOLD_PCT}, MODEL_DIR / "xgb_tail_shock.pkl")
    joblib.dump({
        "model": lr_cal,
        "linear_model": lr_base,
        "scaler": cls_scaler,
        "shap_background": X_all_s[-500:],
        "features": FEATURE_COLS,
        "threshold_pct": TAIL_CRASH_THRESHOLD_PCT,
    }, MODEL_DIR / "lr_tail_shock.pkl")
    joblib.dump({"model": xgb_vol, "har": har, "features": FEATURE_COLS, "har_features": HAR_COLS}, MODEL_DIR / "xgb_volatility.pkl")

    results = {
        "status": "success",
        "data_summary": {
            "source": "FRED (DCOILBRENTEU, DCOILWTICO, VIXCLS, DGS10)",
            "n_supervised_rows": int(len(df_sup)),
            "n_latest_rows": int(len(df_latest)),
            "date_range": [df_sup["date"].min().strftime("%Y-%m-%d"), df_latest["date"].max().strftime("%Y-%m-%d")],
            "tail_crash_threshold_pct": TAIL_CRASH_THRESHOLD_PCT,
            "tail_shock_base_rate": round(float(df_sup["fwd_tail_shock"].mean()), 4),
            "oos_anomaly_count": int(wf["oos_df"]["is_anomaly"].sum()),
        },
        "walk_forward": {
            "n_folds": len(wf["folds"]),
            "embargo_days": HORIZON,
            "folds": wf["folds"],
            "summary": wf["summary"],
        },
        "gmm_diagnostics": gmm_diag,
        "anomaly_proxy_eval": evaluate_anomaly_proxy(wf["oos_df"]),
        "shap_importance": shap_importance,
        "crisis_anatomy_oos": summarize_crises(wf["oos_df"]),
        "latest_reading": {
            "date": latest_row["date"].strftime("%Y-%m-%d"),
            "brent_usd": round(float(latest_row["brent_usd"]), 2),
            "wti_usd": round(float(latest_row["wti_usd"]), 2),
            "vix": round(float(latest_row["vix"]), 2),
            "rv_5": round(float(latest_row["rv_5"]), 4),
            "rv_21": round(float(latest_row["rv_21"]), 4),
            "regime": all_regimes[-1],
            "anomaly_score": round(latest_anom_score, 4),
            "is_anomaly": latest_is_anom,
            "fwd_5d_tail_shock_prob": round(latest_tail_prob, 4),
            "fwd_5d_vol_forecast_xgb": round(latest_vol_xgb, 4),
            "fwd_5d_vol_forecast_har": round(latest_vol_har, 4),
        },
        "recent_observations": recent_records,
    }

    out_path = MODEL_DIR / "pipeline_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = train_and_save_all()
    print("Walk-forward Volatility Forecast (5-day RV %):")
    for m, vals in res["walk_forward"]["summary"]["volatility_avg"].items():
        print(f"  {m:22s}: MAE={vals['mae']:.4f}, RMSE={vals['rmse']:.4f}, R2={vals['r2']:.4f}")
    print("\nWalk-forward Tail-Shock Classification (5-day crash <= -4.5%):")
    for m, vals in res["walk_forward"]["summary"]["tail_shock_avg"].items():
        print(f"  {m:22s}: ROC-AUC={vals['roc_auc']:.4f}, PR-AUC={vals['pr_auc']:.4f}, F1={vals['f1']:.4f}")
    print("\nLatest Reading:", res["latest_reading"])
