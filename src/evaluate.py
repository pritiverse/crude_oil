"""Evaluation metrics and historical crisis-window diagnostics."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    roc_auc_score,
)

HISTORICAL_CRISES: Dict[str, tuple[str, str]] = {
    "Gulf War": ("1990-08-01", "1991-03-01"),
    "Asian Crisis": ("1997-10-01", "1998-03-01"),
    "9/11 Attacks": ("2001-09-01", "2001-12-01"),
    "Financial Crisis": ("2008-07-01", "2009-03-01"),
    "OPEC Supply Glut": ("2014-11-01", "2016-01-01"),
    "COVID-19 Crash": ("2020-01-15", "2020-06-01"),
    "Russia-Ukraine": ("2022-02-20", "2022-09-01"),
}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R^2 for volatility forecasting."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ROC-AUC, PR-AUC, F1, precision, recall, and Brier score."""
    y_pred = (y_prob >= threshold).astype(int)
    has_both = len(np.unique(y_true)) > 1
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if has_both else 0.0,
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score_safe(y_true, y_pred)), 4),
        "brier": round(float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0))), 4),
        "positive_rate": round(float(np.mean(y_true)), 4),
    }


def recall_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0


def summarize_crises(df: pd.DataFrame) -> List[Dict[str, object]]:
    """Summarize out-of-sample anomaly/regime/volatility behavior across major crises."""
    rows: List[Dict[str, object]] = []
    for name, (start, end) in HISTORICAL_CRISES.items():
        period = df[(df["date"] >= start) & (df["date"] <= end)]
        if len(period) < 5:
            continue
        regime_pct = period["regime"].value_counts(normalize=True).to_dict()
        rows.append({
            "name": name,
            "start": start,
            "end": end,
            "n_days": int(len(period)),
            "avg_return_pct": round(float(period["brent_ret"].mean()), 4),
            "worst_day_pct": round(float(period["brent_ret"].min()), 4),
            "avg_rv_21_pct": round(float(period["rv_21"].mean()), 4),
            "avg_vix": round(float(period["vix"].mean()), 2),
            "anomaly_pct": round(float((period["is_anomaly"] == 1).mean() * 100.0), 1),
            "regime_breakdown": {k: round(float(v * 100.0), 1) for k, v in regime_pct.items()},
        })
    return rows
