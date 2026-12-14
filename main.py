"""Crude Oil Market Shock & Volatility Monitor — FastAPI Backend."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.features import ANOMALY_COLS, FEATURE_COLS, HAR_COLS, REGIME_COLS, build_causal_features
from src.ingest import RAW_MARKET_PATH

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("PETROLEUM_MODEL_DIR", PROJECT_DIR / "saved_models"))
RESULTS_PATH = Path(os.getenv("PETROLEUM_RESULTS_PATH", MODEL_DIR / "pipeline_results.json"))
RAW_PATH = Path(os.getenv("PETROLEUM_RAW_PATH", RAW_MARKET_PATH))
FRONTEND_DIR = PROJECT_DIR / "frontend"

app = FastAPI(
    title="Crude Oil Market Shock & Volatility Monitor",
    description="Leakage-free walk-forward shock detection, regime segmentation, and 5-day volatility forecasting",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

iso_bundle = None
gmm_bundle = None
cls_bundle = None
lr_bundle = None
vol_bundle = None
shap_explainer = None


@app.on_event("startup")
def load_models() -> None:
    global iso_bundle, gmm_bundle, cls_bundle, lr_bundle, vol_bundle, shap_explainer
    iso_p = MODEL_DIR / "isolation_forest.pkl"
    gmm_p = MODEL_DIR / "gmm_regime.pkl"
    cls_p = MODEL_DIR / "xgb_tail_shock.pkl"
    lr_p = MODEL_DIR / "lr_tail_shock.pkl"
    vol_p = MODEL_DIR / "xgb_volatility.pkl"
    if all(p.exists() for p in (iso_p, gmm_p, cls_p, lr_p, vol_p)):
        iso_bundle = joblib.load(iso_p)
        gmm_bundle = joblib.load(gmm_p)
        cls_bundle = joblib.load(cls_p)
        lr_bundle = joblib.load(lr_p)
        vol_bundle = joblib.load(vol_p)
        shap_explainer = shap.LinearExplainer(lr_bundle["linear_model"], lr_bundle["shap_background"])


def load_results() -> dict:
    if not RESULTS_PATH.exists():
        raise HTTPException(503, f"Pipeline results not found: {RESULTS_PATH}")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


class PredictRequest(BaseModel):
    date: Optional[str] = Field(default=None, description="Existing trading date YYYY-MM-DD (defaults to latest)")
    brent_usd: Optional[float] = Field(default=None, gt=0, description="Optional hypothetical Brent spot price")
    wti_usd: Optional[float] = Field(default=None, description="Optional hypothetical WTI spot price")
    vix: Optional[float] = Field(default=None, gt=0, description="Optional hypothetical VIX level")
    treasury_10y: Optional[float] = Field(default=None, description="Optional hypothetical 10Y Treasury yield")


@app.get("/health")
def health():
    models_ready = all(b is not None for b in (iso_bundle, gmm_bundle, cls_bundle, lr_bundle, vol_bundle))
    results_ready = RESULTS_PATH.exists()
    return {
        "status": "online" if (models_ready and results_ready) else "degraded",
        "models_loaded": models_ready,
        "results_available": results_ready,
        "model_dir": str(MODEL_DIR),
    }


@app.get("/", include_in_schema=False)
def frontend():
    if not (FRONTEND_DIR / "index.html").exists():
        raise HTTPException(404, "Frontend is not installed")
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/dashboard")
def get_dashboard():
    data = load_results()
    return {
        "data_summary": data["data_summary"],
        "walk_forward_summary": data["walk_forward"]["summary"],
        "gmm_diagnostics": data.get("gmm_diagnostics", {}),
        "anomaly_proxy_eval": data.get("anomaly_proxy_eval", {}),
        "latest_reading": data["latest_reading"],
        "recent_observations": data["recent_observations"],
        "shap_importance": data["shap_importance"],
    }


@app.get("/api/shocks")
def get_shocks():
    data = load_results()
    return {"crises": data["crisis_anatomy_oos"]}


@app.get("/api/validation")
def get_validation():
    data = load_results()
    return data["walk_forward"]


@app.get("/api/features")
def get_features():
    data = load_results()
    return {"shap_importance": data["shap_importance"]}


@app.post("/api/predict")
def predict_market_risk(req: PredictRequest):
    if any(b is None for b in (iso_bundle, gmm_bundle, cls_bundle, lr_bundle, vol_bundle)):
        raise HTTPException(503, "Models not loaded")
    if not RAW_PATH.exists():
        raise HTTPException(503, f"Raw market data not found: {RAW_PATH}")

    df_raw = pd.read_csv(RAW_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    # Scenario mode: append hypothetical next-day observation to trailing history
    if any(v is not None for v in (req.brent_usd, req.wti_usd, req.vix, req.treasury_10y)):
        last = df_raw.iloc[-1].copy()
        new_date = pd.Timestamp(req.date) if req.date else (last["date"] + pd.tseries.offsets.BDay(1))
        new_row = {
            "date": new_date,
            "brent_usd": req.brent_usd if req.brent_usd is not None else float(last["brent_usd"]),
            "wti_usd": req.wti_usd if req.wti_usd is not None else float(last["wti_usd"]),
            "vix": req.vix if req.vix is not None else float(last["vix"]),
            "treasury_10y": req.treasury_10y if req.treasury_10y is not None else float(last["treasury_10y"]),
        }
        df_window = pd.concat([df_raw.tail(300), pd.DataFrame([new_row])], ignore_index=True)
        df_feat = build_causal_features(df_window).dropna(subset=FEATURE_COLS)
        row = df_feat.iloc[[-1]]
    else:
        df_feat = build_causal_features(df_raw).dropna(subset=FEATURE_COLS)
        if req.date:
            target_dt = pd.Timestamp(req.date)
            match = df_feat[df_feat["date"] == target_dt]
            if match.empty:
                raise HTTPException(404, f"Date {req.date} not found in feature-ready trading days")
            row = match.iloc[[-1]]
        else:
            row = df_feat.iloc[[-1]]

    # 1. Anomaly score
    iso_s = iso_bundle["scaler"].transform(row[ANOMALY_COLS].values)
    anom_score = float(-iso_bundle["model"].score_samples(iso_s)[0])
    is_anom = bool(iso_bundle["model"].predict(iso_s)[0] == -1)

    # 2. GMM regime
    gmm_s = gmm_bundle["scaler"].transform(row[REGIME_COLS].values)
    comp = int(gmm_bundle["model"].predict(gmm_s)[0])
    regime = gmm_bundle["mapping"][comp]

    # 3. 5-day tail-shock probability (calibrated LogisticRegression primary + Linear SHAP drivers)
    X_cls = row[FEATURE_COLS].values
    X_cls_s = lr_bundle["scaler"].transform(X_cls)
    tail_prob_lr = float(lr_bundle["model"].predict_proba(X_cls_s)[0, 1])
    tail_prob_xgb = float(cls_bundle["model"].predict_proba(X_cls)[0, 1])
    shap_vals = shap_explainer.shap_values(X_cls_s)[0]
    top_drivers = [
        {"feature": f, "value": round(float(row[f].iloc[0]), 4), "shap": round(float(s), 4)}
        for f, s in sorted(zip(FEATURE_COLS, shap_vals), key=lambda x: -abs(x[1]))[:5]
    ]

    # 4. 5-day realized volatility forecasts (HAR-RV + XGBoost)
    vol_har = float(max(vol_bundle["har"].predict(row[HAR_COLS].values)[0], 0.0))
    vol_xgb = float(max(vol_bundle["model"].predict(X_cls)[0], 0.0))

    return {
        "date": row["date"].iloc[0].strftime("%Y-%m-%d"),
        "brent_usd": round(float(row["brent_usd"].iloc[0]), 2),
        "vix": round(float(row["vix"].iloc[0]), 2),
        "regime": regime,
        "anomaly_score": round(anom_score, 4),
        "is_anomaly": is_anom,
        "fwd_5d_tail_shock_prob": round(tail_prob_lr, 4),
        "fwd_5d_tail_shock_prob_xgb": round(tail_prob_xgb, 4),
        "fwd_5d_vol_forecast_har": round(vol_har, 4),
        "fwd_5d_vol_forecast_xgb": round(vol_xgb, 4),
        "top_shap_drivers": top_drivers,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
