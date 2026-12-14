# Crude Oil Market Shock & Volatility Risk Monitor

A leakage-free, walk-forward **time-series risk-analysis system** for crude oil anomaly detection, volatility regime segmentation, 5-day downside tail-shock early warning, and 5-day realized volatility forecasting using real daily FRED market data (`1990–2026`).

> **Scope note:** This system models future realized volatility and 5-day downside crash risk — it is a quantitative risk-monitoring framework, not a directional oil-price predictor.

## Architecture

1. **Ingestion (`src/ingest.py`)** — Fetches real daily series from FRED public CSV endpoints (`DCOILBRENTEU`, `DCOILWTICO`, `VIXCLS`, `DGS10`), aligns on Brent trading days with causal forward-fill, and writes `data/raw/market_daily.csv` + `data/data_audit.json` (with SHA-256 hash).
2. **Causal Features (`src/features.py`)** — Computes 19 strictly causal features (log returns, realized volatility `rv_1/5/21/63`, downside volatility, Brent–WTI spread, 252-day drawdown, VIX/10Y changes, lags) and non-circular forward 5-day targets (`fwd_vol_5`, `fwd_tail_shock` for 5-day min return $\le -4.5\%$).
3. **Walk-Forward Training & Chronological Calibration (`src/train.py`, `src/evaluate.py`)** — 5 expanding-window folds with a 5-day embargo between train and test. All scalers, `IsolationForest`, and 3-state `GaussianMixture` regimes are fit strictly inside each training fold.
   - **Chronological Calibration Design:** To avoid mixing dates via `StratifiedKFold`, `fit_chronological_calibrated_lr()` splits each training fold chronologically into an earlier 80% base-training slice (for `StandardScaler` + `LogisticRegression`), a 5-day embargo, and a later 20% holdout slice for Platt sigmoid calibration (`CalibratedClassifierCV(..., cv="prefit")`). `Balanced LogisticRegression` is retained as a separate benchmark.
4. **API & Dashboard (`main.py`, `frontend/index.html`)** — FastAPI service exposing `/health`, `/api/dashboard`, `/api/validation`, `/api/shocks`, `/api/features`, and `POST /api/predict` (date lookup or hypothetical macro/price stress-test with `LinearExplainer` SHAP drivers).

## Walk-Forward Results (5 Expanding Folds, 5-Day Embargo, `n=8,414`)

### 5-Day Realized Volatility Forecasting (%)
| Model | MAE | RMSE | $R^2$ |
|---|---|---|---|
| **HAR-RV (OLS Baseline)** | **0.8031%** | **1.2957%** | **0.2275** |
| Persistence Baseline | 0.9699% | 1.5646% | -0.1327 |
| LSTM (2-Layer) | 0.9992% | 1.5681% | -0.2200 |
| XGBoost Regressor | 1.3107% | 2.0347% | -1.7331 |

### 5-Day Downside Tail-Shock Classification ($\min r_{t+1:t+5} \le -4.5\%$)
| Model | ROC-AUC | PR-AUC | F1 | Brier Score |
|---|---|---|---|---|
| **Balanced Logistic Regression** | **0.6742** | **0.3024** | **0.3275** | 0.2212 |
| **Chronologically Calibrated LR** | 0.5937 | 0.2490 | 0.1407 | **0.1366** |
| Random Forest | 0.6712 | 0.2808 | 0.2631 | 0.1426 |
| XGBoost Classifier | 0.6356 | 0.2214 | 0.1951 | 0.1438 |

### Unsupervised Diagnostics
- **Isolation Forest (OOS Crisis-Window Proxy):** `26.08%` crisis-window capture vs. `3.87%` non-crisis flag rate (`6.74x` lift).
- **GMM Regimes (`Low-Vol`, `Elevated-Stress`, `Crisis`):** Silhouette `0.334`, Davies–Bouldin `1.5682`, 5-seed ARI `0.9911`.

## Run

```powershell
# 1. Fetch real FRED daily data
venv\Scripts\python.exe -m src.ingest

# 2. Run leakage-free walk-forward training & save models
venv\Scripts\python.exe -m src.train

# 3. Run unit & leakage tests
venv\Scripts\python.exe -m unittest discover -s tests -v

# 4. Start API & dashboard
venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`.
