# Crude Oil Market Shock & Volatility Monitor

A leakage-free, walk-forward machine learning pipeline for crude oil anomaly detection, volatility regime segmentation, 5-day tail-shock early warning, and 5-day realized volatility forecasting using real daily FRED market data (`1990–2026`).

## Architecture

1. **Ingestion (`src/ingest.py`)** — Fetches real daily series from FRED public CSV endpoints (`DCOILBRENTEU`, `DCOILWTICO`, `VIXCLS`, `DGS10`), aligns on Brent trading days with causal forward-fill, and writes `data/raw/market_daily.csv` + `data/data_audit.json` (with SHA-256 hash).
2. **Causal Features (`src/features.py`)** — Computes 19 strictly causal features (log returns, realized volatility `rv_1/5/21/63`, downside volatility, Brent–WTI spread, 252-day drawdown, VIX/10Y changes, lags) and non-circular forward 5-day targets (`fwd_vol_5`, `fwd_tail_shock` for 5-day min return $\le -4.5\%$).
3. **Walk-Forward Training & Evaluation (`src/train.py`, `src/evaluate.py`)** — 5 expanding-window folds with a 5-day embargo between train and test. All scalers, `IsolationForest`, and 3-state `GaussianMixture` regimes are fit strictly inside each training fold. Benchmarks ML/DL models (`RandomForest`, `XGBoost`, `LSTM`) against `HAR-RV`, `Persistence`, and `LogisticRegression` baselines, plus SHAP feature attribution.
4. **API & Dashboard (`main.py`, `frontend/index.html`)** — FastAPI service exposing `/health`, `/api/dashboard`, `/api/validation`, `/api/shocks`, `/api/features`, and `POST /api/predict` (date lookup or hypothetical macro/price stress-test; computes all 19 causal features automatically).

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
