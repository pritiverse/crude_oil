# Project Progress Log — Crude Oil Market Shock Forecasting (Rebuild)

## Objective & Approved Scope
Rebuild the petroleum market shock pipeline (`src/`) with real daily market data (FRED), strictly causal feature engineering, leakage-free expanding-window walk-forward validation, non-circular forward targets (5-day tail-shock probability and 5-day realized volatility), statistical/ML baselines (Logistic Regression, HAR-RV, XGBoost, LSTM), SHAP explainability, and an updated FastAPI + HTML/JS dashboard.

## Phase Checklist
- [x] Repository audit completed and rebuild plan approved (Gate B)
- [x] Initialize `docs/PROJECT_PROGRESS.md` and `docs/DECISIONS.md`
- [x] Build `src/ingest.py` (FRED public CSV ingestion + `data/data_audit.json`)
- [x] Build `src/features.py` (causal-only feature engineering + forward targets)
- [x] Build `src/train.py` and `src/evaluate.py` (leakage-free walk-forward, baselines, Isolation Forest, GMM, XGBoost, RF, LSTM, SHAP)
- [x] Update `main.py`, `frontend/index.html`, and `README.md`
- [x] Run `unittest` suite (`tests/test_pipeline.py`), full pipeline, and API smoke test

## Verified Validation Results
- `venv\Scripts\python.exe -m src.ingest`: Saved `8,482` real trading days (`1990-01-02` to `2026-12-08`) from FRED (`DCOILBRENTEU`, `DCOILWTICO`, `VIXCLS`, `DGS10`).
- `venv\Scripts\python.exe -m src.train`: 5-fold expanding-window walk-forward with 5-day embargo (`8,414` supervised rows):
  - **5-day Realized Volatility (%):** `HAR-RV` (`MAE=0.8031`, `RMSE=1.2957`, `R2=0.2275`) outperformed `LSTM` (`MAE=0.9222`, `RMSE=1.4724`, `R2=0.0155`), `Persistence` (`MAE=0.9699`, `RMSE=1.5646`, `R2=-0.1327`), and `XGBoost` (`MAE=1.3107`, `RMSE=2.0347`, `R2=-1.7331`).
  - **5-day Tail-Crash (`<= -4.5%`) Early Warning:** `Logistic Regression` (`ROC-AUC=0.6742`, `PR-AUC=0.3024`, `F1=0.3275`), `Random Forest` (`ROC-AUC=0.6712`, `PR-AUC=0.2808`, `F1=0.2631`), `XGBoost` (`ROC-AUC=0.6356`, `PR-AUC=0.2214`, `F1=0.1951`).
- `venv\Scripts\python.exe -m unittest discover -s tests -v`: 3/3 tests passed (`test_no_future_leakage_in_features`, `test_saved_results_and_embargo`, `test_api_endpoints`).

## Files Created & Modified
- Created: `src/__init__.py`, `src/ingest.py`, `src/features.py`, `src/evaluate.py`, `src/train.py`, `tests/test_pipeline.py`, `docs/PROJECT_PROGRESS.md`, `docs/DECISIONS.md`, `data/raw/market_daily.csv`, `data/data_audit.json`, `saved_models/gmm_regime.pkl`, `saved_models/xgb_tail_shock.pkl`, `saved_models/xgb_volatility.pkl`
- Updated: `main.py`, `frontend/index.html`, `README.md`, `saved_models/isolation_forest.pkl`, `saved_models/pipeline_results.json`
- Archived to `archive/`: `app.py`, `crudeoil.csv`, `dataminingproject_lpg.ipynb`, `exports/`, `ml_pipeline.py`, `processed_features.csv`, `oil_prices_daily.csv`, `risk_indicators.csv`, `geopolitical_events.csv`, `iran_oil_exports.csv`, `sanctions_timeline.csv`, `Problem-Fix.csv`, `TODO.md`, `PROJECT_*.md`, `Data Mining-project-document.doc`, `lpg_ieee_report.docx`, `plan.pdf`
