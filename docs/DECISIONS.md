# Architecture & Modeling Decisions

## DEC-001 (2026-12-14): Real Market Data via Public FRED CSVs
- **Problem:** Existing `oil_prices_daily.csv` had synthetic clipping (`WTI=160`, `Brent=180`) and weekday-only calendar dates; `processed_features.csv` had global MinMax scaling leakage.
- **Chosen Approach:** Fetch `DCOILBRENTEU`, `DCOILWTICO`, `VIXCLS`, and `DTWEXBGS` from FRED public CSV endpoints (`requests`), aligned on Brent trading days with causal forward-fill for macro series.
- **Status:** Active.

## DEC-002 (2026-12-14): Non-Circular Targets & Leakage-Free Walk-Forward
- **Problem:** Existing pipeline fit K-Means and Isolation Forest globally and trained Random Forest to re-predict contemporaneous K-Means labels.
- **Chosen Approach:** Fit all scalers, `IsolationForest`, and `GaussianMixture(n_components=3)` strictly inside each expanding walk-forward training fold. Replace contemporaneous cluster re-prediction with: (1) forward 5-day tail-shock classification (`min_return_{t+1:t+5} <= -3.0%` or `vol_5_{t+5}` in training-fold top decile) and (2) forward 5-day realized volatility forecasting benchmarked against HAR-RV.
- **Status:** Active.

## DEC-003 (2026-12-14): Use Installed Stack + Built-in `unittest`
- **Problem:** `yfinance`, `pytest`, `matplotlib`, and `hmmlearn` are not installed in `venv`.
- **Chosen Approach:** Use `requests` (FRED), `sklearn.mixture.GaussianMixture`, `xgboost`, `tensorflow.keras`, `statsmodels`, `shap`, and Python's built-in `unittest` to avoid unnecessary environment changes.
- **Status:** Active.

## DEC-004 (2026-12-14): Chronological 80/20 + 5-Day Embargo Calibration
- **Problem:** `CalibratedClassifierCV(..., cv=3)` uses `StratifiedKFold`, mixing earlier and later training dates during Platt scaling.
- **Chosen Approach:** Split each training fold chronologically into an earlier 80% base-training slice (for `StandardScaler` + `LogisticRegression`), a 5-day embargo, and a later 20% calibration slice (`CalibratedClassifierCV(..., method="sigmoid", cv="prefit")`), keeping `Balanced LogisticRegression` as a separate benchmark.
- **Status:** Active.
