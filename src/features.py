"""Causal feature engineering and forward-looking targets for crude oil shock analysis."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.ingest import RAW_MARKET_PATH

HORIZON = 5
TAIL_CRASH_THRESHOLD_PCT = -4.5

FEATURE_COLS: List[str] = [
    "brent_ret",
    "brent_ret_lag1",
    "brent_ret_lag3",
    "brent_ret_lag5",
    "rv_1",
    "rv_5",
    "rv_21",
    "rv_63",
    "vol_ratio_5_21",
    "downside_vol_21",
    "rv_5_lag1",
    "rv_21_lag1",
    "brent_wti_spread",
    "spread_change",
    "drawdown_252",
    "vix",
    "vix_chg_5",
    "treasury_10y",
    "treasury_chg_5",
]

HAR_COLS: List[str] = ["rv_1", "rv_5", "rv_21"]
REGIME_COLS: List[str] = ["brent_ret", "rv_21", "vix"]
ANOMALY_COLS: List[str] = ["brent_ret", "rv_5", "rv_21", "spread_change", "vix_chg_5", "drawdown_252"]
LSTM_COLS: List[str] = ["brent_ret", "rv_1", "rv_5", "rv_21", "brent_wti_spread", "vix", "drawdown_252"]


def build_causal_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal features at time t (no future information)."""
    df = df_raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

    # Daily log return (%) on Brent (always > 0)
    df["brent_ret"] = 100.0 * np.log(df["brent_usd"] / df["brent_usd"].shift(1))

    # Realized volatility (root mean squared return over trailing windows, in %)
    sq_ret = df["brent_ret"] ** 2
    df["rv_1"] = df["brent_ret"].abs()
    df["rv_5"] = np.sqrt(sq_ret.rolling(5).mean())
    df["rv_21"] = np.sqrt(sq_ret.rolling(21).mean())
    df["rv_63"] = np.sqrt(sq_ret.rolling(63).mean())
    df["vol_ratio_5_21"] = df["rv_5"] / (df["rv_21"] + 1e-6)
    df["downside_vol_21"] = np.sqrt((np.minimum(df["brent_ret"], 0.0) ** 2).rolling(21).mean())

    # Lags
    for lag in (1, 3, 5):
        df[f"brent_ret_lag{lag}"] = df["brent_ret"].shift(lag)
    df["rv_5_lag1"] = df["rv_5"].shift(1)
    df["rv_21_lag1"] = df["rv_21"].shift(1)

    # Spread & drawdown (safe even when WTI <= 0)
    df["brent_wti_spread"] = df["brent_usd"] - df["wti_usd"]
    df["spread_change"] = df["brent_wti_spread"].diff()
    df["drawdown_252"] = 100.0 * (df["brent_usd"] / df["brent_usd"].rolling(252, min_periods=21).max() - 1.0)

    # Macro stress changes
    df["vix_chg_5"] = df["vix"].diff(5)
    df["treasury_chg_5"] = df["treasury_10y"].diff(5)

    return df


def add_forward_targets(
    df_feat: pd.DataFrame,
    horizon: int = HORIZON,
    crash_threshold: float = TAIL_CRASH_THRESHOLD_PCT,
) -> pd.DataFrame:
    """Attach forward 5-day realized volatility and tail-crash targets (shifted -horizon)."""
    df = df_feat.copy()
    # Forward 5-day realized volatility: sqrt(mean(r_{t+1}^2 ... r_{t+5}^2))
    df["fwd_vol_5"] = df["rv_5"].shift(-horizon)
    # Forward 5-day minimum daily return: min(r_{t+1} ... r_{t+5})
    fwd_min = pd.concat([df["brent_ret"].shift(-k) for k in range(1, horizon + 1)], axis=1).min(axis=1)
    df["fwd_min_ret_5"] = fwd_min
    df["fwd_tail_shock"] = (df["fwd_min_ret_5"] <= crash_threshold).astype(float)
    df.loc[df["fwd_min_ret_5"].isna(), "fwd_tail_shock"] = np.nan
    return df


def load_modeling_frame(raw_path: Path = RAW_MARKET_PATH) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (latest_inference_df, supervised_df) from raw market CSV."""
    df_raw = pd.read_csv(raw_path, parse_dates=["date"])
    df_feat = build_causal_features(df_raw)
    df_latest = df_feat.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    df_sup = add_forward_targets(df_feat)
    df_sup = df_sup.dropna(subset=FEATURE_COLS + ["fwd_vol_5", "fwd_tail_shock"]).reset_index(drop=True)
    df_sup["fwd_tail_shock"] = df_sup["fwd_tail_shock"].astype(int)
    return df_latest, df_sup


if __name__ == "__main__":
    df_latest, df_sup = load_modeling_frame()
    print(f"Latest inference rows: {len(df_latest)} ({df_latest['date'].min().date()}..{df_latest['date'].max().date()})")
    print(f"Supervised rows      : {len(df_sup)} ({df_sup['date'].min().date()}..{df_sup['date'].max().date()})")
    print(f"Tail-shock base rate : {df_sup['fwd_tail_shock'].mean():.2%}")
    print(f"Mean fwd_vol_5 (%)   : {df_sup['fwd_vol_5'].mean():.4f}")
