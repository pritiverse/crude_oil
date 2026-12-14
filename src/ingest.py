"""Fetch and audit real daily oil and macro series from public FRED CSV endpoints."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Dict

import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_MARKET_PATH = RAW_DIR / "market_daily.csv"
AUDIT_PATH = DATA_DIR / "data_audit.json"

FRED_SERIES: Dict[str, str] = {
    "DCOILBRENTEU": "brent_usd",
    "DCOILWTICO": "wti_usd",
    "VIXCLS": "vix",
    "DGS10": "treasury_10y",
}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
START_DATE = "1990-01-02"


def fetch_fred_series(series_id: str, col_name: str, timeout: int = 30) -> pd.DataFrame:
    """Download a single FRED series CSV and parse numeric observations."""
    url = FRED_URL.format(series_id=series_id)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    date_col = df.columns[0]
    val_col = df.columns[1]
    df = df.rename(columns={date_col: "date", val_col: col_name})
    df["date"] = pd.to_datetime(df["date"])
    df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
    return df[["date", col_name]]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for provenance tracking."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_market_dataset(start_date: str = START_DATE, output_path: Path = RAW_MARKET_PATH) -> pd.DataFrame:
    """Fetch FRED series, align on Brent trading days causally, and write audit metadata."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    frames = {
        col_name: fetch_fred_series(series_id, col_name)
        for series_id, col_name in FRED_SERIES.items()
    }

    # Anchor on real Brent trading days (non-null, strictly positive spot price)
    brent = frames["brent_usd"].dropna(subset=["brent_usd"]).copy()
    brent = brent[(brent["date"] >= pd.Timestamp(start_date)) & (brent["brent_usd"] > 0)]
    merged = brent.sort_values("date").reset_index(drop=True)

    for col_name, frame in frames.items():
        if col_name == "brent_usd":
            continue
        merged = merged.merge(frame, on="date", how="left")
        # Causal forward-fill only (max 5 trading days for US/UK holiday mismatches)
        merged[col_name] = merged[col_name].ffill(limit=5)

    merged = merged.dropna().drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    merged.to_csv(output_path, index=False, date_format="%Y-%m-%d")

    audit = {
        "source": "FRED (Federal Reserve Economic Data) public CSV endpoints",
        "series": FRED_SERIES,
        "output_path": str(output_path),
        "sha256": sha256_file(output_path),
        "n_rows": int(len(merged)),
        "date_min": merged["date"].min().strftime("%Y-%m-%d"),
        "date_max": merged["date"].max().strftime("%Y-%m-%d"),
        "duplicates": int(merged.duplicated(subset=["date"]).sum()),
        "nulls_after_cleaning": {c: int(merged[c].isna().sum()) for c in merged.columns},
        "summary_stats": {
            col: {
                "min": round(float(merged[col].min()), 4),
                "median": round(float(merged[col].median()), 4),
                "max": round(float(merged[col].max()), 4),
            }
            for col in ["brent_usd", "wti_usd", "vix", "treasury_10y"]
        },
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return merged


if __name__ == "__main__":
    df = build_market_dataset()
    print(f"Saved {len(df)} trading days ({df['date'].min().date()} to {df['date'].max().date()}) -> {RAW_MARKET_PATH}")
