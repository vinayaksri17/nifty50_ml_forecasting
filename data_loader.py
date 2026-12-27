import os
import pandas as pd
import yfinance as yf
from config import NIFTY50_TICKERS, START_DATE, END_DATE, CACHE_PATH


def load_nifty50_data(use_cache: bool = True) -> pd.DataFrame:
    """Download or load cached OHLCV data for all 50 Nifty constituents."""
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if use_cache and os.path.exists(CACHE_PATH):
        return pd.read_parquet(CACHE_PATH)

    raw = yf.download(
        NIFTY50_TICKERS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    records = []
    for ticker in NIFTY50_TICKERS:
        if ticker not in raw.columns.get_level_values(0):
            continue
        df_t = raw[ticker].dropna(how="all").copy()
        df_t["ticker"] = ticker
        df_t["date"] = df_t.index
        records.append(df_t.reset_index(drop=True))

    panel = pd.concat(records, ignore_index=True)
    panel.columns = [c.lower() for c in panel.columns]
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel.to_parquet(CACHE_PATH, index=False)
    return panel
