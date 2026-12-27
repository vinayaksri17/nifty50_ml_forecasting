import numpy as np
import pandas as pd


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Engineer return, volatility, momentum, and volume features without lookahead."""
    df = panel.copy().sort_values(["ticker", "date"])
    g = df.groupby("ticker", group_keys=False)

    df["ret_1d"] = g["close"].pct_change(1)
    df["ret_5d"] = g["close"].pct_change(5)
    df["ret_21d"] = g["close"].pct_change(21)
    df["ret_63d"] = g["close"].pct_change(63)

    # Realized volatility (annualized)
    df["vol_5d"] = g["ret_1d"].transform(lambda s: s.rolling(5).std() * np.sqrt(252))
    df["vol_21d"] = g["ret_1d"].transform(lambda s: s.rolling(21).std() * np.sqrt(252))
    df["vol_63d"] = g["ret_1d"].transform(lambda s: s.rolling(63).std() * np.sqrt(252))
    df["vol_ratio_5_21"] = df["vol_5d"] / (df["vol_21d"] + 1e-8)

    # High-Low Parkinson proxy & volume shock
    df["hl_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-8)
    df["vol_zscore_21d"] = g["volume"].transform(
        lambda s: (s - s.rolling(21).mean()) / (s.rolling(21).std() + 1e-8)
    )

    # Targets: next-day return and next-5-day realized volatility
    df["target_ret_1d"] = g["ret_1d"].shift(-1)
    df["target_vol_5d"] = g["ret_1d"].transform(
        lambda s: s.shift(-1).rolling(5).std().shift(-4) * np.sqrt(252)
    )

    # Cross-sectional z-scoring of features per date
    feature_cols = [
        "ret_1d", "ret_5d", "ret_21d", "ret_63d",
        "vol_5d", "vol_21d", "vol_63d", "vol_ratio_5_21",
        "hl_range", "vol_zscore_21d",
    ]
    for col in feature_cols:
        df[f"{col}_cs"] = df.groupby("date")[col].transform(
            lambda s: (s - s.mean()) / (s.std() + 1e-8)
        )

    return df.dropna(subset=feature_cols + ["target_ret_1d", "target_vol_5d"]).reset_index(drop=True)
