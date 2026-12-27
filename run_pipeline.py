import numpy as np
import pandas as pd
from tqdm import tqdm
from config import TRAIN_WINDOW_DAYS, TEST_WINDOW_DAYS, STEP_DAYS
from data_loader import load_nifty50_data
from features import build_features
from models import fit_predict_xgboost, forecast_arima_baseline, forecast_garch_baseline
from backtest import compute_ic, run_long_short_backtest


def main():
    print("1. Loading Nifty 50 OHLCV panel...")
    panel = load_nifty50_data(use_cache=True)
    print(f"Loaded {len(panel):,} bars across {panel['ticker'].nunique()} tickers.")

    print("2. Building features...")
    df = build_features(panel)
    unique_dates = sorted(df["date"].unique())

    oos_chunks = []
    start_idx = TRAIN_WINDOW_DAYS
    pbar = tqdm(total=max(0, (len(unique_dates) - start_idx) // STEP_DAYS + 1), desc="Walk-Forward Folds")

    while start_idx + TEST_WINDOW_DAYS <= len(unique_dates):
        train_dates = unique_dates[start_idx - TRAIN_WINDOW_DAYS : start_idx]
        test_dates = unique_dates[start_idx : start_idx + TEST_WINDOW_DAYS]

        train_df = df[df["date"].isin(train_dates)]
        test_df = df[df["date"].isin(test_dates)].copy()

        # XGBoost return & volatility forecasts
        test_df["xgb_ret_pred"] = fit_predict_xgboost(train_df, test_df, "target_ret_1d")
        test_df["xgb_vol_pred"] = fit_predict_xgboost(train_df, test_df, "target_vol_5d")

        # ARIMA / GARCH baselines per ticker
        arima_preds, garch_preds = [], []
        for ticker, grp in test_df.groupby("ticker"):
            tr_ret = train_df[train_df["ticker"] == ticker]["ret_1d"]
            n_steps = len(grp)
            a_pred = forecast_arima_baseline(tr_ret, n_steps)
            g_pred = forecast_garch_baseline(tr_ret, n_steps)
            arima_preds.append(pd.Series(a_pred, index=grp.index))
            garch_preds.append(pd.Series(g_pred, index=grp.index))

        test_df["arima_ret_pred"] = pd.concat(arima_preds).sort_index()
        test_df["garch_vol_pred"] = pd.concat(garch_preds).sort_index()

        oos_chunks.append(test_df)
        start_idx += STEP_DAYS
        pbar.update(1)

    pbar.close()
    oos = pd.concat(oos_chunks, ignore_index=True)

    print("\n=== RETURN FORECASTING METRICS ===")
    print("XGBoost IC:", compute_ic(oos["xgb_ret_pred"], oos["target_ret_1d"], oos["date"]))
    print("ARIMA IC:  ", compute_ic(oos["arima_ret_pred"], oos["target_ret_1d"], oos["date"]))

    print("\n=== VOLATILITY FORECASTING RMSE ===")
    xgb_rmse = float(np.sqrt(np.mean((oos["xgb_vol_pred"] - oos["target_vol_5d"]) ** 2)))
    garch_rmse = float(np.sqrt(np.mean((oos["garch_vol_pred"] - oos["target_vol_5d"]) ** 2)))
    print(f"XGBoost Vol RMSE: {xgb_rmse:.4f} | GARCH(1,1) Vol RMSE: {garch_rmse:.4f}")

    print("\n=== LONG-SHORT BACKTEST (NET OF COSTS) ===")
    print("XGBoost Strategy:", run_long_short_backtest(oos, "xgb_ret_pred"))
    print("ARIMA Strategy:  ", run_long_short_backtest(oos, "arima_ret_pred"))


if __name__ == "__main__":
    main()
