# Nifty 50 Return & Volatility Forecasting: XGBoost vs. ARIMA/GARCH

A quantitative research pipeline benchmarking gradient-boosted trees (**XGBoost**) against classical econometric baselines (**ARIMA** for returns, **GARCH(1,1)** for volatility) across all **50 Nifty 50 constituents** using strict walk-forward validation.

## Features
- **Universe:** 50 Nifty 50 NSE equities (`.NS` tickers via `yfinance`, ~6 years / ~75,500 stock-day bars).
- **Leakage-Free Walk-Forward Splits:** Expanding/rolling train-test windows with purged gaps.
- **Baselines:** Per-ticker ARIMA(1,0,1) return forecasts and GARCH(1,1) conditional volatility forecasts.
- **ML Model:** Cross-sectional XGBoost with engineered momentum, mean-reversion, volatility, and volume features.
- **Evaluation:** Information Coefficient (IC), Rank IC, RMSE/QLIKE (volatility), Sharpe Ratio, Sortino Ratio, Max Drawdown, and net-of-cost returns (configurable bps).

## Setup & Usage
```bash
pip install -r requirements.txt
python run_pipeline.py
```
