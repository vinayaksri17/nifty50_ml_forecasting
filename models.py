import warnings
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "ret_1d_cs", "ret_5d_cs", "ret_21d_cs", "ret_63d_cs",
    "vol_5d_cs", "vol_21d_cs", "vol_63d_cs", "vol_ratio_5_21_cs",
    "hl_range_cs", "vol_zscore_21d_cs",
]


def fit_predict_xgboost(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> np.ndarray:
    model = XGBRegressor(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(train_df[FEATURE_COLS], train_df[target_col])
    return model.predict(test_df[FEATURE_COLS])


def forecast_arima_baseline(train_series: pd.Series, steps: int) -> np.ndarray:
    """Fit ARIMA(1,0,1) on a single ticker's returns and forecast."""
    try:
        res = ARIMA(train_series.values * 100.0, order=(1, 0, 1)).fit()
        return res.forecast(steps=steps) / 100.0
    except Exception:
        return np.full(steps, train_series.mean())


def forecast_garch_baseline(train_series: pd.Series, steps: int) -> np.ndarray:
    """Fit GARCH(1,1) on a single ticker's returns and forecast annualized vol."""
    try:
        am = arch_model(train_series.values * 100.0, vol="Garch", p=1, q=1, dist="normal")
        res = am.fit(disp="off")
        var_forecast = res.forecast(horizon=steps).variance.values[-1]
        return np.sqrt(var_forecast) / 100.0 * np.sqrt(252)
    except Exception:
        return np.full(steps, train_series.std() * np.sqrt(252))
