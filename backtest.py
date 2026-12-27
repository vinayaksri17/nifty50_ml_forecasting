import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from config import TOP_K, BOTTOM_K, TRANSACTION_COST_BPS


def compute_ic(preds: pd.Series, actuals: pd.Series, dates: pd.Series) -> dict:
    df = pd.DataFrame({"date": dates, "pred": preds, "actual": actuals}).dropna()
    daily_ic = df.groupby("date").apply(lambda g: g["pred"].corr(g["actual"])).dropna()
    daily_rank_ic = df.groupby("date").apply(lambda g: spearmanr(g["pred"], g["actual"])[0]).dropna()
    return {
        "mean_ic": float(daily_ic.mean()),
        "ic_ir": float(daily_ic.mean() / (daily_ic.std() + 1e-8) * np.sqrt(252)),
        "mean_rank_ic": float(daily_rank_ic.mean()),
    }


def run_long_short_backtest(oos_df: pd.DataFrame, score_col: str) -> dict:
    """Equal-weighted Top-K / Bottom-K cross-sectional backtest net of transaction costs."""
    df = oos_df.sort_values(["date", score_col]).copy()
    dates = sorted(df["date"].unique())

    prev_weights = {}
    daily_returns = []

    for dt in dates:
        day = df[df["date"] == dt]
        if len(day) < TOP_K + BOTTOM_K:
            continue

        longs = day.tail(TOP_K)["ticker"].tolist()
        shorts = day.head(BOTTOM_K)["ticker"].tolist()

        weights = {t: 0.5 / TOP_K for t in longs}
        for t in shorts:
            weights[t] = -0.5 / BOTTOM_K

        # Turnover calculation
        all_tickers = set(weights.keys()) | set(prev_weights.keys())
        turnover = sum(abs(weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers)
        cost = turnover * (TRANSACTION_COST_BPS / 10000.0)

        ret_map = dict(zip(day["ticker"], day["target_ret_1d"]))
        gross_ret = sum(w * ret_map.get(t, 0.0) for t, w in weights.items())
        daily_returns.append({"date": dt, "gross_ret": gross_ret, "net_ret": gross_ret - cost, "turnover": turnover})
        prev_weights = weights

    res = pd.DataFrame(daily_returns)
    net = res["net_ret"]
    cum = (1 + net).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak

    sharpe = float(net.mean() / (net.std() + 1e-8) * np.sqrt(252))
    downside = net[net < 0].std() + 1e-8
    sortino = float(net.mean() / downside * np.sqrt(252))

    return {
        "cagr": float(cum.iloc[-1] ** (252 / max(len(net), 1)) - 1),
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": float(dd.min()),
        "avg_daily_turnover": float(res["turnover"].mean()),
    }
