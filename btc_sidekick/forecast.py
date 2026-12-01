from __future__ import annotations

import numpy as np
import pandas as pd

from src.stat_tests import diebold_mariano


def realized_variance(ohlcv: pd.DataFrame, bars_per_day=24):
    df = ohlcv.sort_values("timestamp").reset_index(drop=True).copy()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["date"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    daily = df.groupby("date")["log_return"].apply(lambda r: float((r.dropna() ** 2).sum()))
    daily = daily.rename("rv")
    return daily


def har_forecast(rv: pd.Series, train_window=250):
    daily = rv
    weekly = rv.rolling(5).mean()
    monthly = rv.rolling(22).mean()
    X = pd.DataFrame({"const": 1.0, "d": daily, "w": weekly, "m": monthly})
    y = rv.shift(-1)
    forecasts = pd.Series(np.nan, index=rv.index, dtype=float)
    for end in range(train_window, len(rv) - 1):
        train = X.iloc[end - train_window:end].dropna()
        target = y.loc[train.index]
        beta, *_ = np.linalg.lstsq(train.values, target.values, rcond=None)
        forecasts.iloc[end + 1] = float(X.iloc[end].values @ beta)
    return forecasts


def ewma_forecast(rv: pd.Series, lam=0.94):
    return rv.ewm(alpha=1 - lam).mean().shift(1)


def compare_vol_forecasts(rv: pd.Series):
    har = har_forecast(rv)
    ewma = ewma_forecast(rv)
    naive = rv.shift(1)
    frame = pd.DataFrame({"actual": rv, "har": har, "ewma": ewma, "naive": naive}).dropna()
    results = {}
    for name in ("har", "ewma", "naive"):
        ratio = frame["actual"] / frame[name].clip(lower=1e-12)
        qlike = float(np.mean(ratio - np.log(ratio) - 1))
        results[name] = {"qlike": qlike, "rmse": float(np.sqrt(np.mean((frame["actual"] - frame[name]) ** 2)))}
    dm = diebold_mariano(frame["actual"].values, frame["har"].values, frame["naive"].values, horizon=1)
    results["dm_har_vs_naive"] = dm
    return results
