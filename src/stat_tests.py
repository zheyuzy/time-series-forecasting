from __future__ import annotations

import numpy as np
from scipy.stats import norm


def diebold_mariano(y_true, pred_a, pred_b, horizon=1, loss="squared"):
    y_true = np.asarray(y_true, dtype=float)
    e_a = y_true - np.asarray(pred_a, dtype=float)
    e_b = y_true - np.asarray(pred_b, dtype=float)
    if loss == "squared":
        d = e_a**2 - e_b**2
    elif loss == "absolute":
        d = np.abs(e_a) - np.abs(e_b)
    else:
        raise ValueError("loss must be 'squared' or 'absolute'")
    n = len(d)
    if n < 10:
        raise ValueError("need at least 10 observations")
    d_mean = d.mean()
    gamma0 = np.var(d, ddof=1)
    var = gamma0
    for lag in range(1, horizon):
        cov = np.cov(d[:-lag], d[lag:])[0, 1]
        var += 2 * cov
    var = max(var, 1e-18)
    dm = d_mean / np.sqrt(var / n)
    p_value = float(2 * (1 - norm.cdf(abs(dm))))
    return {"dm_stat": float(dm), "p_value": p_value, "mean_loss_diff": float(d_mean)}


def economic_pnl(predicted_returns, actual_returns, cost_bps=5.0, vol_window=21):
    pred = np.asarray(predicted_returns, dtype=float)
    actual = np.asarray(actual_returns, dtype=float)
    if len(pred) != len(actual):
        raise ValueError("predicted and actual must have the same length")
    vol = np.full(len(actual), np.nan)
    for i in range(len(actual)):
        start = max(0, i - vol_window)
        window = actual[start:i]
        vol[i] = window.std(ddof=1) if len(window) > 1 else np.nan
    vol = np.where(np.isnan(vol) | (vol == 0), np.nanmean(vol[~np.isnan(vol)]) if np.any(~np.isnan(vol)) else 1.0, vol)
    position = np.sign(pred) / vol
    position = position / np.mean(np.abs(position))
    turnover = np.abs(np.diff(np.concatenate([[0.0], position])))
    gross = position * actual
    net = gross - turnover * cost_bps / 10000.0
    sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(252)) if net.std(ddof=1) > 0 else float("nan")
    return {"net_pnl": net, "gross_pnl": gross, "position": position, "sharpe": sharpe, "total_net": float(net.sum())}
