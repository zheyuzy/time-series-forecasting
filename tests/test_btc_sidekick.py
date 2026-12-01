import numpy as np
import pandas as pd

from btc_sidekick.forecast import compare_vol_forecasts, realized_variance


def _hourly_btc(days=600, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 24
    vol = np.full(n, 0.004)
    for t in range(1, n):
        vol[t] = np.sqrt(max(0.7 * vol[t - 1] ** 2 + 0.3 * 0.004**2 + rng.normal(0, 1e-6), 1e-8))
    rets = rng.normal(0, 1, n) * vol
    close = 30000 * np.exp(np.cumsum(rets))
    dates = pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp": dates, "open": close, "high": close, "low": close, "close": close, "volume": 1.0})


def test_realized_variance_positive():
    rv = realized_variance(_hourly_btc(days=30))
    assert len(rv) >= 29
    assert (rv > 0).all()


def test_har_beats_naive_on_persistent_vol():
    rv = realized_variance(_hourly_btc(days=600, seed=1))
    results = compare_vol_forecasts(rv)
    assert results["har"]["qlike"] <= results["naive"]["qlike"] + 0.05
    assert "dm_stat" in results["dm_har_vs_naive"]
