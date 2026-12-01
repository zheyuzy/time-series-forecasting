import numpy as np
import pytest

from src.stat_tests import diebold_mariano, economic_pnl


def test_dm_detects_better_forecaster():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 500)
    good = y + rng.normal(0, 0.5, 500)
    bad = y + rng.normal(0, 1.5, 500)
    res = diebold_mariano(y, good, bad)
    assert res["dm_stat"] < 0
    assert res["p_value"] < 0.05


def test_dm_no_difference_for_identical_forecasts():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 200)
    pred = y + rng.normal(0, 1, 200)
    res = diebold_mariano(y, pred, pred.copy())
    assert res["mean_loss_diff"] == 0.0


def test_economic_pnl_perfect_forecast_profitable_after_costs():
    rng = np.random.default_rng(1)
    actual = rng.normal(0, 0.01, 500)
    out = economic_pnl(actual.copy(), actual, cost_bps=5.0)
    assert out["total_net"] > 0
    assert out["sharpe"] > 1


def test_economic_pnl_random_forecast_near_zero():
    rng = np.random.default_rng(2)
    actual = rng.normal(0, 0.01, 2000)
    pred = rng.normal(0, 0.01, 2000)
    out = economic_pnl(pred, actual, cost_bps=5.0)
    assert abs(out["sharpe"]) < 1.5


def test_economic_pnl_costs_reduce_profit():
    rng = np.random.default_rng(3)
    actual = rng.normal(0, 0.01, 500)
    free = economic_pnl(actual.copy(), actual, cost_bps=0.0)
    costly = economic_pnl(actual.copy(), actual, cost_bps=50.0)
    assert costly["total_net"] < free["total_net"]
