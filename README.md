# Time-Series Forecasting for Financial Returns

This project compares four forecasters for next-day financial log returns:

- ARIMA (statsmodels)
- LSTM (PyTorch)
- A small Transformer encoder (PyTorch)
- A naive zero-return baseline

All models are evaluated with the same expanding-window walk-forward validation, with no lookahead.

## Modeling choice

Prices are nonstationary, so the models forecast log returns:

$$
r_t = \log(P_t) - \log(P_{t-1})
$$

where $$P_t$$ is the adjusted closing price. A predicted return becomes a predicted price:

$$
\hat{P}_{t+1} = P_t \exp(\hat{r}_{t+1})
$$

Metrics are reported on both returns and reconstructed prices.

## Validation design

For each test date $$t$$ in the test window:

1. Select all returns strictly before $$t$$ (the history).
2. Fit the feature scaler on the history only.
3. Fit the target scaler on the history only.
4. Fit or train each model on the history only.
5. Predict the return at $$t$$.
6. Inverse-transform the prediction.
7. Compare it with the realised return at $$t$$.

The same expanding history is used for every model. No scaler or model sees the test observation before it is predicted. The naive baseline predicts zero return, which is equivalent to predicting that tomorrow's price equals today's.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Model comparison done properly

RMSE leaderboards are not evidence. `src/stat_tests.py` adds:

- **Diebold-Mariano tests** with HAC (Newey-West style) loss differentials, so "LSTM beats ARIMA" comes with a p-value that survives overlapping forecast horizons.
- **Economic evaluation** — vol-scaled sign strategy PnL net of transaction costs. A model can win on RMSE and still lose money; this catches that.

Forecasts are evaluated walk-forward with scalers fit inside each fold only.

## BTC sidekick (Deribit)

`btc_sidekick/forecast.py` forecasts BTC realized variance (from hourly Deribit perp bars) with HAR-RV against EWMA and naive benchmarks, judged by QLIKE and Diebold-Mariano tests. Volatility is the forecastable part of BTC; returns mostly are not — this sidekick shows the difference with proper tests instead of cherry-picked RMSE.

### Kaggle horse race (Jun–Dec 2024, hourly)

A GPU-scale version of the same question ran on Kaggle: HAR-RV vs GARCH-t vs EGARCH-t vs a 5-seed LSTM vs persistence on BTC hourly realized variance (2022–2024 data, monthly walk-forward refits, 5,129 test hours, QLIKE loss, Diebold-Mariano with Holm correction, bootstrap CIs).

| Model | Mean QLIKE | Median QLIKE |
|---|---|---|
| HAR-RV | 0.558 | 0.317 |
| GARCH-t | 0.608 | 0.316 |
| EGARCH-t | 0.615 | 0.425 |
| LSTM (5-seed mean) | 0.929 | 0.506 |
| Persistence | 86.248 | 0.169 |

HAR-RV beats GARCH-t with Holm p = 0.032; the LSTM is significantly worse than all three classical models (Holm p ≈ 0; seeds ranged 0.81–1.02, so it is not one bad seed). Persistence shows why mean and median must be reported together: best in a typical hour, catastrophic in spike hours. One asset, one window, one loss — but the well-specified simple model won again.
