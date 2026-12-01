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
