from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .models import (
    LSTMRegressor,
    NeuralConfig,
    TransformerRegressor,
    fit_predict_arima,
    make_windows,
    predict_neural_model,
    train_neural_model,
)


@dataclass
class WalkForwardConfig:
    lookback: int = 30
    test_size: int = 100
    min_train_size: int = 300
    arima_order: tuple[int, int, int] = (1, 0, 0)
    neural: NeuralConfig = field(default_factory=NeuralConfig)


def _inverse_target(scaler: StandardScaler, value: float) -> float:
    return float(scaler.inverse_transform([[value]])[0, 0])


def _fit_predict_neural(
    model_kind: str,
    train_returns: np.ndarray,
    lookback: int,
    config: NeuralConfig,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
) -> float:
    """Scale only the supplied historical data, fit, and forecast one step."""
    scaled = feature_scaler.transform(train_returns.reshape(-1, 1)).reshape(-1)

    x, y = make_windows(scaled, lookback)

    if model_kind == "lstm":
        model = LSTMRegressor(
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
        )
    elif model_kind == "transformer":
        model = TransformerRegressor(
            d_model=config.d_model,
            nhead=config.nhead,
            num_layers=config.num_layers,
            max_length=lookback,
        )
    else:
        raise ValueError(f"Unknown neural model: {model_kind}")

    train_neural_model(model, x, y, config)

    latest_sequence = scaled[-lookback:]
    prediction_scaled = predict_neural_model(
        model,
        latest_sequence,
        device=config.device,
    )

    return _inverse_target(target_scaler, prediction_scaled)


def walk_forward_forecast(
    returns: pd.Series,
    prices: pd.Series,
    config: WalkForwardConfig,
) -> pd.DataFrame:
    """
    Expanding-window walk-forward validation.

    At test position i, only returns[:i] are available. The target return at i
    is never used for scaling, fitting, or input construction.
    """
    returns = returns.astype(float).dropna()
    prices = prices.astype(float).dropna()

    common_index = returns.index.intersection(prices.index)
    returns = returns.loc[common_index]
    prices = prices.loc[common_index]

    start = max(config.min_train_size, config.lookback + 5)
    stop = min(len(returns), start + config.test_size)

    if stop <= start:
        raise ValueError("Not enough observations for the requested validation.")

    output_rows: list[dict] = []

    for test_position in range(start, stop):
        historical_returns = returns.iloc[:test_position].to_numpy()
        actual_return = float(returns.iloc[test_position])
        previous_price = float(prices.iloc[test_position - 1])
        actual_price = float(prices.iloc[test_position])

        feature_scaler = StandardScaler()
        feature_scaler.fit(historical_returns.reshape(-1, 1))

        target_scaler = StandardScaler()
        target_scaler.fit(historical_returns.reshape(-1, 1))

        scaled_historical = target_scaler.transform(
            historical_returns.reshape(-1, 1)
        ).reshape(-1)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arima_scaled_prediction = fit_predict_arima(
                scaled_historical,
                order=config.arima_order,
            )

        arima_prediction = _inverse_target(target_scaler, arima_scaled_prediction)

        lstm_prediction = _fit_predict_neural(
            "lstm",
            historical_returns,
            config.lookback,
            config.neural,
            feature_scaler,
            target_scaler,
        )

        transformer_prediction = _fit_predict_neural(
            "transformer",
            historical_returns,
            config.lookback,
            config.neural,
            feature_scaler,
            target_scaler,
        )

        row = {
            "date": returns.index[test_position],
            "previous_price": previous_price,
            "actual_price": actual_price,
            "actual_return": actual_return,
            "pred_arima_return": arima_prediction,
            "pred_lstm_return": lstm_prediction,
            "pred_transformer_return": transformer_prediction,
            "pred_naive_return": 0.0,
        }

        for model_name in ("arima", "lstm", "transformer", "naive"):
            predicted_return = row[f"pred_{model_name}_return"]
            row[f"pred_{model_name}_price"] = previous_price * np.exp(predicted_return)

        output_rows.append(row)

    return pd.DataFrame(output_rows).set_index("date")
