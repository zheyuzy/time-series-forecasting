import numpy as np
import pandas as pd

from src.models import NeuralConfig
from src.walk_forward import WalkForwardConfig, walk_forward_forecast


def test_walk_forward_has_no_missing_predictions():
    index = pd.date_range("2020-01-01", periods=80, freq="D")

    returns = pd.Series(
        np.sin(np.arange(80) / 5.0) * 0.01,
        index=index,
        name="return",
    )

    prices = pd.Series(
        100.0 * np.exp(returns.cumsum()),
        index=index,
        name="price",
    )

    config = WalkForwardConfig(
        lookback=5,
        min_train_size=20,
        test_size=3,
        neural=NeuralConfig(
            epochs=1,
            batch_size=8,
            hidden_size=4,
            d_model=4,
            nhead=2,
            seed=1,
        ),
    )

    result = walk_forward_forecast(
        returns=returns,
        prices=prices,
        config=config,
    )

    assert len(result) == 3

    prediction_columns = [
        "pred_arima_return",
        "pred_lstm_return",
        "pred_transformer_return",
        "pred_naive_return",
    ]

    assert not result[prediction_columns].isna().any().any()
    assert result.index.min() > index[19]
