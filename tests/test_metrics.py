import numpy as np
import pandas as pd

from src.metrics import (
    directional_accuracy,
    evaluate_predictions,
    mae,
    rmse,
)


def test_rmse():
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.0, 2.0, 5.0])

    expected = np.sqrt(4.0 / 3.0)

    assert np.isclose(rmse(actual, predicted), expected)


def test_mae():
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.0, 4.0, 5.0])

    assert np.isclose(mae(actual, predicted), 4.0 / 3.0)


def test_directional_accuracy():
    # Signs match for positions 0 and 1 only: 2 of 4 agree.
    actual = np.array([0.1, -0.2, 0.0, 0.3])
    predicted = np.array([0.2, -0.1, 0.4, -0.2])

    assert np.isclose(directional_accuracy(actual, predicted), 0.5)


def test_evaluate_predictions():
    frame = pd.DataFrame(
        {
            "actual_return": [0.1, -0.1],
            "pred_arima_return": [0.1, 0.0],
            "pred_naive_return": [0.0, 0.0],
        }
    )

    result = evaluate_predictions(frame)

    assert set(result["model"]) == {"arima", "naive"}
    assert len(result) == 2
