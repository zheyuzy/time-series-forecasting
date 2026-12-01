from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of observations where the predicted and realised signs agree."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def evaluate_predictions(
    frame: pd.DataFrame,
    actual_column: str = "actual_return",
) -> pd.DataFrame:
    """Return RMSE, MAE and directional accuracy for each return-prediction column."""
    prediction_columns = [
        column
        for column in frame.columns
        if column.startswith("pred_") and column.endswith("_return")
    ]

    rows = []
    actual = frame[actual_column].to_numpy()

    for column in prediction_columns:
        model_name = column.removeprefix("pred_").removesuffix("_return")
        prediction = frame[column].to_numpy()

        rows.append(
            {
                "model": model_name,
                "rmse_return": rmse(actual, prediction),
                "mae_return": mae(actual, prediction),
                "directional_accuracy": directional_accuracy(actual, prediction),
            }
        )

    return pd.DataFrame(rows).sort_values("rmse_return").reset_index(drop=True)
