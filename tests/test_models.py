import numpy as np
import pytest
import torch

from src.models import (
    LSTMRegressor,
    TransformerRegressor,
    make_windows,
)


def test_make_windows():
    values = np.arange(5, dtype=np.float32)

    x, y = make_windows(values, lookback=2)

    assert x.shape == (3, 2, 1)
    assert y.shape == (3, 1)
    assert np.array_equal(x[0, :, 0], np.array([0.0, 1.0]))
    assert y[0, 0] == 2.0


def test_make_windows_requires_enough_data():
    with pytest.raises(ValueError):
        make_windows(np.array([1.0, 2.0]), lookback=2)


def test_lstm_shape():
    model = LSTMRegressor(hidden_size=8)
    x = torch.randn(4, 10, 1)

    assert model(x).shape == (4, 1)


def test_transformer_shape():
    model = TransformerRegressor(
        d_model=8,
        nhead=2,
        num_layers=1,
        max_length=10,
    )
    x = torch.randn(4, 10, 1)

    assert model(x).shape == (4, 1)
