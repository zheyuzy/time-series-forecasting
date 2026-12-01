from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from statsmodels.tsa.arima.model import ARIMA
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LSTMRegressor(nn.Module):
    def __init__(
        self,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        effective_dropout = dropout if num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_length: int = 512) -> None:
        super().__init__()

        position = torch.arange(max_length).unsqueeze(1).float()
        denominator = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )

        encoding = torch.zeros(max_length, d_model)
        encoding[:, 0::2] = torch.sin(position * denominator)

        if d_model % 2 == 0:
            encoding[:, 1::2] = torch.cos(position * denominator)
        else:
            encoding[:, 1::2] = torch.cos(position * denominator[:-1])

        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.encoding[:, : x.size(1), :]


class TransformerRegressor(nn.Module):
    def __init__(
        self,
        d_model: int = 16,
        nhead: int = 2,
        num_layers: int = 1,
        dim_feedforward: int = 32,
        dropout: float = 0.1,
        max_length: int = 512,
    ) -> None:
        super().__init__()

        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead.")

        self.projection = nn.Linear(1, d_model)
        self.position = PositionalEncoding(d_model, max_length)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)
        x = self.position(x)
        x = self.encoder(x)
        return self.head(x[:, -1, :])


@dataclass
class NeuralConfig:
    epochs: int = 8
    batch_size: int = 32
    learning_rate: float = 1e-3
    hidden_size: int = 32
    d_model: int = 16
    nhead: int = 2
    num_layers: int = 1
    seed: int = 42
    device: str = "cpu"


def make_windows(
    values: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build supervised windows where each target follows its input sequence.

    For a series [x0, x1, x2, x3, x4] and lookback 3:
        [x0, x1, x2] -> x3
        [x1, x2, x3] -> x4
    """
    values = np.asarray(values, dtype=np.float32).reshape(-1)

    if len(values) <= lookback:
        raise ValueError("Not enough observations for the requested lookback.")

    features = []
    targets = []

    for end in range(lookback, len(values)):
        features.append(values[end - lookback : end])
        targets.append(values[end])

    x = np.asarray(features, dtype=np.float32)[..., None]
    y = np.asarray(targets, dtype=np.float32)[:, None]

    return x, y


def train_neural_model(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    config: NeuralConfig,
) -> nn.Module:
    set_seed(config.seed)

    device = torch.device(config.device)
    model = model.to(device)

    dataset = TensorDataset(
        torch.from_numpy(x).float(),
        torch.from_numpy(y).float(),
    )

    loader = DataLoader(
        dataset,
        batch_size=min(config.batch_size, len(dataset)),
        shuffle=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.MSELoss()

    model.train()

    for _ in range(config.epochs):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            prediction = model(batch_x)
            loss = loss_function(prediction, batch_y)
            loss.backward()
            optimizer.step()

    return model


def predict_neural_model(
    model: nn.Module,
    sequence: np.ndarray,
    device: str = "cpu",
) -> float:
    model.eval()

    tensor = torch.from_numpy(
        np.asarray(sequence, dtype=np.float32).reshape(1, -1, 1)
    )

    with torch.no_grad():
        prediction = model(tensor.to(device)).cpu().numpy().reshape(-1)[0]

    return float(prediction)


def fit_predict_arima(
    values: np.ndarray,
    order: tuple[int, int, int] = (1, 0, 0),
) -> float:
    """Fit ARIMA to the historical (scaled) return series and forecast one step."""
    model = ARIMA(values, order=order)
    fitted = model.fit()
    forecast = fitted.forecast(steps=1)

    return float(np.asarray(forecast).reshape(-1)[0])
