from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alpaca_client import close_panel


@dataclass(frozen=True)
class PriceData:
    prices: pd.Series
    returns: pd.Series


def load_prices(
    ticker: str,
    start: str,
    end: str | None = None,
) -> PriceData:
    panel = close_panel(ticker, start, end, adjustment="all")
    if panel.empty or ticker not in panel.columns:
        raise ValueError(f"No data returned for ticker={ticker!r}")
    prices = panel[ticker].astype(float).dropna()
    prices = prices[prices > 0]
    prices.name = "price"
    if len(prices) < 20:
        raise ValueError("Not enough price observations.")
    returns = np.log(prices).diff().dropna()
    returns.name = "return"
    return PriceData(prices=prices, returns=returns)
