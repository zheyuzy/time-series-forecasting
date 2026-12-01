from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class PriceData:
    prices: pd.Series
    returns: pd.Series


def load_prices(
    ticker: str,
    start: str,
    end: str | None = None,
) -> PriceData:
    """
    Download adjusted daily close prices and compute log returns.

    The end date is exclusive, following the yfinance API convention.
    """
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    if raw is None or raw.empty:
        raise ValueError(f"No data returned for ticker={ticker!r}")

    if isinstance(raw.columns, pd.MultiIndex):
        if ("Close", ticker) in raw.columns:
            prices = raw[("Close", ticker)]
        elif "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].iloc[:, 0]
        else:
            raise ValueError("Downloaded data does not contain a Close column.")
    else:
        if "Close" not in raw.columns:
            raise ValueError("Downloaded data does not contain a Close column.")
        prices = raw["Close"]

    prices = pd.Series(prices, index=pd.to_datetime(prices.index), name="price")
    prices = prices.astype(float).dropna()
    prices = prices[prices > 0]

    if len(prices) < 20:
        raise ValueError("Not enough price observations.")

    returns = np.log(prices).diff().dropna()
    returns.name = "return"

    return PriceData(prices=prices, returns=returns)
