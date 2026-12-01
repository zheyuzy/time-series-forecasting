from __future__ import annotations

import argparse

from .data import load_prices
from .metrics import evaluate_predictions
from .walk_forward import WalkForwardConfig, walk_forward_forecast


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward ARIMA vs LSTM vs Transformer forecast comparison")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--min-train-size", type=int, default=300)
    args = parser.parse_args()

    data = load_prices(args.ticker, args.start, args.end)
    config = WalkForwardConfig(
        lookback=args.lookback,
        test_size=args.test_size,
        min_train_size=args.min_train_size,
    )
    predictions = walk_forward_forecast(data.returns, data.prices, config)
    print(evaluate_predictions(predictions).to_string(index=False))


if __name__ == "__main__":
    main()
