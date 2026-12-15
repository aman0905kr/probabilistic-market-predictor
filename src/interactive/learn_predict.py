from __future__ import annotations

import argparse

from src.data.load_csv import load_stock_csv
from src.features.build_features import build_features
from src.models.probabilistic_predictor import train_and_predict
from src.reports.prediction_report import format_prediction, save_prediction_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive probabilistic stock predictor.")
    parser.add_argument("--symbol", help="Stock symbol matching data/raw/stocks/SYMBOL.csv")
    return parser.parse_args()


def ask_symbol() -> str:
    symbol = input("Enter stock symbol, for example HDFCBANK: ").strip().upper()
    if not symbol:
        raise ValueError("Symbol cannot be empty.")
    return symbol


def main() -> None:
    args = parse_args()
    symbol = (args.symbol or ask_symbol()).upper()

    print("\nStep 1: Loading local CSV data.")
    raw = load_stock_csv(symbol)
    print(f"Loaded {len(raw):,} rows for {symbol}.")

    print("\nStep 2: Building learning features from OHLCV data.")
    features = build_features(raw)
    usable_rows = features["next_day_return"].notna().sum()
    print(f"Built features. Usable supervised rows: {usable_rows:,}.")

    print("\nStep 3: Training probabilistic models with a time-based split.")
    print("The model learns next-day return, then converts it into expected close.")
    prediction, distribution = train_and_predict(features, symbol)

    print("\nStep 4: Prediction with confidence.")
    print(format_prediction(prediction))

    print("\nStep 5: Saving report files.")
    csv_path, plot_path = save_prediction_report(prediction, distribution)
    print(f"Saved CSV report: {csv_path}")
    print(f"Saved distribution plot: {plot_path}")

    print("\nLearning note:")
    print("Treat the expected close as the center of a distribution, not a guaranteed value.")
    print("The interval and probability are more important than the point estimate.")


if __name__ == "__main__":
    main()
