from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data.load_csv import PROJECT_ROOT, load_index_csv, load_stock_csv


REPORTS_DIR = PROJECT_ROOT / "reports"


def plot_history(df: pd.DataFrame, symbol: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = df.sort_values("date").copy()
    data["return_1d"] = data["close"].pct_change()
    data["volatility_20d"] = data["return_1d"].rolling(20).std() * (252**0.5)
    data["dma_20"] = data["close"].rolling(20).mean()
    data["dma_50"] = data["close"].rolling(50).mean()

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)

    axes[0].plot(data["date"], data["close"], label="Close")
    axes[0].plot(data["date"], data["dma_20"], label="20 DMA")
    axes[0].plot(data["date"], data["dma_50"], label="50 DMA")
    axes[0].set_title(f"{symbol.upper()} close and moving averages")
    axes[0].set_ylabel("Price / Index level")
    axes[0].legend()

    axes[1].bar(data["date"], data["return_1d"] * 100)
    axes[1].set_title("Daily returns")
    axes[1].set_ylabel("Return %")

    axes[2].plot(data["date"], data["volatility_20d"] * 100)
    axes[2].set_title("20-day annualized volatility")
    axes[2].set_ylabel("Volatility %")
    axes[2].set_xlabel("Date")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def load_symbol_history(symbol: str, asset_type: str) -> pd.DataFrame:
    if asset_type == "index":
        return load_index_csv(symbol)
    if asset_type == "stock":
        return load_stock_csv(symbol)
    raise ValueError("asset_type must be 'index' or 'stock'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize local OHLCV history.")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--asset-type", choices=["index", "stock"], default="stock")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output = args.output or REPORTS_DIR / f"{args.symbol.upper()}_history.png"
    history = load_symbol_history(args.symbol, args.asset_type)
    saved_path = plot_history(history, args.symbol, output)
    print(f"Saved visualization: {saved_path}")
