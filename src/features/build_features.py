from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_COLUMN = "next_day_return"

BASE_FEATURE_COLUMNS = [
    "return_1d",
    "return_2d",
    "return_5d",
    "return_10d",
    "volume_change",
    "volume_zscore_20",
    "gap_percent",
    "atr_percent_14",
    "rsi_14",
    "distance_from_10dma",
    "distance_from_20dma",
    "high_low_range_percent",
    "close_position_in_range",
    "delivery_percentage_change",
]


def calculate_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
    return rsi


def calculate_atr_percent(df: pd.DataFrame, window: int = 14) -> pd.Series:
    previous_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window).mean()
    return atr / df["close"] * 100


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()

    for days in [1, 2, 5, 10]:
        df[f"return_{days}d"] = df["close"].pct_change(days)

    df["volume_change"] = df["volume"].pct_change()
    volume_mean = df["volume"].rolling(20).mean()
    volume_std = df["volume"].rolling(20).std()
    df["volume_zscore_20"] = (df["volume"] - volume_mean) / volume_std.replace(0, np.nan)

    previous_close = df["close"].shift(1)
    df["gap_percent"] = (df["open"] - previous_close) / previous_close * 100
    df["atr_percent_14"] = calculate_atr_percent(df)
    df["rsi_14"] = calculate_rsi(df["close"])

    for window in [10, 20]:
        moving_average = df["close"].rolling(window).mean()
        df[f"distance_from_{window}dma"] = (df["close"] - moving_average) / moving_average * 100

    df["high_low_range_percent"] = (df["high"] - df["low"]) / df["close"] * 100
    daily_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_position_in_range"] = (df["close"] - df["low"]) / daily_range

    if "delivery_percentage" in df.columns:
        df["delivery_percentage_change"] = df["delivery_percentage"].pct_change()

    df[TARGET_COLUMN] = df["close"].shift(-1) / df["close"] - 1
    df["next_day_close"] = df["close"].shift(-1)
    return df


def available_feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in BASE_FEATURE_COLUMNS if column in df.columns]
