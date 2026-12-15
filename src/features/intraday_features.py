from __future__ import annotations

import pandas as pd


def build_intraday_summary(df: pd.DataFrame) -> pd.DataFrame:
    data = df.sort_values("date").copy()
    data["date_only"] = data["date"].dt.date
    data["return"] = data["close"].pct_change()
    data["range_percent"] = (data["high"] - data["low"]) / data["close"] * 100
    data["vwap_proxy"] = (data["high"] + data["low"] + data["close"]) / 3
    data["rolling_volume_20"] = data["volume"].rolling(20).mean()
    data["volume_zscore_20"] = (
        (data["volume"] - data["rolling_volume_20"])
        / data["volume"].rolling(20).std().replace(0, pd.NA)
    )

    daily = data.groupby("date_only").agg(
        symbol=("symbol", "last"),
        asset_type=("asset_type", "last"),
        interval=("interval", "last"),
        candles=("close", "count"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        avg_range_percent=("range_percent", "mean"),
        realized_volatility=("return", "std"),
        max_volume_zscore=("volume_zscore_20", "max"),
    )
    daily["intraday_return"] = daily["close"] / daily["open"] - 1
    daily["realized_volatility"] = daily["realized_volatility"] * (daily["candles"] ** 0.5)
    return daily.reset_index().rename(columns={"date_only": "date"})


def latest_intraday_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = build_intraday_summary(df)
    return summary.sort_values("date").tail(1)
