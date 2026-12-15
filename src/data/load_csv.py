from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_STOCK_DIR = PROJECT_ROOT / "data" / "raw" / "stocks"
RAW_INDEX_DIR = PROJECT_ROOT / "data" / "raw" / "indices"
RAW_INTRADAY_STOCK_DIR = PROJECT_ROOT / "data" / "raw" / "intraday" / "stocks"
RAW_INTRADAY_INDEX_DIR = PROJECT_ROOT / "data" / "raw" / "intraday" / "indices"

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]

COLUMN_ALIASES = {
    "date": "date",
    "datetime": "date",
    "time": "date",
    "timestamp": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "last": "close",
    "ltp": "close",
    "volume": "volume",
    "total traded quantity": "volume",
    "totaltradedquantity": "volume",
    "delivery_percentage": "delivery_percentage",
    "delivery percent": "delivery_percentage",
    "deliverable %": "delivery_percentage",
    "%deliverble": "delivery_percentage",
}


def normalize_column_name(column: str) -> str:
    return (
        str(column)
        .strip()
        .lower()
        .replace("\n", " ")
        .replace("-", "_")
        .replace(".", "")
        .replace("  ", " ")
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for column in df.columns:
        normalized = normalize_column_name(column)
        underscore_key = normalized.replace(" ", "_")
        target = COLUMN_ALIASES.get(underscore_key) or COLUMN_ALIASES.get(normalized)
        if target:
            rename_map[column] = target
    return df.rename(columns=rename_map)


def load_ohlcv_csv(path: Path, symbol: str, asset_type: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}")

    df = pd.read_csv(path)
    df = normalize_columns(df)

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    keep_columns = REQUIRED_COLUMNS.copy()
    if "delivery_percentage" in df.columns:
        keep_columns.append("delivery_percentage")

    df = df[keep_columns].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for column in keep_columns:
        if column != "date":
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    df = df.sort_values("date").drop_duplicates("date", keep="last")
    df.insert(0, "asset_type", asset_type)
    df.insert(0, "symbol", symbol.upper())
    return df.reset_index(drop=True)


def load_stock_csv(symbol: str, raw_dir: Path = RAW_STOCK_DIR) -> pd.DataFrame:
    path = raw_dir / f"{symbol.upper()}.csv"
    return load_ohlcv_csv(path=path, symbol=symbol, asset_type="stock")


def load_index_csv(symbol: str, raw_dir: Path = RAW_INDEX_DIR) -> pd.DataFrame:
    path = raw_dir / f"{symbol.upper()}.csv"
    return load_ohlcv_csv(path=path, symbol=symbol, asset_type="index")


def load_intraday_csv(symbol: str, asset_type: str, interval: str = "1m") -> pd.DataFrame:
    if asset_type == "index":
        raw_dir = RAW_INTRADAY_INDEX_DIR
    elif asset_type == "stock":
        raw_dir = RAW_INTRADAY_STOCK_DIR
    else:
        raise ValueError("asset_type must be 'index' or 'stock'")

    path = raw_dir / f"{symbol.upper()}_{interval}.csv"
    df = load_ohlcv_csv(path=path, symbol=symbol, asset_type=asset_type)
    df.insert(2, "interval", interval)
    return df
