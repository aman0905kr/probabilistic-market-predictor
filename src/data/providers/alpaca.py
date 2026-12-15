from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.data.load_csv import PROJECT_ROOT


ALPACA_DATA_BASE_URL = "https://data.alpaca.markets/v2"
ENV_PATH = PROJECT_ROOT / ".env"
RAW_INTRADAY_STOCK_DIR = PROJECT_ROOT / "data" / "raw" / "intraday" / "stocks"


def load_dotenv(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_alpaca_keys() -> tuple[str, str]:
    load_dotenv()
    api_key = os.environ.get("ALPACA_API_KEY_ID", "").strip()
    api_secret = os.environ.get("ALPACA_API_SECRET_KEY", "").strip()
    if not api_key or not api_secret:
        raise EnvironmentError(
            "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY must be set in .env or your shell."
        )
    return api_key, api_secret


def get_json(url: str) -> dict:
    api_key, api_secret = get_alpaca_keys()
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": api_secret,
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def fetch_stock_bars(
    symbol: str,
    start: datetime,
    end: datetime,
    timeframe: str = "1Min",
    feed: str = "iex",
) -> pd.DataFrame:
    params = {
        "symbols": symbol.upper(),
        "timeframe": timeframe,
        "start": iso_utc(start),
        "end": iso_utc(end),
        "feed": feed,
        "limit": 10000,
        "adjustment": "raw",
    }
    bars = []
    next_page_token = None

    while True:
        page_params = params.copy()
        if next_page_token:
            page_params["page_token"] = next_page_token
        url = f"{ALPACA_DATA_BASE_URL}/stocks/bars?{urllib.parse.urlencode(page_params)}"
        payload = get_json(url)
        bars.extend(payload.get("bars", {}).get(symbol.upper(), []))
        next_page_token = payload.get("next_page_token")
        if not next_page_token:
            break

    if not bars:
        raise ValueError(f"No Alpaca bars returned for {symbol.upper()}.")

    df = pd.DataFrame(bars)
    df = df.rename(
        columns={
            "t": "Datetime",
            "o": "Open",
            "h": "High",
            "l": "Low",
            "c": "Close",
            "v": "Volume",
            "n": "Trade_Count",
            "vw": "VWAP",
        }
    )
    keep = ["Datetime", "Open", "High", "Low", "Close", "Volume"]
    optional = [column for column in ["Trade_Count", "VWAP"] if column in df.columns]
    df = df[keep + optional].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    return df.sort_values("Datetime").reset_index(drop=True)


def save_stock_intraday_bars(
    symbol: str,
    days: int = 15,
    timeframe: str = "1Min",
    feed: str = "iex",
    end: datetime | None = None,
) -> Path:
    end = end or datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    bars = fetch_stock_bars(symbol=symbol, start=start, end=end, timeframe=timeframe, feed=feed)

    interval = timeframe.lower().replace("min", "m")
    output_path = RAW_INTRADAY_STOCK_DIR / f"{symbol.upper()}_{interval}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Alpaca market-data bars.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_parser = subparsers.add_parser("fetch-stock-bars")
    fetch_parser.add_argument("--symbol", required=True)
    fetch_parser.add_argument("--days", type=int, default=15)
    fetch_parser.add_argument("--timeframe", default="1Min")
    fetch_parser.add_argument("--feed", default="iex")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "fetch-stock-bars":
        saved = save_stock_intraday_bars(
            symbol=args.symbol,
            days=args.days,
            timeframe=args.timeframe,
            feed=args.feed,
        )
        print(f"Saved Alpaca bars: {saved}")
