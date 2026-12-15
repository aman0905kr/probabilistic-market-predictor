from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.data.load_csv import PROJECT_ROOT


UPSTOX_BASE_URL = "https://api.upstox.com/v3"
ENV_PATH = PROJECT_ROOT / ".env"
RAW_INTRADAY_DIRS = {
    "index": PROJECT_ROOT / "data" / "raw" / "intraday" / "indices",
    "stock": PROJECT_ROOT / "data" / "raw" / "intraday" / "stocks",
}


def load_dotenv(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_access_token() -> str:
    load_dotenv()
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise EnvironmentError(
            "UPSTOX_ACCESS_TOKEN is not set. Export it in your shell before fetching data."
        )
    return token


def get_json(url: str, token: str | None = None) -> dict:
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def search_instruments(query: str, segment: str | None = None) -> pd.DataFrame:
    token = get_access_token()
    params = {"query": query}
    if segment:
        params["segment"] = segment
    url = f"{UPSTOX_BASE_URL}/search/instruments?{urllib.parse.urlencode(params)}"
    payload = get_json(url, token=token)
    data = payload.get("data", [])
    return pd.DataFrame(data)


def fetch_historical_candles(
    instrument_key: str,
    from_date: str,
    to_date: str,
    interval: int = 1,
    unit: str = "minutes",
) -> pd.DataFrame:
    token = get_access_token()
    encoded_key = urllib.parse.quote(instrument_key, safe="")
    url = (
        f"{UPSTOX_BASE_URL}/historical-candle/"
        f"{encoded_key}/{unit}/{interval}/{to_date}/{from_date}"
    )
    payload = get_json(url, token=token)
    candles = payload.get("data", {}).get("candles", [])
    if not candles:
        raise ValueError(f"No candles returned for {instrument_key}")

    df = pd.DataFrame(
        candles,
        columns=["datetime", "open", "high", "low", "close", "volume", "open_interest"],
    )
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    for column in ["open", "high", "low", "close", "volume", "open_interest"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.sort_values("datetime").reset_index(drop=True)


def save_intraday_candles(
    symbol: str,
    asset_type: str,
    instrument_key: str,
    days: int = 15,
    interval: int = 1,
    to_date: date | None = None,
) -> Path:
    to_date = to_date or date.today()
    from_date = to_date - timedelta(days=days)
    candles = fetch_historical_candles(
        instrument_key=instrument_key,
        from_date=from_date.isoformat(),
        to_date=to_date.isoformat(),
        interval=interval,
        unit="minutes",
    )
    output_dir = RAW_INTRADAY_DIRS[asset_type]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{symbol.upper()}_{interval}m.csv"

    candles = candles.rename(columns={"datetime": "Datetime"})
    candles[["Datetime", "open", "high", "low", "close", "volume"]].rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    ).to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Tier 2 intraday candles from Upstox.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search", help="Search Upstox instruments.")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--segment")

    fetch_parser = subparsers.add_parser("fetch", help="Fetch and save intraday candles.")
    fetch_parser.add_argument("--symbol", required=True)
    fetch_parser.add_argument("--asset-type", choices=["index", "stock"], required=True)
    fetch_parser.add_argument("--instrument-key", required=True)
    fetch_parser.add_argument("--days", type=int, default=15)
    fetch_parser.add_argument("--interval", type=int, default=1)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "search":
        results = search_instruments(args.query, args.segment)
        columns = [
            column
            for column in ["instrument_key", "segment", "name", "trading_symbol", "exchange"]
            if column in results.columns
        ]
        print(results[columns].head(25).to_string(index=False))
    elif args.command == "fetch":
        saved = save_intraday_candles(
            symbol=args.symbol,
            asset_type=args.asset_type,
            instrument_key=args.instrument_key,
            days=args.days,
            interval=args.interval,
        )
        print(f"Saved Upstox candles: {saved}")
