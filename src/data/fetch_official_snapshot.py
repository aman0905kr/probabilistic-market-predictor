from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

from src.data.instruments import Instrument, get_instrument
from src.data.load_csv import PROJECT_ROOT


RAW_DIR_BY_ASSET_TYPE = {
    "index": PROJECT_ROOT / "data" / "raw" / "indices",
    "stock": PROJECT_ROOT / "data" / "raw" / "stocks",
}


def parse_number(value: str | None) -> float | None:
    if value in (None, "", "-"):
        return None
    return float(str(value).replace(",", "").replace("+", ""))


def fetch_json(url: str) -> list[dict] | dict:
    request = urllib.request.Request(
        url,
        headers={
            "Referer": "https://www.bseindia.com/",
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json,text/plain,*/*",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        payload = response.read().decode("utf-8")
    return json.loads(payload)


def normalize_bse_sensex_snapshot(raw: dict, instrument: Instrument) -> pd.DataFrame:
    row = {
        "source": instrument.source,
        "exchange": instrument.exchange,
        "asset_type": instrument.asset_type,
        "symbol": instrument.symbol,
        "name": instrument.name,
        "timestamp": raw.get("dttm"),
        "open": parse_number(raw.get("I_open")),
        "high": parse_number(raw.get("High")),
        "low": parse_number(raw.get("Low")),
        "close": parse_number(raw.get("ltp")),
        "previous_close": parse_number(raw.get("Prev_Close")),
        "change": parse_number(raw.get("chg")),
        "change_percent": parse_number(raw.get("perchg")),
    }
    return pd.DataFrame([row])


def fetch_official_snapshot(symbol: str) -> pd.DataFrame:
    instrument = get_instrument(symbol)
    if not instrument.official_snapshot_url:
        raise ValueError(f"No official snapshot URL configured for {instrument.symbol}")

    payload = fetch_json(instrument.official_snapshot_url)
    if isinstance(payload, list):
        if not payload:
            raise ValueError(f"Empty official response for {instrument.symbol}")
        raw = payload[0]
    else:
        raw = payload

    if instrument.symbol == "SENSEX":
        return normalize_bse_sensex_snapshot(raw, instrument)

    raise NotImplementedError(f"No normalizer configured for {instrument.symbol}")


def default_output_path(symbol: str) -> Path:
    instrument = get_instrument(symbol)
    raw_dir = RAW_DIR_BY_ASSET_TYPE[instrument.asset_type]
    return raw_dir / f"{instrument.symbol.lower()}_snapshot.csv"


def save_official_snapshot(symbol: str, output_path: Path | None = None) -> pd.DataFrame:
    output_path = output_path or default_output_path(symbol)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = fetch_official_snapshot(symbol)
    snapshot.to_csv(output_path, index=False)
    return snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch an official market-data snapshot.")
    parser.add_argument("--symbol", default="SENSEX")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = save_official_snapshot(args.symbol, args.output)
    print(df.to_string(index=False))
    print(f"Saved snapshot for {args.symbol.upper()}")
