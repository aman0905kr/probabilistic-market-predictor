from __future__ import annotations

import argparse
import binascii
import json
import os
import socket
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from uuid import getnode

import pandas as pd

from src.data.load_csv import PROJECT_ROOT


ANGEL_BASE_URL = "https://apiconnect.angelone.in"
SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)
ENV_PATH = PROJECT_ROOT / ".env"
RAW_INTRADAY_DIRS = {
    "index": PROJECT_ROOT / "data" / "raw" / "intraday" / "indices",
    "stock": PROJECT_ROOT / "data" / "raw" / "intraday" / "stocks",
}
INTERVALS = {
    "1m": "ONE_MINUTE",
    "3m": "THREE_MINUTE",
    "5m": "FIVE_MINUTE",
    "10m": "TEN_MINUTE",
    "15m": "FIFTEEN_MINUTE",
    "30m": "THIRTY_MINUTE",
    "1h": "ONE_HOUR",
    "1d": "ONE_DAY",
}


@dataclass(frozen=True)
class AngelOneCredentials:
    api_key: str
    client_code: str
    password: str
    totp_secret: str | None = None
    totp: str | None = None


@dataclass(frozen=True)
class AngelOneSession:
    jwt_token: str
    refresh_token: str
    feed_token: str


def load_dotenv(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_credentials() -> AngelOneCredentials:
    load_dotenv()
    credentials = AngelOneCredentials(
        api_key=os.environ.get("ANGEL_ONE_API_KEY", "").strip(),
        client_code=os.environ.get("ANGEL_ONE_CLIENT_CODE", "").strip(),
        password=os.environ.get("ANGEL_ONE_PASSWORD", "").strip(),
        totp_secret=os.environ.get("ANGEL_ONE_TOTP_SECRET", "").strip() or None,
        totp=os.environ.get("ANGEL_ONE_TOTP", "").strip() or None,
    )
    missing = [
        name
        for name, value in [
            ("ANGEL_ONE_API_KEY", credentials.api_key),
            ("ANGEL_ONE_CLIENT_CODE", credentials.client_code),
            ("ANGEL_ONE_PASSWORD", credentials.password),
        ]
        if not value
    ]
    if missing:
        raise EnvironmentError(f"Missing Angel One credentials: {', '.join(missing)}")
    if not credentials.totp and not credentials.totp_secret:
        raise EnvironmentError("Set ANGEL_ONE_TOTP_SECRET or a current ANGEL_ONE_TOTP value.")
    return credentials


def current_totp(credentials: AngelOneCredentials) -> str:
    if credentials.totp:
        return credentials.totp
    try:
        import pyotp
    except ImportError as exc:
        raise ImportError(
            "pyotp is required when using ANGEL_ONE_TOTP_SECRET. "
            "Install requirements.txt or set ANGEL_ONE_TOTP to the current code."
        ) from exc
    try:
        return pyotp.TOTP(credentials.totp_secret).now()
    except binascii.Error as exc:
        raise ValueError(
            "ANGEL_ONE_TOTP_SECRET is not a valid base32 authenticator secret. "
            "Use the TOTP setup secret from your authenticator app, or set "
            "ANGEL_ONE_TOTP to the current 6-digit code."
        ) from exc


def local_ip() -> str:
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def mac_address() -> str:
    raw = f"{getnode():012x}"
    return ":".join(raw[i : i + 2] for i in range(0, 12, 2))


def angel_headers(credentials: AngelOneCredentials, session: AngelOneSession | None = None) -> dict:
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "X-PrivateKey": credentials.api_key,
        "X-UserType": "USER",
        "X-SourceID": "WEB",
        "X-ClientLocalIP": os.environ.get("ANGEL_ONE_CLIENT_LOCAL_IP", local_ip()),
        "X-ClientPublicIP": os.environ.get("ANGEL_ONE_CLIENT_PUBLIC_IP", local_ip()),
        "X-MACAddress": os.environ.get("ANGEL_ONE_MAC_ADDRESS", mac_address()),
    }
    if session:
        headers["Authorization"] = f"Bearer {session.jwt_token}"
        headers["x-api-key"] = credentials.api_key
        headers["x-client-code"] = credentials.client_code
        headers["x-feed-token"] = session.feed_token
    return headers


def post_json(url: str, payload: dict, headers: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def login(credentials: AngelOneCredentials | None = None) -> AngelOneSession:
    credentials = credentials or get_credentials()
    payload = {
        "clientcode": credentials.client_code,
        "password": credentials.password,
        "totp": current_totp(credentials),
    }
    response = post_json(
        f"{ANGEL_BASE_URL}/rest/auth/angelbroking/user/v1/loginByPassword",
        payload,
        angel_headers(credentials),
    )
    if not response.get("status"):
        raise RuntimeError(f"Angel One login failed: {response.get('message') or response}")
    data = response.get("data") or {}
    return AngelOneSession(
        jwt_token=data["jwtToken"],
        refresh_token=data["refreshToken"],
        feed_token=data["feedToken"],
    )


def fetch_scrip_master() -> pd.DataFrame:
    request = urllib.request.Request(
        SCRIP_MASTER_URL,
        headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return pd.DataFrame(payload)


def search_instruments(query: str, exchange: str | None = None) -> pd.DataFrame:
    instruments = fetch_scrip_master()
    if instruments.empty:
        return instruments

    query_lower = query.lower()
    mask = (
        instruments.get("symbol", pd.Series("", index=instruments.index))
        .astype(str)
        .str.lower()
        .str.contains(query_lower, regex=False)
    ) | (
        instruments.get("name", pd.Series("", index=instruments.index))
        .astype(str)
        .str.lower()
        .str.contains(query_lower, regex=False)
    )
    if exchange:
        mask &= instruments.get("exch_seg", pd.Series("", index=instruments.index)).eq(exchange)
    return instruments[mask].copy()


def normalize_interval(interval: str) -> str:
    normalized = interval.lower().strip()
    if normalized not in INTERVALS:
        raise ValueError(f"Unsupported interval '{interval}'. Choose one of: {', '.join(INTERVALS)}")
    return INTERVALS[normalized]


def fetch_historical_candles(
    exchange: str,
    symbol_token: str,
    from_datetime: datetime,
    to_datetime: datetime,
    interval: str = "1m",
    credentials: AngelOneCredentials | None = None,
    session: AngelOneSession | None = None,
) -> pd.DataFrame:
    credentials = credentials or get_credentials()
    session = session or login(credentials)
    payload = {
        "exchange": exchange,
        "symboltoken": symbol_token,
        "interval": normalize_interval(interval),
        "fromdate": from_datetime.strftime("%Y-%m-%d %H:%M"),
        "todate": to_datetime.strftime("%Y-%m-%d %H:%M"),
    }
    response = post_json(
        f"{ANGEL_BASE_URL}/rest/secure/angelbroking/historical/v1/getCandleData",
        payload,
        angel_headers(credentials, session),
    )
    if not response.get("status"):
        raise RuntimeError(f"Angel One candle fetch failed: {response.get('message') or response}")
    candles = response.get("data") or []
    if not candles:
        raise ValueError(f"No candles returned for {exchange}:{symbol_token}")

    df = pd.DataFrame(candles, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=["Datetime"]).sort_values("Datetime").reset_index(drop=True)


def save_intraday_candles(
    symbol: str,
    asset_type: str,
    exchange: str,
    symbol_token: str,
    days: int = 15,
    interval: str = "1m",
    to_datetime: datetime | None = None,
) -> Path:
    to_datetime = to_datetime or datetime.now()
    from_datetime = to_datetime - timedelta(days=days)
    candles = fetch_historical_candles(
        exchange=exchange,
        symbol_token=symbol_token,
        from_datetime=from_datetime,
        to_datetime=to_datetime,
        interval=interval,
    )

    output_dir = RAW_INTRADAY_DIRS[asset_type]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{symbol.upper()}_{interval.lower()}.csv"
    candles.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Indian market data from Angel One SmartAPI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search", help="Search Angel One scrip master.")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--exchange", help="Optional exchange segment, for example NSE or BSE.")

    subparsers.add_parser("login-check", help="Validate Angel One credentials and TOTP.")

    fetch_parser = subparsers.add_parser("fetch", help="Fetch and save intraday candles.")
    fetch_parser.add_argument("--symbol", required=True)
    fetch_parser.add_argument("--asset-type", choices=["index", "stock"], required=True)
    fetch_parser.add_argument("--exchange", required=True, help="NSE, BSE, NFO, BFO, or MCX.")
    fetch_parser.add_argument("--symbol-token", required=True)
    fetch_parser.add_argument("--days", type=int, default=15)
    fetch_parser.add_argument("--interval", default="1m", choices=sorted(INTERVALS))

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "search":
        results = search_instruments(args.query, args.exchange)
        columns = [
            column
            for column in ["exch_seg", "symbol", "name", "token", "instrumenttype", "expiry"]
            if column in results.columns
        ]
        print(results[columns].head(25).to_string(index=False))
    elif args.command == "login-check":
        session = login()
        print(
            "Angel One login OK. "
            f"jwt={bool(session.jwt_token)} refresh={bool(session.refresh_token)} feed={bool(session.feed_token)}"
        )
    elif args.command == "fetch":
        saved = save_intraday_candles(
            symbol=args.symbol,
            asset_type=args.asset_type,
            exchange=args.exchange,
            symbol_token=args.symbol_token,
            days=args.days,
            interval=args.interval,
        )
        print(f"Saved Angel One candles: {saved}")
