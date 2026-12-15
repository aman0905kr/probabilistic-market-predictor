from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    asset_type: str
    exchange: str
    source: str
    official_snapshot_url: str | None = None


INSTRUMENTS = {
    "SENSEX": Instrument(
        symbol="SENSEX",
        name="BSE SENSEX",
        asset_type="index",
        exchange="BSE",
        source="BSE official realtime endpoint",
        official_snapshot_url="https://api.bseindia.com/RealTimeBseIndiaAPI/api/GetSensexData/w",
    ),
}


def get_instrument(symbol: str) -> Instrument:
    normalized_symbol = symbol.upper()
    if normalized_symbol not in INSTRUMENTS:
        raise KeyError(
            f"Unknown instrument '{symbol}'. Add it to src/data/instruments.py first."
        )
    return INSTRUMENTS[normalized_symbol]
