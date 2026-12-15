from datetime import datetime

import pandas as pd
import pytest

from src.data.providers import angel_one
from src.data.providers.angel_one import AngelOneCredentials, AngelOneSession


def test_normalize_interval_accepts_short_interval():
    assert angel_one.normalize_interval("5m") == "FIVE_MINUTE"


def test_normalize_interval_rejects_unknown_interval():
    with pytest.raises(ValueError, match="Unsupported interval"):
        angel_one.normalize_interval("2m")


def test_fetch_historical_candles_normalizes_api_rows(monkeypatch):
    def fake_post_json(url, payload, headers):
        assert payload["exchange"] == "NSE"
        assert payload["symboltoken"] == "1333"
        assert payload["interval"] == "ONE_MINUTE"
        return {
            "status": True,
            "data": [
                ["2026-05-22T09:16:00+05:30", 10, 12, 9, 11, 100],
                ["2026-05-22T09:15:00+05:30", "9", "11", "8", "10", "90"],
            ],
        }

    monkeypatch.setattr(angel_one, "post_json", fake_post_json)

    credentials = AngelOneCredentials(
        api_key="api-key",
        client_code="client",
        password="password",
        totp="123456",
    )
    session = AngelOneSession(jwt_token="jwt", refresh_token="refresh", feed_token="feed")

    result = angel_one.fetch_historical_candles(
        exchange="NSE",
        symbol_token="1333",
        from_datetime=datetime(2026, 5, 22, 9, 15),
        to_datetime=datetime(2026, 5, 22, 9, 16),
        interval="1m",
        credentials=credentials,
        session=session,
    )

    assert list(result.columns) == ["Datetime", "Open", "High", "Low", "Close", "Volume"]
    assert result["Close"].tolist() == [10, 11]
    assert pd.api.types.is_datetime64_any_dtype(result["Datetime"])


def test_save_intraday_candles_writes_stock_csv(tmp_path, monkeypatch):
    monkeypatch.setitem(angel_one.RAW_INTRADAY_DIRS, "stock", tmp_path)
    monkeypatch.setattr(
        angel_one,
        "fetch_historical_candles",
        lambda **kwargs: pd.DataFrame(
            {
                "Datetime": [pd.Timestamp("2026-05-22 09:15")],
                "Open": [100],
                "High": [101],
                "Low": [99],
                "Close": [100.5],
                "Volume": [1000],
            }
        ),
    )

    output = angel_one.save_intraday_candles(
        symbol="HDFCBANK",
        asset_type="stock",
        exchange="NSE",
        symbol_token="1333",
        days=1,
        interval="1m",
        to_datetime=datetime(2026, 5, 22, 15, 30),
    )

    assert output == tmp_path / "HDFCBANK_1m.csv"
    saved = pd.read_csv(output)
    assert saved.loc[0, "Close"] == 100.5
