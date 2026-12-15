import pandas as pd

from src.features.build_features import build_features, calculate_rsi


def test_build_features_creates_next_day_target():
    df = pd.DataFrame(
        {
            "symbol": ["TEST"] * 5,
            "date": pd.date_range("2024-01-01", periods=5),
            "open": [100, 101, 102, 103, 104],
            "high": [102, 103, 104, 105, 106],
            "low": [99, 100, 101, 102, 103],
            "close": [101, 102, 103, 104, 105],
            "volume": [1000, 1100, 1200, 1300, 1400],
        }
    )

    result = build_features(df)

    assert "next_day_return" in result.columns
    assert result.loc[0, "next_day_return"] == (102 / 101) - 1


def test_rsi_handles_steady_uptrend():
    close = pd.Series(range(1, 30), dtype=float)
    rsi = calculate_rsi(close)

    assert rsi.notna().sum() > 0
    assert rsi.dropna().iloc[-1] == 100
