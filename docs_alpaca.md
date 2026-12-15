# Alpaca Tier 2 Setup

This connector is for market data only. It does not place orders or connect to
trading execution endpoints.

## What You Need

- Alpaca account
- Alpaca API key ID
- Alpaca API secret key

Put keys in `.env`:

```text
ALPACA_API_KEY_ID=your_key_id_here
ALPACA_API_SECRET_KEY=your_secret_key_here
```

Do not commit `.env`.

## Fetch US Stock 1-Minute Candles

Example using free/basic IEX feed:

```bash
.venv/bin/python -m src.data.providers.alpaca fetch-stock-bars \
  --symbol AAPL \
  --days 15 \
  --timeframe 1Min \
  --feed iex
```

The output is:

```text
data/raw/intraday/stocks/AAPL_1m.csv
```

Then open the local dashboard:

```text
http://127.0.0.1:8766
```

Select `AAPL (stock)` to see the Tier 2 intraday candle summary.

## Fetch US Stock 5-Minute Candles

For the last month of 5-minute candles:

```bash
.venv/bin/python -m src.data.providers.alpaca fetch-stock-bars \
  --symbol AAPL \
  --days 31 \
  --timeframe 5Min \
  --feed iex
```

The output is:

```text
data/raw/intraday/stocks/AAPL_5m.csv
```

For roughly one year of 5-minute candles:

```bash
.venv/bin/python -m src.data.providers.alpaca fetch-stock-bars \
  --symbol SPY \
  --days 365 \
  --timeframe 5Min \
  --feed iex
```

The fetcher follows Alpaca pagination so larger ranges can be saved locally when
your Alpaca data plan permits the requested history.

## Notes

- `iex` is usually the accessible free/basic US equity feed.
- Free/basic data may be delayed and may not represent full consolidated SIP volume.
- For professional-grade US data, compare against SIP or a paid vendor.
- Use this first for learning the Tier 2 pipeline and validation.
