# Upstox Tier 2 Setup

Use this only for market data. Do not connect order placement or trading APIs.

## What You Need

- Upstox account/developer access
- Upstox access token
- Instrument key for the index or stock

Do not paste the token into code. Set it as an environment variable:

```bash
export UPSTOX_ACCESS_TOKEN="your_access_token_here"
```

For local development, you can also put it in `.env`:

```text
UPSTOX_ACCESS_TOKEN=your_access_token_here
```

The `.env` file is ignored by git through `.gitignore`. Keep it only on your machine.

## Search Instrument Key

Search for Sensex:

```bash
.venv/bin/python -m src.data.providers.upstox search --query SENSEX --segment BSE_INDEX
```

Search for a stock:

```bash
.venv/bin/python -m src.data.providers.upstox search --query HDFCBANK --segment NSE_EQ
```

## Fetch Last 15 Calendar Days Of 1-Minute Candles

For an index:

```bash
.venv/bin/python -m src.data.providers.upstox fetch \
  --symbol SENSEX \
  --asset-type index \
  --instrument-key "BSE_INDEX|SENSEX" \
  --days 15 \
  --interval 1
```

For a stock:

```bash
.venv/bin/python -m src.data.providers.upstox fetch \
  --symbol HDFCBANK \
  --asset-type stock \
  --instrument-key "NSE_EQ|INE040A01034" \
  --days 15 \
  --interval 1
```

The output paths are:

```text
data/raw/intraday/indices/SENSEX_1m.csv
data/raw/intraday/stocks/HDFCBANK_1m.csv
```

## Notes

- The `days` value is calendar days, not trading sessions.
- Upstox historical candle availability and access rules can change.
- Use the search command to verify instrument keys instead of guessing.
