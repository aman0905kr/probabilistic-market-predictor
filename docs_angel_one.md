# Angel One SmartAPI Setup

Use this only for market data. Do not connect order placement or trading APIs.

## What You Need

- Angel One trading account
- SmartAPI app/API key
- Client code
- Angel One password
- TOTP secret from your authenticator setup, or a current TOTP code

Do not paste credentials into code. Set them as environment variables:

```bash
export ANGEL_ONE_API_KEY="your_smartapi_key"
export ANGEL_ONE_CLIENT_CODE="your_client_code"
export ANGEL_ONE_PASSWORD="your_password"
export ANGEL_ONE_TOTP_SECRET="your_totp_secret"
```

For local development, you can also put them in `.env`:

```text
ANGEL_ONE_API_KEY=your_smartapi_key
ANGEL_ONE_CLIENT_CODE=your_client_code
ANGEL_ONE_PASSWORD=your_password
ANGEL_ONE_TOTP_SECRET=your_totp_secret
```

If you do not want to store the TOTP secret, set the current 6-digit code before a run:

```bash
export ANGEL_ONE_TOTP="123456"
```

## Validate Login

```bash
.venv/bin/python -m src.data.providers.angel_one login-check
```

Expected output:

```text
Angel One login OK. jwt=True refresh=True feed=True
```

## Search Symbol Token

Angel One candle requests need a numeric `symboltoken`.

Search for HDFC Bank:

```bash
.venv/bin/python -m src.data.providers.angel_one search --query HDFCBANK --exchange NSE
```

Search for Sensex:

```bash
.venv/bin/python -m src.data.providers.angel_one search --query SENSEX --exchange BSE
```

## Fetch Last 15 Calendar Days Of 1-Minute Candles

For a stock:

```bash
.venv/bin/python -m src.data.providers.angel_one fetch \
  --symbol HDFCBANK \
  --asset-type stock \
  --exchange NSE \
  --symbol-token 1333 \
  --days 15 \
  --interval 1m
```

For an index:

```bash
.venv/bin/python -m src.data.providers.angel_one fetch \
  --symbol SENSEX \
  --asset-type index \
  --exchange BSE \
  --symbol-token 99919000 \
  --days 15 \
  --interval 1m
```

Use the `search` command to verify tokens before fetching.

The output paths are:

```text
data/raw/intraday/stocks/HDFCBANK_1m.csv
data/raw/intraday/indices/SENSEX_1m.csv
```

## Notes

- The `days` value is calendar days, not trading sessions.
- Supported intervals are `1m`, `3m`, `5m`, `10m`, `15m`, `30m`, `1h`, and `1d`.
- Angel One sessions and TOTP codes expire. If `login-check` fails, generate a fresh code or verify the TOTP secret.
- Historical API behavior and rate limits can change. Validate fresh candles before using them for modeling.
