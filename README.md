# Probabilistic Market Predictor

This project predicts a probabilistic next-day outcome for an instrument using local CSV data.
The first official-source example is `SENSEX`, treated as an index. Later, stocks can
be added with the same data shape.

It estimates:

- Expected next-day close
- Expected next-day return
- Probability the stock closes higher tomorrow
- Model quantile interval, such as 10th to 90th percentile
- Empirical/conformal-style prediction interval from held-out residuals
- Probability distribution plot based on historical forecast errors

This is for learning and research only. It does not place trades, connect to brokers,
use API keys, or execute real-money logic.

## Important Reality Check

The model cannot know the exact close of tomorrow with certainty. The right output is:

```text
Expected close: 1520.40
Empirical 80% interval: 1496.10 to 1546.80
Probability of up day: 57.2%
```

That is a probabilistic forecast, not a guarantee.

## Data Layout

Put one CSV per stock here:

```text
data/raw/stocks/HDFCBANK.csv
data/raw/stocks/RELIANCE.csv
```

Put one CSV per index here:

```text
data/raw/indices/SENSEX.csv
```

For Tier 2 intraday work, put candle files here:

```text
data/raw/intraday/indices/SENSEX_1m.csv
data/raw/intraday/stocks/HDFCBANK_1m.csv
```

Expected intraday columns:

```text
Datetime, Open, High, Low, Close, Volume
```

`Datetime` should include both date and time, for example:

```text
2026-05-22 09:15:00
```

Expected columns:

```text
Date, Open, High, Low, Close, Volume
```

Optional:

```text
Delivery_Percentage
```

## Official Sensex Snapshot

Sensex is an index, not a stock. For a current official BSE snapshot, run:

```bash
.venv/bin/python -m src.data.fetch_official_snapshot --symbol SENSEX
```

This uses BSE's official real-time Sensex endpoint and saves:

```text
data/raw/indices/sensex_snapshot.csv
```

The snapshot includes timestamp, open, high, low, current close/index level,
previous close, change, and percent change.

The source configuration lives in:

```text
src/data/instruments.py
```

That is where we will add future official sources for other indices or stocks.

## Visualization

Run the local dashboard:

```bash
.venv/bin/python -m src.app.dashboard
```

Then open:

```text
http://127.0.0.1:8765
```

The dashboard shows:

- Available local data files
- Official Sensex snapshot
- Latest engineered features when historical OHLCV exists
- Latest Tier 2 intraday candle summary when minute-candle CSVs exist
- Clear warnings when more data is needed

## Tier 2 Direction

Tier 2 means intraday candle data, usually 1-minute or 5-minute OHLCV. This project
now supports local intraday CSVs without connecting to a broker or scraping.

For serious modeling, use a licensed source for intraday candles. Sensex itself is
an index, so order book data does not directly apply to it. For stocks, market depth
and tick data are separate higher-tier datasets.

## Upstox Connector

An optional Upstox market-data connector is included for Tier 2 candles.
It only fetches candles and saves CSVs locally. It does not place orders.

Secrets are local-only:

```text
.env
```

The real `.env` file is ignored by git. Use `.env.example` as the template.

See:

```text
docs_upstox.md
```

## Angel One Connector

An optional Angel One SmartAPI connector is included for Indian market candles.
It only fetches historical candle data and saves CSVs locally.

See:

```text
docs_angel_one.md
```

## Alpaca Connector

An optional Alpaca market-data connector is included for US Tier 2 stock candles.
It only fetches historical bars and saves CSVs locally.

See:

```text
docs_alpaca.md
```

Visualize local OHLCV history for an index:

```bash
.venv/bin/python -m src.reports.visualize_history --symbol SENSEX --asset-type index
```

Visualize local OHLCV history for a stock:

```bash
.venv/bin/python -m src.reports.visualize_history --symbol HDFCBANK --asset-type stock
```

This saves charts under:

```text
reports/
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You can also run commands directly through the venv:

```bash
.venv/bin/python -m src.interactive.learn_predict
```

## Interactive Learning Mode

Run:

```bash
.venv/bin/python -m src.interactive.learn_predict
```

The script will:

1. Ask which stock symbol to predict.
2. Load the local CSV.
3. Build features.
4. Train probabilistic models.
5. Show expected tomorrow close and confidence interval.
6. Save a report and distribution plot.

Run directly for one symbol:

```bash
.venv/bin/python -m src.interactive.learn_predict --symbol HDFCBANK
```

## Outputs

```text
reports/HDFCBANK_prediction.csv
reports/HDFCBANK_distribution.png
```

## Experiment Tracking

The project has a broad tracking layer so model changes can be compared across
multiple tools before choosing a final workflow:

- DVC-compatible metrics in `reports/dvc_metrics.json`
- MLflow local runs under `mlruns/`
- TensorBoard logs under `tracking/tensorboard/`
- Weights & Biases offline runs under `wandb/`

Train the intraday baseline with tracking:

```bash
.venv/bin/python -m src.models.train_intraday_baseline --interval 5m
```

See `docs_tracking.md` for UI commands and workflow notes.

## Model Approach

The first version uses:

- Gradient Boosting regression for expected return
- Quantile Gradient Boosting models for lower, median, and upper estimates
- Time-based train/test split to avoid future leakage
- Historical held-out residuals to estimate probability of an up day
- Empirical/conformal-style intervals from forecast errors
- Naive no-change benchmark, because a model must beat a simple baseline to matter

No deep learning is used.

## Finance And Math Principles

This project follows these rules:

- Predict returns first, then convert to price. Prices are non-stationary; returns are usually more suitable for short-horizon modeling.
- Use only information known at end of day `t` to predict day `t+1`.
- Split by time, not randomly, to avoid leakage.
- Compare against a naive forecast where tomorrow's return is `0`.
- Report uncertainty, not just a point estimate.
- Treat probability as empirical model uncertainty, not a guarantee.
- Judge the model by out-of-sample MAE, RMSE, directional accuracy, interval coverage, and skill versus naive baseline.

## Guardrails

- No live trading.
- No broker integration.
- No order placement.
- No options or futures logic.
- No secrets or API keys.
- Local CSV input only.
