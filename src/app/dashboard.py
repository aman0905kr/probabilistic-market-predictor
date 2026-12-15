from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from src.data.load_csv import (
    PROJECT_ROOT,
    RAW_INDEX_DIR,
    RAW_INTRADAY_INDEX_DIR,
    RAW_INTRADAY_STOCK_DIR,
    RAW_STOCK_DIR,
    load_intraday_csv,
)
from src.features.intraday_features import latest_intraday_summary


REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_METRICS_PATH = REPORTS_DIR / "intraday_model_metrics.csv"
MODEL_PREDICTIONS_PATH = REPORTS_DIR / "intraday_model_predictions.csv"
RAW_INDICES_DIR = PROJECT_ROOT / "data" / "raw" / "indices"
SNAPSHOT_PATH = RAW_INDICES_DIR / "sensex_snapshot.csv"


def format_number(value: object, decimals: int = 2) -> str:
    if pd.isna(value):
        return "-"
    if isinstance(value, (int, float)):
        return f"{value:,.{decimals}f}"
    return html.escape(str(value))


def list_csv_symbols(directory: Path, suffix_to_strip: str = "") -> list[str]:
    if not directory.exists():
        return []
    symbols = []
    for path in sorted(directory.glob("*.csv")):
        if path.name.endswith("_snapshot.csv"):
            continue
        symbol = path.stem
        if suffix_to_strip and symbol.endswith(suffix_to_strip):
            symbol = symbol[: -len(suffix_to_strip)]
        symbols.append(symbol.upper())
    return symbols


def list_intraday_symbols(directory: Path) -> list[str]:
    if not directory.exists():
        return []
    symbols = []
    for path in sorted(directory.glob("*.csv")):
        name = path.stem
        if "_" in name:
            symbol = name.rsplit("_", 1)[0]
        else:
            symbol = name
        symbols.append(symbol.upper())
    return sorted(set(symbols))


def list_intraday_intervals(symbol: str, asset_type: str) -> list[str]:
    directory = RAW_INTRADAY_INDEX_DIR if asset_type == "index" else RAW_INTRADAY_STOCK_DIR
    if not directory.exists():
        return []

    prefix = f"{symbol.upper()}_"
    intervals = []
    for path in sorted(directory.glob(f"{prefix}*.csv")):
        intervals.append(path.stem.replace(prefix, ""))
    return intervals


def dataframe_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return '<p class="muted">No rows available.</p>'

    display = df.head(max_rows).copy()
    headers = "".join(f"<th>{html.escape(str(column))}</th>" for column in display.columns)
    rows = []
    for _, row in display.iterrows():
        cells = "".join(f"<td>{format_number(value)}</td>" for value in row)
        rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def load_snapshot() -> pd.DataFrame:
    if not SNAPSHOT_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(SNAPSHOT_PATH)


def load_model_metrics() -> pd.DataFrame:
    if not MODEL_METRICS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(MODEL_METRICS_PATH)


def load_model_predictions() -> pd.DataFrame:
    if not MODEL_PREDICTIONS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(MODEL_PREDICTIONS_PATH, parse_dates=["date"])


def intraday_summary(symbol: str, asset_type: str, interval: str = "5m") -> tuple[pd.DataFrame, str | None]:
    try:
        intraday = load_or_resample_intraday(symbol, asset_type, interval)
        summary = latest_intraday_summary(intraday)
    except Exception as exc:
        return pd.DataFrame(), str(exc)
    return summary, None


def interval_to_minutes(interval: str) -> int:
    normalized = interval.lower().strip()
    if normalized.endswith("m"):
        return int(normalized[:-1])
    raise ValueError(f"Unsupported interval: {interval}")


def resample_intraday(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    minutes = interval_to_minutes(interval)
    data = df.sort_values("date").set_index("date")
    grouped = data.resample(f"{minutes}min").agg(
        {
            "symbol": "last",
            "asset_type": "last",
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    grouped = grouped.dropna(subset=["open", "high", "low", "close"]).reset_index()
    grouped.insert(2, "interval", interval)
    return grouped


def load_or_resample_intraday(symbol: str, asset_type: str, interval: str) -> pd.DataFrame:
    try:
        return load_intraday_csv(symbol, asset_type, interval)
    except FileNotFoundError:
        pass

    requested_minutes = interval_to_minutes(interval)
    for source_interval in ["1m", "5m"]:
        source_minutes = interval_to_minutes(source_interval)
        if requested_minutes % source_minutes != 0:
            continue
        try:
            source = load_intraday_csv(symbol, asset_type, source_interval)
        except FileNotFoundError:
            continue
        return resample_intraday(source, interval)

    return load_intraday_csv(symbol, asset_type, interval)


def intraday_chart_payload(symbol: str, asset_type: str, interval: str) -> tuple[list[dict], str | None]:
    try:
        intraday = load_or_resample_intraday(symbol, asset_type, interval)
    except Exception as exc:
        return [], str(exc)

    data = intraday.sort_values("date").copy()
    payload = []
    for _, row in data.iterrows():
        payload.append(
            {
                "time": row["date"].strftime("%Y-%m-%d %H:%M"),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
        )
    return payload, None


def raw_intraday_sample(symbol: str, asset_type: str, interval: str, rows: int = 12) -> tuple[pd.DataFrame, str | None]:
    try:
        intraday = load_or_resample_intraday(symbol, asset_type, interval)
    except Exception as exc:
        return pd.DataFrame(), str(exc)

    columns = ["date", "symbol", "asset_type", "interval", "open", "high", "low", "close", "volume"]
    available = [column for column in columns if column in intraday.columns]
    return intraday.sort_values("date").tail(rows)[available], None


def training_feature_sample(symbol: str, asset_type: str, interval: str, rows: int = 12) -> tuple[pd.DataFrame, str | None]:
    if asset_type != "stock":
        return pd.DataFrame(), "Training feature preview is currently implemented for stocks."
    try:
        from src.models.train_intraday_baseline import build_intraday_ml_features

        intraday = load_or_resample_intraday(symbol, asset_type, interval)
        features = build_intraday_ml_features(intraday)
    except Exception as exc:
        return pd.DataFrame(), str(exc)

    columns = [
        "date",
        "symbol",
        "close",
        "return_1",
        "return_2",
        "return_6",
        "range_percent",
        "volume_zscore_20",
        "rolling_volatility_20",
        "distance_from_vwap_20",
        "minute_of_day",
        "target_next_return",
    ]
    available = [column for column in columns if column in features.columns]
    return features.sort_values("date").dropna(subset=["target_next_return"]).tail(rows)[available], None


def prediction_distribution(symbol: str) -> tuple[dict, str | None]:
    predictions = load_model_predictions()
    if predictions.empty:
        return {}, "No model predictions found. Run .venv/bin/python -m src.models.train_intraday_baseline first."

    symbol_predictions = predictions[predictions["symbol"] == symbol.upper()].copy()
    if symbol_predictions.empty:
        return {}, f"No model predictions found for {symbol.upper()}."

    symbol_predictions = symbol_predictions.sort_values("date")
    residuals = symbol_predictions["target_next_return"] - symbol_predictions["prediction"]
    latest = symbol_predictions.iloc[-1]
    latest_prediction = float(latest["prediction"])
    simulated = latest_prediction + residuals.dropna()

    if simulated.empty:
        return {}, f"No residuals available for {symbol.upper()}."

    quantiles = simulated.quantile([0.10, 0.50, 0.90])
    probability_up = float((simulated > 0).mean())
    payload = {
        "symbol": symbol.upper(),
        "prediction_time": latest["date"].strftime("%Y-%m-%d %H:%M"),
        "latest_close": float(latest["close"]),
        "expected_return": latest_prediction,
        "expected_close": float(latest["close"]) * (1 + latest_prediction),
        "p10": float(quantiles.loc[0.10]),
        "p50": float(quantiles.loc[0.50]),
        "p90": float(quantiles.loc[0.90]),
        "probability_up": probability_up,
        "returns": [float(value) for value in simulated.clip(-0.02, 0.02).tolist()],
    }
    return payload, None


def render_dashboard(query: dict[str, list[str]]) -> str:
    index_symbols = list_csv_symbols(RAW_INDEX_DIR)
    stock_symbols = list_csv_symbols(RAW_STOCK_DIR)
    intraday_index_symbols = list_intraday_symbols(RAW_INTRADAY_INDEX_DIR)
    intraday_stock_symbols = list_intraday_symbols(RAW_INTRADAY_STOCK_DIR)
    default_symbol = intraday_stock_symbols[0] if intraday_stock_symbols else "AAPL"

    selected_symbol = query.get("symbol", [default_symbol])[0].upper()
    selected_asset_type = query.get("asset_type", ["stock"])[0]
    selected_interval = query.get("interval", ["5m"])[0]

    snapshot = load_snapshot()
    model_metrics = load_model_metrics()
    latest_intraday, intraday_error = intraday_summary(
        selected_symbol,
        selected_asset_type,
        selected_interval,
    )
    raw_sample, raw_sample_error = raw_intraday_sample(
        selected_symbol,
        selected_asset_type,
        selected_interval,
    )
    feature_sample, feature_sample_error = training_feature_sample(
        selected_symbol,
        selected_asset_type,
        selected_interval,
    )
    distribution_payload, distribution_error = prediction_distribution(selected_symbol)
    chart_data, chart_error = intraday_chart_payload(
        selected_symbol,
        selected_asset_type,
        selected_interval,
    )

    selected_options = [
        *[(symbol, "index") for symbol in intraday_index_symbols],
        *[(symbol, "stock") for symbol in intraday_stock_symbols],
        *[(symbol, "stock") for symbol in stock_symbols],
        *[(symbol, "index") for symbol in index_symbols if symbol != "SENSEX"],
    ]
    seen = set()
    unique_options = []
    for option in selected_options:
        if option not in seen:
            seen.add(option)
            unique_options.append(option)

    options_html = "".join(
        (
            f'<option value="{symbol}|{asset_type}" '
            f'{"selected" if (symbol == selected_symbol and asset_type == selected_asset_type) else ""}>'
            f"{symbol} ({asset_type})</option>"
        )
        for symbol, asset_type in unique_options
    )

    available_intervals = list_intraday_intervals(selected_symbol, selected_asset_type)
    available_intervals = sorted(
        set([*available_intervals, "5m", "10m", "15m", "30m"]),
        key=interval_to_minutes,
    )
    if selected_interval not in available_intervals:
        available_intervals = [selected_interval, *available_intervals]
    interval_options_html = "".join(
        f'<option value="{interval}" {"selected" if interval == selected_interval else ""}>{interval}</option>'
        for interval in available_intervals
    )

    snapshot_panel = dataframe_table(snapshot) if not snapshot.empty else (
        '<p class="muted">No Sensex snapshot found. Run '
        '<code>.venv/bin/python -m src.data.fetch_official_snapshot --symbol SENSEX</code>.</p>'
    )
    metrics_panel = dataframe_table(model_metrics) if not model_metrics.empty else (
        '<p class="muted">No model metrics yet. Run '
        '<code>.venv/bin/python -m src.models.train_intraday_baseline</code>.</p>'
    )

    files_table = pd.DataFrame(
        [
            {"area": "index_history", "count": len(index_symbols), "symbols": ", ".join(index_symbols) or "-"},
            {"area": "stock_history", "count": len(stock_symbols), "symbols": ", ".join(stock_symbols) or "-"},
            {
                "area": "intraday_index_candles",
                "count": len(intraday_index_symbols),
                "symbols": ", ".join(intraday_index_symbols) or "-",
            },
            {
                "area": "intraday_stock_candles",
                "count": len(intraday_stock_symbols),
                "symbols": ", ".join(intraday_stock_symbols) or "-",
            },
            {"area": "snapshot", "count": int(SNAPSHOT_PATH.exists()), "symbols": "SENSEX" if SNAPSHOT_PATH.exists() else "-"},
        ]
    )

    if intraday_error:
        intraday_panel = (
            '<div class="empty-state">'
            "<h3>Tier 2 intraday candles needed</h3>"
            f"<p>{html.escape(intraday_error)}</p>"
            "<p>Add a candle file like <code>data/raw/intraday/indices/SENSEX_5m.csv</code> "
            "or <code>data/raw/intraday/stocks/AAPL_5m.csv</code>.</p>"
            "</div>"
        )
    else:
        intraday_panel = dataframe_table(latest_intraday)

    raw_sample_panel = (
        '<div class="empty-state"><h3>Raw candles unavailable</h3>'
        f"<p>{html.escape(raw_sample_error or 'No raw sample available.')}</p></div>"
        if raw_sample_error
        else dataframe_table(raw_sample)
    )
    feature_sample_panel = (
        '<div class="empty-state"><h3>Feature sample unavailable</h3>'
        f"<p>{html.escape(feature_sample_error or 'No feature sample available.')}</p></div>"
        if feature_sample_error
        else dataframe_table(feature_sample)
    )

    chart_json = json.dumps(chart_data)
    distribution_json = json.dumps(distribution_payload)
    chart_panel = (
        '<div class="empty-state"><h3>Candlestick data needed</h3>'
        f"<p>{html.escape(chart_error or 'No chart data available.')}</p></div>"
        if chart_error or not chart_data
        else '<canvas id="candlestickChart" width="1200" height="520"></canvas>'
    )
    distribution_panel = (
        '<div class="empty-state"><h3>Prediction distribution unavailable</h3>'
        f"<p>{html.escape(distribution_error or 'No distribution data available.')}</p></div>"
        if distribution_error
        else '<div id="distributionChart" style="width:100%;height:440px;"></div>'
    )
    distribution_stats_panel = ""
    if not distribution_error:
        distribution_stats = pd.DataFrame(
            [
                {
                    "symbol": distribution_payload["symbol"],
                    "prediction_time": distribution_payload["prediction_time"],
                    "latest_close": distribution_payload["latest_close"],
                    "expected_return": distribution_payload["expected_return"],
                    "expected_close": distribution_payload["expected_close"],
                    "p10_return": distribution_payload["p10"],
                    "median_return": distribution_payload["p50"],
                    "p90_return": distribution_payload["p90"],
                    "probability_up": distribution_payload["probability_up"],
                }
            ]
        )
        distribution_stats_panel = dataframe_table(distribution_stats)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Probabilistic Market Predictor</title>
  <style>
    :root {{
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #17202a;
      --muted: #5f6b7a;
      --line: #d9dee7;
      --accent: #0f766e;
      --accent-soft: #e6f4f1;
      --warn: #8a5a00;
      --warn-bg: #fff4d6;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    header {{
      background: #101820;
      color: white;
      padding: 22px 28px;
    }}
    header h1 {{ margin: 0 0 6px; font-size: 24px; }}
    header p {{ margin: 0; color: #cbd5df; }}
    main {{ padding: 22px; max-width: 1280px; margin: 0 auto; }}
    .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 16px; }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      overflow: auto;
    }}
    .span-12 {{ grid-column: span 12; }}
    .span-8 {{ grid-column: span 8; }}
    .span-4 {{ grid-column: span 4; }}
    h2 {{ margin: 0 0 12px; font-size: 18px; }}
    h3 {{ margin: 0 0 8px; font-size: 16px; }}
    .muted {{ color: var(--muted); }}
    .empty-state {{
      border: 1px solid #f1d48b;
      background: var(--warn-bg);
      color: var(--warn);
      border-radius: 8px;
      padding: 14px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid var(--line); padding: 8px 10px; text-align: left; white-space: nowrap; }}
    th {{ background: #f0f3f6; font-weight: 650; }}
    code {{ background: #eef1f5; padding: 2px 5px; border-radius: 4px; }}
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 12px;
    }}
    select, button {{
      height: 36px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 0 10px;
      background: white;
    }}
    button {{
      background: var(--accent);
      color: white;
      border-color: var(--accent);
      cursor: pointer;
    }}
    .pill {{
      display: inline-block;
      padding: 5px 8px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-size: 12px;
      font-weight: 650;
    }}
    canvas {{
      width: 100%;
      height: 620px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: white;
      cursor: crosshair;
      display: block;
    }}
    .chart-shell {{
      position: relative;
      min-height: 620px;
    }}
    .chart-toolbar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }}
    .interval-group {{
      display: inline-flex;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .interval-link {{
      border: 1px solid var(--line);
      background: #fff;
      color: var(--text);
      text-decoration: none;
      border-radius: 6px;
      padding: 7px 10px;
      font-size: 13px;
    }}
    .interval-link.active {{
      border-color: var(--accent);
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 650;
    }}
    .chart-tooltip {{
      position: absolute;
      top: 52px;
      left: 18px;
      background: rgba(16, 24, 32, 0.92);
      color: #fff;
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 12px;
      line-height: 1.45;
      pointer-events: none;
      min-width: 245px;
      display: none;
      z-index: 2;
    }}
    .range-row {{
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 12px;
      align-items: center;
      margin-top: 10px;
    }}
    input[type="range"] {{
      width: 100%;
      accent-color: var(--accent);
    }}
    .range-label {{
      min-width: 210px;
      color: var(--muted);
      font-size: 13px;
      text-align: right;
    }}
    @media (max-width: 900px) {{
      .span-8, .span-4 {{ grid-column: span 12; }}
      main {{ padding: 14px; }}
      table {{ font-size: 12px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Probabilistic Market Predictor</h1>
    <p>Local research dashboard. No broker connection, no live trading, no order execution.</p>
  </header>
  <main>
    <div class="grid">
      <section class="panel span-12">
        <h2>Data Inventory</h2>
        {dataframe_table(files_table)}
      </section>

      <section class="panel span-8">
        <h2>Official Snapshot</h2>
        <span class="pill">SENSEX index</span>
        {snapshot_panel}
      </section>

      <section class="panel span-4">
        <h2>What You Have Now</h2>
        <p>Current training universe is built from Alpaca 5-minute candles:</p>
        <p><code>SPY, AAPL, MSFT, NVDA, QQQ</code></p>
        <p class="muted">Sensex snapshot is stored separately, but it is not shown as a chart instrument until historical candles exist.</p>
      </section>

      <section class="panel span-12">
        <h2>Instrument Controls</h2>
        <form class="toolbar" method="get">
          <label for="instrument">Instrument</label>
          <select id="instrument" name="selection" onchange="const [s,t]=this.value.split('|'); document.getElementById('symbol').value=s; document.getElementById('asset_type').value=t;">
            {options_html}
          </select>
          <input type="hidden" id="symbol" name="symbol" value="{html.escape(selected_symbol)}">
          <input type="hidden" id="asset_type" name="asset_type" value="{html.escape(selected_asset_type)}">
          <label for="interval">Interval</label>
          <select id="interval" name="interval">{interval_options_html}</select>
          <button type="submit">Load Chart</button>
        </form>
      </section>

      <section class="panel span-12">
        <h2>Intraday Model Performance</h2>
        <p class="muted">Older data is used for training. The latest six months are reserved for testing.</p>
        {metrics_panel}
      </section>

      <section class="panel span-12">
        <h2>Probabilistic Next-Candle Prediction</h2>
        <p class="muted">Distribution = latest model prediction plus historical test residuals for the selected symbol.</p>
        {distribution_stats_panel}
        {distribution_panel}
      </section>

      <section class="panel span-12">
        <h2>Tier 2 Intraday Candle View</h2>
        <p class="muted">This panel summarizes the latest available intraday session from selected candles.</p>
        {intraday_panel}
      </section>

      <section class="panel span-12">
        <h2>Raw Candle Sample</h2>
        <p class="muted">These are the latest raw OHLCV candles the model starts from.</p>
        {raw_sample_panel}
      </section>

      <section class="panel span-12">
        <h2>Training Feature Sample</h2>
        <p class="muted">These are derived from raw candles. <code>target_next_return</code> is the next 5-minute return the model tries to predict.</p>
        {feature_sample_panel}
      </section>

      <section class="panel span-12">
        <h2>{html.escape(selected_symbol)} {html.escape(selected_interval)} Candlestick Chart</h2>
        <div class="chart-toolbar">
          <div class="interval-group">
            {"".join(
                f'<a class="interval-link {"active" if interval == selected_interval else ""}" '
                f'href="?symbol={html.escape(selected_symbol)}&asset_type={html.escape(selected_asset_type)}&interval={html.escape(interval)}">{html.escape(interval)}</a>'
                for interval in ["5m", "10m", "15m", "30m"]
            )}
          </div>
          <p class="muted">Drag to move. Scroll to zoom. Hover to inspect candles.</p>
        </div>
        <div class="chart-shell">
          {chart_panel}
          <div id="chartTooltip" class="chart-tooltip"></div>
        </div>
        <div class="range-row">
          <input id="rangeNavigator" type="range" min="0" max="100" value="100" step="1">
          <div id="rangeLabel" class="range-label">Latest candles</div>
        </div>
      </section>
    </div>
  </main>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <script>
    const candleData = {chart_json};
    const distributionData = {distribution_json};
    const canvas = document.getElementById("candlestickChart");
    const tooltip = document.getElementById("chartTooltip");
    const rangeNavigator = document.getElementById("rangeNavigator");
    const rangeLabel = document.getElementById("rangeLabel");
    if (canvas && candleData.length) {{
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      let viewSize = Math.min(candleData.length, 160);
      let viewEnd = candleData.length;
      let hoverIndex = null;
      let dragging = false;
      let dragStartX = 0;
      let dragStartEnd = viewEnd;

      function resizeCanvas() {{
        const rect = canvas.getBoundingClientRect();
        canvas.width = Math.floor(rect.width * dpr);
        canvas.height = Math.floor(620 * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        draw();
      }}

      function getDims() {{
        const rect = canvas.getBoundingClientRect();
        const width = rect.width;
        const height = 620;
        const margin = {{ top: 26, right: 76, bottom: 92, left: 58 }};
        return {{
          width,
          height,
          margin,
          plotW: width - margin.left - margin.right,
          plotH: height - margin.top - margin.bottom,
        }};
      }}

      function visibleData() {{
        const start = Math.max(0, viewEnd - viewSize);
        return candleData.slice(start, viewEnd).map((d, i) => ({{ ...d, absoluteIndex: start + i }}));
      }}

      function updateNavigator() {{
        if (!rangeNavigator || !rangeLabel) return;
        const maxStart = Math.max(0, candleData.length - viewSize);
        const start = Math.max(0, viewEnd - viewSize);
        rangeNavigator.value = maxStart ? Math.round((start / maxStart) * 100) : 100;
        const data = visibleData();
        if (data.length) {{
          rangeLabel.textContent = `${{data[0].time}} -> ${{data[data.length - 1].time}}`;
        }}
      }}

      function draw() {{
        const dims = getDims();
        const {{ width, height, margin, plotW, plotH }} = dims;
        const data = visibleData();
        if (!data.length) return;

        const minP = Math.min(...data.map(d => d.low));
        const maxP = Math.max(...data.map(d => d.high));
        const pad = (maxP - minP) * 0.08 || 1;
        const yMin = minP - pad;
        const yMax = maxP + pad;
        const xStep = plotW / data.length;
        const candleW = Math.max(3, Math.min(14, xStep * 0.64));
        const x = i => margin.left + i * xStep + xStep / 2;
        const y = price => margin.top + (yMax - price) / (yMax - yMin) * plotH;

        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, width, height);

        ctx.strokeStyle = "#e7ebf0";
        ctx.fillStyle = "#5f6b7a";
        ctx.font = "12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        for (let i = 0; i <= 6; i++) {{
          const price = yMin + (yMax - yMin) * i / 6;
          const yy = y(price);
          ctx.beginPath();
          ctx.moveTo(margin.left, yy);
          ctx.lineTo(width - margin.right, yy);
          ctx.stroke();
          ctx.fillText(price.toFixed(2), width - margin.right + 10, yy + 4);
        }}

        data.forEach((d, i) => {{
          const up = d.close >= d.open;
          const color = up ? "#0f766e" : "#b42318";
          const xx = x(i);
          const yHigh = y(d.high);
          const yLow = y(d.low);
          const yOpen = y(d.open);
          const yClose = y(d.close);
          const top = Math.min(yOpen, yClose);
          const bodyH = Math.max(1, Math.abs(yClose - yOpen));

          ctx.strokeStyle = color;
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.moveTo(xx, yHigh);
          ctx.lineTo(xx, yLow);
          ctx.stroke();
          ctx.fillRect(xx - candleW / 2, top, candleW, bodyH);
        }});

        if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < data.length) {{
          const d = data[hoverIndex];
          const xx = x(hoverIndex);
          ctx.strokeStyle = "rgba(23, 32, 42, 0.45)";
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(xx, margin.top);
          ctx.lineTo(xx, margin.top + plotH);
          ctx.stroke();
          ctx.setLineDash([]);
        }}

        ctx.fillStyle = "#17202a";
        ctx.font = "13px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        ctx.fillText(data[0].time, margin.left, height - 48);
        ctx.fillText(data[data.length - 1].time, Math.max(margin.left, width - margin.right - 145), height - 48);
        ctx.fillStyle = "#5f6b7a";
        ctx.fillText(`Showing ${{data.length}} of ${{candleData.length}} candles`, margin.left, height - 24);
        updateNavigator();
      }}

      function updateHover(event) {{
        const dims = getDims();
        const rect = canvas.getBoundingClientRect();
        const xPos = event.clientX - rect.left;
        const data = visibleData();
        const index = Math.floor((xPos - dims.margin.left) / (dims.plotW / data.length));
        if (index < 0 || index >= data.length) {{
          hoverIndex = null;
          tooltip.style.display = "none";
          draw();
          return;
        }}
        hoverIndex = index;
        const d = data[index];
        tooltip.style.display = "block";
        tooltip.innerHTML = `
          <strong>${{d.time}}</strong><br>
          O ${{d.open.toFixed(2)}} &nbsp; H ${{d.high.toFixed(2)}}<br>
          L ${{d.low.toFixed(2)}} &nbsp; C ${{d.close.toFixed(2)}}<br>
          Volume ${{Math.round(d.volume).toLocaleString()}}
        `;
        draw();
      }}

      canvas.addEventListener("mousemove", event => {{
        if (dragging) {{
          const dims = getDims();
          const moved = event.clientX - dragStartX;
          const candlesMoved = Math.round(-moved / (dims.plotW / viewSize));
          viewEnd = Math.max(viewSize, Math.min(candleData.length, dragStartEnd + candlesMoved));
          draw();
          return;
        }}
        updateHover(event);
      }});

      canvas.addEventListener("mouseleave", () => {{
        hoverIndex = null;
        tooltip.style.display = "none";
        dragging = false;
        draw();
      }});

      canvas.addEventListener("mousedown", event => {{
        dragging = true;
        dragStartX = event.clientX;
        dragStartEnd = viewEnd;
      }});
      window.addEventListener("mouseup", () => {{ dragging = false; }});

      canvas.addEventListener("wheel", event => {{
        event.preventDefault();
        const direction = event.deltaY > 0 ? 1 : -1;
        const nextSize = Math.round(viewSize * (direction > 0 ? 1.18 : 0.84));
        viewSize = Math.max(30, Math.min(candleData.length, nextSize));
        viewEnd = Math.max(viewSize, Math.min(candleData.length, viewEnd));
        draw();
      }}, {{ passive: false }});

      if (rangeNavigator) {{
        rangeNavigator.addEventListener("input", event => {{
          const maxStart = Math.max(0, candleData.length - viewSize);
          const start = Math.round((Number(event.target.value) / 100) * maxStart);
          viewEnd = Math.min(candleData.length, start + viewSize);
          draw();
        }});
      }}

      window.addEventListener("resize", resizeCanvas);
      resizeCanvas();
    }}

    const distributionEl = document.getElementById("distributionChart");
    if (distributionEl && distributionData && distributionData.returns) {{
      const returnsPct = distributionData.returns.map(v => v * 100);
      const expectedPct = distributionData.expected_return * 100;
      const p10 = distributionData.p10 * 100;
      const p50 = distributionData.p50 * 100;
      const p90 = distributionData.p90 * 100;

      const trace = {{
        x: returnsPct,
        type: "histogram",
        histnorm: "probability density",
        nbinsx: 80,
        marker: {{ color: "rgba(15, 118, 110, 0.42)", line: {{ color: "#0f766e", width: 1 }} }},
        name: "Simulated next-candle returns"
      }};

      const layout = {{
        margin: {{ l: 54, r: 26, t: 24, b: 48 }},
        paper_bgcolor: "#ffffff",
        plot_bgcolor: "#ffffff",
        xaxis: {{ title: "Next 5-min return (%)", zeroline: true }},
        yaxis: {{ title: "Density" }},
        bargap: 0.02,
        shapes: [
          {{ type: "line", x0: expectedPct, x1: expectedPct, y0: 0, y1: 1, yref: "paper", line: {{ color: "#0f766e", width: 2 }} }},
          {{ type: "line", x0: p10, x1: p10, y0: 0, y1: 1, yref: "paper", line: {{ color: "#64748b", width: 1, dash: "dot" }} }},
          {{ type: "line", x0: p50, x1: p50, y0: 0, y1: 1, yref: "paper", line: {{ color: "#17202a", width: 1, dash: "dash" }} }},
          {{ type: "line", x0: p90, x1: p90, y0: 0, y1: 1, yref: "paper", line: {{ color: "#64748b", width: 1, dash: "dot" }} }},
          {{ type: "rect", x0: p10, x1: p90, y0: 0, y1: 1, yref: "paper", fillcolor: "rgba(15, 118, 110, 0.08)", line: {{ width: 0 }} }}
        ],
        annotations: [
          {{ x: expectedPct, y: 1, yref: "paper", text: "Expected", showarrow: false, yanchor: "bottom" }},
          {{ x: p10, y: 0.92, yref: "paper", text: "P10", showarrow: false }},
          {{ x: p50, y: 0.84, yref: "paper", text: "Median", showarrow: false }},
          {{ x: p90, y: 0.92, yref: "paper", text: "P90", showarrow: false }}
        ]
      }};

      Plotly.newPlot(distributionEl, [trace], layout, {{ responsive: true, displaylogo: false }});
    }}
  </script>
</body>
</html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in ("/", "/dashboard"):
            self.send_error(404)
            return

        body = render_dashboard(parse_qs(parsed.query)).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        print(f"dashboard: {format % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local research dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Dashboard running at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
