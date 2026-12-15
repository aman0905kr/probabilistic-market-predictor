from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.load_csv import PROJECT_ROOT, RAW_INTRADAY_STOCK_DIR, load_intraday_csv
from src.experiment_tracking import ExperimentTracker


REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "intraday_model_metrics.csv"
PREDICTIONS_PATH = REPORTS_DIR / "intraday_model_predictions.csv"

FEATURE_COLUMNS = [
    "return_1",
    "return_2",
    "return_3",
    "return_6",
    "return_12",
    "range_percent",
    "close_position",
    "volume_change",
    "volume_zscore_20",
    "rolling_volatility_20",
    "distance_from_vwap_20",
    "minute_of_day",
]


def available_symbols(interval: str = "5m") -> list[str]:
    suffix = f"_{interval}.csv"
    return sorted(path.name.replace(suffix, "") for path in RAW_INTRADAY_STOCK_DIR.glob(f"*{suffix}"))


def build_intraday_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.sort_values("date").copy()
    data["date_only"] = data["date"].dt.date
    data["minute_of_day"] = data["date"].dt.hour * 60 + data["date"].dt.minute
    data["return_1"] = data["close"].pct_change(1)

    for lag in [2, 3, 6, 12]:
        data[f"return_{lag}"] = data["close"].pct_change(lag)

    data["range_percent"] = (data["high"] - data["low"]) / data["close"]
    daily_range = (data["high"] - data["low"]).replace(0, np.nan)
    data["close_position"] = (data["close"] - data["low"]) / daily_range

    data["volume_change"] = data["volume"].pct_change()
    volume_mean = data["volume"].rolling(20).mean()
    volume_std = data["volume"].rolling(20).std()
    data["volume_zscore_20"] = (data["volume"] - volume_mean) / volume_std.replace(0, np.nan)
    data["rolling_volatility_20"] = data["return_1"].rolling(20).std()

    vwap_proxy = (data["high"] + data["low"] + data["close"]) / 3
    rolling_vwap = vwap_proxy.rolling(20).mean()
    data["distance_from_vwap_20"] = (data["close"] - rolling_vwap) / rolling_vwap

    data["target_next_return"] = data["close"].shift(-1) / data["close"] - 1
    data.loc[data["date_only"] != data["date_only"].shift(-1), "target_next_return"] = np.nan
    return data


def load_training_frame(interval: str = "5m") -> pd.DataFrame:
    frames = []
    for symbol in available_symbols(interval):
        raw = load_intraday_csv(symbol, "stock", interval)
        frames.append(build_intraday_ml_features(raw))

    if not frames:
        raise FileNotFoundError(f"No *_{interval}.csv files found in {RAW_INTRADAY_STOCK_DIR}")
    return pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"])


def make_model() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(random_state=42, max_depth=3)),
        ]
    )


def summarize_metrics(frame: pd.DataFrame, group: str) -> dict:
    y_true = frame["target_next_return"]
    y_pred = frame["prediction"]
    naive = np.zeros(len(frame))
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    naive_mae = mean_absolute_error(y_true, naive)
    naive_rmse = mean_squared_error(y_true, naive) ** 0.5
    return {
        "group": group,
        "rows": len(frame),
        "start": frame["date"].min(),
        "end": frame["date"].max(),
        "mae": mae,
        "rmse": rmse,
        "naive_mae": naive_mae,
        "naive_rmse": naive_rmse,
        "skill_vs_naive_mae": 1 - mae / naive_mae if naive_mae else 0,
        "skill_vs_naive_rmse": 1 - rmse / naive_rmse if naive_rmse else 0,
        "directional_accuracy": float(np.mean(np.sign(y_pred) == np.sign(y_true))),
    }


def train_and_evaluate(interval: str = "5m") -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_training_frame(interval)
    data = data.dropna(subset=["target_next_return"]).copy()
    data = data.dropna(how="all", subset=FEATURE_COLUMNS)

    cutoff = data["date"].max() - pd.DateOffset(months=6)
    train = data[data["date"] < cutoff].copy()
    test = data[data["date"] >= cutoff].copy()

    if train.empty or test.empty:
        raise ValueError("Need enough history to keep older data for train and latest six months for test.")

    model = make_model()
    model.fit(train[FEATURE_COLUMNS], train["target_next_return"])
    test["prediction"] = model.predict(test[FEATURE_COLUMNS])

    metrics = [summarize_metrics(test, "ALL")]
    for symbol, group in test.groupby("symbol"):
        metrics.append(summarize_metrics(group, symbol))

    metrics_df = pd.DataFrame(metrics)
    predictions = test[
        ["date", "symbol", "close", "target_next_return", "prediction", *FEATURE_COLUMNS]
    ].copy()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_PATH, index=False)
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    return metrics_df, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the intraday baseline model.")
    parser.add_argument("--interval", default="5m", help="Intraday candle interval, for example 1m or 5m.")
    parser.add_argument(
        "--tracking-backends",
        default="dvc,mlflow,tensorboard,wandb",
        help="Comma-separated optional trackers: dvc, mlflow, tensorboard, wandb.",
    )
    parser.add_argument("--experiment-name", default="p2-intraday-baseline")
    return parser.parse_args()


def tracking_params(interval: str) -> dict:
    return {
        "model_family": "GradientBoostingRegressor",
        "interval": interval,
        "feature_columns": ",".join(FEATURE_COLUMNS),
        "test_window": "latest_6_months",
        "target": "next_intraday_candle_return",
    }


if __name__ == "__main__":
    args = parse_args()
    backends = [backend.strip() for backend in args.tracking_backends.split(",")]
    run_name = f"intraday-baseline-{args.interval}"

    with ExperimentTracker(
        experiment_name=args.experiment_name,
        run_name=run_name,
        backends=backends,
        params=tracking_params(args.interval),
    ) as tracker:
        metrics, _ = train_and_evaluate(args.interval)
        dvc_metrics_path = tracker.log_results(
            metrics,
            {
                "metrics_csv": METRICS_PATH,
                "predictions_csv": PREDICTIONS_PATH,
            },
        )

    print(metrics.to_string(index=False))
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")
    print(f"Saved DVC-compatible metrics: {dvc_metrics_path}")
