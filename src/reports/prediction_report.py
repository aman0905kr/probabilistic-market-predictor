from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data.load_csv import PROJECT_ROOT
from src.models.probabilistic_predictor import ProbabilisticPrediction


REPORTS_DIR = PROJECT_ROOT / "reports"


def save_prediction_report(
    prediction: ProbabilisticPrediction,
    distribution: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    symbol = prediction.symbol

    csv_path = reports_dir / f"{symbol}_prediction.csv"
    plot_path = reports_dir / f"{symbol}_distribution.png"

    pd.DataFrame([asdict(prediction)]).to_csv(csv_path, index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(distribution["predicted_close"], distribution["density"])
    plt.axvline(prediction.last_close, linestyle="--", label="Last close")
    plt.axvline(prediction.expected_close, linestyle="-", label="Expected close")
    plt.axvspan(
        prediction.conformal_lower_close,
        prediction.conformal_upper_close,
        alpha=0.15,
        label="Empirical 80% interval",
    )
    plt.title(f"{symbol} next-day close probability distribution")
    plt.xlabel("Predicted close")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    return csv_path, plot_path


def format_prediction(prediction: ProbabilisticPrediction) -> str:
    return "\n".join(
        [
            f"Symbol: {prediction.symbol}",
            f"Prediction date based on latest row: {prediction.date.date()}",
            f"Last close: {prediction.last_close:.2f}",
            f"Expected tomorrow close: {prediction.expected_close:.2f}",
            f"Expected tomorrow return: {prediction.expected_return * 100:.2f}%",
            f"Median tomorrow return: {prediction.median_return * 100:.2f}%",
            f"Model 10-90% close interval: {prediction.lower_close:.2f} to {prediction.upper_close:.2f}",
            (
                "Empirical 80% close interval: "
                f"{prediction.conformal_lower_close:.2f} to {prediction.conformal_upper_close:.2f}"
            ),
            f"Probability of closing higher tomorrow: {prediction.probability_up * 100:.1f}%",
            f"Backtest MAE on next-day returns: {prediction.test_mae * 100:.2f}%",
            f"Backtest RMSE on next-day returns: {prediction.test_rmse * 100:.2f}%",
            f"Directional accuracy: {prediction.directional_accuracy * 100:.1f}%",
            f"80% interval test coverage: {prediction.interval_coverage_80 * 100:.1f}%",
            f"Naive no-change MAE: {prediction.naive_mae * 100:.2f}%",
            f"Skill vs naive MAE: {prediction.skill_vs_naive_mae * 100:.1f}%",
        ]
    )
