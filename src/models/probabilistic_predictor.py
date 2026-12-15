from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import TARGET_COLUMN, available_feature_columns


@dataclass
class ProbabilisticPrediction:
    symbol: str
    date: pd.Timestamp
    last_close: float
    expected_return: float
    expected_close: float
    median_return: float
    lower_return: float
    upper_return: float
    lower_close: float
    upper_close: float
    probability_up: float
    conformal_lower_return: float
    conformal_upper_return: float
    conformal_lower_close: float
    conformal_upper_close: float
    empirical_residual_std: float
    test_mae: float
    test_rmse: float
    test_r2: float
    directional_accuracy: float
    interval_coverage_80: float
    naive_mae: float
    naive_rmse: float
    skill_vs_naive_mae: float
    skill_vs_naive_rmse: float


def make_mean_model() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(random_state=42)),
        ]
    )


def make_quantile_model(alpha: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(loss="quantile", alpha=alpha, random_state=42)),
        ]
    )


def empirical_probability_up(expected_return: float, residuals: np.ndarray) -> float:
    simulated_returns = expected_return + residuals
    return float(np.mean(simulated_returns > 0))


def conformal_bounds(expected_return: float, residuals: np.ndarray, coverage: float = 0.80) -> tuple[float, float]:
    tail = (1 - coverage) / 2
    lower_error = float(np.quantile(residuals, tail))
    upper_error = float(np.quantile(residuals, 1 - tail))
    return expected_return + lower_error, expected_return + upper_error


def train_and_predict(df: pd.DataFrame, symbol: str) -> tuple[ProbabilisticPrediction, pd.DataFrame]:
    feature_columns = available_feature_columns(df)
    if not feature_columns:
        raise ValueError("No usable feature columns found.")

    model_data = df.dropna(subset=[TARGET_COLUMN]).copy()
    model_data = model_data.sort_values("date").reset_index(drop=True)
    model_data = model_data.dropna(how="all", subset=feature_columns)

    if len(model_data) < 80:
        raise ValueError("Need at least 80 usable rows for a first probabilistic model.")

    split_index = int(len(model_data) * 0.8)
    train = model_data.iloc[:split_index]
    test = model_data.iloc[split_index:]

    x_train = train[feature_columns]
    y_train = train[TARGET_COLUMN]
    x_test = test[feature_columns]
    y_test = test[TARGET_COLUMN]

    mean_model = make_mean_model()
    q10_model = make_quantile_model(0.10)
    q50_model = make_quantile_model(0.50)
    q90_model = make_quantile_model(0.90)

    mean_model.fit(x_train, y_train)
    q10_model.fit(x_train, y_train)
    q50_model.fit(x_train, y_train)
    q90_model.fit(x_train, y_train)

    test_prediction = mean_model.predict(x_test)
    residuals = y_test.to_numpy() - test_prediction
    residual_std = float(np.std(residuals, ddof=1))
    test_mae = float(mean_absolute_error(y_test, test_prediction))
    test_rmse = float(mean_squared_error(y_test, test_prediction) ** 0.5)
    test_r2 = float(r2_score(y_test, test_prediction))
    directional_accuracy = float(np.mean(np.sign(test_prediction) == np.sign(y_test.to_numpy())))

    naive_prediction = np.zeros_like(y_test.to_numpy())
    naive_mae = float(mean_absolute_error(y_test, naive_prediction))
    naive_rmse = float(mean_squared_error(y_test, naive_prediction) ** 0.5)
    skill_vs_naive_mae = float(1 - (test_mae / naive_mae)) if naive_mae else 0.0
    skill_vs_naive_rmse = float(1 - (test_rmse / naive_rmse)) if naive_rmse else 0.0

    q10_test = q10_model.predict(x_test)
    q90_test = q90_model.predict(x_test)
    interval_coverage_80 = float(np.mean((y_test >= q10_test) & (y_test <= q90_test)))

    latest = df.sort_values("date").iloc[-1]
    latest_features = pd.DataFrame([latest[feature_columns]], columns=feature_columns)

    expected_return = float(mean_model.predict(latest_features)[0])
    median_return = float(q50_model.predict(latest_features)[0])
    lower_return = float(q10_model.predict(latest_features)[0])
    upper_return = float(q90_model.predict(latest_features)[0])

    lower_return, upper_return = sorted([lower_return, upper_return])
    last_close = float(latest["close"])
    probability_up = empirical_probability_up(expected_return, residuals)
    conformal_lower_return, conformal_upper_return = conformal_bounds(expected_return, residuals)

    prediction = ProbabilisticPrediction(
        symbol=symbol.upper(),
        date=pd.Timestamp(latest["date"]),
        last_close=last_close,
        expected_return=expected_return,
        expected_close=last_close * (1 + expected_return),
        median_return=median_return,
        lower_return=lower_return,
        upper_return=upper_return,
        lower_close=last_close * (1 + lower_return),
        upper_close=last_close * (1 + upper_return),
        probability_up=probability_up,
        conformal_lower_return=conformal_lower_return,
        conformal_upper_return=conformal_upper_return,
        conformal_lower_close=last_close * (1 + conformal_lower_return),
        conformal_upper_close=last_close * (1 + conformal_upper_return),
        empirical_residual_std=residual_std,
        test_mae=test_mae,
        test_rmse=test_rmse,
        test_r2=test_r2,
        directional_accuracy=directional_accuracy,
        interval_coverage_80=interval_coverage_80,
        naive_mae=naive_mae,
        naive_rmse=naive_rmse,
        skill_vs_naive_mae=skill_vs_naive_mae,
        skill_vs_naive_rmse=skill_vs_naive_rmse,
    )

    distribution = make_distribution_frame(prediction, residuals)
    return prediction, distribution


def make_distribution_frame(
    prediction: ProbabilisticPrediction,
    residuals: np.ndarray,
    points: int = 300,
) -> pd.DataFrame:
    simulated_returns = prediction.expected_return + residuals
    lower = float(np.quantile(simulated_returns, 0.01))
    upper = float(np.quantile(simulated_returns, 0.99))
    if lower == upper:
        lower -= 0.01
        upper += 0.01

    returns = np.linspace(lower, upper, points)
    if len(np.unique(simulated_returns)) > 5:
        density = gaussian_kde(simulated_returns)(returns)
    else:
        density = np.repeat(1 / len(returns), len(returns))

    return pd.DataFrame(
        {
            "predicted_return": returns,
            "predicted_close": prediction.last_close * (1 + returns),
            "density": density,
        }
    )
