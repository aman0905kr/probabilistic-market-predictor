import pandas as pd

from src.experiment_tracking import dvc_metrics_payload, flatten_metrics


def test_flatten_metrics_prefixes_each_group():
    metrics = pd.DataFrame(
        [
            {"group": "ALL", "rows": 10, "mae": 0.1, "start": "2024-01-01", "end": "2024-02-01"},
            {"group": "AAPL", "rows": 4, "mae": 0.2, "start": "2024-01-01", "end": "2024-02-01"},
        ]
    )

    result = flatten_metrics(metrics)

    assert result["all_rows"] == 10
    assert result["all_mae"] == 0.1
    assert result["aapl_rows"] == 4
    assert result["aapl_mae"] == 0.2
    assert "all_start" not in result


def test_dvc_metrics_payload_contains_params_metrics_and_artifacts():
    metrics = pd.DataFrame([{"group": "ALL", "rows": 10, "mae": 0.1}])

    payload = dvc_metrics_payload(metrics, {"interval": "5m"}, {})

    assert payload["params"]["interval"] == "5m"
    assert payload["metrics"]["all_mae"] == 0.1
    assert "created_at" in payload
