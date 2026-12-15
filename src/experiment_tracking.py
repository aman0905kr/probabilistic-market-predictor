from __future__ import annotations

import json
import os
import importlib
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.load_csv import PROJECT_ROOT


TRACKING_DIR = PROJECT_ROOT / "tracking"
TENSORBOARD_DIR = TRACKING_DIR / "tensorboard"
WANDB_DIR = TRACKING_DIR / "wandb"
DVC_METRICS_PATH = PROJECT_ROOT / "reports" / "dvc_metrics.json"


def _optional_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def flatten_metrics(metrics: pd.DataFrame) -> dict[str, float]:
    if metrics.empty:
        return {}

    flattened = {}
    for _, row in metrics.iterrows():
        group = str(row["group"]).lower()
        for column, value in row.items():
            if column in {"group", "start", "end"}:
                continue
            if isinstance(value, (int, float)) and pd.notna(value):
                flattened[f"{group}_{column}"] = float(value)
    return flattened


def dvc_metrics_payload(
    metrics: pd.DataFrame,
    params: dict[str, Any],
    artifacts: dict[str, Path],
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "params": {key: _jsonable(value) for key, value in params.items()},
        "metrics": flatten_metrics(metrics),
        "artifacts": {key: str(value) for key, value in artifacts.items()},
    }


class ExperimentTracker(AbstractContextManager["ExperimentTracker"]):
    def __init__(
        self,
        experiment_name: str,
        run_name: str,
        backends: list[str],
        params: dict[str, Any],
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.backends = {backend.lower() for backend in backends if backend}
        self.params = params
        self.mlflow = None
        self.wandb_run = None
        self.tb_writer = None

    def __enter__(self) -> "ExperimentTracker":
        TRACKING_DIR.mkdir(parents=True, exist_ok=True)
        if "mlflow" in self.backends:
            self._start_mlflow()
        if "wandb" in self.backends:
            self._start_wandb()
        if "tensorboard" in self.backends:
            self._start_tensorboard()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.tb_writer:
            self.tb_writer.close()
        if self.wandb_run:
            self.wandb_run.finish()
        if self.mlflow:
            self.mlflow.end_run()

    def _start_mlflow(self) -> None:
        mlflow = _optional_import("mlflow")
        if not mlflow:
            print("MLflow is not installed. Skipping MLflow logging.")
            return

        mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").as_uri())
        mlflow.set_experiment(self.experiment_name)
        mlflow.start_run(run_name=self.run_name)
        mlflow.log_params({key: _jsonable(value) for key, value in self.params.items()})
        self.mlflow = mlflow

    def _start_wandb(self) -> None:
        wandb = _optional_import("wandb")
        if not wandb:
            print("Weights & Biases is not installed. Skipping W&B logging.")
            return

        WANDB_DIR.mkdir(parents=True, exist_ok=True)
        mode = os.getenv("WANDB_MODE", "offline")
        os.environ.setdefault("WANDB_DIR", str(WANDB_DIR))
        os.environ.setdefault("WANDB_CACHE_DIR", str(WANDB_DIR / "cache"))
        os.environ.setdefault("WANDB_CONFIG_DIR", str(WANDB_DIR / "config"))
        try:
            self.wandb_run = wandb.init(
                project=self.experiment_name,
                name=self.run_name,
                config={key: _jsonable(value) for key, value in self.params.items()},
                mode=mode,
                dir=str(WANDB_DIR),
            )
        except Exception as exc:
            print(f"Weights & Biases failed to start. Skipping W&B logging: {exc}")

    def _start_tensorboard(self) -> None:
        tensorboard = _optional_import("torch.utils.tensorboard")
        if not tensorboard:
            print("PyTorch TensorBoard support is not installed. Skipping TensorBoard logging.")
            return

        writer_class = tensorboard.SummaryWriter
        log_dir = TENSORBOARD_DIR / self.experiment_name / self.run_name
        self.tb_writer = writer_class(log_dir=str(log_dir))
        for key, value in self.params.items():
            self.tb_writer.add_text(f"params/{key}", str(_jsonable(value)), 0)

    def log_results(
        self,
        metrics: pd.DataFrame,
        artifacts: dict[str, Path],
    ) -> Path:
        flat_metrics = flatten_metrics(metrics)

        if self.mlflow:
            self.mlflow.log_metrics(flat_metrics)
            for name, path in artifacts.items():
                if path.exists():
                    self.mlflow.log_artifact(str(path), artifact_path=name)

        if self.wandb_run:
            self.wandb_run.log(flat_metrics)
            for name, path in artifacts.items():
                if path.exists():
                    self.wandb_run.save(str(path), base_path=str(PROJECT_ROOT))

        if self.tb_writer:
            for key, value in flat_metrics.items():
                self.tb_writer.add_scalar(key, value, 0)
            for name, path in artifacts.items():
                if path.exists():
                    self.tb_writer.add_text(f"artifacts/{name}", str(path), 0)

        return write_dvc_metrics(metrics, self.params, artifacts)


def write_dvc_metrics(
    metrics: pd.DataFrame,
    params: dict[str, Any],
    artifacts: dict[str, Path],
    path: Path = DVC_METRICS_PATH,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dvc_metrics_payload(metrics, params, artifacts)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return path
