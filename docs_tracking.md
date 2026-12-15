# Experiment Tracking

This project is set up to keep multiple experiment trackers available while the
final workflow is still being decided.

## Backends

- DVC-style metrics: always available through `reports/dvc_metrics.json`.
- MLflow: local experiment UI and artifact tracking under `mlruns/`.
- TensorBoard: scalar and artifact notes under `tracking/tensorboard/`.
- Weights & Biases: offline by default unless `WANDB_MODE` is changed.

## Install Tracking Tools

```bash
.venv/bin/python -m pip install -r requirements-tracking.txt
```

## Train With All Trackers Enabled

```bash
.venv/bin/python -m src.models.train_intraday_baseline --interval 5m
```

The script keeps running even if optional tracking packages are not installed.
Missing backends are skipped and printed in the terminal.

## Open Local UIs

MLflow:

```bash
.venv/bin/mlflow ui --backend-store-uri mlruns --host 127.0.0.1 --port 5000
```

TensorBoard:

```bash
.venv/bin/tensorboard --logdir tracking/tensorboard --host 127.0.0.1 --port 6006
```

W&B offline sync, if you later choose to use the hosted UI:

```bash
.venv/bin/wandb sync wandb/
```

DVC reproduction:

```bash
.venv/bin/dvc repro
.venv/bin/dvc metrics show
```
