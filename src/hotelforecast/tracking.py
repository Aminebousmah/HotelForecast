"""MLflow tracking: one parent run per backtest, one nested run per model."""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
import pandas as pd

from hotelforecast import backtest as bt
from hotelforecast.models.lgbm import PARAMS

EXPERIMENT = "hotelforecast"


def log_backtest(results: pd.DataFrame, reports_dir: Path) -> str:
    """Returns the parent run id. Uses MLFLOW_TRACKING_URI, or a local SQLite file without it."""
    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve().as_posix()}")
    mlflow.set_experiment(EXPERIMENT)
    horizons = [7, 30, 90]
    table = bt.accuracy_by_horizon(results, horizons)
    with mlflow.start_run(run_name="backtest") as parent:
        mlflow.log_params({f"lgbm_{k}": v for k, v in PARAMS.items()})
        mlflow.log_params({"folds": int(results["fold"].nunique()), "rows": len(results)})
        mlflow.log_metric("interval_80_coverage", bt.interval_coverage(results))
        for model, rows in table.groupby("model"):
            with mlflow.start_run(run_name=str(model), nested=True):
                for row in rows.itertuples():
                    mlflow.log_metric(f"wape_h{row.horizon}", row.wape)
                    mlflow.log_metric(f"bias_h{row.horizon}", row.bias)
        for path in sorted(reports_dir.glob("*.csv")):
            mlflow.log_artifact(str(path), artifact_path="reports")
    return str(parent.info.run_id)
