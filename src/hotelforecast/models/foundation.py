"""Zero-shot challenger: a pretrained time series foundation model, never trained on these hotels.

It only sees past rooms sold. It knows nothing of the rooms already on the books, the holidays or
the events, which is exactly what makes the comparison informative.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hotelforecast import metrics
from hotelforecast.backtest import fold_origins
from hotelforecast.features import ALIGNED_YEAR, MAX_HORIZON
from hotelforecast.simulate import World

MODEL_ID = "amazon/chronos-bolt-small"
CONTEXT = 730  # days: two full years, so that the model can see the yearly season twice


def load_pipeline(model_id: str = MODEL_ID) -> Any:
    import torch
    from chronos import BaseChronosPipeline

    return BaseChronosPipeline.from_pretrained(
        model_id, device_map="cpu", torch_dtype=torch.float32
    )


def forecast(pipeline: Any, history: np.ndarray, capacity: np.ndarray) -> np.ndarray:
    """p10, p50 and p90 for each hotel over the next 90 days, shape (hotels, 90, 3)."""
    import torch

    context = torch.tensor(history[:, -CONTEXT:], dtype=torch.float32)
    with torch.inference_mode():
        quantiles, _ = pipeline.predict_quantiles(
            context, prediction_length=MAX_HORIZON, quantile_levels=[0.1, 0.5, 0.9]
        )
    return np.clip(np.sort(quantiles.numpy(), axis=2), 0, capacity[:, None, None])


def run(world: World, pipeline: Any, folds: int = 6) -> pd.DataFrame:
    """Same origins, hotels and horizons as the main backtest."""
    capacity = world.hotels["capacity"].to_numpy(dtype=float)
    n_hotels, n_days = world.rooms_sold.shape
    frames = []
    for fold, origin in enumerate(fold_origins(n_days, folds), start=1):
        predicted = forecast(pipeline, world.rooms_sold[:, : origin + 1], capacity)
        stays = np.arange(origin + 1, origin + 1 + MAX_HORIZON)
        frames.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "hotel_id": np.repeat(world.hotels["hotel_id"].to_numpy(), MAX_HORIZON),
                    "horizon": np.tile(np.arange(1, MAX_HORIZON + 1), n_hotels),
                    "actual_rooms": world.rooms_sold[:, stays].ravel().astype(float),
                    "naive_y1": world.rooms_sold[:, stays - ALIGNED_YEAR].ravel().astype(float),
                    "p10_rooms": predicted[:, :, 0].ravel(),
                    "chronos": predicted[:, :, 1].ravel(),
                    "p90_rooms": predicted[:, :, 2].ravel(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def accuracy(results: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Same windows as the main report: horizon H covers the days H-6 to H."""
    records = []
    for horizon in horizons:
        window = results[results["horizon"].between(max(1, horizon - 6), horizon)]
        for column, label in (("naive_y1", "Naïve Y-1"), ("chronos", "Chronos-Bolt (zero-shot)")):
            records.append(
                {
                    "horizon": horizon,
                    "model": label,
                    "wape": metrics.wape(window["actual_rooms"], window[column]),
                    "bias": metrics.bias(window["actual_rooms"], window[column]),
                }
            )
    return pd.DataFrame(records)
