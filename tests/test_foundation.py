import numpy as np

from hotelforecast.features import MAX_HORIZON
from hotelforecast.models import foundation


class FakePipeline:
    """Answers out of order and above capacity: the wrapper has to clean that up."""

    def __init__(self):
        self.contexts = []

    def predict_quantiles(self, context, prediction_length, quantile_levels):
        import torch

        self.contexts.append(context.shape)
        base = torch.full((context.shape[0], prediction_length, 1), 1e6)
        return torch.cat([base, base * 0 + 5, base * 0 - 3], dim=2), None


def test_forecasts_are_ordered_capped_and_blind_to_the_future(world):
    import pytest

    pytest.importorskip("torch")
    pipeline = FakePipeline()
    results = foundation.run(world, pipeline, folds=2)
    assert len(results) == 2 * len(world.hotels) * MAX_HORIZON
    assert (results["p10_rooms"] <= results["chronos"]).all()
    assert (results["chronos"] <= results["p90_rooms"]).all()
    capacity = world.hotels.set_index("hotel_id")["capacity"]
    assert (results["p90_rooms"] <= results["hotel_id"].map(capacity)).all()
    assert (results["p10_rooms"] >= 0).all()
    assert pipeline.contexts[0] == (len(world.hotels), foundation.CONTEXT)


def test_accuracy_uses_the_same_windows_as_the_backtest(world):
    import pytest

    pytest.importorskip("torch")
    results = foundation.run(world, FakePipeline(), folds=1)
    table = foundation.accuracy(results, [7, 30])
    window = results[results["horizon"].between(24, 30)]
    expected = np.abs(window["actual_rooms"] - window["naive_y1"]).sum()
    expected /= window["actual_rooms"].sum()
    row = table[(table["horizon"] == 30) & (table["model"] == "Naïve Y-1")]
    assert np.isclose(row["wape"].iloc[0], expected)
