"""The Spark job must find, from the raw log alone, what the simulator computed in numpy."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")
pytest.importorskip("delta")

from hotelforecast.lakehouse import medallion as m
from hotelforecast.lakehouse.session import get_spark
from hotelforecast.simulate import SimConfig, simulate


@pytest.fixture(scope="module")
def spark():
    session = get_spark("tests")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def small():
    return simulate(SimConfig(n_hotels=2, years=1, seed=7))


@pytest.fixture(scope="module")
def lake(spark, small, tmp_path_factory):
    folder = tmp_path_factory.mktemp("lake")
    source = folder / "reservations.parquet"
    small.reservations.to_parquet(source, index=False, coerce_timestamps="us")
    layout = m.Layout((folder / "tables").as_posix())
    report = {"bronze": m.ingest_bronze(spark, source.as_posix(), layout, "b1")}
    report |= m.build_silver(spark, layout, "b1")
    report |= m.build_gold(spark, layout, str(small.calendar["date"].max().date()))
    return layout, source, report


def read(spark, layout, layer, table) -> pd.DataFrame:
    frame = spark.read.format("delta").load(layout.path(layer, table)).toPandas()
    if "stay_date" in frame:
        frame["stay_date"] = pd.to_datetime(frame["stay_date"])
    return frame


def indices(frame, world):
    hotels = pd.Index(world.hotels["hotel_id"]).get_indexer(frame["hotel_id"])
    days = pd.DatetimeIndex(world.calendar["date"]).get_indexer(frame["stay_date"])
    assert (hotels >= 0).all() and (days >= 0).all()
    return hotels, days


def test_nothing_is_lost_or_rejected(lake, small):
    _, _, report = lake
    assert report["bronze"] == report["silver_rows"] == len(small.reservations)
    assert report["quarantined"] == 0


def test_daily_figures_match_the_simulator(spark, lake, small):
    daily = read(spark, lake[0], "gold", "daily_hotel")
    h, d = indices(daily, small)
    for column in ("rooms_sold", "rooms_occupied", "rooms_denied"):
        rebuilt = np.zeros_like(getattr(small, column))
        rebuilt[h, d] = daily[column]
        np.testing.assert_array_equal(rebuilt, getattr(small, column))
    revenue = np.zeros_like(small.room_revenue)
    revenue[h, d] = daily["room_revenue"]
    np.testing.assert_allclose(revenue, small.room_revenue, atol=0.01)


def test_booking_curve_matches_the_simulator_at_every_lead(spark, lake, small):
    curve = read(spark, lake[0], "gold", "booking_curve")
    h, d = indices(curve, small)
    rebuilt = np.zeros_like(small.otb)
    steps = zip(h, d, curve["lead_from"], curve["lead_to"], curve["rooms_on_books"], strict=True)
    for hotel, day, lead_from, lead_to, rooms in steps:
        rebuilt[hotel, day, lead_to : lead_from + 1] = rooms
    np.testing.assert_array_equal(rebuilt, small.otb)
    # the step representation is what makes the table affordable
    assert len(curve) < small.otb.size / 2


def test_pickup_snapshot(spark, lake, small):
    snapshots = read(spark, lake[0], "gold", "pickup_snapshots")
    h, d = indices(snapshots, small)
    np.testing.assert_array_equal(snapshots["otb_30"], small.otb[h, d, 30])
    np.testing.assert_array_equal(
        snapshots["pickup_30"], small.rooms_sold[h, d] - small.otb[h, d, 30]
    )


def test_replaying_a_batch_changes_nothing(spark, lake, small):
    layout, source, report = lake
    assert m.ingest_bronze(spark, source.as_posix(), layout, "b1") == report["bronze"]
    assert m.build_silver(spark, layout, "b1")["silver_rows"] == report["silver_rows"]


def test_a_bad_batch_is_quarantined_and_a_correction_is_applied(spark, lake, small, tmp_path):
    layout, _, report = lake
    batch = small.reservations.head(3).copy()
    batch.loc[0, "los"] = 0
    batch.loc[1, "adr"] = -5.0
    batch.loc[2, "adr"] = 123.45
    path = tmp_path / "late.parquet"
    batch.to_parquet(path, index=False, coerce_timestamps="us")
    m.ingest_bronze(spark, path.as_posix(), layout, "b2")
    result = m.build_silver(spark, layout, "b2")
    assert result == {"silver_rows": report["silver_rows"], "quarantined": 2}

    rejected = read(spark, layout, "silver", "reservations_quarantine")
    reasons = {r for rules in rejected["_broken_rules"] for r in rules}
    assert reasons == {"no_night", "negative_price"}
    silver = read(spark, layout, "silver", "reservations").set_index("reservation_id")
    assert silver.loc[batch["reservation_id"].iloc[2], "adr"] == 123.45
