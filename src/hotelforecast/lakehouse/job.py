"""Entry point of the Spark job, run the same way on a laptop and on Databricks."""

from __future__ import annotations

import argparse
import json

from hotelforecast.lakehouse import medallion as m
from hotelforecast.lakehouse.session import get_spark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Reservation log, in Parquet.")
    parser.add_argument("--root", required=True, help="Root folder of the lakehouse.")
    parser.add_argument("--batch-id", default="initial")
    parser.add_argument("--last-night", default=None, help="Ignore the nights after this date.")
    parser.add_argument("--layers", default="bronze,silver,gold")
    args = parser.parse_args()

    spark = get_spark()
    layout = m.Layout(args.root)
    layers = set(args.layers.split(","))
    report: dict[str, int] = {}
    if "bronze" in layers:
        report["bronze_rows"] = m.ingest_bronze(spark, args.source, layout, args.batch_id)
    if "silver" in layers:
        report |= m.build_silver(spark, layout, args.batch_id)
    if "gold" in layers:
        report |= m.build_gold(spark, layout, args.last_night)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
