"""Bronze, silver and gold layers.

The simulator already holds the answer in numpy arrays. Spark never reads them: it rebuilds rooms
sold and booking curves from the reservation log alone, and the tests compare both results cell by
cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce

from delta.tables import DeltaTable
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

MAX_LEAD = 120
SNAPSHOT_LEADS = (7, 14, 30, 60, 90)

# A row breaking one of these goes to quarantine with the names of the rules it broke.
RULES: dict[str, str] = {
    "missing_key": "reservation_id is not null and hotel_id is not null",
    "missing_dates": "arrival_date is not null and booking_date is not null",
    "booked_after_arrival": "booking_date <= arrival_date",
    "no_night": "los >= 1",
    "negative_price": "adr >= 0",
    "cancel_out_of_range": (
        "cancel_date is null or cancel_date between booking_date and arrival_date"
    ),
}


@dataclass(frozen=True)
class Layout:
    """Where the tables live: a local folder, or an S3, GCS, ADLS or Unity Catalog volume path."""

    root: str

    def path(self, layer: str, table: str) -> str:
        return f"{self.root.rstrip('/')}/{layer}/{table}"


def ingest_bronze(spark: SparkSession, source: str, layout: Layout, batch_id: str) -> int:
    """Append the raw file as it is. Replaying a batch replaces it instead of duplicating it."""
    raw = (
        spark.read.parquet(source)
        .withColumn("_batch_id", F.lit(batch_id))
        .withColumn("_ingested_at", F.current_timestamp())
    )
    target = layout.path("bronze", "reservations")
    writer = raw.write.format("delta").option("mergeSchema", "true").partitionBy("_batch_id")
    if DeltaTable.isDeltaTable(spark, target):
        writer.mode("overwrite").option("replaceWhere", f"_batch_id = '{batch_id}'").save(target)
    else:
        writer.save(target)
    return spark.read.format("delta").load(target).where(F.col("_batch_id") == batch_id).count()


def _broken_rules() -> Column:
    # coalesce: a null makes the rule unknown, which counts as broken
    checks = [
        F.when(~F.coalesce(F.expr(rule), F.lit(False)), F.lit(name)) for name, rule in RULES.items()
    ]
    return F.filter(F.array(*checks), lambda x: x.isNotNull())


def build_silver(spark: SparkSession, layout: Layout, batch_id: str) -> dict[str, int]:
    """Check, deduplicate and upsert one batch. Running it twice changes nothing."""
    bronze = (
        spark.read.format("delta")
        .load(layout.path("bronze", "reservations"))
        .where(F.col("_batch_id") == batch_id)
        .withColumn("_broken_rules", _broken_rules())
    )
    for name in ("arrival_date", "booking_date", "cancel_date"):
        bronze = bronze.withColumn(name, F.to_date(name))

    rejected = bronze.where(F.size("_broken_rules") > 0)
    (
        rejected.write.format("delta")
        .mode("overwrite")
        .option("partitionOverwriteMode", "dynamic")
        .partitionBy("_batch_id")
        .save(layout.path("silver", "reservations_quarantine"))
    )

    latest = Window.partitionBy("reservation_id").orderBy(F.col("booking_date").desc())
    clean = (
        bronze.where(F.size("_broken_rules") == 0)
        .withColumn("_rank", F.row_number().over(latest))
        .where("_rank = 1")
        .drop("_rank", "_broken_rules", "_ingested_at")
    )
    target = layout.path("silver", "reservations")
    if DeltaTable.isDeltaTable(spark, target):
        (
            DeltaTable.forPath(spark, target)
            .alias("t")
            .merge(clean.alias("s"), "t.reservation_id = s.reservation_id")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
    else:
        clean.write.format("delta").partitionBy("hotel_id").save(target)
    return {
        "silver_rows": spark.read.format("delta").load(target).count(),
        "quarantined": rejected.count(),
    }


def stay_nights(reservations: DataFrame, last_night: str | None = None) -> DataFrame:
    """One row per reservation and night, with the lead times at which it came and went.

    `enter_lead` is how many days before that night the room was booked, `leave_lead` how many days
    before it was released (null when it never was).
    """
    nights = (
        reservations.withColumn(
            "offset", F.explode(F.sequence(F.lit(0), F.col("los").cast("int") - 1))
        )
        .withColumn("stay_date", F.expr("date_add(arrival_date, offset)"))
        .withColumn("enter_lead", F.least(F.datediff("stay_date", "booking_date"), F.lit(MAX_LEAD)))
        .withColumn(
            "leave_lead",
            F.when(
                F.col("will_cancel"),
                F.least(F.datediff("stay_date", "cancel_date"), F.lit(MAX_LEAD)),
            ),
        )
    )
    return nights if last_night is None else nights.where(F.col("stay_date") <= F.lit(last_night))


def daily_hotel(nights: DataFrame) -> DataFrame:
    """Rooms sold, occupied and refused, and revenue, per hotel and night."""
    sold = F.col("accepted") & ~F.col("will_cancel")
    return nights.groupBy("hotel_id", "stay_date").agg(
        F.sum(sold.cast("int")).alias("rooms_sold"),
        F.sum((sold & ~F.col("will_noshow")).cast("int")).alias("rooms_occupied"),
        F.sum((~F.col("accepted")).cast("int")).alias("rooms_denied"),
        F.round(F.sum(F.when(sold, F.col("adr")).otherwise(0.0)), 2).alias("room_revenue"),
    )


def booking_curve(nights: DataFrame) -> DataFrame:
    """Rooms on the books as a step function of the lead time.

    A dense table would hold 121 rows per hotel and night, most of them repeating the previous one.
    Storing only the steps, each valid from `lead_from` down to `lead_to`, says the same thing.
    """
    kept = nights.where("accepted")
    keys = ["hotel_id", "stay_date"]
    arrivals = kept.select(*keys, F.col("enter_lead").alias("lead"), F.lit(1).alias("delta"))
    departures = kept.where("leave_lead is not null").select(
        *keys, F.col("leave_lead").alias("lead"), F.lit(-1).alias("delta")
    )
    moves = arrivals.unionByName(departures)
    steps = moves.groupBy(*keys, "lead").agg(F.sum("delta").alias("delta")).where("delta <> 0")
    by_lead = Window.partitionBy(*keys).orderBy(F.col("lead").desc())
    return steps.select(
        *keys,
        F.col("lead").alias("lead_from"),
        (F.coalesce(F.lead("lead").over(by_lead), F.lit(-1)) + 1).alias("lead_to"),
        F.sum("delta")
        .over(by_lead.rowsBetween(Window.unboundedPreceding, Window.currentRow))
        .cast("int")
        .alias("rooms_on_books"),
    )


def pickup_snapshots(curve: DataFrame, daily: DataFrame) -> DataFrame:
    """Rooms on the books at the usual lead times, next to what was finally sold."""

    def at(lead: int) -> Column:
        inside = F.lit(lead).between(F.col("lead_to"), F.col("lead_from"))
        return F.coalesce(F.max(F.when(inside, F.col("rooms_on_books"))), F.lit(0))

    snapshots = curve.groupBy("hotel_id", "stay_date").agg(
        *[at(lead).alias(f"otb_{lead}") for lead in SNAPSHOT_LEADS]
    )
    joined = daily.select("hotel_id", "stay_date", "rooms_sold").join(
        snapshots, ["hotel_id", "stay_date"], "left"
    )
    filled = joined.fillna(0, subset=[f"otb_{lead}" for lead in SNAPSHOT_LEADS])
    return reduce(
        lambda df, lead: df.withColumn(
            f"pickup_{lead}", F.col("rooms_sold") - F.col(f"otb_{lead}")
        ),
        SNAPSHOT_LEADS,
        filled,
    )


def build_gold(
    spark: SparkSession, layout: Layout, last_night: str | None = None
) -> dict[str, int]:
    reservations = spark.read.format("delta").load(layout.path("silver", "reservations"))
    nights = stay_nights(reservations, last_night)
    daily = daily_hotel(nights)
    curve = booking_curve(nights)
    counts = {}
    tables = {
        "daily_hotel": daily,
        "booking_curve": curve,
        "pickup_snapshots": pickup_snapshots(curve, daily),
    }
    for name, frame in tables.items():
        path = layout.path("gold", name)
        (
            frame.write.format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .partitionBy("hotel_id")
            .save(path)
        )
        counts[name] = spark.read.format("delta").load(path).count()
    return counts
