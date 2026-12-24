"""Spark session: the cluster's own on Databricks, a local one with Delta everywhere else."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

from pyspark.sql import SparkSession

MAVEN = "https://repo1.maven.org/maven2"
# Spark marks every jar it adds as executable, which on Windows calls winutils.exe. Jars already on
# the class path escape that, and the first one replaces the file system that needs winutils too.
WINDOWS_JARS = {
    "com/globalmentor/hadoop-bare-naked-local-fs/0.1.0/hadoop-bare-naked-local-fs-0.1.0.jar": (
        "e0cc30fb0531eb0b59468dc0abf5b257533d2365b5e9f45e795edd707aa78c62"
    ),
    "io/delta/delta-spark_2.12/3.3.3/delta-spark_2.12-3.3.3.jar": (
        "4912bf902a1c453aba3bd838ff212dedd357155212f9bb37a6b47d97f2827ebc"
    ),
    "io/delta/delta-storage/3.3.3/delta-storage-3.3.3.jar": (
        "45ad193053fd30cebe6d9ab1889873cde39b223a0f210e00ebee8b6642476901"
    ),
    "org/antlr/antlr4-runtime/4.9.3/antlr4-runtime-4.9.3.jar": (
        "131a6594969bc4f321d652ea2a33bc0e378ca312685ef87791b2c60b29d01ea5"
    ),
}


def get_spark(app_name: str = "hotelforecast") -> SparkSession:
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        return SparkSession.builder.getOrCreate()

    builder = (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("SPARK_MASTER", "local[2]"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "1g"))
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"
        )
        # local volumes are small: 200 shuffle partitions would mostly be empty
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "8"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
    )
    if os.name == "nt":
        file_system = "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem"
        return (
            builder.config("spark.driver.extraClassPath", os.pathsep.join(_windows_jars()))
            .config("spark.hadoop.fs.file.impl", file_system)
            .config("spark.delta.logStore.file.impl", "io.delta.storage.LocalLogStore")
            .getOrCreate()
        )

    from delta import configure_spark_with_delta_pip

    return configure_spark_with_delta_pip(builder).getOrCreate()


def _windows_jars() -> list[str]:
    folder = Path.home() / ".cache" / "hotelforecast"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for location, checksum in WINDOWS_JARS.items():
        jar = folder / location.rsplit("/", 1)[1]
        if not jar.exists():
            with urllib.request.urlopen(f"{MAVEN}/{location}", timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError(f"unexpected checksum for {jar.name}")
            jar.write_bytes(content)
        paths.append(str(jar))
    return paths
