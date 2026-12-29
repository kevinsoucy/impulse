# Databricks notebook source
# MAGIC %md
# MAGIC # BL-034 — does the v0 / channels-1.0 grouped-map path under-count on distributed compute?
# MAGIC
# MAGIC BL-032 found the v1 cross-series reduction silently drops events on distributed
# MAGIC Databricks compute (a high-cardinality `groupBy(...).applyInPandas` effect that never
# MAGIC reproduces on a single machine). The shipped channels-1.0 solve path uses the **same
# MAGIC construct** — `QuerySolver._grouped_map_udf` → `groupBy(container_id).applyInPandas` —
# MAGIC but groups by **container only** (~N groups) rather than v1's ~2.25 M
# MAGIC `(container, signal, entity)` groups. Lower-risk, but untested. This notebook tests it.
# MAGIC
# MAGIC **Method.** Run one pure-channel event (`vehicle_speed > 30`, no series leaf, so it routes
# MAGIC straight through the grouped-map path) on the deterministic load-test channels at R7 scale
# MAGIC (N=10000), and compare two counts computed on the **same** serverless cluster over the
# MAGIC **same** data:
# MAGIC - **C** — the grouped-map solve (the shipped v0 path under test).
# MAGIC - **R** — a Spark-native gaps-and-islands merge (no high-cardinality `applyInPandas`, so it
# MAGIC   cannot suffer the distributed grouped-map drop). This is the "Spark-native equivalent"
# MAGIC   reference the finding endorses.
# MAGIC
# MAGIC `C == R` → v0 clear at this scale. `C < R` → v0 shares the BL-032 defect, drop = `R - C`.
# MAGIC The local single-machine engine golden **G** (run separately) confirms `R` matches the
# MAGIC engine's interval-boundary semantics, so the C-vs-R verdict is engine-faithful.

# COMMAND ----------

from pyspark.sql import SparkSession, Window
import pyspark.sql.functions as F
from databricks.sdk import WorkspaceClient

from impulse_reporting.core.page import Page
from impulse_reporting.core.report import Report
from impulse_reporting.events.basic_event import BasicEvent

spark = SparkSession.builder.getOrCreate()

CATALOG = "adas_engine_validate_catalog"
SILVER = "demo_loadtest_silver"
GOLD = "demo_loadtest_gold"
THRESH = 30.0

# COMMAND ----------

# MAGIC %md ## Sanity — the channels input we are solving over
# COMMAND ----------

channels = spark.table(f"{CATALOG}.{SILVER}.channels")
n_rows = channels.count()
n_containers = channels.select("container_id").distinct().count()
print(f"channels: {n_rows:,} RLE rows across {n_containers:,} containers")
print("value range:")
channels.agg(
    F.min("value").alias("min"), F.max("value").alias("max"), F.mean("value").alias("mean")
).show()
# How many containers ever exceed the threshold at all (a floor on both C and R).
n_containers_over = (
    channels.where(F.col("value") > THRESH).select("container_id").distinct().count()
)
print(f"containers with any frame > {THRESH} kph: {n_containers_over:,}")

# COMMAND ----------

# MAGIC %md ## C — the shipped v0 grouped-map solve (path under test)
# MAGIC
# MAGIC `DeltaSolver` + `data_type=RAW` reads the RLE channels; a bare `vehicle_speed > 30`
# MAGIC event (no series leaf) routes through `_grouped_map_udf` →
# MAGIC `groupBy(container_id).applyInPandas`. We persist and count the materialized fact, the
# MAGIC full shipped pipeline.

# COMMAND ----------

config = {
    "source": {
        "container_metrics_table": f"{CATALOG}.{SILVER}.container_metrics",
        "container_tags_table": f"{CATALOG}.{SILVER}.container_tags",
        "channel_metrics_table": f"{CATALOG}.{SILVER}.channel_metrics",
        "channel_tags_table": f"{CATALOG}.{SILVER}.channel_tags",
        "channels_uri": f"{CATALOG}.{SILVER}.channels",
    },
    "unity_sink": {"catalog": CATALOG, "schema": GOLD, "table_prefix": "bl034_channel"},
    "query_engine": {"solver": "DeltaSolver", "data_type": "RAW"},
    "measurement_dimensions": ["container_id"],
}

report = Report(
    name="bl034_channel",
    spark=spark,
    workspace_client=WorkspaceClient(),
    config=config,
)
db = report.get_db()
vehicle_speed = db.query.channel(channel_name="Vehicle_Speed_kph")
report.add_event(
    BasicEvent(
        name="vehicle_speed_over_30",
        expr=vehicle_speed > THRESH,
        desc="Channel-only: vehicle speed > 30 kph (v0 grouped-map path under test)",
    )
)
report.add_page(Page(page_number=1))
report.determine_report()
report.persist_results()

fact = spark.read.table(f"{CATALOG}.{GOLD}.bl034_channel_event_instance_fact")
C = fact.count()
C_containers = fact.select("container_id").distinct().count()
print(f"C (grouped-map solve) = {C:,} fact rows across {C_containers:,} containers")

# COMMAND ----------

# MAGIC %md ## R — Spark-native gaps-and-islands reference (drop-immune)
# MAGIC
# MAGIC Merge contiguous RLE frames where `value > 30` into windows, per container, with pure
# MAGIC DataFrame window functions — no high-cardinality grouped-map, so the distributed drop
# MAGIC cannot apply. A new window starts at the first qualifying frame of a container or wherever
# MAGIC the previous qualifying frame's `tend` does not abut this frame's `tstart` (a gap).

# COMMAND ----------

over = channels.where(F.col("value") > THRESH)
w = Window.partitionBy("container_id").orderBy("tstart")
islands = over.withColumn("prev_tend", F.lag("tend").over(w)).withColumn(
    "is_new",
    ((F.col("prev_tend").isNull()) | (F.col("prev_tend") != F.col("tstart"))).cast("int"),
)
R = islands.agg(F.sum("is_new")).collect()[0][0]
R_containers = over.select("container_id").distinct().count()
print(f"R (Spark-native merge) = {R:,} windows across {R_containers:,} containers")

# COMMAND ----------

# MAGIC %md ## Verdict
# COMMAND ----------

print("=" * 64)
print(f"  C  (grouped-map, distributed) : {C:,}  over {C_containers:,} containers")
print(f"  R  (Spark-native reference)   : {R:,}  over {R_containers:,} containers")
print(f"  drop = R - C                  : {R - C:,}  ({100.0 * (R - C) / R:.3f}%)" if R else "  R == 0")
print("=" * 64)
if C == R:
    print("VERDICT: C == R — v0 channel path does NOT under-count at N=10000. v0 clear at this scale.")
else:
    print(f"VERDICT: C != R — v0 channel path DIVERGES by {R - C}. Same defect class if C < R.")

# COMMAND ----------

# MAGIC %md ## Per-container window-count shape (context for the golden)
# COMMAND ----------

per_container = (
    fact.groupBy("container_id").count().groupBy("count").count().orderBy("count")
)
print("windows-per-container distribution (grouped-map solve):")
per_container.show(50, truncate=False)
