# Databricks notebook source
# MAGIC %md
# MAGIC # Regression guard — distributed under-count (BL-033, folds in BL-034)
# MAGIC
# MAGIC The shipped per-group cross-series reduction silently **under-counted events on
# MAGIC distributed Databricks compute** (BL-032 / `findings_distributed_reduction_undercount.md`):
# MAGIC a high-cardinality `groupBy(...).applyInPandas` dropped output across real executors. It is
# MAGIC **deterministic** and **never reproduces on single-machine local Spark**, so the engine's
# MAGIC local-only test suite structurally cannot see it. This notebook is the guard that runs on
# MAGIC real serverless compute: deterministic gen (seed 42) → fixed correct counts → assert.
# MAGIC
# MAGIC It checks **both** grouped-map families:
# MAGIC - **v1 — cross-series reduction** (the path that had the bug): assert the four pedestrian /
# MAGIC   VRU event counts equal their pinned Layer-2 goldens. A regression that reintroduces the
# MAGIC   per-group `applyInPandas` reduction drops the counts below golden → this fails.
# MAGIC - **v0 — channel grouped-map** (`_grouped_map_udf` → `groupBy(container_id).applyInPandas`,
# MAGIC   BL-034): solve a channel-only event and assert its distributed count equals a drop-immune
# MAGIC   Spark-native gaps-and-islands reference computed on the same data. v0 was verified clear at
# MAGIC   N=10000; this keeps it guarded. The reference is computed live, so no magic number to drift.
# MAGIC
# MAGIC **Config is fixed and goldens are pinned to it** (BL-033 recommended: `500×60×2×15`, per_frame,
# MAGIC seed 42). Counts are gen-param- and seed-specific; a run at any other config fails the config
# MAGIC guard below rather than a confusing golden miss. Manual-trigger; wire into a CI gate later.

# COMMAND ----------

dbutils.widgets.text("catalog", "adas_engine_validate_catalog")
dbutils.widgets.text("schema_prefix", "demo_regression")
dbutils.widgets.text("adapter", "nuscenes")

CATALOG = dbutils.widgets.get("catalog")
PREFIX = dbutils.widgets.get("schema_prefix")
ADAPTER = dbutils.widgets.get("adapter")
SILVER = f"{CATALOG}.{PREFIX}_silver"
GOLD = f"{CATALOG}.{PREFIX}_gold"
THRESH = 30.0

# Goldens for the fixed BL-033 config (n_containers=500, duration_s=60, frame_hz=2,
# entities_per_frame=15, per_frame, seed 42). v1 = Layer-2 correct counts (the per-group
# reduction under-counts these); per_object=6316 is the value characterized in the findings.
EXPECTED_CONTAINERS = 500
V1_GOLDENS = {
    "pedestrian_high_speed_per_object": 6316,
    "pedestrian_high_speed_combined": 2960,
    "pedestrian_high_speed_proximity": 2960,
    "vru_while_car_closing": 1721,
}

# COMMAND ----------

from pyspark.sql import SparkSession, Window
import pyspark.sql.functions as F
from databricks.sdk import WorkspaceClient

from impulse_reporting.core.page import Page
from impulse_reporting.core.report import Report
from impulse_reporting.events.basic_event import BasicEvent

spark = SparkSession.builder.getOrCreate()
failures = []

# Config guard — goldens are pinned to N=500; refuse to "pass" against the wrong data.
n_containers = spark.table(f"{SILVER}.channels").select("container_id").distinct().count()
if n_containers != EXPECTED_CONTAINERS:
    raise ValueError(
        f"Config mismatch: {SILVER}.channels has {n_containers} containers, goldens are pinned to "
        f"{EXPECTED_CONTAINERS} (BL-033 config 500×60×2×15, seed 42). Re-derive goldens or fix the gen config."
    )

# COMMAND ----------

# MAGIC %md ## v1 — cross-series reduction goldens (the path that had the bug)
# COMMAND ----------

fact = spark.table(f"{GOLD}.{ADAPTER}_demo_event_instance_fact")
dim = spark.table(f"{GOLD}.{ADAPTER}_demo_event_dimension")
counts = {
    r["event_name"]: r["n"]
    for r in fact.join(dim, "event_id").groupBy("event_name").agg(F.count("*").alias("n")).collect()
}
print("v1 cross-series event counts:")
for name, golden in V1_GOLDENS.items():
    got = counts.get(name, 0)
    ok = got == golden
    print(f"  {'OK ' if ok else 'FAIL'}  {name}: got {got:,}  expected {golden:,}")
    if not ok:
        failures.append(f"v1 {name}: got {got}, expected {golden}")

# COMMAND ----------

# MAGIC %md ## v0 — channel grouped-map path (BL-034): distributed count == drop-immune reference
# MAGIC
# MAGIC A bare `vehicle_speed > 30` event (no series leaf) routes through `_grouped_map_udf` →
# MAGIC `groupBy(container_id).applyInPandas`. We force its distributed execution (`.count()` on the
# MAGIC solve output) and compare to a Spark-native gaps-and-islands merge over the same channels —
# MAGIC pure window functions, no high-cardinality grouped-map, so it cannot suffer the drop.

# COMMAND ----------

config = {
    "source": {
        "container_metrics_table": f"{SILVER}.container_metrics",
        "container_tags_table": f"{SILVER}.container_tags",
        "channel_metrics_table": f"{SILVER}.channel_metrics",
        "channel_tags_table": f"{SILVER}.channel_tags",
        "channels_uri": f"{SILVER}.channels",
    },
    "unity_sink": {"catalog": CATALOG, "schema": f"{PREFIX}_gold", "table_prefix": "regression_v0"},
    "query_engine": {"solver": "DeltaSolver", "data_type": "RAW"},
    "measurement_dimensions": ["container_id"],
}
report = Report(name="regression_v0", spark=spark, workspace_client=WorkspaceClient(), config=config)
db = report.get_db()
vehicle_speed = db.query.channel(channel_name="Vehicle_Speed_kph")
report.add_event(
    BasicEvent(name="vehicle_speed_over_30", expr=vehicle_speed > THRESH,
               desc="Channel-only: vehicle speed > 30 kph (v0 grouped-map path)")
)
report.add_page(Page(page_number=1))
report.determine_report()
# Force the distributed grouped-map solve. A dropped container group lowers this count.
C = report.event_dfs["BASIC_EVENT"]["changed"].count()

over = spark.table(f"{SILVER}.channels").where(F.col("value") > THRESH)
w = Window.partitionBy("container_id").orderBy("tstart")
R = (
    over.withColumn("prev_tend", F.lag("tend").over(w))
    .withColumn("is_new", ((F.col("prev_tend").isNull()) | (F.col("prev_tend") != F.col("tstart"))).cast("int"))
    .agg(F.sum("is_new")).collect()[0][0]
)
ok = C == R
print(f"v0 channel event:  {'OK ' if ok else 'FAIL'}  C (grouped-map) = {C:,}  R (Spark-native) = {R:,}")
if not ok:
    failures.append(f"v0 vehicle_speed_over_30: grouped-map C={C} != Spark-native R={R} (drop = {R - C})")

# COMMAND ----------

# MAGIC %md ## Verdict
# COMMAND ----------

if failures:
    raise AssertionError(
        "Regression guard FAILED — distributed under-count detected:\n  " + "\n  ".join(failures)
    )
msg = f"PASS — v1 goldens {list(V1_GOLDENS.values())} and v0 C==R=={R} at N={EXPECTED_CONTAINERS}"
print(msg)
dbutils.notebook.exit(msg)
