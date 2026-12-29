# Databricks notebook source
# MAGIC %md
# MAGIC # 00 — Synthetic `object_tracks` load-test generator
# MAGIC
# MAGIC Generates a synthetic `object_tracks` table — plus the companion `channels`
# MAGIC (ego speed), `channel_tags`, `channel_metrics`, `container_metrics`, and
# MAGIC `container_tags` tables that `02_detect_events` reads — straight to silver at
# MAGIC **configurable scale**, so the cross-series cogroup can be load-tested without
# MAGIC real nuScenes data.
# MAGIC
# MAGIC **Isolation.** Writes via `lib.demo_setup.connect(dbutils)` under
# MAGIC `schema_prefix=demo_loadtest` → `demo_loadtest_perception_silver.object_tracks`,
# MAGIC `demo_loadtest_silver.channels` / `container_metrics` / …. It never touches the
# MAGIC `demo_mini` or `demo_trainval` deployments. No core/adapter change — `schema_prefix`
# MAGIC is the existing base widget.
# MAGIC
# MAGIC **Realistic tracks, not random rows.** `object_id` is a *stable identity across
# MAGIC frames*: each track enters, persists for a contiguous frame run, then exits, with
# MAGIC `distance_m` / `relative_velocity_ms` / `lane_offset` / `azimuth` varying smoothly
# MAGIC per track via a random walk (cumulative per-step deltas over the per-`(container,
# MAGIC object)` frame order, using window functions). That produces realistic interval
# MAGIC runs and exercises the `.each()` / roster entity-windowing paths; independent
# MAGIC per-row randomness would under-test the engine.
# MAGIC
# MAGIC **Reproducible.** All randomness derives from `hash((container_id, object_id,
# MAGIC frame_idx, salt))`, not `rand()` or `dbldatagen` — so the same widget params
# MAGIC produce byte-identical data regardless of Spark partitioning.
# MAGIC
# MAGIC **Two encodings (widget `encoding`).**
# MAGIC - `per_frame` — one row per object per frame (point-in-time, max stress; matches
# MAGIC   today's `object_tracks` shape). Written to `cfg.t_object_tracks`; this is what
# MAGIC   `02_detect_events` reads.
# MAGIC - `rle` — one row per track segment (`[tstart, tend)`; Q-007 mitigation-1's dense
# MAGIC   encoding). Written to `{cfg.t_object_tracks}_rle`; validated by the in-notebook
# MAGIC   self-check (`02` registers `object_tracks` point-in-time, so the RLE path is
# MAGIC   verified here instead).

# COMMAND ----------

# Initialize Spark as the first notebook command (serverless requirement).
from pyspark.sql import SparkSession
spark = SparkSession.builder.getOrCreate()

import os
import sys

try:
    _nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    _demo_dir = os.path.dirname(_nb_path)
except Exception:
    _demo_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if _demo_dir not in sys.path:
    sys.path.insert(0, _demo_dir)

from pyspark.sql import Window
from pyspark.sql import functions as F
import pyspark.sql.types as T

from lib.demo_setup import connect
from lib.scalar_metrics import derive_channel_metrics_from_channels
from lib.silver_schema import OBJECT_TRACKS
import impulse_query_engine.schema as core_schema

# COMMAND ----------

# MAGIC %md ## Configuration via widgets
# MAGIC
# MAGIC The four base widgets (`adapter`, `dataset_version`, `catalog`, `schema_prefix`)
# MAGIC come from `connect`; `adapter`/`dataset_version` are irrelevant for synthetic data
# MAGIC but keep the table-name layout consistent. The scale widgets map to story S-7's
# MAGIC three axes — **fan-out** (`n_containers`), **per-container density**
# MAGIC (`frame_hz` × `entities_per_frame`), and **skew** (`skew`).

# COMMAND ----------

ctx = connect(dbutils, extra_widgets=[
    ("n_containers",       "3",         "Number of recordings (containers) — fan-out axis"),
    ("duration_s",         "60",        "Recording duration in seconds"),
    ("frame_hz",           "10",        "Frame rate (Hz) — density axis"),
    ("entities_per_frame", "20",        "Mean objects active per frame — density axis"),
    ("track_len_mean_s",   "4",         "Mean track lifetime in seconds"),
    ("skew",               "1.0",       "Duration multiplier for the first ~10% of recordings (>1 = skew)"),
    ("seed",               "42",        "Reproducibility salt — same params + seed → same data"),
    ("encoding",           "per_frame", "object_tracks encoding", ["per_frame", "rle"]),
    ("self_check",         "true",      "Run the in-notebook cross-series self-check", ["true", "false"]),
    ("shuffle_partitions", "0",         "spark.sql.shuffle.partitions override (0 = Spark default)"),
    ("force_regen",        "false",     "Regenerate even if data already matches this config", ["true", "false"]),
])
cfg = ctx["cfg"]

# Optional parallelism override (load-test lever). 0 = leave Spark's default. Set defensively
# — serverless rejects some confs; a rejected one warns rather than failing the run.
_shuffle = int(ctx.get("shuffle_partitions", "0") or "0")
if _shuffle > 0:
    for _k, _v in [("spark.sql.shuffle.partitions", str(_shuffle)),
                   ("spark.sql.adaptive.coalescePartitions.enabled", "false")]:
        try:
            spark.conf.set(_k, _v)
            print(f"✓ set {_k}={_v}")
        except Exception as _e:
            print(f"⚠️  could not set {_k}: {_e}")

N_CONTAINERS = int(ctx["n_containers"])
DURATION_S = float(ctx["duration_s"])
FRAME_HZ = float(ctx["frame_hz"])
ENTITIES_PER_FRAME = float(ctx["entities_per_frame"])
TRACK_LEN_MEAN_S = float(ctx["track_len_mean_s"])
SKEW = float(ctx["skew"])
SEED = int(ctx["seed"])
ENCODING = ctx["encoding"]
SELF_CHECK = ctx["self_check"].lower() == "true"

assert N_CONTAINERS >= 1, "n_containers must be >= 1"
assert FRAME_HZ >= 1.0, "frame_hz must be >= 1"
assert SKEW >= 1.0, "skew must be >= 1.0 (1.0 = uniform)"
assert ENCODING in ("per_frame", "rle")

# Microsecond time axis (aligns to object_tracks.frame_ts and channels.tstart). A fixed
# epoch keeps runs reproducible; each container starts on its own day so timelines never
# overlap across containers.
PERIOD_US = int(round(1_000_000 / FRAME_HZ))
BASE_EPOCH_US = 1_704_067_200_000_000  # 2024-01-01T00:00:00Z in microseconds
CONTAINER_STRIDE_US = 86_400_000_000   # 1 day
TRACK_LEN_MEAN_FRAMES = max(2.0, TRACK_LEN_MEAN_S * FRAME_HZ)
N_SKEW_CONTAINERS = max(1, N_CONTAINERS // 10)
# The per-frame random-walk step magnitudes below are tuned at 10 Hz. Scale each by
# 1/frame_hz (relative to 10 Hz) so a track's per-second motion — how fast distance,
# velocity, etc. drift in real time — stays comparable regardless of the frame rate.
# At 10 Hz the factor is 1.0, leaving the verified default behaviour unchanged.
HZ_SCALE = 10.0 / FRAME_HZ

# Weighted class mix (sums to 1.0). Cumulative bounds drive the bucketize below.
CLASS_MIX = [
    ("car", 0.35), ("pedestrian", 0.30), ("cyclist", 0.12),
    ("truck", 0.10), ("motorcycle", 0.08), ("bus", 0.05),
]
AZIMUTH_SECTORS = [
    "front", "front_left", "front_right", "left", "right", "rear", "rear_left", "rear_right",
]

print(
    f"encoding={ENCODING}  containers={N_CONTAINERS}  duration={DURATION_S}s  hz={FRAME_HZ}  "
    f"entities/frame={ENTITIES_PER_FRAME}  track_len={TRACK_LEN_MEAN_S}s  skew={SKEW}  seed={SEED}"
)
print(f"sink: {cfg.catalog}.{cfg.schema_silver}.* / {cfg.schema_perception}.object_tracks")

# COMMAND ----------

# MAGIC %md ## Idempotency — skip regeneration when data already matches this config
# MAGIC
# MAGIC Generation is deterministic (same params + seed → identical data), so a sweep that
# MAGIC only varies a *detect-side* knob (e.g. `reduce_partitions`) need not regenerate. We
# MAGIC fingerprint the data-affecting params and stamp it on the written table as a Delta
# MAGIC property at the *very end* of generation — a commit marker, so a crashed partial run
# MAGIC leaves no/old fingerprint and is regenerated. On entry, generation is skipped only if
# MAGIC the target table already carries a matching fingerprint and has rows. Any change to a
# MAGIC data-affecting param (or `seed`/`encoding`) changes the fingerprint and forces a full
# MAGIC regenerate — the data can never be silently stale. `force_regen=true` overrides the skip.

# COMMAND ----------

import hashlib

# Fingerprint over every param that affects the generated data. Deliberately excludes the
# detect-side knobs (reduce_partitions / shuffle_partitions) and catalog/schema (these select
# the target table, not its contents). Order-fixed canonical string → short stable hash.
_FP_FIELDS = [N_CONTAINERS, DURATION_S, FRAME_HZ, ENTITIES_PER_FRAME,
              TRACK_LEN_MEAN_S, SKEW, SEED, ENCODING]
CONFIG_FINGERPRINT = hashlib.sha256("|".join(str(f) for f in _FP_FIELDS).encode()).hexdigest()[:16]
FP_PROP = "loadtest.config_fingerprint"

# Target table tracks the encoding (per_frame → object_tracks; rle → object_tracks_rle), and
# the fingerprint includes ENCODING, so switching encoding never false-skips.
TARGET_TABLE = cfg.t_object_tracks if ENCODING == "per_frame" else f"{cfg.t_object_tracks}_rle"
FORCE_REGEN = ctx.get("force_regen", "false").lower() == "true"

# Every table this notebook writes — i.e. the full input set the downstream detect / self-check
# reads. The fingerprint is stamped on ALL of them (last, after every write succeeds) and the
# skip below requires ALL to carry the matching fingerprint, so a missing or stale companion
# table forces a regenerate rather than a half-current skip.
GEN_OUTPUT_TABLES = [
    TARGET_TABLE,
    cfg.t_channels, cfg.t_channel_tags, cfg.t_channel_metrics,
    cfg.t_container_metrics, cfg.t_container_tags,
]


def _stored_fingerprint(table):
    if not spark.catalog.tableExists(table):
        return None
    try:
        props = {r["key"]: r["value"] for r in spark.sql(f"SHOW TBLPROPERTIES {table}").collect()}
    except Exception:
        return None
    return props.get(FP_PROP)


_all_current = all(_stored_fingerprint(t) == CONFIG_FINGERPRINT for t in GEN_OUTPUT_TABLES)
if not FORCE_REGEN and _all_current and spark.read.table(TARGET_TABLE).limit(1).count() > 0:
    print(f"✓ all {len(GEN_OUTPUT_TABLES)} gen outputs already current for config "
          f"{CONFIG_FINGERPRINT} — skipping generation")
    dbutils.notebook.exit(f"skipped: data current ({CONFIG_FINGERPRINT})")

print(f"generating — config fingerprint {CONFIG_FINGERPRINT} (force_regen={FORCE_REGEN})")

# COMMAND ----------

# MAGIC %md ## Step 1 — Provision schemas
# MAGIC
# MAGIC Same idempotent `CREATE SCHEMA IF NOT EXISTS` as `01_ingest`. No volumes — synthetic
# MAGIC data writes no binary artifacts. The gold schema is created so `02_detect_events`
# MAGIC has its event sink.

# COMMAND ----------

for s in cfg.schemas_to_create():
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {cfg.catalog}.{s}")
    print(f"✓ schema {cfg.catalog}.{s}")

# COMMAND ----------

# MAGIC %md ## Deterministic keyed randomness
# MAGIC
# MAGIC `u01(salt, *keys)` is a uniform value in `[0, 1)` derived purely from the row's
# MAGIC stable keys + a salt, via Spark's partition-independent `hash`. Same keys + salt →
# MAGIC same value on every run and every partitioning, which is what makes the whole
# MAGIC generator reproducible. `signed01` recenters to `[-1, 1)` for symmetric walk steps.

# COMMAND ----------

def u01(salt: str, *cols):
    key = F.concat_ws("|", F.lit(f"{salt}:{SEED}"), *[F.col(c).cast("string") for c in cols])
    # hash() is Murmur3 (signed 32-bit). pmod keeps it non-negative and partition-stable.
    return F.pmod(F.hash(key), F.lit(1_000_003)) / F.lit(1_000_003.0)


def signed01(salt: str, *cols):
    return u01(salt, *cols) * F.lit(2.0) - F.lit(1.0)


def bucketize(ucol, mix):
    """Map a [0,1) column onto weighted string buckets via cumulative thresholds.

    Chains ``.when()`` in increasing-threshold order so the first match wins:
    ``when(u<c0, l0).when(u<c1, l1)...otherwise(last)``. The last bucket is the
    fallthrough (no threshold), so the weights need not sum to exactly 1.0.
    """
    cum = 0.0
    expr = None
    for label, w in mix[:-1]:
        cum += w
        expr = F.when(ucol < F.lit(cum), F.lit(label)) if expr is None \
            else expr.when(ucol < F.lit(cum), F.lit(label))
    return expr.otherwise(F.lit(mix[-1][0]))

# COMMAND ----------

# MAGIC %md ## Step 2 — Container time grids
# MAGIC
# MAGIC One row per container with its frame count and base timestamp. The first
# MAGIC `N_SKEW_CONTAINERS` get `duration × skew` frames (the skew axis); the rest are
# MAGIC uniform.

# COMMAND ----------

containers = (
    spark.range(N_CONTAINERS)
    .withColumnRenamed("id", "container_id")
    .withColumn(
        "n_frames",
        F.when(
            F.col("container_id") < F.lit(N_SKEW_CONTAINERS),
            F.lit(int(round(DURATION_S * FRAME_HZ * SKEW))),
        ).otherwise(F.lit(int(round(DURATION_S * FRAME_HZ)))).cast("int"),
    )
    .withColumn("base_ts", F.lit(BASE_EPOCH_US) + F.col("container_id") * F.lit(CONTAINER_STRIDE_US))
    # Expected concurrent objects = n_tracks * track_len / n_frames → solve for n_tracks.
    .withColumn(
        "n_tracks",
        F.ceil(F.lit(ENTITIES_PER_FRAME) * F.col("n_frames") / F.lit(TRACK_LEN_MEAN_FRAMES)).cast("int"),
    )
)
print(f"✓ {N_CONTAINERS} containers; "
      f"{containers.agg(F.sum('n_tracks')).first()[0]:,} tracks total")

# COMMAND ----------

# MAGIC %md ## Step 3 — Tracks (stable per-object identity)
# MAGIC
# MAGIC One row per track: a global `object_id`, a weighted `detection_class`, a uniform
# MAGIC `enter_frame`, and an exponentially-distributed contiguous `len_frames` (min 2),
# MAGIC clamped to the recording. Per-track *base* values (`d0`, `v0`, …) seed the walk in
# MAGIC Step 4. `source` provenance always includes `radar` for vehicles so the
# MAGIC `source.contains("radar")` clause in the cross-entity event can fire.

# COMMAND ----------

tracks = (
    containers.withColumn("ti", F.explode(F.sequence(F.lit(0), F.col("n_tracks") - 1)))
    # Stable, reproducible global id (not monotonically_increasing_id, which is unstable).
    .withColumn("object_id", F.col("container_id") * F.lit(1_000_000) + F.col("ti"))
    .withColumn("detection_class", bucketize(u01("class", "container_id", "object_id"), CLASS_MIX))
    .withColumn("enter_frame", F.floor(u01("enter", "container_id", "object_id") * (F.col("n_frames") - 1)).cast("int"))
    # Exponential lifetime: -ln(U) * mean, min 2 frames, clamped so exit < n_frames.
    .withColumn(
        "len_frames",
        F.greatest(
            F.lit(2),
            F.floor(-F.log(F.greatest(u01("len", "container_id", "object_id"), F.lit(1e-6))) * F.lit(TRACK_LEN_MEAN_FRAMES)).cast("int"),
        ),
    )
    .withColumn("exit_frame", F.least(F.col("enter_frame") + F.col("len_frames"), F.col("n_frames") - 1))
    # Per-track base values for the random walk.
    .withColumn("d0", F.lit(2.0) + u01("d0", "object_id") * F.lit(78.0))            # 2–80 m
    .withColumn("v0", F.lit(-15.0) + u01("v0", "object_id") * F.lit(25.0))          # -15..10 m/s
    .withColumn("lane0", (F.floor(u01("lane0", "object_id") * F.lit(5.0)) - F.lit(2.0)).cast("int"))  # -2..2
    .withColumn("conf0", F.lit(0.55) + u01("conf0", "object_id") * F.lit(0.44))     # 0.55–0.99
    .withColumn("_is_vehicle", F.col("detection_class").isin("car", "truck", "bus", "motorcycle"))
    # Azimuth base: bias vehicles toward the forward arc (front / front_left / front_right).
    .withColumn(
        "azimuth",
        F.when(
            F.col("_is_vehicle"),
            F.element_at(F.array(*[F.lit(s) for s in ["front", "front_left", "front_right"]]),
                         (F.floor(u01("az", "object_id") * F.lit(3.0)) + 1).cast("int")),
        ).otherwise(
            F.element_at(F.array(*[F.lit(s) for s in AZIMUTH_SECTORS]),
                         (F.floor(u01("az", "object_id") * F.lit(float(len(AZIMUTH_SECTORS)))) + 1).cast("int")),
        ),
    )
    .withColumn(
        "source",
        F.when(F.col("detection_class") == "car", F.lit("lidar|radar|camera"))
        .when(F.col("detection_class").isin("truck", "bus"), F.lit("lidar|radar"))
        .when(F.col("detection_class") == "motorcycle", F.lit("lidar|radar|camera"))
        .when(F.col("detection_class") == "cyclist", F.lit("lidar|camera"))
        .otherwise(F.lit("lidar|camera")),  # pedestrian
    )
    .select(
        "container_id", "object_id", "detection_class", "enter_frame", "exit_frame",
        "base_ts", "d0", "v0", "lane0", "conf0", "azimuth", "source",
    )
)

# COMMAND ----------

# MAGIC %md ## Step 4 — Per-frame rows with a smooth per-track random walk
# MAGIC
# MAGIC Explode each track over its contiguous `[enter_frame, exit_frame]` run, then walk
# MAGIC `distance_m` / `relative_velocity_ms` / `confidence` as a cumulative sum of small
# MAGIC keyed deltas over the `(container, object)` frame order. `lane_offset` steps rarely
# MAGIC (a lane change is a discrete, infrequent event). The result is per-object coherence:
# MAGIC distance drifts smoothly, producing realistic `<= 15 m` interval runs rather than
# MAGIC i.i.d. noise.

# COMMAND ----------

w = Window.partitionBy("container_id", "object_id").orderBy("frame_idx")

per_frame = (
    tracks.withColumn("frame_idx", F.explode(F.sequence(F.col("enter_frame"), F.col("exit_frame"))))
    .withColumn("frame_ts", F.col("base_ts") + F.col("frame_idx").cast("long") * F.lit(PERIOD_US))
    # Cumulative walks (step magnitudes tuned to the 10 Hz default: ~0.8 m/frame, ~0.3 m/s/frame).
    .withColumn("_dstep", signed01("dist", "container_id", "object_id", "frame_idx") * F.lit(0.8 * HZ_SCALE))
    .withColumn("_vstep", signed01("vel", "container_id", "object_id", "frame_idx") * F.lit(0.3 * HZ_SCALE))
    .withColumn("_cstep", signed01("conf", "container_id", "object_id", "frame_idx") * F.lit(0.02 * HZ_SCALE))
    .withColumn("distance_m", F.greatest(F.lit(0.5), F.col("d0") + F.sum("_dstep").over(w)))
    .withColumn("relative_velocity_ms", F.least(F.lit(20.0), F.greatest(F.lit(-30.0), F.col("v0") + F.sum("_vstep").over(w))))
    .withColumn("confidence", F.least(F.lit(1.0), F.greatest(F.lit(0.0), F.col("conf0") + F.sum("_cstep").over(w))))
    # Lane offset: a rare discrete step (~2% of frames shift by ±1), clamped to [-2, 2].
    .withColumn("_lane_shift", F.when(u01("lane", "container_id", "object_id", "frame_idx") < F.lit(min(0.5, 0.02 * HZ_SCALE)),
                                      F.when(signed01("laned", "object_id", "frame_idx") < 0, F.lit(-1)).otherwise(F.lit(1))).otherwise(F.lit(0)))
    .withColumn("lane_offset", F.least(F.lit(2), F.greatest(F.lit(-2), F.col("lane0") + F.sum("_lane_shift").over(w))).cast("int"))
    .select(
        F.col("container_id"),
        F.col("frame_ts"),
        F.col("object_id"),
        F.col("detection_class"),
        F.col("distance_m"),
        F.col("lane_offset"),
        F.col("relative_velocity_ms"),
        F.col("azimuth"),
        F.col("confidence"),
        F.col("source"),
    )
)

# COMMAND ----------

# MAGIC %md ## Step 5 — Write `object_tracks` in the selected encoding
# MAGIC
# MAGIC `per_frame` writes the point-in-time `OBJECT_TRACKS` schema to `cfg.t_object_tracks`
# MAGIC (what `02` reads). `rle` quantizes the continuous payloads (distance → nearest m,
# MAGIC velocity → nearest m/s) so adjacent equal-valued frames coalesce, then collapses each
# MAGIC maximal run of identical `(class, qdist, qvel, lane, azimuth)` into one
# MAGIC `[tstart, tend)` segment row, written to `{cfg.t_object_tracks}_rle`.

# COMMAND ----------

OBJECT_TRACKS_RLE = T.StructType(
    [
        T.StructField("container_id", T.LongType(), nullable=False),
        T.StructField("tstart", T.LongType(), nullable=False),
        T.StructField("tend", T.LongType(), nullable=False),
        T.StructField("object_id", T.LongType(), nullable=False),
        T.StructField("detection_class", T.StringType()),
        T.StructField("distance_m", T.DoubleType()),
        T.StructField("lane_offset", T.IntegerType()),
        T.StructField("relative_velocity_ms", T.DoubleType()),
        T.StructField("azimuth", T.StringType()),
        T.StructField("confidence", T.DoubleType()),
        T.StructField("source", T.StringType()),
    ]
)

if ENCODING == "per_frame":
    out = per_frame.select([F.col(f.name).cast(f.dataType) for f in OBJECT_TRACKS.fields])
    out.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(cfg.t_object_tracks)
    n_tracks_rows = spark.read.table(cfg.t_object_tracks).count()
    object_tracks_table = cfg.t_object_tracks
    print(f"✓ wrote {n_tracks_rows:,} rows to {cfg.t_object_tracks} (per_frame)")
else:
    # Quantize, then coalesce contiguous equal-tuple runs into [tstart, tend) segments.
    wq = Window.partitionBy("container_id", "object_id").orderBy("frame_ts")
    quant = (
        per_frame
        .withColumn("qdist", F.round(F.col("distance_m")).cast("double"))
        .withColumn("qvel", F.round(F.col("relative_velocity_ms")).cast("double"))
        .withColumn("_sig", F.concat_ws("|", "detection_class", "qdist", "qvel", "lane_offset", "azimuth"))
        # New segment whenever the quantized signature changes or there is a frame gap.
        .withColumn("_prev_sig", F.lag("_sig").over(wq))
        .withColumn("_prev_ts", F.lag("frame_ts").over(wq))
        .withColumn(
            "_seg_start",
            ((F.col("_prev_sig").isNull()) | (F.col("_sig") != F.col("_prev_sig")) |
             (F.col("frame_ts") - F.col("_prev_ts") > F.lit(PERIOD_US))).cast("int"),
        )
        .withColumn("seg_id", F.sum("_seg_start").over(wq))
    )
    rle = (
        quant.groupBy("container_id", "object_id", "seg_id")
        .agg(
            F.min("frame_ts").alias("tstart"),
            (F.max("frame_ts") + F.lit(PERIOD_US)).alias("tend"),  # close the last frame of the run
            F.first("detection_class").alias("detection_class"),
            F.first("qdist").alias("distance_m"),
            F.first("lane_offset").alias("lane_offset"),
            F.first("qvel").alias("relative_velocity_ms"),
            F.first("azimuth").alias("azimuth"),
            F.avg("confidence").alias("confidence"),
            F.first("source").alias("source"),
        )
        .select([F.col(f.name).cast(f.dataType) for f in OBJECT_TRACKS_RLE.fields])
    )
    object_tracks_table = f"{cfg.t_object_tracks}_rle"
    rle.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(object_tracks_table)
    n_seg = spark.read.table(object_tracks_table).count()
    n_pf = per_frame.count()
    print(f"✓ wrote {n_seg:,} RLE segments to {object_tracks_table} "
          f"(from {n_pf:,} point-in-time rows — {n_pf / max(n_seg, 1):.1f}× compression)")

# COMMAND ----------

# MAGIC %md ## Step 6 — Companion tables
# MAGIC
# MAGIC `02_detect_events` needs the scalar `Vehicle_Speed_kph` channel (so the `> 30 kph`
# MAGIC clause fires), the `channel_tags` row that name-resolves it, the derived
# MAGIC `channel_metrics` (the solver inner-joins it to scope the scan), `container_metrics`
# MAGIC (container time bounds), and `container_tags`. Speed walks around 40 kph so it clears
# MAGIC 30 frequently. The speed grid shares the object_tracks frame axis.

# COMMAND ----------

frames = (
    containers.withColumn("frame_idx", F.explode(F.sequence(F.lit(0), F.col("n_frames") - 1)))
    .withColumn("frame_ts", F.col("base_ts") + F.col("frame_idx").cast("long") * F.lit(PERIOD_US))
)
ws = Window.partitionBy("container_id").orderBy("frame_idx")

# channels — RLE shape (container_id, channel_id, tstart, tend, value); one channel (id 0).
channels_df = (
    frames
    .withColumn("channel_id", F.lit(0))
    .withColumn("_sstep", signed01("speed", "container_id", "frame_idx") * F.lit(1.5 * HZ_SCALE))
    .withColumn("value", F.least(F.lit(90.0), F.greatest(F.lit(5.0), F.lit(40.0) + F.sum("_sstep").over(ws))))
    .withColumn("tstart", F.col("frame_ts"))
    .withColumn("tend", F.col("frame_ts") + F.lit(PERIOD_US))
    .select([F.col(f.name).cast(f.dataType) for f in core_schema.CHANNELS_SCHEMA.fields])
)
channels_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(cfg.t_channels)
print(f"✓ wrote {channels_df.count():,} rows to {cfg.t_channels} (Vehicle_Speed_kph)")

# channel_tags — name-resolves Vehicle_Speed_kph for db.query.channel(channel_name=...).
channel_tags_df = (
    containers.select("container_id")
    .withColumn("channel_id", F.lit(0))
    .withColumn("key", F.lit("channel_name"))
    .withColumn("value", F.lit("Vehicle_Speed_kph"))
    .select([F.col(f.name).cast(f.dataType) for f in core_schema.CHANNEL_TAGS.fields])
)
channel_tags_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(cfg.t_channel_tags)
print(f"✓ wrote {channel_tags_df.count():,} rows to {cfg.t_channel_tags}")

# channel_metrics — derived from channels (same helper 01_ingest uses).
channel_metrics_df = derive_channel_metrics_from_channels(spark, cfg.t_channels)
channel_metrics_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(cfg.t_channel_metrics)
print(f"✓ wrote {channel_metrics_df.count():,} rows to {cfg.t_channel_metrics}")

# container_metrics — per-container time bounds (start_dt/stop_dt timestamps, micros-aligned).
container_metrics_df = (
    containers
    .withColumn("_stop_ts", F.col("base_ts") + F.col("n_frames").cast("long") * F.lit(PERIOD_US))
    .withColumn("start_dt", F.timestamp_micros(F.col("base_ts")))
    .withColumn("stop_dt", F.timestamp_micros(F.col("_stop_ts")))
    .withColumn("duration_ms", ((F.col("_stop_ts") - F.col("base_ts")) / F.lit(1000)).cast("int"))
    .withColumn("num_channels", F.lit(1))
    .select([F.col(f.name).cast(f.dataType) for f in core_schema.CONTAINER_METRICS.fields])
)
container_metrics_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(cfg.t_container_metrics)
print(f"✓ wrote {container_metrics_df.count():,} rows to {cfg.t_container_metrics}")

# container_tags — one benign tag per container (report source reads this table).
container_tags_df = (
    containers.select("container_id")
    .withColumn("key", F.lit("dataset"))
    .withColumn("value", F.lit("loadtest"))
    .select([F.col(f.name).cast(f.dataType) for f in core_schema.CONTAINER_TAGS.fields])
)
container_tags_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(cfg.t_container_tags)
print(f"✓ wrote {container_tags_df.count():,} rows to {cfg.t_container_tags}")

# COMMAND ----------

# MAGIC %md ## Step 7 — Self-check: cross-series predicate resolves with `entity_key`
# MAGIC
# MAGIC Registers `object_tracks` (point-in-time for `per_frame`, RLE for `rle`) and runs one
# MAGIC per-object event — *pedestrian within 15 m (`.each().ids()`) AND vehicle speed > 30
# MAGIC kph* — through a minimal Report, asserting the per-object rows carry a populated
# MAGIC `entity_key`. This is the BL-031 acceptance gate, and the **only** validation of the
# MAGIC `rle` encoding (which `02` cannot read). For `per_frame` runs inside the load-test
# MAGIC job, `02_detect_events` runs the full event suite next, so set `self_check=false`
# MAGIC there to avoid the redundant pass.

# COMMAND ----------

if not SELF_CHECK:
    print("self_check=false — skipping (02_detect_events covers the per_frame path).")
else:
    from databricks.sdk import WorkspaceClient

    from impulse_query_engine.surfaces.series import Series
    from impulse_reporting.core.page import Page
    from impulse_reporting.core.report import Report
    from impulse_reporting.events.basic_event import BasicEvent

    selfcheck_config = {
        "source": {
            "container_metrics_table": cfg.t_container_metrics,
            "container_tags_table": cfg.t_container_tags,
            "channel_metrics_table": cfg.t_channel_metrics,
            "channel_tags_table": cfg.t_channel_tags,
            "channels_uri": cfg.t_channels,
        },
        "unity_sink": {
            "catalog": cfg.catalog,
            "schema": cfg.schema_gold,
            "table_prefix": f"loadtest_selfcheck_{ENCODING}",
        },
        "query_engine": {"solver": "DeltaSolver", "data_type": "RAW"},
        "measurement_dimensions": ["container_id"],
    }

    report = Report(
        name=f"loadtest_selfcheck_{ENCODING}",
        spark=spark,
        workspace_client=WorkspaceClient(),
        config=selfcheck_config,
    )
    db = report.get_db()

    # Register object_tracks with the shape matching the written encoding. The fused table
    # carries no signal column, so synthesize the constant "fusion" signal at registration
    # (same pattern as lib/series_defs.py).
    if ENCODING == "per_frame":
        ot_schema = T.StructType(list(OBJECT_TRACKS.fields) + [T.StructField("signal_id", T.StringType(), False)])
        ot_series = Series(
            name="object_tracks", schema=ot_schema,
            session_col="container_id", signal_col="signal_id",
            timestamp_col="frame_ts", entity_key="object_id",
        )
    else:
        ot_schema = T.StructType(list(OBJECT_TRACKS_RLE.fields) + [T.StructField("signal_id", T.StringType(), False)])
        ot_series = Series(
            name="object_tracks", schema=ot_schema,
            session_col="container_id", signal_col="signal_id",
            tstart_col="tstart", tend_col="tend", entity_key="object_id",
        )
    db.register_series(
        ot_series,
        source_factory=lambda spark: spark.read.table(object_tracks_table).withColumn("signal_id", F.lit("fusion")),
    )

    ot = db.query.series("object_tracks")
    vehicle_speed = db.query.channel(channel_name="Vehicle_Speed_kph")
    report.add_event(
        BasicEvent(
            name="loadtest_pedestrian_high_speed_per_object",
            expr=((ot.detection_class == "pedestrian") & (ot.distance_m <= 15.0)).each().ids(as_="pedestrian")
            & (vehicle_speed > 30.0),
            desc="Per-object pedestrian within 15 m while speed > 30 kph (load-test self-check)",
        )
    )
    report.add_page(Page(page_number=1))
    report.determine_report()
    report.persist_results()

    fact = spark.read.table(f"{cfg.catalog}.{cfg.schema_gold}.loadtest_selfcheck_{ENCODING}_event_instance_fact")
    n_fact = fact.count()
    n_keyed = fact.filter(F.col("entity_key").isNotNull()).count()
    assert n_fact > 0, (
        f"self-check produced no events ({ENCODING}) — the cross-series predicate matched nothing. "
        f"Check that pedestrians dip <= 15 m on interior frames and speed clears 30 kph."
    )
    assert n_keyed > 0, (
        f"self-check ({ENCODING}): no per-object rows carry a populated entity_key — "
        f"cross-series entity attribution did not resolve."
    )
    print(f"✓ self-check ({ENCODING}) — {n_fact} fact rows, {n_keyed} carry entity_key")

# COMMAND ----------

# Commit marker: stamp the config fingerprint on EVERY gen output LAST, after all writes (and
# the self-check, if run) have succeeded. The presence of a matching fingerprint on all of them
# is the guarantee a complete, validated generation for this exact config exists — which is
# what the skip check at the top requires. A run that fails earlier never reaches here, so it
# regenerates. (object_tracks_table == TARGET_TABLE, already first in GEN_OUTPUT_TABLES.)
for _t in GEN_OUTPUT_TABLES:
    spark.sql(f"ALTER TABLE {_t} SET TBLPROPERTIES ('{FP_PROP}' = '{CONFIG_FINGERPRINT}')")
print(f"✓ stamped {len(GEN_OUTPUT_TABLES)} gen outputs with config fingerprint {CONFIG_FINGERPRINT}")

# COMMAND ----------

# MAGIC %md ## Done
# MAGIC
# MAGIC `demo_loadtest_*` now holds synthetic `object_tracks` + companion tables at the
# MAGIC requested scale. The load-test job runs `02_detect_events` next (per_frame). To
# MAGIC compare encodings at the same logical scale, run this notebook twice with the same
# MAGIC params, `encoding=per_frame` then `encoding=rle`.
