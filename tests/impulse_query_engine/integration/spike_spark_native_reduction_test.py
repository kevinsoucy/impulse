"""SPIKE — Spark-native interval reduction vs. the pandas reference.

Purpose (ADR-2, Layer 2 / the deferred Q-007 "full Spark-native reduction"):
prove that per-(signal, entity) interval synthesis can be done in Spark with
window functions (gaps-and-islands) and produce **row-for-row identical** output to
the shipped pandas path (`SeriesSelector.entity_intervals` →
`Intervals(merge_overlaps=True, del_last_empty=True)`).

This file is a spike, not a feature: it touches NO engine source. It exercises the
real engine for ground truth and a standalone candidate Spark implementation, then
asserts equality across the equivalence matrix:
point-in-time & RLE · single/cross-entity · same-id-two-signals · touching ·
overlapping/contained · gaps · last-frame close (with and without stop_ts) ·
time-varying predicate (the case Layer 1 cannot push but Layer 2 must reduce).

Run from the spike worktree:
    uv run pytest tests/impulse_query_engine/integration/spike_spark_native_reduction_test.py -p no:cov -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyspark.sql.types as T
from pyspark.sql import Window
from pyspark.sql import functions as F

from impulse_query_engine.analyze.query.solvers.series_cache import MultiSeriesCache
from impulse_query_engine.surfaces import Series, SeriesAccessor


# --------------------------------------------------------------------------- #
# Candidate: Spark-native per-(signal, entity) interval reduction.
# --------------------------------------------------------------------------- #
def candidate_entity_intervals(
    spark,
    pdf: pd.DataFrame,
    *,
    session_col: str,
    signal_col: str,
    entity_col: str,
    predicate,  # a pyspark Column over the raw row schema
    stop_ts: float | None,
    ts_col: str | None = None,
    tstart_col: str | None = None,
    tend_col: str | None = None,
) -> dict[tuple, list[tuple[float, float]]]:
    """Reduce raw rows to {(signal, entity): [(tstart, tend), ...]} entirely in Spark.

    Mirrors ``_row_intervals`` (per-signal frame list + lead-close for point-in-time;
    direct columns for RLE) and ``Intervals.merge_overlaps``/``del_last_empty``
    (running-max-end coalescing, touching merges, strict-gap splits, drop empties).
    """
    sdf = spark.createDataFrame(pdf)
    is_rle = tstart_col is not None

    if is_rle:
        rows = sdf.withColumn("_ts", F.col(tstart_col).cast("double")).withColumn(
            "_te", F.col(tend_col).cast("double")
        )
    else:
        # Per-(session, signal) frame list = distinct ticks across ALL entities; the
        # close is the next tick (lead), last tick → stop_ts (or its own ts when no
        # stop_ts, yielding a zero-length last interval that del_last_empty drops).
        frames = (
            sdf.select(
                F.col(session_col).alias("_fs"),
                F.col(signal_col).alias("_fsig"),
                F.col(ts_col).alias("_fts"),
            )
            .distinct()
        )
        w_frames = Window.partitionBy("_fs", "_fsig").orderBy("_fts")
        default_close = F.lit(float(stop_ts)) if stop_ts is not None else F.col("_fts")
        frames = frames.withColumn(
            "_te",
            F.coalesce(F.lead("_fts").over(w_frames).cast("double"), default_close.cast("double")),
        )
        rows = sdf.join(
            frames,
            (F.col(session_col) == F.col("_fs"))
            & (F.col(signal_col) == F.col("_fsig"))
            & (F.col(ts_col) == F.col("_fts")),
        ).withColumn("_ts", F.col(ts_col).cast("double"))

    matched = rows.filter(predicate).select(
        F.col(signal_col).alias("_sig"),
        F.col(entity_col).alias("_ent"),
        "_ts",
        "_te",
    )

    # Gaps-and-islands: running max end, a new run starts where _ts is strictly past
    # the previous running-max end (touching intervals merge; real gaps split).
    order = Window.partitionBy("_sig", "_ent").orderBy("_ts", "_te")
    cummax = order.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    m = matched.withColumn("_cummax", F.max("_te").over(cummax))
    m = m.withColumn("_prev", F.lag("_cummax").over(order))
    m = m.withColumn(
        "_runstart",
        F.when(F.col("_prev").isNull(), F.lit(1))
        .when(F.col("_ts") > F.col("_prev"), F.lit(1))
        .otherwise(F.lit(0)),
    )
    m = m.withColumn("_runid", F.sum("_runstart").over(order))

    runs = (
        m.groupBy("_sig", "_ent", "_runid")
        .agg(F.min("_ts").alias("ts"), F.max("_te").alias("te"))
        .filter(F.col("ts") < F.col("te"))  # del_last_empty: drop tstart >= tend
    )

    out: dict[tuple, list[tuple[float, float]]] = {}
    for r in runs.collect():
        out.setdefault((str(r["_sig"]), int(r["_ent"])), []).append((float(r["ts"]), float(r["te"])))
    return {k: sorted(v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Reference: the real engine path.
# --------------------------------------------------------------------------- #
def reference_entity_intervals(series: Series, predicate_selector, pdf, stop_ts):
    cache = MultiSeriesCache({series.name: pdf}, container_stop_ts=stop_ts)
    ei = predicate_selector.each().entity_intervals(pdf, cache)
    return {
        (str(sig), int(ent)): sorted(
            zip([float(t) for t in iv.tstarts], [float(t) for t in iv.tends], strict=False)
        )
        for (sig, ent), iv in ei.items()
    }


# --------------------------------------------------------------------------- #
# Fixtures: series builders mirroring series_selector_test.py.
# --------------------------------------------------------------------------- #
def _pit_series(entity_key="object_id"):
    schema = T.StructType(
        [
            T.StructField("container_id", T.LongType(), nullable=False),
            T.StructField("sensor_type", T.StringType(), nullable=False),
            T.StructField("ts", T.LongType(), nullable=False),
            T.StructField("object_id", T.LongType(), nullable=False),
            T.StructField("distance_m", T.DoubleType()),
        ]
    )
    return Series(
        name="object_tracks",
        schema=schema,
        session_col="container_id",
        signal_col="sensor_type",
        timestamp_col="ts",
        entity_key=entity_key,
    )


def _pit_frame(rows, signal="fusion"):
    return pd.DataFrame(
        [(c, signal, ts, oid, d) for (c, ts, oid, d) in rows],
        columns=["container_id", "sensor_type", "ts", "object_id", "distance_m"],
    )


def _rle_series():
    schema = T.StructType(
        [
            T.StructField("container_id", T.LongType()),
            T.StructField("sensor_type", T.StringType()),
            T.StructField("seg_start", T.LongType()),
            T.StructField("seg_end", T.LongType()),
            T.StructField("object_id", T.LongType()),
            T.StructField("magnitude", T.DoubleType()),
        ]
    )
    return Series(
        name="tracks",
        schema=schema,
        session_col="container_id",
        signal_col="sensor_type",
        tstart_col="seg_start",
        tend_col="seg_end",
        entity_key="object_id",
    )


def _assert_match(reference, candidate, label):
    assert reference == candidate, (
        f"\n[{label}] DIVERGENCE\n"
        f"  reference (pandas): {reference}\n"
        f"  candidate (spark) : {candidate}"
    )


# --------------------------------------------------------------------------- #
# Point-in-time cases.
# --------------------------------------------------------------------------- #
def test_pit_close_at_next_signal_frame_not_own_appearance(spark):
    rows = [
        (1, 0, 47, 5.0),
        (1, 100, 47, 5.0),
        (1, 200, 47, 5.0),
        (1, 0, 99, 5.0),
        (1, 300, 99, 5.0),
    ]
    pdf = _pit_frame(rows)
    series = _pit_series()
    ref = reference_entity_intervals(series, SeriesAccessor(series).distance_m < 8.0, pdf, 400)
    cand = candidate_entity_intervals(
        spark, pdf,
        session_col="container_id", signal_col="sensor_type", entity_col="object_id",
        ts_col="ts", predicate=F.col("distance_m") < 8.0, stop_ts=400,
    )
    _assert_match(ref, cand, "pit/next-frame-close")


def test_pit_without_stop_ts_drops_final_frame(spark):
    rows = [(1, 0, 1, 5.0), (1, 1, 1, 5.0)]
    pdf = _pit_frame(rows)
    series = _pit_series()
    ref = reference_entity_intervals(series, SeriesAccessor(series).distance_m < 8.0, pdf, None)
    cand = candidate_entity_intervals(
        spark, pdf,
        session_col="container_id", signal_col="sensor_type", entity_col="object_id",
        ts_col="ts", predicate=F.col("distance_m") < 8.0, stop_ts=None,
    )
    _assert_match(ref, cand, "pit/no-stop-ts")


def test_pit_same_id_two_signals_stays_distinct(spark):
    pdf = pd.DataFrame(
        [
            (1, "lidar", 0, 47, 5.0),
            (1, "lidar", 100, 47, 5.0),
            (1, "radar", 0, 47, 5.0),
        ],
        columns=["container_id", "sensor_type", "ts", "object_id", "distance_m"],
    )
    series = _pit_series()
    ref = reference_entity_intervals(series, SeriesAccessor(series).distance_m < 8.0, pdf, 200)
    cand = candidate_entity_intervals(
        spark, pdf,
        session_col="container_id", signal_col="sensor_type", entity_col="object_id",
        ts_col="ts", predicate=F.col("distance_m") < 8.0, stop_ts=200,
    )
    _assert_match(ref, cand, "pit/two-signals")


def test_pit_time_varying_predicate(spark):
    # The case Layer 1 cannot push (distance varies per tick) but Layer 2 must reduce
    # correctly: predicate evaluated per row, then coalesced on the full stream.
    rows = [
        (1, 0, 47, 5.0),    # match
        (1, 100, 47, 20.0),  # no match (gap)
        (1, 200, 47, 4.0),   # match
        (1, 300, 47, 3.0),   # match
    ]
    pdf = _pit_frame(rows)
    series = _pit_series()
    ref = reference_entity_intervals(series, SeriesAccessor(series).distance_m < 8.0, pdf, 400)
    cand = candidate_entity_intervals(
        spark, pdf,
        session_col="container_id", signal_col="sensor_type", entity_col="object_id",
        ts_col="ts", predicate=F.col("distance_m") < 8.0, stop_ts=400,
    )
    _assert_match(ref, cand, "pit/time-varying")


# --------------------------------------------------------------------------- #
# RLE cases (touching, overlapping/contained, gaps).
# --------------------------------------------------------------------------- #
def _rle_frame(rows):
    return pd.DataFrame(
        rows,
        columns=["container_id", "sensor_type", "seg_start", "seg_end", "object_id", "magnitude"],
    )


def test_rle_touching_intervals_merge(spark):
    rows = [
        (1, "fusion", 0, 10, 1, 5.0),
        (1, "fusion", 10, 20, 1, 5.0),  # touches → merge into [0,20)
        (1, "fusion", 40, 50, 1, 5.0),  # gap → separate
    ]
    pdf = _rle_frame(rows)
    series = _rle_series()
    ref = reference_entity_intervals(series, SeriesAccessor(series).magnitude < 8.0, pdf, None)
    cand = candidate_entity_intervals(
        spark, pdf,
        session_col="container_id", signal_col="sensor_type", entity_col="object_id",
        tstart_col="seg_start", tend_col="seg_end",
        predicate=F.col("magnitude") < 8.0, stop_ts=None,
    )
    _assert_match(ref, cand, "rle/touching")


def test_rle_contained_window(spark):
    rows = [
        (1, "fusion", 100, 500, 1, 5.0),
        (1, "fusion", 300, 400, 1, 5.0),  # contained → running-max keeps [100,500)
    ]
    pdf = _rle_frame(rows)
    series = _rle_series()
    ref = reference_entity_intervals(series, SeriesAccessor(series).magnitude < 8.0, pdf, None)
    cand = candidate_entity_intervals(
        spark, pdf,
        session_col="container_id", signal_col="sensor_type", entity_col="object_id",
        tstart_col="seg_start", tend_col="seg_end",
        predicate=F.col("magnitude") < 8.0, stop_ts=None,
    )
    _assert_match(ref, cand, "rle/contained")


def test_rle_cross_entity(spark):
    rows = [
        (1, "fusion", 0, 10, 1, 5.0),
        (1, "fusion", 5, 25, 2, 5.0),
        (1, "lidar", 0, 10, 1, 5.0),
        (1, "fusion", 100, 120, 1, 9.0),  # no match
    ]
    pdf = _rle_frame(rows)
    series = _rle_series()
    ref = reference_entity_intervals(series, SeriesAccessor(series).magnitude < 8.0, pdf, None)
    cand = candidate_entity_intervals(
        spark, pdf,
        session_col="container_id", signal_col="sensor_type", entity_col="object_id",
        tstart_col="seg_start", tend_col="seg_end",
        predicate=F.col("magnitude") < 8.0, stop_ts=None,
    )
    _assert_match(ref, cand, "rle/cross-entity")


# --------------------------------------------------------------------------- #
# Fuzz: randomized RLE, candidate must match reference every trial.
# --------------------------------------------------------------------------- #
def test_rle_fuzz_equivalence(spark):
    series = _rle_series()
    acc = SeriesAccessor(series)
    rng = np.random.default_rng(20260604)
    signals = ["fusion", "lidar"]
    failures = []

    for trial in range(60):
        rows = []
        for signal in signals:
            for object_id in range(1, int(rng.integers(2, 5))):
                for _seg in range(int(rng.integers(1, 6))):
                    start = int(rng.integers(0, 100))
                    end = start + int(rng.integers(1, 60))
                    mag = float(rng.integers(0, 16))
                    rows.append((1, signal, start, end, object_id, mag))
        pdf = _rle_frame(rows)
        ref = reference_entity_intervals(series, acc.magnitude < 8.0, pdf, None)
        cand = candidate_entity_intervals(
            spark, pdf,
            session_col="container_id", signal_col="sensor_type", entity_col="object_id",
            tstart_col="seg_start", tend_col="seg_end",
            predicate=F.col("magnitude") < 8.0, stop_ts=None,
        )
        if ref != cand:
            failures.append((trial, ref, cand))

    assert not failures, f"{len(failures)}/60 trials diverged; first: {failures[0]}"
