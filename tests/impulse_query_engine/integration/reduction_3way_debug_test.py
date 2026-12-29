# pylint: disable=missing-function-docstring
"""DEBUG — 3-way reduction comparison to localize the serverless A/B divergence.

Serverless R7 showed Layer 2 emits MORE events than the old per-track reduction on
deterministic (identical) data. The local equivalence fuzz says Layer 2 == unreduced
pandas. This test runs all THREE on the same prepared DataFrame to find which diverges
and on what shape:

  OLD   : groupBy(cid,signal,entity).applyInPandas(_reduce_group_udf)   [the deleted path]
  LAYER2: _synthesize_intervals (mapInPandas explode + window coalesce)  [current]
  PANDAS: SeriesSelector.entity_intervals on the full container frame    [ground truth]

Both engine paths run through the EXACT prepared df from `_reduce_series` (monkeypatch
of `_synthesize_intervals`), so only the reduction step differs.

Run: SPARK_LOCAL_IP=127.0.0.1 uv run pytest <this file> -p no:cacheprovider -o addopts="" -q
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pyspark.sql.types as T

from impulse_query_engine.analyze.query.solvers.empty_cache import EmptyTimeSeriesCache
from impulse_query_engine.analyze.query.solvers.key_value_store_solver import KeyValueStoreSolver
from impulse_query_engine.analyze.query.solvers.query_solver import QuerySolver
from impulse_query_engine.analyze.query.solvers.series_cache import MultiSeriesCache
from impulse_query_engine.analyze.query.solvers.solver_config import SolverConfig
from impulse_query_engine.model.series.intervals import Intervals
from impulse_query_engine.surfaces import Series, SeriesAccessor
from impulse_query_engine.surfaces.series_selector import render_entity_key

_SCHEMA = T.StructType([
    T.StructField("container_id", T.LongType(), nullable=False),
    T.StructField("sensor_type", T.StringType(), nullable=False),
    T.StructField("ts", T.LongType(), nullable=False),
    T.StructField("object_id", T.LongType(), nullable=False),
    T.StructField("distance_m", T.DoubleType()),
])
_COLS = ["container_id", "sensor_type", "ts", "object_id", "distance_m"]


def _series():
    return Series(name="object_tracks", schema=_SCHEMA, session_col="container_id",
                  signal_col="sensor_type", timestamp_col="ts", entity_key="object_id")


# --- the OLD reduction (verbatim from the pre-Layer-2 backup) ----------------
def _old_reduce_group_udf(group_df, *, leaves, cid_col, signal_col, entity_cols, tstart_col, tend_col):
    out_cols = [cid_col, "leaf_key", "signal", "entity", "tstarts", "tends"]
    if group_df is None or len(group_df) == 0:
        return pd.DataFrame(columns=out_cols)
    cid_val = int(group_df[cid_col].iloc[0])
    signal_str = render_entity_key(group_df[signal_col].iloc[0])
    if len(entity_cols) == 1:
        entity_str = render_entity_key(group_df[entity_cols[0]].iloc[0])
    else:
        entity_str = render_entity_key(tuple(group_df[c].iloc[0] for c in entity_cols))
    ts = group_df[tstart_col].to_numpy(dtype=np.float64)
    te = group_df[tend_col].to_numpy(dtype=np.float64)
    rows = []
    for leaf in leaves:
        mask = np.asarray(leaf._predicate(group_df), dtype=bool)
        if not mask.any():
            continue
        sub_ts, sub_te = ts[mask], te[mask]
        order = np.argsort(sub_ts, kind="mergesort")
        ivs = Intervals(sub_ts[order], sub_te[order], merge_overlaps=True, del_last_empty=True)
        if len(ivs) == 0:
            continue
        rows.append((cid_val, leaf._reduce_key, signal_str, entity_str,
                     [float(x) for x in ivs.tstarts], [float(x) for x in ivs.tends]))
    if not rows:
        rows.append((cid_val, None, None, None, [], []))
    return pd.DataFrame(rows, columns=out_cols)


def _old_synthesize(solver):
    def _fn(df, leaves, cid, signal_col, entity_cols):
        udf = partial(_old_reduce_group_udf, leaves=leaves, cid_col=cid, signal_col=signal_col,
                      entity_cols=entity_cols, tstart_col=solver.REDUCED_TSTART, tend_col=solver.REDUCED_TEND)
        return df.groupBy(cid, signal_col, *entity_cols).applyInPandas(udf, solver._reduced_schema())
    return _fn


def _run(solver, series, pdf, leaves, stop_ts, synthesize=None):
    cid = solver.config.container_id_col
    for i, leaf in enumerate(leaves):
        leaf._reduce_key = i
    stop_df = None
    if stop_ts is not None:
        cids = sorted(pdf[cid].unique().tolist())
        m = solver.spark.createDataFrame(pd.DataFrame({cid: cids, "stop_ts": [float(stop_ts)] * len(cids)}),
                                         T.StructType([T.StructField(cid, T.LongType()), T.StructField("stop_ts", T.DoubleType())]))
        stop_df = solver._container_stop_ts_df(m)
    orig = solver._synthesize_intervals
    if synthesize is not None:
        solver._synthesize_intervals = synthesize
    try:
        reduced = solver._reduce_series(solver.spark, series, lambda s: s.createDataFrame(pdf, _SCHEMA),
                                        leaves, stop_df, None, cid).toPandas()
    finally:
        solver._synthesize_intervals = orig
    out = {}
    for cid_val, sub in reduced.groupby(cid):
        cache = QuerySolver._build_reduced_cache(sub.reset_index(drop=True), EmptyTimeSeriesCache())
        ent = cache.reduced_entities(leaves[0])
        pres = cache.reduced_presence(leaves[0])
        out[int(cid_val)] = {"ent": _norm(ent), "pres": _norm_iv(pres)}
    return out


def _norm_iv(iv):
    if iv is None:
        return []
    return sorted((float(a), float(b)) for a, b in iv.get_data())


def _pandas_ground_truth(series, pdf, leaf, stop_ts):
    out = {}
    for cid_val, sub in pdf.groupby("container_id"):
        sub = sub.reset_index(drop=True)
        cache = MultiSeriesCache({series.name: sub}, container_stop_ts=stop_ts)
        out[int(cid_val)] = {"ent": _norm(leaf.entity_intervals(sub, cache)),
                             "pres": _norm_iv(leaf.build(cache))}
    return out


def _norm(ei):
    if ei is None:
        return {}
    d = {}
    for (s, e), iv in ei.items():
        data = sorted((float(a), float(b)) for a, b in iv.get_data())
        if data:
            d[(render_entity_key(s), render_entity_key(e))] = data
    return d


def test_3way_loadtest_shaped_fuzz(spark):
    """Point-in-time, many entities sharing a tick stream, partial presence, stop_ts —
    the R7 shape. Find any (old vs layer2 vs pandas) divergence."""
    series = _series()
    solver = KeyValueStoreSolver(SolverConfig(project_id="DBG"))
    solver.spark = spark
    # Force MULTIPLE shuffle partitions so the window-function coalescing shuffles
    # across partitions (conftest pins this to 1, masking any multi-partition bug).
    spark.conf.set("spark.sql.shuffle.partitions", "16")
    acc = SeriesAccessor(series)
    rng = np.random.default_rng(7)
    layer2_fn = None  # default path

    diverged = []
    for trial in range(25):
        rows = []
        for c in range(1, 121):  # 120 containers → spreads across the 16 shuffle partitions
            for sig in ("fusion", "lidar"):
                n_ticks = int(rng.integers(3, 12))
                ticks = sorted({int(rng.integers(0, 30)) * 10 for _ in range(n_ticks)})
                n_ent = int(rng.integers(2, 16))  # up to 15 entities, like the load test
                for oid in range(1, n_ent + 1):
                    for t in ticks:
                        if rng.random() < 0.6:  # partial presence — sparse per entity
                            rows.append((c, sig, t, oid, float(rng.integers(0, 30))))
        if not rows:
            continue
        pdf = pd.DataFrame(rows, columns=_COLS)
        leaf = (acc.distance_m <= 15.0).each()

        old = _run(solver, series, pdf, [(acc.distance_m <= 15.0).each()], 400, _old_synthesize(solver))
        l2 = _run(solver, series, pdf, [(acc.distance_m <= 15.0).each()], 400, layer2_fn)
        gt = _pandas_ground_truth(series, pdf, leaf, 400)

        for cid_val in gt:
            o, x, g = old.get(cid_val, {}), l2.get(cid_val, {}), gt[cid_val]
            if not (o == x == g):
                diverged.append({"trial": trial, "cid": cid_val,
                                 "old": o, "layer2": x, "pandas": g})
        if diverged:
            break

    if diverged:
        d = diverged[0]
        old_ok = all(x["old"] == x["pandas"] for x in diverged)
        l2_ok = all(x["layer2"] == x["pandas"] for x in diverged)
        # show the presence + entity diff for the first diverging container
        msg = (f"\nDIVERGENCE trial={d['trial']} cid={d['cid']}  (diverging containers: {len(diverged)})\n"
               f"  OLD    pres={d['old'].get('pres')}\n  LAYER2 pres={d['layer2'].get('pres')}\n"
               f"  PANDAS pres={d['pandas'].get('pres')}\n"
               f"  --- entity sets ---\n"
               f"  OLD    ent={d['old'].get('ent')}\n  LAYER2 ent={d['layer2'].get('ent')}\n"
               f"  PANDAS ent={d['pandas'].get('ent')}\n"
               f"  OLD==PANDAS all diffs: {old_ok} | LAYER2==PANDAS all diffs: {l2_ok}")
        raise AssertionError(msg)
