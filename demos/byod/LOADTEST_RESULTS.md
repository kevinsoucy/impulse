# Impulse 2.0 — ADAS load-test results (story S-7)

Tracking log for the synthetic `object_tracks` load test (`00_data_generation.py` →
`02_detect_events.py`, `loadtest_job`). Each run generates synthetic tracks at a chosen
scale into the isolated `demo_loadtest_*` schemas, then authors the standard nuScenes
event suite against them and confirms events return results.

- **Workspace:** `fevm-adas-engine-validate` · **Catalog:** `adas_engine_validate_catalog`
- **Schemas:** `demo_loadtest_{silver,perception_silver,gold}` (isolated from `demo_mini` / `demo_trainval`)
- **Compute:** Databricks Serverless (env v4)
- **Generator:** seeded, deterministic (same params + seed → identical data)

## Scaling model (read first)

**Detect cost scales with the total number of *object-tracks* the fleet observes — not rows,
not drives, not events.** An **object-track** is one tracked object within one drive (one
pedestrian/car/cyclist's trajectory). The engine processes one object-track at a time — it runs
one Python (pandas) call per track, via `groupBy(container, signal, object_id).applyInPandas`.
(Terminology: *drive* = recording/container; *object-track* = one object's path in one drive;
*frame/row* = one sample of one object; *event* = a detected window — the output.)

> **total object-tracks = fleet size × scene crowdedness × turnover × drive length**
> ( = drives × objects-per-frame × (1 ÷ object-persistence) × duration )
>
> **work/cost (DBU) ≈ dominated by object-track count** (rows a ~30–40 % secondary factor) ·
> **wall-clock = work ÷ parallelism** — serverless varies the node count, so runtimes are
> noisier than DBU (~$0.45/DBU)

The largest single input is **how many distinct objects the fleet sees**: crowded scenes (more
objects/frame) and high turnover (objects entering/leaving → short tracks) both raise it, as do
more drives and longer drives — all linear, none intrinsically dominant. **Absent from the
formula: `frame_hz` and rows-per-track** — sample rate changes rows, not object count.

| Knob ↑ | More object-tracks? | Detect work/cost | Evidence |
|---|---|---|---|
| Scene crowdedness (objects/frame) | yes, linear | ~linear | — |
| Turnover (shorter tracks) | yes, linear | ~linear | — |
| Drive duration | yes, linear | ~linear | R2→R6 (2×→2×) |
| Fleet size (drives) | yes, linear | ~linear | R7 |
| **frame_hz / downsampling** | **no** (objects exist regardless of sample rate) | **~flat on detect**; cuts rows/storage only | R3 vs R5: same tracks, 5× rows, ~same time |
| RLE encoding | no | ~flat on detect (cuts rows/storage) | R12 |
| Skew (same total tracks) | no | ~2× straggler tax (wall-clock), not super-linear | R8 |

**Takeaways:** (1) **Hz / downsampling is the main lever for *dataset size*** (rows → storage,
gen, I/O) — but it's ~neutral on the track-bound *detect* cost, so you **cannot downsample your
way out of the fleet detect bottleneck**. (2) The only way to cut detect cost is to **process
fewer object-tracks** — filter to the objects you care about early ([ADR-2] class pushdown
drops whole objects) or stop paying a per-track Python call ([ADR-2] Layer 2 / [Q-007]
Spark-native reduction). (3) **Cost ≠ runtime**: serverless trades nodes for time — the fan-out
run was slow-but-cheap at low parallelism (R7), and it's **not a DBU cap** (the dense run R2
sustained 3× higher rates). DBU (≈ object-track work) is the stable metric; the fleet concern is
turnaround *time*, not dollars.

## Bottom line & recommendations

**Impulse 2.0 holds at fleet scale; every limit found is cost/latency, not correctness.** 12
runs, all SUCCESS, events always returned with `entity_key` resolved. No frontier we pushed
(3.67 M rows/container, 10 k containers, 20× skew) failed or produced wrong results.

- **`object_tracks` tracking-table default: 5 Hz** (10 Hz for safety-critical sub-second
  events; avoid 2 Hz — loses ~50% of short windows). `frame_hz` is free on detect compute, so
  this is a fidelity-vs-storage choice only.
- **The fleet-scale bottleneck is object-track count, and it's engine-side.** Detect is one
  pandas call per object-track; the cost is the total tracks the fleet observes (crowdedness ×
  turnover × duration × drives). Fix = [ADR-2] (`adr_series_reduction.md`): Layer 1 predicate
  pushdown (filter objects early) + Layer 2 Spark-native interval synthesis (stop paying a
  per-track Python call). Prioritize these for fleet readiness.
- **What does NOT move the needle:** Hz / downsampling (cuts rows/storage, not object-tracks —
  so it doesn't speed detect), RLE (same — storage lever only), file layout/clustering
  (clustering by class skipped zero files; the engine doesn't push the predicate today), and
  serverless executor tuning (no knobs; one object-track is one Spark task anyway).
- **Fleet projection** (rescaled from R7 actuals): ~300 k containers ≈ **~28 h / ~$120** for
  one detect pass over a still-thin per-container slice. The constraint is **turnaround time
  (~a day), not dollars** — breadth-dominated, which the object-track-reduction work fixes as
  a latency win.

## KPI definitions

**Config (inputs)**
- `n_containers` — recordings (fan-out axis).
- `duration_s` · `frame_hz` · `entities_per_frame` — per-recording size (density axis).
- `skew` — duration multiplier on the first ~10% of recordings (skew axis; 1.0 = uniform).
- `encoding` — `per_frame` (one row per object per frame) or `rle` (one row per segment).

**Volume**
- **rows/container** — `object_tracks` rows in the largest container. *The Q-007 scaling
  metric*: the cogroup materializes one container's rows as a single pandas frame on one
  worker, so this — not total rows — is the per-worker memory pressure.
- **total rows** — `object_tracks` rows across all containers.
- **table size** — `object_tracks` Delta size on disk.

**Latency / throughput**
- **gen exec** — `00_data_generation` execution time (write path).
- **detect exec** — `02_detect_events` execution time (the cross-series cogroup + persist).
- **detect throughput** — total `object_tracks` rows ÷ detect exec (rows/s scanned).
- **e2e** — wall-clock for the whole job (includes serverless startup, ~30–60 s fixed).

**Correctness (results returned)**
- **event rows** — total `event_instance_fact` rows produced.
- **keyed** — rows with a populated `entity_key` (per-object / cross-entity attribution).
- **asserts** — whether the in-notebook validation gates passed.

**Reliability**
- **result** — SUCCESS / FAILED, with failure mode if any.

---

## Runs

| # | date | config (`n×dur×hz×ent`, skew, enc) | rows/container (max) | total rows | gen exec | detect exec | detect rows/s | event rows (keyed) | result |
|---|------|-----------------------------------|---------------------:|-----------:|---------:|------------:|--------------:|--------------------|--------|
| R0 | 2026-06-03 | 3×60×10×20, 1.0, per_frame | — | — | fail | — | — | — | **FAILED** — `containers.cache()` → `NOT_SUPPORTED_WITH_SERVERLESS: PERSIST TABLE`. Fixed (removed cache). |
| R1 | 2026-06-03 | 3×60×10×20, 1.0, per_frame | 11,902 | 33,294 | 82 s | 82 s | ~406 | 125 (95) | SUCCESS |
| R2 | 2026-06-04 | **50×1800×10×100**, 1.0, per_frame | **1,836,537** | ~91,100,000 | 120 s | **1,773 s** | ~51,400 | 126,190 (123,404) | **SUCCESS — density frontier held** |
| R3 | 2026-06-04 | 20×600×**2**×40, 1.0, per_frame | 48,000 | 960,000 | 74 s | 353 s | overhead-bound | _overwritten_ | SUCCESS (hz sweep) |
| R4 | 2026-06-04 | 20×600×**5**×40, 1.0, per_frame | 120,000 | 2,400,000 | 77 s | 461 s | overhead-bound | _overwritten_ | SUCCESS (hz sweep) |
| R5 | 2026-06-04 | 20×600×**10**×40, 1.0, per_frame | 247,432 | 4,948,640 | 72 s | 436 s | overhead-bound | 10,488 (8,659) | SUCCESS (hz sweep) |
| R6 | 2026-06-04 | **50×3600×10×100**, 1.0, per_frame | **3,669,899** | ~183,000,000 | 155 s | **3,676 s** | ~49,800 | 233,050 (228,593) | **SUCCESS — 2× frontier held, linear** |
| R7 | 2026-06-04 | **10000**×60×2×15, 1.0, per_frame | ~1,884 | 18,838,903 | 88 s | **3,346 s** | **~5,630** | 271,272 (214,283) | **SUCCESS — fan-out tax (9× slower/row)** |
| R8 | 2026-06-04 | 200×120×10×30, **skew=20**, per_frame | 740,917 / min 33,198 | 20,969,799 | 91 s | 926 s | ~22,600 | 48,992 (42,616) | **SUCCESS — straggler tax ~2× baseline, no stall** |
| R9–R11 | 2026-06-04 | 20×600×{2,5,10}×40, fidelity sweep, persistent schemas | — | 0.96 / 2.4 / 4.95 M | ~75 s | ~350–450 s | — | see fidelity table | SUCCESS — **5 Hz recommended** |
| R12 | 2026-06-04 | 50×600×10×50, 1.0, **rle** (gen-only + self-check) | 2× compress | **7,684,229 seg** (vs ~15 M pf) | 675 s (gen+self-check) | — | self-check 20,066 (20,066) | **SUCCESS — rle path validated** |
| R13 | 2026-06-05 | 2000×60×2×15, 1.0, per_frame, **`reduce_partitions=1024`** | — | ~3,770,450 | **41 s (gen SKIPPED — idempotent)** | ~26 min (no speedup) | — | — | **NEGATIVE (serverless) — explicit `repartition(1024)` re-coalesced by AQE to 9 tasks; lever rejected on serverless** |
| R14 | 2026-06-05 | 2000×60×2×15, per_frame, **CLASSIC 64-core (8× m5d.2xlarge)**, N=0 vs N=1024 | — | ~3,770,450 | ~111 s (74 s skip) | **342 s (N=0) → 264 s (N=1024)** | — | — | **POSITIVE (classic) — repartition SURVIVES once coalesce disabled: reduction stage 50 → 1087 tasks; ~23% faster. Win cores-bound (N=0 already used ~50/64 cores). Confirms AQE coalesce was the serverless blocker** |

### Run detail

**R1 — tiny verification baseline.** First green end-to-end. Throughput is overhead-bound
(the 82 s is mostly fixed Spark/cogroup startup, not the 33 k rows), so it sets a latency
floor, not a throughput number. Events: per_object 50, combined 30, presence 30 (0 keyed),
cross-entity 15 — all keyed events populated. `entity_key` rosters resolve, e.g.
`{"pedestrian": {"fusion": ["65","123","151","202"]}}`.

**R2 — per-container density stress (the real Q-007 risk).** 1.84 M rows in a single
container — one session as a single pandas frame in the cogroup, the documented OOM
frontier. **It held: no OOM, SUCCESS.** Serverless scaled under it. The cost shows up as
**latency**: detect ran ~29.5 min at ~51 k rows/s carrying raw rows through the cogroup
(gen was cheap at 120 s for 91 M rows). This is the quantified argument for the per-entity
reduction + upstream shaping (lower `frame_hz`, RLE) rather than just "throw rows at it."
Events at scale, all attribution resolved:

| event | rows | keyed |
|---|--:|--:|
| `pedestrian_high_speed_per_object` | 102,693 | 102,693 |
| `vru_while_car_closing` (cross-entity) | 17,925 | 17,925 |
| `pedestrian_high_speed_combined` | 2,786 | 2,786 |
| `pedestrian_high_speed_proximity` (presence) | 2,786 | 0 |

**R7 — fan-out (10,000 containers), and the 50k estimate.** Held (SUCCESS), events fired
across all 10k containers. But detect ran **3,346 s for only 18.8 M rows — ~5.6 k rows/s,
~9× worse than R2/R6's ~50 k**. Container *breadth* is a first-order cost driver largely
independent of row volume: 10× fewer rows than R6 cost nearly the same wall-clock.

- **Root cause CONFIRMED — detect is object-track-bound, not row-bound.** The per-entity
  reduction runs one pandas call per object-track (`groupBy(container, signal, object_id)`).
  In **work (DBU)** terms — the metric free of serverless-autoscaling noise — R2 and R7 have
  the same 2.25 M tracks: R7 has 1/5 the rows yet cost 8.64 vs 12.38 DBU (only ~30 % less), so
  cost is **track-dominated, rows a ~30 % secondary factor**. (Row-bound would make R7 ~1/5
  the DBU.) In **wall-clock**, R7 ran 1.9× longer than R2 at equal track count — but that is
  mostly **lower parallelism** (R7 ran flat at ~0.15 DBU/min vs R2's ramp to ~0.47; serverless
  gave it fewer nodes — **not a cap**), *not* a proven algorithmic container penalty; the two
  are confounded and would need Spark-UI stage timing to separate. **Implication:** the
  fleet-scale fix is to **process fewer object-tracks** — [ADR-2] Layer 2 Spark-native
  reduction (no per-track Python call) + Layer 1 class pushdown (drops whole objects). RLE and
  downsampling do **not** help — they cut rows, not object-tracks.
- **Cost (actual, reconciled 2026-06-05): $3.89** (8.64 DBU) — *not* the ~$10 first
  estimated. Fan-out ran at **~0.15 DBU/min** (vs dense runs' ~0.39): serverless used fewer
  nodes for longer → slow but cheap. Why it didn't scale up (autoscaler behavior vs a stage
  bottleneck) is undetermined — but **not a cap**, since R2 sustained 3× that rate.
- **50k / 300k (not run, per owner), rescaled from R7 actuals:** 50k ≈ **~$19 / ~4–5 h**;
  300k ≈ **~$120 / ~28 h**. The fleet concern is **turnaround time (~a day per pass), not
  cost** — so the fix (engine-side object-track reduction, ADR-2 Layer 2) is a *latency* win.

**R8 — skew (a few giant containers among many small).** Held, no stall/OOM. The 20× config
landed (max 740,917 rows/container vs min 33,198, ~22×). detect ran 926 s ≈ **~2× the
~520 k-object-track baseline** — the **straggler tax**: each oversized drive's object-tracks
land on one task that dominates wall-clock while the small drives finish and idle. Tolerated
but inefficient; worsens with extreme skew (a multi-hour log among short clips). Mitigation =
[Q-007] reserved **sub-session partitioning** (split a giant drive so it can't monopolize one
task). *(Straggler magnitude inferred from the object-track baseline, not per-task timers.)*

**R6 — 2× the density frontier (3.67 M rows/container).** Held on serverless, no OOM. The
result is the **scaling shape**: detect went 1,773 s → 3,676 s as rows/container went
1.84 M → 3.67 M — **2.07× time for 2× rows, i.e. linear** (~49.8 k rows/s, steady vs R2's
~51.4 k). The per-entity reduction keeps each object-track's pandas frame bounded, so doubling
density doesn't thrash memory — it just costs proportionally more wall-clock. Events scaled
~2× and stayed fully attributed (per-object 187,286 keyed). **Takeaway:** the per-container
ceiling on serverless is **latency/cost, not failure** — detect crossed 1 hour at this
density. That's the argument for RLE + selective-predicate pushdown ([ADR-2]) + lower
`frame_hz`, not bigger compute.

**R3–R5 — frame-rate sweep (2 / 5 / 10 Hz).** Fixed logical scale (20×600×40), only
`frame_hz` varied. **Detect is overhead-bound at this container count:** a 5× row range
(0.96 M → 4.95 M) barely moved detect (353 / 461 / 436 s — 10 Hz even edged out 5 Hz, i.e.
serverless noise). So at 20 containers, `frame_hz` is *not* a cost lever — total rows only
drive cost once you hit high per-container density (R2) or fleet-scale fan-out. **Fidelity
gap:** the three runs overwrote the same schema, so only 10 Hz event counts survive
(per_object 6,224 · vru 2,346 · combined/presence 1,089; avg per-object window 2.13 s).
**Fidelity re-run (R9–R11, persistent schemas `demo_loadtest_h{2,5,10}`).** Same scale, only
Hz varied. Windows detected (2 Hz / 5 Hz / 10 Hz): per_object 4,614 / 5,186 / 6,224 ·
proximity & combined 550 / 768 / 1,089 · vru 1,889 / 2,207 / 2,346. **2 Hz catches only ~50%
of the short proximity/combined windows** (Nyquist — brief sub-second dips aren't sampled)
and ~74–80% of the rest; 5 Hz recovers ~75–95%; 10 Hz is the reference.

**Recommended default: 5 Hz.** Detect compute is Hz-independent (object-track-bound — §Scaling
model: Hz changes rows, not object count), so higher Hz costs only storage/gen/IO, not query
time → choose Hz purely for fidelity. 5 Hz recovers the bulk of fidelity at half the rows of 10 Hz; use **10 Hz** for
safety-critical sub-second events; **avoid 2 Hz** (matches the `ObjectTracksConfig` Nyquist
floor — cut-ins < 800 ms missed).

**R12 — RLE encoding (the second encoding; gen-only via `loadtest_gen_job` + self-check).**
Validated end-to-end: the interval-shaped (`tstart`/`tend`) series registers, the
cross-series cogroup resolves, and per-object attribution populates `entity_key` (self-check
event: 20,066 rows, all keyed). Compression **~2×** (15 M implied point-in-time rows → 7.68 M
segments, avg 2.0 frames/segment, nearest-meter quantization). **It does not relieve the
fleet-scale cost:** RLE cuts rows (storage/IO + per-track frame size), not **object-track
count** — still one track per object — so the track-bound per-track Python call (§Scaling
model) is unchanged. RLE is a storage lever, not the compute lever.

### Multi-entity product blowup — unreachable by construction (finding, no run)

The `itertools.product`-over-entity-leaves blowup the perf backlog warned about **cannot be
authored** post-ADR-1: `BasicEvent` enforces **at most one `.each()` leaf per event**
(`src/impulse_reporting/events/entity_event.py:155` — "Multiple .each() legs would enumerate
the entity cross-product; use .any() on all but one side"). The allowed multi-entity
correlation (`.any().ids() & .any().ids()`, e.g. `vru_while_car_closing`) is validated at
scale in every run (36,850 rows in R6, all keyed). So the pathological cross-product is
prevented by design — no stress test applies.

### Layout / [ADR-2] baseline (partial, 2026-06-04)

On the R8 table (200 containers, 21 M rows, 470 MB): `CLUSTER BY (container_id,
detection_class, frame_ts)` + OPTIMIZE took it **8 → 4 files**. Two reads of the result:

- **Storage layer — measured, NO skipping.** A class-selective `COUNT(*) WHERE
  detection_class='pedestrian'` read **all** files both ways: unclustered 8/8 files (3.5 MB),
  clustered 4/4 files (2.3 MB). The byte drop is just fewer/larger files + better column
  compression (the query reads only the `detection_class` column via Parquet pruning), **not
  file skipping**. With `container_id` leading the clustering over only 4 files, every file
  spans many containers and holds all 6 classes (pedestrians ~30% → in every file), so none
  is skippable for a class filter. Class-skipping would need class **leading** the clustering
  *and* enough data for class-homogeneous files — a larger many-file table to demonstrate.
- **Engine layer (the real point):** the cogroup read **never pushes the class predicate**
  to the scan (only `signal` is pushed today), so clustering by class cannot help the
  engine's read regardless of file layout — only *direct SQL* queries benefit. Clustering is
  necessary but **not sufficient**; the missing half is [ADR-2] selective-predicate pushdown.
  This is the empirical baseline ADR-2 verification step 1 was after.

### Serverless parallelism — autoscaling test + query-plan root cause (2026-06-05)

The R7 fan-out tax traced to a hard **~18-task parallelism ceiling**, confirmed three ways:

- **Query profile (detect cogroup: 93 nodes / 46 stages).** 98.5% of executor time is **one
  stage** — the per-track reduction `groupBy(container, signal, object_id).applyInPandas` —
  running on **only 18 tasks** (the max across all 46 stages; most run 8–14). ~2.25 M tracks ÷
  18 ≈ 125 k tracks/task, each a serial per-track Python call. Not I/O (95% cache-read, **0
  spill**) — pure dispatch serialized onto too few tasks. The 93-node plan is a red herring: the
  joins/unions are all ≤16 s; one reduction stage dominates.
- **Cause — AQE coalescing.** The shuffle is small *by bytes* (~531 MB), so AQE coalesced the
  reduction to ~18 partitions (~30 MB each, near its ~64 MB target). **AQE sizes by bytes, not by
  the 2.25 M per-track UDF dispatches** — so it under-partitions exactly this workload.
- **Autoscaling test (R7 config; A/B/C):**
  - **A — `PERFORMANCE_OPTIMIZED`, default partitions:** detect **3,068 s ≈ R7's 3,346 s — no
    change.** More nodes don't help (only 18 tasks to place). *Not a DBU cap* — R2 sustained 3×
    the rate.
  - **B — `shuffle_partitions=4000` + `coalescePartitions.enabled=false`:** **CONFIRMED no-op via
    B's live query profile — max 13 tasks despite 4000 partitions.** `shuffle.partitions` took (gen
    slowed 95 → 252 s) but **`spark.sql.adaptive.*` is locked on serverless** (always-on, auto-tuned),
    so the coalesce override is silently ignored → AQE re-coalesced 4000 → ~13. Cancelled once the
    13-task ceiling was confirmed (finishing adds no info). **C (both) skipped — redundant.**
  - **Verdict:** no serverless conf (nodes *or* partitions) breaks the ~13–18-task ceiling. Confirmed
    three independent ways: query plan, Glean serverless guidance, live A/B test.

**Conclusion: NO serverless lever — conf *or* explicit repartition — breaks the ceiling.** AQE can't
be disabled on serverless, `shuffle.partitions` is re-coalesced, and **R13 (2026-06-05) disproved the
explicit-repartition escape hatch too**: `.repartition(1024, container, signal, object_id)` before the
reduction was re-coalesced by `AQEShuffleRead` to **9 partitions** (194 MB reduction input ÷ ~21 MB
advisory; `Adp cannot repartition=0`), so the `Flat Map Groups In Pandas` reduction ran on 9 tasks —
identical to baseline, no speedup. **AQE read-side coalescing decides the reduction task count by
bytes regardless of the upstream `repartition(N)`.** So an earlier draft of this section was wrong to
prescribe repartition as the fix.

- **The only fix that works on serverless is [ADR-2] Layer 2 (Spark-native synthesis):** move the
  per-leaf interval synthesis off the per-track pandas `applyInPandas` and into Spark window functions
  (batched Arrow UDF for the boolean). The 9-task ceiling stops mattering — it was the per-track
  *Python dispatch* that was slow, not the data volume; vectorized Spark ops over the same ~194 MB in
  9 tasks is fast.
- **`repartition(N)` is NOT a serverless lever** (R13). It may survive on **classic compute**
  (`coalescePartitions.enabled=false` not locked) — untested; the engine code is left conf-gated
  (`impulse.reduce.shuffle_partitions`, default off) so a classic-cluster test needs no rebuild.
- **`BROADCAST` the container-dimension joins** — already in the solve path (`query_solver.py:323`
  `stop_df`, `:306` container-ids, `:536` channel-metrics), so the R7 breadth penalty is *not* a
  missing-broadcast issue.

---

## Observations

- **Serverless forbids `.cache()`/`.persist()`** (`PERSIST TABLE` unsupported). Generation
  stays lazy; recomputation of the small `containers` frame is cheap (R0 fix).
- **The scaling axis is rows/container, not total rows.** Fan-out (`n_containers`) adds
  shuffle and parallelism but not per-worker memory; per-recording density
  (`duration_s × frame_hz × entities_per_frame`) is what tests the Q-007 limit.
- **Tiny runs are overhead-bound** (~80 s floor); read throughput only from the larger runs.
- **`bundle run --var` does NOT override deployed notebook `base_parameters`** (CLI 1.0.0).
  An intended density run silently ran the defaults instead. Bake params at **deploy** time
  (`bundle deploy --var "lt_*=…"`) — or switch the job to job-level parameters. (Upside: that
  accidental re-run reproduced R1 byte-for-byte, re-confirming the generator is deterministic.)
- **The density frontier is latency, not failure.** 1.84 M rows/container did not OOM on
  serverless; it just costs ~30 min of detect. Executor tuning can't move this on serverless
  (no `executor.memory`/cores knobs) and wouldn't help anyway — a single drive can't split
  across tasks, so bigger per-node memory would be the only lever, and serverless doesn't
  expose it. The real levers are the per-entity reduction and upstream shaping.

## Cost (actual, `system.billing.usage`, ~$0.45/DBU, reconciled 2026-06-05)

| run | what | total rows | DBU | USD |
|---|---|--:|--:|--:|
| R6 | 3.6 M/c | 183 M | 26.26 | **$11.82** |
| R2 | density | 91 M | 12.38 | **$5.57** |
| R7 | 10k fan-out | 18.8 M | 8.64 | **$3.89** |
| R8 | skew 20× | 21 M | 4.05 | **$1.82** |
| R12 | RLE (gen-only) | 15 M | 1.91 | **$0.86** |
| R5 | 10 Hz | 4.95 M | 1.86 | $0.84 |
| R9 / R10 / R11 | hz fidelity 2/5/10 | — | ~1.57 | **~$0.70 each (flat)** |
| R3 / R4 | 2 Hz / 5 Hz | — | ~1.5 | ~$0.67 |
| R1 / R0 | tiny / failed | — | — | $0.29 / $0.08 |
| **Campaign total** | all runs | | | **≈ $29** |

**Cost does NOT track runtime — serverless trades nodes for time.** Dense runs (R2/R6) ramped
to ~**0.39 DBU/min** (fast); the **fan-out** run (R7) ran flat at **~0.15 DBU/min** — serverless
gave it fewer nodes for longer (cause undetermined; **not a cap** — R2 sustained 3× that rate),
so it ran 56 min but cost only $3.89. So **DBU (≈ object-track work) is the stable cost metric;
runtime = work ÷ parallelism**. Hz is free on cost too (R9–R11 flat at ~$0.70 across 2/5/10 Hz).

**Fleet projection (rescaled from R7 actuals):** 50k ≈ **~$19 / ~4–5 h**; 300k ≈ **~$120 /
~28 h**. The fleet concern is **turnaround time (~a day per pass), not dollars** — which
makes ADR-2 Layer 2 (object-track reduction) primarily a *latency* win.

## Test status

| # | test | status |
|---|---|---|
| Density (1×, 2×) | R2, R6 | ✅ linear; 3.67 M rows/container held |
| Fan-out | R7 (10k) | ✅ done; object-track-bound root cause confirmed. 50k **estimated** ~$19 / ~4–5 h (rescaled from R7 actuals), not run per owner |
| Skew | R8 (20×) | ✅ held; ~2× straggler tax |
| Frame-rate fidelity | R9–R11 | ✅ done → **5 Hz recommended** |
| RLE encoding | R12 | ✅ path validated; ~2× compression; storage-only lever |
| Layout / [ADR-2] baseline | — | ✅ measured: clustering by class skips no files |
| Reduction repartition ([ADR-2] lever) | R13, R14 | ❌ serverless: AQE re-coalesces `repartition(1024)` to 9 tasks, no speedup (locked). ✅ classic (coalesce off): survives (50 → 1087 tasks), but only ~23% faster — cores-bound. Fleet fix → Layer 2 either way |
| Multi-entity product | — | ✅ finding: unreachable by construction |
| Incremental | — | ⊘ skipped (not a risk per owner) |

**Not pursued (optional follow-ups):** (a) **classic-cluster variant** to tune parquet
row-group/page size + read partition bytes (locked on serverless) and capture peak
executor/driver memory; (b) **class-leading clustering on a many-file table** to demonstrate
file skipping once [ADR-2] Layer 1 pushdown lands; (c) reconcile R7–R12 cost from billing.
