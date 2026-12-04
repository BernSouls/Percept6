# M57 — status: items 0–1 and Parts A–D shipped, Part 5 DONE (default unchanged), Part 6 launched

Branch `arena/d3dc82c4-percept6`. Every number below is from this tree; the artifacts are named.
Nothing here is a plan for later — each section states what was MEASURED and what it decided.

---

## Item 0 — the splits, frozen (`Topology/m57_splits.json`)

Written once by `work/tools/m57_splits.py`; every later stage reads that file.

| set | n | what it is |
|---|---|---|
| DEV | 32 | the old queries (4 per class) — every development measurement |
| FRESH | 40 | 5 per class × 8 per gap bin (B0, B2, B3, B4, B5), disjoint from DEV, touched once in Part 5 |
| FINAL | 80 | the CLOSE-D queries; HEADLINE = the 48 of them in neither DEV nor FRESH |

The view gap is the repo's own convention (`matching/placement_views`): a label is the unit
direction `(sin a cos b, sin a sin b, cos a)`, and the gap is the great-circle angle between two
views in degrees. Bins: B0 0, B1 ≤15, B2 ≤30, B3 ≤45, B4 ≤65, B5 ≤90, B6 >90.

The **k = 4 stored-view rule** is the repo's own, printed in the file and used by Part 6:
`S = {000-000} ∪ the 3-subset of the non-query views minimising the covering radius over all 41
views`, exhaustive over C(39,3), ties by lexicographic label tuple, score-free. It gives
`k=1 ['000-000'] r=90.0` and `k=4 ['000-000','045-000','066-117','066-243'] r=65.5`.

**Amendment 1** (recorded in the file, made before any FRESH query was scored): FRESH may not use
any of the 16 null-reference objects; the first draft reused 8 of them as objects.

---

## Item 1 — the effective flag table (`Topology/m57_flags.json`)

Read from the running front end, not from `parameters/_text.py`: 24 live switches, 2 repro-only,
1 dead name. Three findings:

* `CHROMATIC_BANK_RESCALE` is a reproduction switch and is now
  **`LEGACY_REPRO_CHROMATIC_BANK_DIV255`** (old spelling kept as a resolved alias; both False).
* **`BINDER_REGIONSHAPE_TEXTURE_BOUNDARY` is declared nowhere and read by nobody.** The M57 bench
  had been setting a dead attribute — one cause of its insensitivity.
* `FE_KEYPOINTS` False, `PLACEMENT_FRAME_KEYPOINT_SIGMA` "matched", `PLACEMENT_DENSE_FIELD/JOIN`
  True, `PLACEMENT_DOOR_DENSE_WIRING` False, `MATCH_OBJECTIVE` "pooled_dice".

---

## Part A — the frame rule, decided on 1,120 real view pairs (`Topology/m57_frame_rule.json`)

Keypoint layer only, 70 objects (car excluded), 8 real view pairs × 70 objects, the same two views
on another instance of the same class as the **matched-gap impostor** arm. Correspondence is
**frame-free** (kind + coherence bin + log2 scale within 1.0, 8 px gate, never the orientation).
Statistic: the axial circular concentration of the frame difference per pair. The shipped
coherence bar applies, and every rule is scored on its own node set AND on the joint set all three
can frame.

| rule | pooled AUC | CI |
|---|---|---|
| smallest | 0.5856 | [0.548, 0.620] |
| matched (shipped) | 0.5862 | [0.548, 0.621] |
| largest | 0.5835 | [0.545, 0.618] |

Paired AUC(largest) − AUC(smallest) = **−0.0021, CI [−0.0089, +0.0044], p = 0.51**.

**The three rules are indistinguishable.** The premise that prompted `matched` — a coarse blur
corrupts fine corners — **was not confirmed**, and the default does not rest on it: it stays on the
design argument (a place is a keypoint at a scale), with the measurement beside it. By gap bin the
frame survives 22° (0.87–0.90) and is chance by 68–90° (0.51) for every rule: the frame does not
drift, it does not transport.

---

## Part B — the place term's designed geometry (`tests/test_m57_place_geometry.py`, 6 tests)

* Position of a dense node is scored in the **place's** frame (bearing = `atan2(offset) − place
  frame`, distance in place-scale units, log-scale ratio). Now stated and pinned: a node's own
  frame cannot reach the geometry.
* The node's own orientation, **relative to the place frame**, is a content slot weighted by its
  **own coherence** (`dense_orientation_weight`, `dense_content_slot_diff`, `dense_pair_credit`).
* Combination is `place_pair_credit`: `position·(1−w) + w·q`, **evidence-weighted, not summed**.
  Summing let a noisy slot dilute a good one (identity recovery: position 0.328, both 0.395);
  weighting by the pair's *agreement* was circular and cost AUC 0.818 vs 1.000.

Identity recovery (AUC identity-vs-neighbour, through the term's own arithmetic):
pear/2 1.0000/0.9995, apple/1 1.0000/0.9989, dog/5 1.0000/0.9999, tomato/1 1.0000/1.0000
(position-only / both). Orientation-only is 0.5000 and is reported as such — a cross of nodes in
one place has four bearings and one orientation field.

Two defects fixed on the way: coherence read by population **index** returned an activity vector
and silently made every node's coherence 0.0 (now read by slot **name**), and the ablation itself
re-implemented the combination (now it calls it).

All 6 tests **fail on the pre-mission tree** (`git archive e87f3f8`) and pass now.

---

## Part C — the ladder, and why the harness was blind (`Topology/m57_ladder.json`)

**The blindness, measured.** `placement_frontend.cell()` re-applied the shipped RECIPE on every
build, and RECIPE carries `PLACEMENT_FRAME_KEYPOINT_SIGMA="matched"`, so every arm was measured as
"matched" whatever it asked for. On pear/2 000-000 the arms `m57_historical` (asked "largest"),
`fix_sigma_matched` and `fix_sigma_finest` all produced 389 `DENSE_IN_PLACE` vectors with the same
digest `d66007b54c1e6f5c`. Fixed: the recipe is applied once per process and the arm's keys win.
After: `largest` `d03fe96d…`/391, `matched` `dc03d470…`/389, `smallest` `3be2c012…`/391. Pinned by
`test_d_the_harness_measures_the_arm_it_names`.

**A real defect the fixed harness exposed.** 611 of 974 `DENSE_IN_PLACE` vectors put the node
more than 2.5 place-supports from the place that owned it (max 96 px against a 2.5 px median
support; one Blob owned 21 nodes over 40 px), so the distance slot's chance gap on a TRUE pair was
9.2 place-scales — no resolution. `PLACEMENT_DENSE_OWNER_MAX_SCALE = 2.5` bounds a place's reach:
after it, 0 vectors are far and the distance spread is 0.19–2.31 place-scales.

**The ladder** (6 DEV queries × 2 same-class impostors × 4 stored views = 72 pairs, 34 min):

| rung | AUC | CI | true vs impostor |
|---|---|---|---|
| identity (0°) | — | — | term 0.9765 (204 places) |
| B4 (49°) | 0.500 | [0.212, 0.803] | 0.324 vs 0.325 |
| B5 (69°) | 0.667 | [0.394, 0.924] | 0.323 vs 0.310 |
| B6 (90°) | 0.576 | [0.364, 0.799] | 0.327 vs 0.323 |

B0/B1/B2/B3 are empty on the k=4 rule and reported empty, not dropped. One pair's raw values
(pear/3 090-022 × pear/2 000-000): **0.1941 → 0.2050** with the content slot, mass 370, 834 content
pairs.

**Where the term dies.** pear/3 against its own stored view, geometry only: **1.0000 at 0°,
0.2980 at 22°, 0.2870 at 49°**. The correspondence is NOT the reason — 1,147 / 1,145 / 1,135 places
are mapped and the place-to-place distance is p50 **0.0 / 35.3 / 55.7 px**. The mapping is stable;
the geometry it is scored on collapses between 0 and 22°. The content frame
(`PLACEMENT_PLACE_FRAME="content"`, the coherence-weighted circular mean of a place's own dense
orientations, vectors rebuilt in it) changes nothing: 0.331 vs 0.335 at 22°.

**The named cause is CONTENT**: what a matched place pair carries does not survive a 22° view
change, so there is nothing for the place frame to be measured against. That is the next fix, and
it is a content-layer job (what a dense node holds), not a frame or correspondence job.

---

## Part D — cleanup

* `perception/observation_2d.py:364` no longer tells a reader that this front end measures
  populations on a `RETINOTOPIC_GRID_DENSITY` sheet — a switch that does not exist here.
* `Topology/m57_read_m57_repaired.jsonl` (51 rows from the half-fixed tree, where every arm was
  one arm) deleted.

---

## Part 5 — DONE: the objective choice, chosen on DEV, measured once on FRESH

`work/tools/m57_part5.py --choose` scores three combinations on **DEV only** over the door
shortlists: `pooled_dice` (shipped), `chance_m56` (frozen null), `chance_m57` (recalibrated null).

* `chance_m57` is the null **recomputed on this tree**: the frozen M56 profile **does not
  reproduce** — 19 of its 23 classes come back, 5 are missing, and only 3 of the 19 agree to 1e-9
  (median |diff| 0.012, max 0.081). The M57 profile is `matching/objective_node_null_m57.json`
  (19 calibrated, `Onset`/`Orientation` uncalibrated, references = the frozen 16).
* **A constraint that cannot be met as written, logged:** FINAL is all 80 objects, so the pool of
  reference objects outside DEV/FRESH/FINAL is **empty** (verified: zero free instances in every
  class). The null's estimator is pinned to flags none of the M57 repairs touch; the frozen
  profile's overlap with the splits is *reported* (7 DEV, 0 FRESH objects) rather than avoided.
* `chance_m56` cannot be scored on today's estimator at all: the frozen profile lacks shared lens
  classes the current front end produces (`ColorBoundary` first). That is a fact about the frozen
  file, not about the objective, and it is reported beside the comparison.

### DEV (768 rows, 89 min, 2 workers) — the choice, frozen before FRESH was opened

| combination | top-1 | AUC | n |
|---|---|---|---|
| `pooled_dice` (incumbent) | 0.21875 | 0.7249 | 32 |
| `chance_m57` (**chosen**) | **0.31250** | **0.7619** | 32 |
| `chance_m56` | unscorable (frozen profile) | — | 0 |

Paired, query-clustered: Δ +0.09375, CI [−0.094, +0.281].

### FRESH (640 rows, 40/40 queries on BOTH arms) — the single look

| combination | top-1 | AUC | n |
|---|---|---|---|
| `pooled_dice` (incumbent) | 0.47500 | 0.7250 | 40 |
| `chance_m57` (chosen) | **0.60000** | **0.7781** | 40 |

Paired, query-clustered: Δ **+0.125**, CI **[−0.025, +0.276]** — the interval **includes zero**.

**The default does not change.** The pre-registered rule required the chosen combination to beat
`pooled_dice` with a CI that excludes zero; it does not, so `MATCH_OBJECTIVE` stays `pooled_dice`
and `matching/objective_node_null_m57.json` ships as an *available* profile, not the default. The
responsible term is named in Part C: **CONTENT** — the place/geometry evidence is null (1.0000 at
0° collapsing to 0.2870 at 49°), so what separates instances is what the nodes carry, not where
they sit; a null that corrects for view chance cannot manufacture that separation, only reweight
it. The point estimate moving the right way on FRESH (+0.125, from +0.094 on DEV) while the CI
still spans zero is the same story: a real but small effect under a 40-query read.

### Two harness defects found by the FRESH read, and fixed

1. **`truth` was `candidate == query`.** A FRESH query is `class/instance-view` while its
   candidates are `class/instance`, so *every* FRESH row was labelled impostor — the first
   complete read showed top-1 **0.0000 for both arms**, which reads like a finding and was the
   label. The rows were **relabelled from the names** (`--relabel`); no row was rescored and no
   query re-picked, so the single look is intact. DEV was unaffected (0 corrections, its queries
   are already `class/instance`), and `summarise()` now **refuses** to report a top-1 for a combo
   with no truth-labelled row instead of printing 0.
2. **A scoring process stops after ~20–24 rows** on this box with no OOM entry and no traceback;
   the worker disappears and the parent then waits in `as_completed` forever (three "silent kills"
   this session were this). The pool now recycles a worker **per row** (`RECYCLE = 1`), which
   removed the failure: memory is flat and the run completes.
3. **Resume counted error lines as work.** The completed set was built from every line on disk, so
   a key whose only line was a killed worker looked done (never retried) while a key with both a
   score and a stale error line was retried forever (408 duplicate lines). A key is now finished
   iff some line for it **holds a score**, and superseded error lines are dropped on exit.
4. `fresh_touched` was written `false` while 1,100 rows were already on disk; it is now set
   *before* the pool is built, and an incomplete read can no longer write numbers — missing
   combos are `null` with `complete: false`.

---

## Part 6 — launched: the read on a copy, k = 1 and k = 4

`work/tools/m57_part6_read.py` copies the tree first (`Topology/m57_part6_copy/`, code only, 1,007
files, verified by sha256 `50fefe08…`, origin recorded in `_m57_origin.txt`) and runs every pair
**from the copy**; `--in-copy` without `M57_WRITE_ROOT` refuses to run, so a read can never write
into the tree it is measuring.

* **Projected cost, printed before launch:** 80 FINAL queries × 8 shortlist cells × 4 stored views
  × 2 arms = 5,120 view-pairs at the measured ~30 s ⇒ **42.7 core-hours / 21.3 wall-hours at 2
  workers**, k = 1 arm ≈ 1.8 h (smoke: 14 rows at ~95 s/query).
* **Why it cannot be done on cached graphs:** the dense layer's vectors are a function of the
  front-end switches this read varies, and Part C measured that no cached row in this tree was
  ever built under a second frame rule — a cached graph answers a different question.
* **Checkpoints and heartbeat:** one line per query per arm in `Topology/m57_part6_rows.jsonl`,
  heartbeat every 10 minutes in `Topology/m57_part6_heartbeat.json` (PID alive, CPU seconds, rows
  done, rows in the last 10 minutes, ETA in hours), resume at the first missing query.
* **Headline** = the untouched 48 (in neither DEV nor FRESH), with all 80 reported beside it and
  the overlap marked per row.
* The pool recycles a worker per query for the same reason as Part 5 (`max_tasks_per_child=1`).
