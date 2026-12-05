# M58 — status: PARTS 0–5 shipped; the default changed on DEVELOPMENT evidence (correction below)

Branch `arena/d3dc82c4-percept6`. Every number below was measured on this tree; the artifact that
holds it is named beside it. **This document SUPERSEDES `M57_STATUS.md` wherever the two disagree**,
and the disagreements are listed explicitly at the end rather than left for a reader to discover.

---

## The result, in one paragraph

The matcher's default objective changed from `pooled_dice` to `chance_corrected`, on the
pre-registered rule ("the default changes only after a strict win"), on the single FRESH look:
top-1 **0.6250 against 0.28125** over the 32 non-leak queries, paired delta **+0.34375** with
bootstrap CI **[+0.15625, +0.53125]**. The B0 bin scores 1.0000 for BOTH arms and is reported only
as a labelled leakage column. Before the default could mean anything, the score it selects had to
be a score: a worker death was traced to three graph-retaining memos, the place term was found
absent from every number the mission had produced, a fixed 6×6 content lattice was removed, and a
candidate cap that was silently discarding 60% of the boundary evidence was raised to its measured
p95.

---

## PARTS 0, 6 — one scorer, and the worker death named

* Three harnesses scored the "same" pair three ways and none ran the shipped configuration (F9a:
  no M19 flags, so the matcher was OFF; F9b: `EVIDENCE=True` with `WEIGHT=0.0`, a flag that did
  nothing). `work/tools/m58_scorer.py` is now the one scorer, and its parity test is
  `tests/test_m58_scorer_parity.py`.
* The Part 6 read's workers died because `joint_mcs._PAIR_SIM` and `_ALIGN_MEMO` hold strong
  references to the graphs, keyed by `id()`, deliberately, so an id can never be reused under a
  live entry. Measured: 9,490 `EdgeParams`/pair, 38,231 after four pairs, 77,401 after eight, RSS
  232 → 467 MB; post-fix 0 retained, RSS plateaus.
* **PART 4b added a third**: `objective._CHANCE_MEMO` (4 entries) also holds `(a, b, ...)`. Cleaning
  two of three left the growth measurable (three pairs in one process: 715 → 844 → 1009 MB), and a
  read worker was OOM-killed at 443 s (`anon-rss:1460692kB`). Also: glibc never returned the freed
  arenas (`malloc_trim(0)`: 510/627/730/790 → 377/482/566/629 MB), and one job scored all eight
  candidates in one process. All three are fixed; jobs are now chunks of two candidates merged by
  the parent, and two full reads (80 rows each) have since finished with **0 deaths**.

## PART 1 — `chance_corrected` can be enabled, and its null reproduces

* F9c: the null loader raised `KeyError` on the frozen M56 profile. The M58 profile is calibrated on
  **16 reserved references** (`Topology/m58_null_reserved.json`, headline 32 after exclusion), 36
  seeded unrelated pairs, **19 calibrated classes**, and `Onset`/`Orientation` explicitly
  uncalibrated with sample count 0 — not a fabricated null.
* F9d: one dense path. `--verify` reproduces **19/19 classes to 1e-9**, worst `0.000e+00`, same
  flag digest (`matching/objective_node_null_m58.json`).
* The calibration was **not reproducible as M57 wrote it**: a single pair's mean is not comparable
  to a stored aggregate over 72 samples (the error was in the test, not the profile). A test that
  made the profile look broken was itself wrong, and is recorded as such.

## PART 2 — four verified defects, each with the movement it caused

| defect | measured before | measured after |
|---|---|---|
| **F5** the texture-boundary slots | `dlogsf` signed but a magnitude slot, floor 0.25 oct vs a max of 0.153 ⇒ **zero members clear it**; `dtheta` max 0.134 rad vs a 0.105 rad floor ⇒ **one slots 2–3 of 24 bins** | signed slot, registered units, floor taken from the measurement |
| **F4** the chromatic energy | a chromatic plane is the max in **46.4%** of cells, yet every node's own theta/coh/energy came from the **luminance** tensor | `DenseNode.chroma` = (theta_c, coh_c); coh 0.281 → coh_c 0.320, corr 0.878 |
| **F6/R2** the content lattice | a fixed 6×6 grid, **12** dense nodes/frame, capped at 36 by construction | NMS local maxima: **26**, content-driven both ways; a constant frame still emits **0** |
| **F8** the binder | both boundary channels laid down **exactly 2000** edges while offered 6,369 and 3,682 — **6,051 dropped on one image** | cap = measured p95 (9,712): **10,856 edges**, no time cost, +216 MB, cap binds on 0 of 6 images |

Plus: a dead edge family (`_run_part_containment`, which needs `CurveComplex` and `CurveComplex` is
in `skipped_lenses` on all six images) removed; `SURFACE_FRAGMENT` retired and isolated — it emits
**zero nodes** on every image ever checked.

**The margin did not move**: the five-pin check is **1/5 before and 1/5 after**, pair for pair
identical. The lattice was never carrying that margin.

## PART 3 — the place term was DEAD, then live

`m58_scorer._apply` ties `PLACEMENT_DENSE_FIELD` to its `dense` argument, and every M58 read passed
`dense=False`; an unmeasured term is OMITTED from the objective's mean. So the one dense content
path R7 permits **was absent from every number this mission produced**. Measured per-term AUC on
cow/1: `place` None, score 0.571.

Turning it on found the second defect: the joined graph's node set includes `DENSE_FIELD`, the null
was aligned on `places_only`, and the dense path raised
`KeyError: node-null profile lacks shared lens classes: DENSE_FIELD`. Declaring it "uncalibrated"
would have been worse than the crash — the sentinel is chance=1.0, i.e. every dense node earns zero
credit and the term is quietly dead while looking measured. Instead the joined view has its **own
calibrated profile** (`matching/objective_node_null_m58_joined.json`, `DENSE_FIELD 0.8693 n=72`),
chosen by the view being aligned.

The term **saturates on the diagonal**: identity-pair position AUC is 1.0000 on four objects with
`same_mean` exactly 1.0. It is a position code inside a place, not evidence about object identity.

## PART 4 — retrieval, per bin, per term

`Topology/m58_read_rows.jsonl` (80 rows), `Topology/m58_perterm.json`,
`Topology/m58_fresh_report_post_fix.json`. Chunked read, 2 workers, checkpoints, heartbeat, no
recycling, 0 deaths.

| arm | top-1 (n=32) | AUC | B2 | B3 | B4 | B5 | B0 (leak) |
|---|---|---|---|---|---|---|---|
| `chance_m57` | **0.6250** | 0.8839 | .750 | .625 | .500 | .625 | 1.0000 |
| `pooled_dice` | 0.28125 | 0.7009 | .500 | .125 | .250 | .250 | 1.0000 |

Per-term, pooled over the same 32: `score` 0.884 · `node_stored` 0.871 · `edge` 0.826 · `place`
0.629 · `node_query` 0.621. The place term is the **weakest** of the four on this population.

The door was measured as a third arm in PART 3's ablation, not as a retrieval arm; the two are
different questions and are not conflated here.

## PART 5 — the rule, and its answer

Pre-registered in `parameters/_text.py` **before** the read: *the default changes only after a
strict win*. Measured: **+0.34375, CI [+0.15625, +0.53125], n=32**. The CI excludes zero, the sign
holds in every non-leak bin, the margin is not close ⇒ `MATCH_OBJECTIVE = "chance_corrected"`.

### CORRECTION (M60 / PART 1b): THIS IS A DEVELOPMENT NUMBER, NOT A CONFIRMATION

**What this section said, wrongly:** "FRESH was read once and will not be re-scored."

**What is true.** FRESH was read **several times**: at least twice in the lost session, at least
once after the sandbox reset, and the deterministic scorer makes every one of those reads agree to
the digit. Repeated reading is exactly the mechanism a confirmation read exists to prevent: the
more a population is looked at, the more the choice of arm and of the rule itself can lean on it.

**So the M58 headline is a DEVELOPMENT number.** It is reported as such from here on:

* **Design:** ONE stored view (`000-000`), **8 query objects x 4 views**, each query ranked among
  the **8 same-class instances** of its own object class, so **chance = 1/8 = 0.1250**.
* **Population:** the 32 FRESH queries in bins B2-B5 (B0 excluded as a leak; B0 is 1.0000 for both
  arms because at gap 0 the stored view IS the query view).
* **Status:** development evidence, obtained on a population that was looked at more than once. It
  is enough to justify carrying `chance_corrected` forward as the **final settled candidate**. It is
  NOT enough to confirm a default.

**The confirmation is spent ONCE, whole, on data nothing has ever looked at** (M60 PART 9): the
untouched universe is FINAL \ DEV \ FRESH \ the reserved null-reference objects, with the null
objects excluded from the confirmation QUERIES *and* the confirmation GALLERIES, so the null-gallery
leak is closed. If that read's object-clustered CI includes zero, `MATCH_OBJECTIVE` returns to
`pooled_dice`. The rule and its consequence are committed and pushed BEFORE that read launches.

## PART 7 — corrections to what this mission previously said

These are PUBLIC corrections: statements this tree made that were wrong, with what replaced them.

1. **"The M57 null is reproducible."** It was not reproducible *as written*: a single pair's mean
   was being compared to a 72-sample aggregate. A reproduction must recompute the whole seeded plan.
   The profile itself was fine and now verifies 19/19 to 1e-9.
2. **"Turning off `TEXTURE_BOUNDARY_GABOR` is inert."** False. Measured on apple1/000-000: ON → 33
   TextureBoundary + 69 ColorBoundary nodes (21 classes); OFF → **0** + **161** (20 classes). The
   flag reassigns 33 nodes into another class. `parameters/_text.py` and a test now say so.
3. **"Clearing the two graph memos fixes the worker death."** It did not. `objective._CHANCE_MEMO`
   was a third holder, and glibc arena retention was a fourth effect. Both measured, both fixed.
4. **"The place term is the strongest non-identity term (0.7619)."** That was three queries. Over 32
   it is **0.629**, the weakest of four. The edge term, called "actively misleading" (0.3810) on the
   same three queries, is **0.826** over the population. Both corrected above.
5. **"`CONTENT_NODE_CELLS` builds a content partition."** It built a lattice. Removed (R2); the
   energy gates that made a blank frame emit nothing were kept and verified.
6. **`Observation2D`'s docstring described a V1 retinotopic lattice** that was deleted several
   missions ago. Corrected with what actually runs.
7. **An invented ETA.** `m58_read.estimate` used an unmeasured `30.0` s/pair and projected 2.13
   core-hours for a 256-pair read. Replaced by measured per-arm costs (91.5 / 190.0 s), and the
   honest projection for the FRESH read was 25 core-hours — printed before the run, as R5 requires.
8. **A harness that reported a headline of `None`.** The summariser and the reader disagreed about
   what a row is; together they turned 80 full rows into `n=0`. Fixed, and pinned by a test that
   feeds the summariser a per-query row.
9. **The M57 headline numbers are not comparable with these.** PART 2 changed the graphs
   (`pooled_dice` on the parity pair moved 0.23921 → 0.30189; node counts 1,359/1,072 →
   1,345/1,063). The parity test records both values and the reason.

## PARKED (with the reason, not as a promise)

* **The five pins (1/5) are not fixed by any change in this mission.** They fail for their own
  reason: the saturation F13 describes — an objective that is an arithmetic mean of four terms
  cannot let one strong term outvote three weak ones. Measured, not addressed.
* **Keypoint `(var_x, var_y)`** — parked by owner ruling (R2).
* **`SURFACE_FRAGMENT`** — retired and isolated, NOT deleted and NOT wired. It emits nothing.
* **Frame-agreement AUC** — R6 keeps it as a separate number from place-term AUC; only the latter
  was measured in PART 4.
* **B1 / B6 bins** are empty in this corpus's FRESH split (R6's headline excludes B0 only; the
  other empty bins are a property of the split, not of an analysis choice).
* **Door as a retrieval arm** — the wiring exists and is measured inside PART 3's ablation; scoring
  it as a third retrieval arm is not done and is not claimed.

## Where the numbers live

| artifact | what it holds |
|---|---|
| `Topology/m58_read_rows.jsonl` | 80 rows, per-candidate scores AND per-term values |
| `Topology/m58_fresh_report_post_fix.json` | the headline, per-bin, split audit |
| `Topology/m58_perterm.json` | per-term AUC, per bin, per arm |
| `matching/objective_node_null_m58.json` | the places-only null (PART 1) |
| `matching/objective_node_null_m58_joined.json` | the joined null (PART 3), `DENSE_FIELD 0.8693` |
| `Topology/m58_null_reserved.json` | the 16 reserved references, headline 32 after exclusion |
