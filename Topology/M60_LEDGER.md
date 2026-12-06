# M60 LEDGER — SHA + what landed + what is next

Branch `arena/d3dc82c4-percept6`. Updated at every step; pushed with every commit.
Read this FIRST after any reset: it says exactly what exists and what does not.

## State at session start

- Base: `c436bab` (M58 complete: default objective `chance_corrected`, 0.625 vs 0.281 on the
  FRESH development read).
- **A reset happened** (third one). Local commits from the prior session were lost; origin held
  `c436bab`, which is the M58 tip. Nothing from M60 existed. Restored to origin per R0.
- Environment rebuilt: `.venv` (numpy 2.4.6, scipy, pillow, pytest) + corpus re-fetched via
  `Topology/fetch_corpus.py --fetch` (8 classes x 10 instances x 41 views verified).

## Log

| SHA | what landed |
|---|---|
| `d41d361` | `Topology/M60_LEDGER.md` opened |
| `e4d5f21` | PART 1a: bundle re-frozen (sigma `matched`, digest `6cba58e75f66`); 6 tests |
| `2901080` | PART 1b: M58 headline relabelled DEVELOPMENT; design + chance 1/8 stated; digest `7b7d2456` |
| `1a3d42e` | PART 2a: `work/tools/m60_features.py` + `Topology/m60_features.json`: 18 node classes, 10 edge types |
| `cd47a47` | PART 2b DIAGNOSIS: root cause of the three dead contour edge kinds found and recorded (`Topology/m60_part2b_root_cause.json`); no behaviour change |
| `3d4ae09` | PART 2b RULE pre-registered BEFORE the read (`Topology/M60_PART2B_RULE.md`) |
| `1cea7c4` | PART 2b fix: `ORIENTATION_SEGMENT` admitted to the family (necessary, NOT sufficient); post-run `RAN_EMPTY` gate; 6 tests, 3 fail on old code |
| `41b10ae` | PART 2b: per-view evidence table tracked (`m60_part2b_views.json`) |
| `1edf953` | PART 2b: orientation-thinning evidence tracked (`m60_part2b_orientation_thinning.json`) |
| `c950dc3` | PART 2b DISPOSITION: three edge kinds retired for scoring, chain measured, link 2 corrected (surround suppression EXONERATED) |
| `3c47e9e` | PART 2c: `Onset`/`Orientation` are emitted-but-unscored (zero credit at 0.95); 4 tests |
| `667acce` | PART 2c: label corrected in the table; `--auc` refuses with reason; 5 tests |

## PART 2b — the diagnosis, in full (this is the finding of the mission so far)

The three edge kinds `CONTOUR_CONTINUITY`, `ORIENTATION_JUNCTION`, `CURVE_CONTAINMENT` were never
emitted by any view. Cause is a **three-link chain**, each link measured:

1. **`_ORIENTATION_FAMILY_CLASSES` omitted `ORIENTATION_SEGMENT`** (`lenses/v2.py`). On 7 of 8 DEV
   class views every Orientation detection is a SEGMENT, so `orientation_representatives()` returned
   `{}`. FIXED (rule item 1). Verified: representatives go 0 -> 6 on cow.
2. **The Orientation lens is thinned ~300x between emission and the graph**: the gabor branch returns
   ~1300-1900 detections (classes `ORIENTATION_GABOR`, `ORIENTATION_RICH_12_5`), but `v1_kept`
   holds **6** Orientation detections on cow and **0** on the other 7 views. `surround_suppress()`
   (non-max within one kind, `THETA_SURROUND_SUPPRESS`) is the standing suspect and is NOT yet
   confirmed. NOT FIXED.
3. **Contour needs >=2 linked segments** (`len(chain) < 2` -> skip) and the lens can only join via
   the binder's `ORIENTATION_CONTINUITY`/`CURVATURE` edges over the survivors of (2). With 6
   survivors or 0, no component reaches 2. NOT FIXED.

So the family fix is **necessary and not sufficient**: Contour emitted 0 nodes after it, and the
pre-registered rule says that outcome is reported, not dressed up. Extra fact this mission: a view
whose Orientation count is 0 does NOT get Contour/Junction skipped, because the declared-input gate
only asks whether `by_k["Orientation"]` is non-empty *at any point in the run* — Orientation
detections DO reach it on the first step. After the fix the post-run gate reports
`Contour:RAN_EMPTY`/`Junction:RAN_EMPTY` instead of silence.

**Regression safety:** the graph is byte-identical before/after the fix on cow (813 nodes, 13233
edges, same per-kind histogram) because nothing new could reach a component of 2. So the fix cannot
move a recognition number until link (2)/(3) is opened, which is why it is pushed ON with movement
stated as ZERO (R1 satisfied: verified correct, movement stated).

`tests/test_m60_part2b_orientation_family.py`: 6 passed; 3 of them FAIL when the SEGMENT entry is
removed (verified by reverting the tuple in place). 4 failures elsewhere in the suite
(`test_m31_wire` x2, `test_m35_bag` x1, `test_section_b` x1, `node-null profile lacks ... X`) are
**pre-existing on clean HEAD `3d4ae09`**, verified by running them with my change stashed.

## PART 2c — the two uncalibrated classes (CLOSED)

`Onset` (8 nodes, 8/8 views) and `Orientation` (6 nodes, 1/8 views) were labelled
`scored-but-uncalibrated` by PART 2a. That label was **wrong**.

An uncalibrated class gets the sentinel null **1.0** (`node_null_levels`), and `corrected_grid`
SKIPS any class whose null is `>= 1 - eps`, so its block stays at the **initialised zero**. Measured
at similarity 0.95 (`Topology/m60_part2c_credit.json`): both earn **exactly 0.00** credit, while all
**20** calibrated classes earn positive (0.34 to 0.87). They occupy grid rows and contribute nothing
at any similarity. Correct label: **emitted-but-unscored**.

`--auc` is implemented as a tested REFUSAL rather than a number: a per-class AUC for a zero-credit
class would measure a scorer the objective never runs, so reporting one would invent it. The switch
names the classes and points at the measurement that answers the question.

## PART 2 — CLOSED. The accounting

**22 node classes**: 20 `accounted` (emitted, null-covered, earn credit), 2 `emitted-but-unscored`
(Onset, Orientation). **No `never-emitted` node class and no `scored-but-uncalibrated` class
remains.**

**10 edge types**: 7 emit on 8/8 views (the two dominant are EDGE_TEXTURE_BOUNDARY 60,623 and
EDGE_BORDER_OWNERSHIP 35,447); EDGE_CONTACT 4/8 (37); EDGE_CURVATURE 1/8 (2). The three contour
kinds (`CONTOUR_CONTINUITY`, `ORIENTATION_JUNCTION`, `CURVE_CONTAINMENT`) emit **0** and are
**retired for scoring with reason** (`Topology/M60_PART2B_DISPOSITION.md`) — they have zero weight
today, so retiring them moves no metric and hides no contribution (not R5).

## Next

PART 3: the multi-view arm + controls on DEV. Budget first (R3): a one-arm DEV read is **6.76 wall
h at 2 workers** with 3.6 GB free, so it must be staged across turns with per-query checkpoints,
not launched as one job.

---

## ROUND 2 LOG (the audit) — SHAs and what each proved

| SHA | unit | measured effect |
|---|---|---|
| `a5fc425` | A1 V1 triple + `simple_lum` | the contour field stops recomputing luminance-only after cache eviction |
| `b5377aa` | A2 abstention + rich=False quadrature | Contour 0→24, Junction 0→2, CurveComplex 0→8, Orientation 6→94, 17 dead edge kinds restored |
| `3dc8cb9` | A3 2-D positions + Polarity place | EDGE_TOPOLOGY 0→76, EDGE_DEGREE 0→17, 26 edge kinds |
| `9ed6519` | A3 measurement tool | census counts by EdgeType, not `edge_params` |
| `edc7b8f` | A4 `--recipe shipped` | nodes 893→1262; Blob 0→205, BoundaryArc 0→169, CornerPoint 0→6 |
| `39591dd` | A4 RECIPE census | **24 node classes / 27 edge types, all live** |
| `510e1ab` | A5 retraction | the PART 2b retirement is WITHDRAWN |
| `0540b96` | A6 places-only null | 24 calibrated incl. Contour 0.9670, Junction 0.6211, CurveComplex 0.9411, Orientation 0.8626, OrientationPol 0.3347 |

### A6 completed in BOTH views

The loader routes on `PLACEMENT_DENSE_JOIN` (True on the shipped tree), so the **joined** profile is
the one the matcher reads. Both are now recalibrated on the post-A1/A2/A3 graph:

| class | places-only | joined (what the matcher reads) |
|---|---|---|
| Contour | 0.9670 | 0.96694 |
| Junction | 0.6211 | 0.62115 |
| CurveComplex | 0.9411 | 0.94092 |
| Orientation | 0.8626 | 0.86352 |
| OrientationPol | 0.3347 | 0.33465 |
| DENSE_FIELD | — | 0.86931 |

25 calibrated, `['T']` uncalibrated. **Every class the RECIPE census emits now has a null.**

### A6's own finding: a high null is a second way to earn nothing

`Contour`'s null is **0.9669**, so a similarity of 0.95 — near-perfect — corrects to exactly
**0.00**. Calibration does not imply the class can be charged: a null close to 1 says the unrelated
aligner already matches this class that well, so a real match carries no information. That is a
property of the class, reported, not a bug to hide. `IllusoryContour` at 0.6187 remains the most
informative class in the set.

### ACCIDENT (two lines, as required)

`244b2e0` was meant to be ledger-only but committed a tree-wide revert, because a baseline run had
put the tree into `git checkout ab18beb -- .` and the following `git add -A` staged it.
Restored in `112a077`; baselines now run in a SEPARATE worktree (`../percept6_baseline`), never by
checking out an old commit in the working tree.

### Regression classification (baseline 68 failed vs audit 77 failed, same machine)

Baseline = pre-audit `ab18beb` in a detached worktree (`../percept6_baseline`), full suite,
**68 failed / 586 passed / 14 skipped / 2 errors**. Audit tree: **77 failed / 597 passed**.
Per-file comparison leaves four files with a delta; re-running them on the audit tree:

| test | why it fails | verdict |
|---|---|---|
| `test_m58_f8_edges::test_curve_complex_is_never_emitted` | it ASSERTED THE DEFECT ("CurveComplex is never emitted") | **correctly obsolete — inverted** |
| `test_m42_node_rule` x3 | replay a frozen M42 record built from the old graph | stale recording, not a lost function |
| `test_m58_scorer_parity::test_score_reproduces_the_recorded_row` | replays a recorded M58 row | stale recording, not a lost function |

No functional regression has been identified: every new failure replays a *recording* made before the
front end changed, which is exactly what the audit's order gate predicts. Re-recording is part of
PART 8's measured layers, not a licence to revert A1-A3.

### CORRECTION LIST — ALL FOUR CLOSED

| # | item | state |
|---|---|---|
| 1 | restore A1-A6 | **done** `112a077`, 33 M60 tests pass |
| 2 | joined null (25 classes, DENSE_FIELD) | **done** `43cc197` — reproduced exactly (SEED fixed) |
| 3 | accident in the ledger, two lines | **done** `da27581` |
| 4 | regression baseline in a worktree | **done** `da27581` — 68 baseline vs 77 audit, no functional regression |

### M60-C CONTOURS — step 1 (MEASURE) and step 2 (LANDMARKS)

Step 1 `5ea2510`: Contour 263 nodes / 6 of 8 views (0 on car and cow), CurveComplex 56.
Only **2 of 7** global slots carry spread -- Contour `length` 0.8182, `mean_theta` 0.3533;
CurveComplex `corner_count` 0.7915, `chirality` 0.7809. **~68% of Contour nodes have
all-neutral curvature** (dog 1.0000, horse 0.9286). AUC deferred to the pair-scoring arm.

Step 2 `7f6b257`: the constant `corner_count` had a measurable cause -- corners were counted
from magnitudes (bin units) against a pi-fraction threshold, which scored AXIS FLIPS (turn
0.0) as corners and discarded every moderate turn. Now counts `turns`. Post-fix `corner_count`
is still 0 corpus-wide because these chains never exceed pi/4; the threshold is **not** lowered.

### THIS SESSION (after the correction list) — M60-C 1-5 closed, M60 3-10 worked

| SHA | unit | measured effect |
|---|---|---|
| `a336815` | **cache defect** | placement Side keyed on the image alone: 2 graphs (2879/1506 nodes), 1 payload |
| `f004310` | M42 re-record | + a real test bug: `_recipe_once` made the RECIPE first-test-only, so the file was order-dependent |
| `49821a8` | M58 parity | 0.301888 -> 0.241376 with the value chain kept |
| `df6eaa7` | **PART 2 re-published** | 24 classes / 28 edge kinds, ALL accounted, ALL calibrated, 0 retired |
| `dfbe319`-`6b102a5` | PART 3b/3e | reference read; controls; colour baseline; **SELF-MATCH LEAK** found |
| `08ec64f` | PART 6 guards | 8 tests; 5 fail without the module |
| `ae091a0`-`3f8c862` | PART 4 | both arms inert; budget-scaling flag was DEAD on every scored path |
| `95d1010` | PART 5 | correspondence layer; OFF bit-identical; 68% rows abstain, score unmoved |
| `ebc1de8` | PART 7 | `DenseNode.chroma` wired (registered class, no emitter, no ranges) |
| `9fc8e6d` | PART 3a rule | multi-view pre-registered before the read |
| (P3a) | **PART 3a measured** | **top-1 0.2500 -> 0.7500**, AUC 0.6250 -> 0.8929 |
| (P8) | PART 8 | no layer ships: top-1 identical with and without edges/place |
| (budget) | blocking experiment | 16x budget still exhausts; score moves 1.0e-4 for 21x runtime |
| (P9) | PART 9a | **the confirmation universe is EMPTY**: FINAL is all 80 objects |

### Open regression question

A full-suite run on the audit tree reports **77 failed, 597 passed, 14 skipped, 2 errors**. A
baseline run on the pre-audit tree (`ab18beb`) is in flight to separate pre-existing failures from
regressions; nothing in the audit is declared clean until that comparison is recorded. The 4
failures known to pre-date the audit are `test_m31_wire` x2, `test_m35_bag` x1 and `test_section_b`
x1; the rest are unclassified.
