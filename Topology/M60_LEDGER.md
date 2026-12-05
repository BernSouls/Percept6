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

| `a5fc425` | AUDIT A1: V1 triple travels with the observation (cache eviction fixed); `simple_lum` separated from chromatic quadrature; 7 tests, all 7 fail on old code |
| `b5377aa` | AUDIT A2: abstention over fabrication; rich=False gets real per-anchor quadrature; **17 dead edge kinds restored**; retracts the PART 2b retirement |

## ROUND 2 — THE AUDIT INVALIDATED PART 2, AND THE LEDGER SAYS SO

A read-only audit of HEAD `667acce` found front-end defects that make the PART 2 census describe
a DIFFERENT GRAPH than the one the matcher scores. Its findings are verified at file:line and are
being fixed in order. **The PART 2b retirement is RETRACTED** (A5): it rested on the starved
upstream, not on redundancy.

**A1 — the V1 cache was a one-entry dict that cleared itself, and the settle loop's coarse pass
evicted it.** `peak_lens` then recomputed the contour field from LUMINANCE ONLY, so
CONTOUR_PEAK / PEAK_CHAIN / BorderOwnership / Corner / RegionShape were chroma-blind on every view
despite `CHROMATIC_ORIENTED_BANK=True`. Also: `from_image` overwrote `simple` with chromatic
quadrature, so fixing the cache alone would have leaked rg/by OPPONENCY PHASE into PolarityLens's
ON/OFF split. Both fixed; the triple now travels on the observation and `simple_lum` is separate.

**A2 — the fabrication.** Every non-boundary content region carried placeholder constants
(circularity 1.0, complexity 0.1, roughness 0.0, isotropy 1.0). Boundary and Texture emitted nodes
built from invented values and EDGE_TEXTURE_BOUNDARY compared one fabrication against another.
Placeholders are now None, the accessors are honest, the lenses abstain, and rich=False attaches a
per-anchor sample of the ALREADY COMPUTED quadrature (no extra convolution).

MEASURED on cow1-000-000, before -> after A2:

| node | before | after | | edge kind | before | after |
|---|---|---|---|---|---|---|
| Orientation | 6 | **94** | | EDGE_ORIENTATION_JUNCTION | 0 | **1501** |
| OrientationPol | 0 | **1** | | EDGE_ORIENTATION_BEND | 0 | **1063** |
| Contour | 0 | **24** | | EDGE_CONTOUR_CONTINUITY | 0 | **253** |
| Junction | 0 | **2** | | EDGE_CURVATURE_SIGN_CONTINUITY | 0 | **268** |
| CurveComplex | 0 | **8** | | EDGE_RADIALITY | 0 | **222** |
| Boundary | 15 | 10 | | EDGE_SPIRALITY | 0 | **90** |
| Texture | 10 | 9 | | EDGE_CURVE_CONTAINMENT | 0 | **8** |

17 edge kinds that emitted ZERO now emit. `skipped_lenses` is now EMPTY on this view.

**A correction to this ledger's own history:** the PART 2b section blamed `surround_suppress` for
the orientation thinning, then "exonerated" it by measuring it on a run where only 6 Orientation
detections ever arrived. That exoneration was measured on the starved population and is therefore
worthless. The real cause was the missing per-anchor quadrature on rich=False, which A2 fixed.

## Next

PART 3: the multi-view arm + controls on DEV. Budget first (R3): a one-arm DEV read is **6.76 wall
h at 2 workers** with 3.6 GB free, so it must be staged across turns with per-query checkpoints,
not launched as one job.
