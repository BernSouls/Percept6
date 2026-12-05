# M60 PART 2b — DISPOSITION: the contour / junction / containment tier

Written against the pre-registered rule `Topology/M60_PART2B_RULE.md`. Every number
below is measured; the evidence files are named. Nothing here is inferred.

## The three-link chain, each link measured

| link | claim | evidence | state |
|---|---|---|---|
| 1 | `_ORIENTATION_FAMILY_CLASSES` omitted `ORIENTATION_SEGMENT`, so `orientation_representatives()` returned `{}` | `Topology/m60_part2b_root_cause.json`; reps 0 -> 6 on cow after the fix | **FIXED** |
| 2 | Surround suppression does **not** thin Orientation | `surround_suppress`: 6 before -> **6 after** (total 706 -> 203) | **EXONERATED** |
| 3 | The Orientation lens itself emits only **6** detections per view | `v1_raw = {Texture 129, Onset 64, Color 129, Position 129, ContourFragment 120, Boundary 129, Orientation 6}` on cow; 0 on 7 of 8 DEV views | **OPEN** |
| 4 | Contour needs ≥2 linked segments (`_emit_chain`, `len(chain) < 2` -> skip) | code path `lenses/v2.py` step 3 | **BLOCKED by 3** |

An earlier draft of the ledger named `surround_suppress` as the standing suspect for link 2. That
was **wrong** and is corrected here: suppression removes zero Orientation detections. The thinning
is upstream of it, in V1 emission itself.

## Disposition of each of the three edge kinds

All three are **retired from the scored feature set, with reason, not deleted from the code**:

| edge kind | emitter | emitted by any DEV view | disposition |
|---|---|---|---|
| `CONTOUR_CONTINUITY` | Contour lens (needs ≥2 linked segments) | **0** | RETIRED FOR SCORING |
| `ORIENTATION_JUNCTION` | Junction lens (same population) | **0** | RETIRED FOR SCORING |
| `CURVE_CONTAINMENT` | CurveComplex (needs Contour **or** Junction) | **0** | RETIRED FOR SCORING |

**Why retire rather than open.** Opening them requires raising the V1 Orientation population from 6
to enough segments that two can be linked. That population is a property of the V1 emission path
(caps at `lenses/base.py:2621` / `:1288`, channel thresholds `THETA_ACT_*`, and the gabor/rich
selectors), i.e. it is a **V1 representation change**. Per the rule's item 3 such a change needs its
own pre-registered rule and its own DEV measurement; it is not a PART 2b edit, and doing it here
would silently rewrite the V1 tier that every other number in this mission rests on.

**Why this is not R5 ("never delete or down-weight a feature kind to game a metric").** These kinds
contribute **exactly zero** to every score today — they emit no node and no edge, so they have no
weight to reduce and no metric can move either way by retiring them. Retiring them is an
accounting statement ("this is not scored, and here is why"), which is precisely what PART 2 asks
for. It removes no measurement and hides no contribution.

**What stays ON.** The family fix stays shipped: it is verified correct (3 tests fail without it),
it is a genuine defect repair, and its measured movement is **zero** because nothing new can reach a
component of two. Per R2 it is not reverted for failing to move a number; the reason it does not
move one is stated above.

## What a future mission must do to wake this tier

1. Pre-register a rule to raise the V1 Orientation population (which cap, from what to what, and
   what is expected to *not* change).
2. Measure `v1_raw.Orientation` and `v1_kept.Orientation` per DEV view before and after.
3. Only then does the family fix start to matter, because `ORIENTATION_SEGMENT` is one of the
   classes that population would contain.

## Regression tests

`tests/test_m60_part2b_orientation_family.py` — 6 tests. Three fail if `ORIENTATION_SEGMENT` is
removed from the family tuple (verified by reverting the tuple in place and re-running). One asserts
the arity gate still bites, so the bug cannot be "fixed" by deleting the filter. Two assert the
post-run gate reports `RAN_EMPTY` instead of silence.
