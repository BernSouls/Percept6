# M60 / AUDIT A4 — the census mode, and what it found

## The defect

`work/tools/m60_features.py` ran `eth80_frontend.build_graph` with the **parameters module's
defaults** (`FE_KEYPOINTS=False`, `FE_PLACE_LAYER=False`). The shipped matcher does not run those
defaults: `matching/placement_frontend.py` applies `RECIPE`, which sets `FE_KEYPOINTS=True`,
`FE_PLACE_LAYER=True`, and the matcher enables `PLACEMENT_DENSE_FIELD` / `PLACEMENT_DENSE_JOIN`.

So the PART 2 census described a graph **the matcher never scores**. Its "never-emitted" verdicts
on `Blob`, `BoundaryArc`, `CornerPoint` and `DENSE_FIELD` were true of the default mode and false of
the shipped one.

## The fix

`m60_features.py` takes `--recipe {default,shipped}`. `shipped` applies `RECIPE` + `RECIPE_EXTRA` +
the two dense switches to the parameters module for the duration of the scan and restores them
afterwards; the artifact records which mode produced it (`recipe`, `recipe_switches`).

## Measured, one view (cow1-000-000), default -> shipped RECIPE

| | default | shipped RECIPE |
|---|---|---|
| nodes | 893 | **1262** |
| Blob | 0 | **205** |
| BoundaryArc | 0 | **169** |
| CornerPoint | 0 | **6** |
| Orientation | 94 | **108** |
| EDGE_TOPOLOGY | 76 | **92** |
| EDGE_DEGREE | 17 | **10** |
| EDGE_ORIENTATION_JUNCTION | 1501 | **1935** |
| EDGE_ORIENTATION_BEND | 1063 | **1338** |

The three keypoint classes are the ones the audit named. They were never missing from the shipped
graph; they were missing from the census.

## STILL ZERO UNDER RECIPE: `DENSE_FIELD`, and why

`DENSE_FIELD` remains 0 after the switch, and this is **not** a census bug: the dense layer is not
built by `build_graph` at all. It is joined by `matching/placement_join.py::join()` — the MATCHER's
own path — from `perception.local_difference.dense_field(image)`. `build_graph` has no dense stage,
so no census that calls `build_graph` can ever see a dense node, in any mode.

Consequence for the census: the `DENSE_FIELD` row has to be measured **through the join**, i.e. on
the pair path (`placement_join.join(subgraph, image, sigs, ...)`), not through `build_graph`. That
is a different measurement from a per-view emission census and is recorded as such rather than
being faked into the table. `matching/placement_bag.py:187` already refuses to hand out a
`population='joined'` bundle unless `PLACEMENT_DENSE_FIELD` is on, so the class is live in the
matcher; it is simply not a `build_graph` node class.

## What this does NOT fix

The RECIPE changes **which** nodes exist, so every number measured under the default mode --
including the PART 2 credit table and the null profile it was joined against -- describes the
default graph. The null recalibration (A6) must therefore be run under the SHIPPED recipe, after
A1-A3 have changed what the lenses emit.

## THE RECIPE-MODE CENSUS (8 DEV class views) — this replaces the PART 2 table

**24 node classes, all live.** The three the default mode called "never-emitted" are among the
largest in the graph:

| node class | views | nodes | null | status |
|---|---|---|---|---|
| Blob | 8/8 | 2351 | 0.9006 | accounted |
| CONTOUR_PEAK | 8/8 | 1717 | 0.7636 | accounted |
| BoundaryArc | 8/8 | 1446 | 0.8916 | accounted |
| BorderOwnership | 8/8 | 791 | 0.9130 | accounted |
| Orientation | 8/8 | 735 | — | **emitted-but-unscored** |
| ColorBoundary | 8/8 | 668 | 0.8778 | accounted |
| ContourFragment | 8/8 | 521 | 0.7697 | accounted |
| Surface | 8/8 | 316 | 0.7860 | accounted |
| PEAK_CHAIN | 8/8 | 312 | 0.8112 | accounted |
| EndStopped | 8/8 | 284 | 0.8769 | accounted |
| **Contour** | 6/8 | 263 | **—** | **emitted-but-unscored** |
| Corner | 8/8 | 257 | 0.8648 | accounted |
| TextureBoundary | 8/8 | 245 | 0.8804 | accounted |
| Color | 8/8 | 240 | 0.8174 | accounted |
| CornerPoint | 8/8 | 236 | 0.8485 | accounted |
| RegionShape | 8/8 | 230 | 0.8080 | accounted |
| Position | 8/8 | 175 | 0.9177 | accounted |
| Texture | 8/8 | 103 | 0.8657 | accounted |
| Boundary | 8/8 | 83 | 0.9244 | accounted |
| **CurveComplex** | 6/8 | 56 | **—** | **emitted-but-unscored** |
| IllusoryContour | 7/8 | 27 | 0.6187 | accounted |
| Polarity | 8/8 | 24 | 0.7788 | accounted |
| **Junction** | 8/8 | 19 | **—** | **emitted-but-unscored** |
| **OrientationPol** | 1/8 | 1 | **—** | **emitted-but-unscored** |

`Onset` is GONE: the A2 `t <= 0` gate removed it, as designed.

**27 edge types, all live.** The three the PART 2b disposition RETIRED all emit:

| edge type | views | count |
|---|---|---|
| EDGE_TEXTURE_BOUNDARY_EDGE | 8/8 | 61961 |
| EDGE_BORDER_OWNERSHIP_EDGE | 8/8 | 37905 |
| **EDGE_ORIENTATION_JUNCTION** | 8/8 | **14062** |
| **EDGE_ORIENTATION_BEND** | 8/8 | **10544** |
| **EDGE_RADIALITY** | 6/8 | **8036** |
| **EDGE_CONTOUR_CONTINUITY** | 6/8 | **4431** |
| **EDGE_CURVATURE_SIGN_CONTINUITY** | 6/8 | **4343** |
| EDGE_SURFACE_FOLD | 8/8 | 3623 |
| **EDGE_SPIRALITY** | 6/8 | 2570 |
| EDGE_CONTOUR_ORIENTATION | 8/8 | 1918 |
| **EDGE_COCIRCULAR** | 6/8 | 1756 |
| EDGE_REGION_CONTENT | 8/8 | 1032 |
| **EDGE_JUNCTION_CONTOUR** | 6/8 | 1029 |
| **EDGE_PARALLEL** | 6/8 | 738 |
| **EDGE_TOPOLOGY** | 8/8 | 710 |
| EDGE_SHARED_BOUNDARY | 8/8 | 680 |
| EDGE_ORIENTATION_CONTINUITY | 6/8 | 579 |
| EDGE_COLOR_OPPONENT_BORDER | 8/8 | 551 |
| EDGE_SYMMETRY | 5/8 | 458 |
| EDGE_CONCENTRICITY | 5/8 | 286 |
| EDGE_JUNCTION_ORIENTATION | 8/8 | 180 |
| EDGE_AMODAL_LINK | 5/8 | 147 |
| EDGE_CO_LOCATED | 8/8 | 125 |
| **EDGE_DEGREE** | 8/8 | 122 |
| **EDGE_CURVE_CONTAINMENT** | 6/8 | 56 |
| EDGE_LINE_TERMINATION | 3/8 | 33 |
| EDGE_CONTACT | 3/8 | 29 |

## What A6 must do, stated now

Four classes now emit and earn **zero credit** because the null profile has no entry for them:
`Contour` (263 nodes), `Junction` (19), `CurveComplex` (56), `OrientationPol` (1) — and
`Orientation` (735) is explicitly uncalibrated. Since the A1/A2 fixes made these classes live,
the null profile is answering a question about a graph that no longer exists. A6 recalibrates, and
until A6 lands **no AUC or credit number is trusted**, per the audit's order gate.
