# M60 / PART 2 — THE ACCOUNTING, RE-PUBLISHED UNDER THE SHIPPED RECIPE

**Supersedes the PART 2 table in `M60_LEDGER.md` (closed at `ab18beb`).** That table was measured
on the pre-audit front end, under `--recipe default`, with a 19-class null. It is no longer a
description of the tree. This one is measured with `--recipe shipped` (RECIPE + RECIPE_EXTRA +
`PLACEMENT_DENSE_FIELD` + `PLACEMENT_DENSE_JOIN`, the switches `matching/placement_frontend.py`
actually sets), on restored code, against the **recalibrated** joined null.

Evidence: `Topology/m60_features.json`. Tool: `work/tools/m60_features.py --recipe shipped
--emit --edges`. DEV only, one view per class (8 views), 32 dev queries.

## The headline change

| | old table (`ab18beb`) | this table |
|---|---|---|
| node classes emitted | 22 | **24** |
| `accounted` | 20 | **24** |
| `emitted-but-unscored` | 2 (Onset, Orientation) | **0** |
| `scored-but-uncalibrated` | 0 | **0** |
| `never-emitted` | 0 | **0** |
| edge types with zero emission | 3 retired | **0** |

**Every node class is `accounted` and every edge type emits.** No kind is retired in this table,
because none had to be: the three that were retired in PART 2b (`EDGE_CONTOUR_CONTINUITY`,
`EDGE_ORIENTATION_JUNCTION`, `EDGE_CURVE_CONTAINMENT`) all emit now, and the A5 retraction said so
before this measurement confirmed it.

## Node classes — 24, all `accounted`, all null-covered

| class | views | nodes | null (joined) |
|---|---|---|---|
| Blob | 8/8 | 2351 | 0.8981 |
| CONTOUR_PEAK | 8/8 | 1717 | 0.7755 |
| BoundaryArc | 8/8 | 1446 | 0.8894 |
| BorderOwnership | 8/8 | 791 | 0.9149 |
| Orientation | 8/8 | 735 | 0.8632 |
| ColorBoundary | 8/8 | 668 | 0.8796 |
| ContourFragment | 8/8 | 521 | 0.7677 |
| Surface | 8/8 | 316 | 0.7912 |
| PEAK_CHAIN | 8/8 | 312 | 0.8168 |
| EndStopped | 8/8 | 284 | 0.8752 |
| Contour | 6/8 | 263 | **0.9322** |
| Corner | 8/8 | 257 | 0.8550 |
| TextureBoundary | 8/8 | 245 | 0.8887 |
| Color | 8/8 | 240 | 0.8176 |
| CornerPoint | 8/8 | 236 | 0.8476 |
| RegionShape | 8/8 | 230 | 0.8156 |
| Position | 8/8 | 175 | 0.8989 |
| Texture | 8/8 | 103 | 0.8014 |
| Boundary | 8/8 | 83 | 0.9049 |
| CurveComplex | 6/8 | 58 | **0.9387** |
| IllusoryContour | 7/8 | 27 | **0.6187** |
| Polarity | 8/8 | 24 | 0.7857 |
| Junction | 8/8 | 19 | **0.6218** |
| OrientationPol | **1/8** | **1** | 0.3347 |

### `Orientation` and `OrientationPol`: both CALIBRATED now

The old table had `Orientation` as `emitted-but-unscored` (sentinel null 1.0, earning exactly
0.00). It now emits **735 nodes on 8/8 views** and carries null **0.8632** in the routed profile —
it is inside the kernel and earning credit.

`OrientationPol` is calibrated (0.3347, the most informative null in the set after
`IllusoryContour`) but emits **1 node on 1 of 8 views**. That is the honest state of it: the
calibration is real and the null is usable, but a class that emits once on one view cannot carry
identity for a population. It is reported as sparse, not as dead and not as retired — retiring it
would be the R5 move (deleting a kind because it is inconvenient), and re-weighting it up would be
the other one.

### The four classes below 8/8 views, and why that is not a defect

`Contour` 6/8 and `CurveComplex` 6/8 (both zero on **car** and **cow**), `IllusoryContour` 7/8.
These are cases where the contour lens finds no chain to group on those views — an abstention, which
is the rule (`None`, never a fabricated constant). It is recorded rather than patched, because a
lens that invents a chain to fill a column would be fabricating.

## Edge types — 28, every one emitting, none retired

| edge type | views | count | | edge type | views | count |
|---|---|---|---|---|---|---|
| EDGE_TEXTURE_BOUNDARY | 8/8 | 61961 | | EDGE_PARALLEL | 6/8 | 705 |
| EDGE_BORDER_OWNERSHIP | 8/8 | 37905 | | EDGE_SHARED_BOUNDARY | 8/8 | 680 |
| EDGE_ORIENTATION_JUNCTION | 8/8 | **14062** | | EDGE_ORIENTATION_CONTINUITY | 6/8 | 579 |
| EDGE_ORIENTATION_BEND | 8/8 | 10544 | | EDGE_COLOR_OPPONENT_BORDER | 8/8 | 551 |
| EDGE_RADIALITY | 6/8 | 8036 | | EDGE_CURVATURE_SIGN_CONTINUITY | 6/8 | 536 |
| EDGE_CONTOUR_CONTINUITY | 6/8 | **4431** | | EDGE_SYMMETRY | 5/8 | 505 |
| EDGE_SURFACE_FOLD | 8/8 | 3623 | | EDGE_CONCENTRICITY | 5/8 | 294 |
| EDGE_SPIRALITY | 6/8 | 2570 | | EDGE_JUNCTION_ORIENTATION | 8/8 | 180 |
| EDGE_CONTOUR_ORIENTATION | 8/8 | 1919 | | EDGE_AMODAL_LINK | 5/8 | 147 |
| EDGE_COCIRCULAR | 6/8 | 1618 | | EDGE_CO_LOCATED | 8/8 | 125 |
| EDGE_BOUNDARY_SUCCESSOR | 8/8 | 1281 | | EDGE_DEGREE | 8/8 | 122 |
| EDGE_REGION_CONTENT | 8/8 | 1032 | | EDGE_CURVE_CONTAINMENT | 6/8 | **58** |
| EDGE_JUNCTION_CONTOUR | 6/8 | 1029 | | EDGE_LINE_TERMINATION | 3/8 | 33 |
| EDGE_TOPOLOGY | 8/8 | 710 | | EDGE_CONTACT | 3/8 | 29 |

The three kinds the old table retired as dead are the ones to read closely:

| kind | old | now | what changed |
|---|---|---|---|
| `EDGE_CONTOUR_CONTINUITY` | 0 | **4431** | A2's per-anchor quadrature made the Orientation lens enter its Gabor branch, so there are continuous chains to link |
| `EDGE_ORIENTATION_JUNCTION` | 0 | **14062** | same cause — junctions need oriented chains to join |
| `EDGE_CURVE_CONTAINMENT` | 0 | **58** | needs a `CurveComplex` to contain; C5 fixed the member-anchor unwrap that left the grouping rule receiving zero contours |

`EDGE_CONTACT` (3/8, 29) and `EDGE_LINE_TERMINATION` (3/8, 33) are the two genuinely sparse kinds
left. They are emitted, they are not weighted to zero, and they are not deleted. Reported.

## What is retired in this table

**Nothing.** The PART 2b retirement is withdrawn (`510e1ab`) and the measurement above is why: all
three kinds emit. A retirement can only be re-decided on live inputs, and these are live.

## The one thing this table cannot say

`reaches_score` per class is not a column here. The per-class AUC arm is the expensive one and it
belongs with PART 8's measured layers, where the layers are compared on one baseline (R7). What
this table establishes is the part that must be true first: every kind is emitted, every kind has a
calibrated null, and no kind is dead.
