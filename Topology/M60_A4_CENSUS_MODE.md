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
