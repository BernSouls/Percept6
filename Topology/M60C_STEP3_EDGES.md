# M60-C / C3 — EDGES: the order-along-chain edge exists, and the curvature edge is local

Evidence: `Topology/m60_features.json` (shipped RECIPE, 8 DEV views). Both edge kinds
are measured, not asserted.

## The diagnosis: a correct relation that no view could contain

`EDGE_BOUNDARY_SUCCESSOR` is exactly the relation C3 specifies — consecutive members of
one chain, `arc_gap` in wavelengths and `turn` in radians, one edge per consecutive pair,
O(n), merging pairs that resolve to the same node ("a node is not its own successor"),
counting `successor|unresolved` instead of inventing a position. It is implemented in
`Binder._run_boundary_successor` and it works.

It was **emitted zero times on every view**. The census over 8 DEV views listed 27 live
edge types and this was not among them, because the call sits inside

```python
if bool(getattr(P, "GRAPH_STAGE6_RELATIONS", False)):   # ships False
    self._run_boundary_attachment()
    self._run_boundary_successor()
    self._run_illusory_inducer()
```

That one flag groups five relations (`BOUNDARY_ATTACHMENT`, `BOUNDARY_SUCCESSOR`,
`ILLUSORY_INDUCER`, and R5's CurveComplex link rule) with three different readiness
states. Flipping it whole would have silently changed what the **CurveComplex lens groups
on** — which is C5's subject, not a placement-edge step.

**The fix is a switch split, not a flip.** `GRAPH_CONTOUR_SUCCESSOR` (ships **True**)
enables R2 alone; the grouped flag keeps its exact old meaning, and the read is
`grouped OR successor`, so the change is strictly additive. `BOUNDARY_ATTACHMENT`,
`ILLUSORY_INDUCER` and R5 stay behind the grouped flag.

## Measured movement

| edge type | before | after | views |
|---|---|---|---|
| `EDGE_BOUNDARY_SUCCESSOR` | **0** | **1,281** | 0/8 → **8/8** |
| `EDGE_CURVATURE_SIGN_CONTINUITY` | 4,343 | **627** | 6/8 → 6/8 |
| live edge types | 27 | **28** | |

No node class moved: all 24 remain live.

## The second defect: a proximity graph wearing a curvature name

The pre-C3 writer walked **every** Contour pair within `2R` and gated on `same_sign`:

```python
chir = q[6] - 4.0                      # the chirality slot, centred
same_sign = (chir_a*chir_b > 0) or (abs(chir_a) < 0.5 and abs(chir_b) < 0.5)
```

The chirality slot `q[6]` is **constant 4.0 on every contour of every view** (measured in
step 1, mode share 1.0000), so `chir` is 0.0, `0>0` is False, and the second clause is
**always true**. The gate rejected nothing. `curv_diff` was identically 0 and `signal` was
a pure `exp(-dist/R)` decay: the edge was a proximity graph with a curvature label, and
its 4,343 edges carried no curvature information at all.

It is now:

1. **Local, not all-pairs** — the `CONTOUR_LANDMARK_KNN_K` (4) nearest landmarks per
   source, so the count is bounded by `k × landmarks` rather than by the pair count. The
   measured 4,343 → 627 is that bound taking effect.
2. **In the source's own TANGENT frame** — the bearing is the displacement measured
   against the source contour's chord direction (read from the chain's ordinal member
   order by `_contour_tangent`, which already existed), taken axially over `[0, π)`.
   This is the "curvature in the object frame" the cortical analogy asks for: the same
   physical arrangement scores the same after the object turns. In the image frame it did
   not.
3. **Honest about abstention** — a contour whose tangent cannot be recovered is skipped
   as a *source* (a bearing needs a frame) but may still be a *target*. Where the
   curvature comparison is unmeasured, the edge is emitted with `curv_diff = None` and the
   slot abstains, rather than fabricating a zero.

## Tests

`tests/test_m60c_c3_edges.py` — 6 tests, all passing:

| test | what it pins |
|---|---|
| `the_successor_switch_ships_on` | on its own switch; the grouped flag keeps its old value |
| `the_successor_edge_exists_on_a_real_view` | **fails on old code** (the count was 0) |
| `the_successor_switch_is_the_thing_that_enables_it` | **mutation check** — switch off, edge gone |
| `the_curvature_edge_is_local_not_all_pairs` | count ≤ `k × landmarks`; all-pairs exceeded it |
| `the_bearing_is_measured_in_the_source_tangent_frame` | bearing moves with the source chord; raw angle is only one of them |
| `a_bearing_is_axial_and_bounded` | `[0, π)` on every quadrant |

## What C3 does NOT do

It does not recalibrate the null — that is C4, and it must be done on the kernel *after*
this change because abstention moved which slots are populated. The confirmation read is
untouched.
