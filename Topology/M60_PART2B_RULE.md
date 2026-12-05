# M60 PART 2b — PRE-REGISTERED RULE: the orientation family list

**Written and pushed BEFORE any measurement of the change.** Commit order is the evidence.

## The defect

`lenses/v2.py:516`

```python
_ORIENTATION_FAMILY_CLASSES = (
    "ORIENTATION", "ORIENTATION_POL", "ORIENTATION_GABOR",
)
```

`ORIENTATION_SEGMENT` is absent. On the DEV views **every** Orientation detection is
`ORIENTATION_SEGMENT`, so `orientation_representatives()` (`lenses/v2.py:521`) returns `{}`.
`ContourLens` builds its continuity graph `G_c` from those representatives and therefore emits
0 nodes; `JunctionLens` shares the population and also emits 0; `CurveComplex` requires
`Contour OR Junction` (`lenses/derived_common.py:411`) and is starved. The three edge kinds
`CONTOUR_CONTINUITY`, `ORIENTATION_JUNCTION`, `CURVE_CONTAINMENT` consequently cannot be emitted
by any view.

Evidence: `Topology/m60_part2b_root_cause.json` (one step of each lens, cow1-000-000).

## Why it is a defect and not a design decision

`lenses/base.py:2125-2148` documents `ORIENTATION_SEGMENT` as a **first-class emission mode** of
the Orientation lens ("Multi-segment: ... emit one ORIENTATION_SEGMENT node per segment, arity 4:
theta, arc_len, chain_id, chain_pos"). It is the mode the boundary-polyline path emits. Nothing
in the codebase reads this class as "not a contour candidate": there is no parameter, no comment
and no consumer that excludes it. The family list names the other three and omits this one.

## The rule (decided now, before the read)

1. **Add `ORIENTATION_SEGMENT` to `_ORIENTATION_FAMILY_CLASSES`.** It is a member of the
   orientation family by construction (emitted by the Orientation lens) and passes the arity
   test `len(sigma.quantized) >= 3` that the same helper already applies (its quantized length
   is 4 on every DEV view).
   Rejected alternative: *retire* Contour/Junction/CurveComplex and their three edge kinds.
   Rejected because the paradigm requires contour continuity, junctions and containment to be
   kinds the view shows; retiring them would delete a feature family to avoid a bug (R5/R2).

2. **Also fix the gate blindness.** `missing_inputs()` must not report a lens as fine when its
   declared kind is populated only by detections the lens will discard. After the family fix this
   no longer applies to Contour/Junction, but the reporting gap is real: add a post-run
   **zero-emission** record so a lens that runs and produces nothing is named in
   `skipped_lenses` as `RAN_EMPTY` with its input counts, instead of being silent.

3. **This is a REPRESENTATION CHANGE.** It restructures the scene graph (three node kinds and
   three edge kinds go from 0 to non-zero). Therefore:
   - measurement is on **DEV only** (R4);
   - the change ships **ON** only if it is verified correct and its movement is **stated**
     (R1). A DEV top-1 that goes down does **not** revert it (R2): the diagnosis stands on its
     own, and if a number falls, the finding is *what leaned on the absence*, reported in PART 10.
   - no feature kind, and not the edge term, may be deleted or down-weighted to recover a number
     (R5).

4. **Report, per the pre-registration, before the change is called done:**
   - node counts for Contour / Junction / CurveComplex per DEV view (must go 0 -> >0);
   - emitter counts for `CONTOUR_CONTINUITY` / `ORIENTATION_JUNCTION` / `CURVE_CONTAINMENT`;
   - the same per-kind accounting table as PART 2a, so the previous 18-row table is directly
     comparable;
   - DEV top-1 / AUC of the shipped arm, before and after, both stated;
   - whether any *other* node or edge kind moved, and why.

5. **Regression test that fails on the old code:** a test asserting that an
   `ORIENTATION_SEGMENT` detection is admitted by `orientation_representatives()`, and that a
   graph built from a real DEV view has Contour / Junction / CurveComplex nodes > 0 and at
   least one emitted edge of each of the three kinds. On the old constant the first assertion
   fails, so the test cannot pass by accident.

## Prediction recorded before the read

The fix adds segments as contour candidates. Segments are numerous on these views, so Contour
and Junction node counts are expected to be non-trivial, and the continuity/junction edges are
expected to join segments on the same polyline (chain_id is in the signature). If instead the
counts stay at 0 the fix is incomplete and must be diagnosed further, not declared done.

Whatever the answer, it is reported. Nothing here is conditioned on the number being favourable.
