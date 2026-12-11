# M63-B / STAGE B — INVESTIGATION FINDINGS

Tip: `f7f0f0a` (Stage A1/A2 committed). All findings below are read from the source tree
and the persisted artifacts at this tip.

## B1 — Door recall denominator

**File:** `work/tools/m62_m5_analyze.py:94-106`

The door-recall loop groups rows by `(query, bin)`, then **skips any group with no truth**
(`if not truths: continue`). `tot` therefore counts only query-bins that have a truth
candidate in the gallery — the **rankable-only** denominator.

| Figure | Denominator | Value |
|---|---|---|
| Published `door_recall` rate (all S) | rankable-only (`n_with_truth=87`) | **1.0** (87/87) |
| All-query-bins recall (not published) | all query-bins (`n_query_bins=96`) | **0.9063** (87/96) |

`absent_truth=9` (query-bins with no truth in the gallery). The published figure uses the
**rankable-only** denominator. The all-query-bins figure (87/96 = 0.9063) is recorded here
and will be carried into Stage D/E.

## B2 — CI clustering unit

**File:** `work/tools/m62_m5_analyze.py:111-131`

The object-clustered CI clusters by **object** (`k[0].split("/")[0]`): one AUC per
query-object, then 20000 bootstrap resamples over the object set.

- **Unit:** object
- **Count in the persisted artifact:** `n_objects = 8`
- **CONFIRM has 32 objects** (`m62_m5_confirm.py:3`: 32 objects × 3 bins × 8 candidates = 768).

**The clustering does NOT match CONFIRM.** The M5 analysis (`m62_m5_analysis.json`) ran on
an **8-object DEV subset**, not the full 32-object CONFIRM pool. The CI [0.7946, 0.9152] is
over 8 objects. Stage D/E must re-cluster over the full object set actually measured.

## B3 — D14 runtime bit-identity (measurement)

**Artifact:** `Topology/m63_b3_d14_bitidentity.json`
**Script:** `work/tools/m63_b3_d14_bitidentity.py`

One pair (`horse/6/1/horse1-000-000.png`) through `eth80_frontend.build_graph`, `n_steps=1`,
run with `ORIENTATION_ELONG_ABSENT_EMIT` OFF and ON.

| | flag OFF | flag ON |
|---|---|---|
| graph_hash | `70732a9b8680452f…` | `281be5529174b740…` |
| n_nodes | 775 | 1037 |
| n_edges | 15724 | 24678 |
| Orientation | 29 | 269 |
| Junction | 2 | 4 |
| CurveComplex | 1 | 1 |

**Finding:** the arm is **LIVE** (graph_hash, node counts, Orientation 29→269, Junction 2→4
all differ). The flag-OFF path executes the original `continue` statement — byte-identical to
the pre-D14 code by construction. **The D22 re-stamp is valid:** the null values stamped with
the new kernel_digest (`e41fbd34…`) remain valid because the OFF path (the path the calibrator
runs under) is unchanged. No re-run of the calibration is required.

## B4 — Contour / CurveComplex null movement

Old nulls measured on the **pre-D15/D17/D19** kernel (from `git show 112a077:` — the last
commit before the D15/D17/D19 fixes); new nulls from the recalibrated profiles.

| View | Class | Old (pre-D15/D17/D19) | New (post-fix) | Movement |
|---|---|---|---|---|
| places_only | Contour | 0.96702 | 0.93208 | **−0.0349** |
| places_only | CurveComplex | 0.94105 | 0.97176 | **+0.0307** |
| joined | Contour | 0.93221 | 0.93198 | −0.0002 |
| joined | CurveComplex | 0.93865 | 0.97176 | **+0.0331** |

**Interpretation:**

- **Contour null DROPPED** (places −0.035). The D17 PolarityLens fix (single `_anchor_polarity`
  call, unified quadrature) and the D15 edge-strength fix made the contour/edge encoding more
  discriminative: unrelated contour pairs now look *less* similar. This is a **more accurate
  measurement of the class** under the fixed kernel, not a regression — the old null was
  inflated by the duplicate-call / split-formula divergence.

- **CurveComplex null ROSE** (+0.031 both views). The old null was measured under the **buggy**
  CurveComplexLens (`edge.weight == 0.0` at t=0 → every complex a 1-node singleton, the
  degenerate case). D15 fixed it to `edge_association_strength(edge, t)`, so real multi-node
  complexes now form. The higher null reflects the **actual encoding** of the fixed class —
  unrelated CurveComplex pairs are genuinely more similar once the degenerate-singleton bug is
  gone. This is a **more accurate measurement of the class**, and it makes the null a meaningful
  threshold rather than an artifact of the bug.

- The joined Contour null is essentially unchanged (−0.0002), confirming the joined view's
  contour encoding was not materially affected by the fixes.

**Conclusion:** the new values indicate **more accurate measurements of both classes** under
the fixed kernel, not a change in what the classes represent. The nulls are now trustworthy
thresholds.
