# M61 / STEP 0 — EXISTENCE AUDIT (the gate: nothing is built before this is pushed)

Tip audited: `74814c5`. Every row below was checked against the code at that SHA, not against a
summary. **F1 and F3 from the brief are CONFIRMED and one M60 claim of mine is OVERTURNED.**

## F1 — confirmed, and it overturns my own M60 "leak" finding

`work/tools/m58_labels.py:89` `QUERY_VIEW = "090-022"`; `work/tools/m58_read.py:148` builds the
query with `LB.query_path(corpus, q)` and enumerates galleries only over
`["000-000", "045-000", "066-117", "066-243"]` (`m58_read.py:217`).

**A query is never a stored image.** The identical-image result I reported in M60 came from
`work/tools/m60_p3_colour.py`, which measured `000-000` on BOTH sides because I wrote it to use
`LB.image_path(..., view="000-000")` for the query. It was a bug in that one tool, not a property
of the corpus or the protocol. STEP 1 corrects it.

## F3 — confirmed

`PlacementBundle.load()` refuses: the bundle's pinned digest has drifted from the tree. STEP 8
re-freezes it last, once the code is stable.

## STEP 3 — the mechanisms

| # | item | exists in code? | emits at runtime? | gated by | consumed by the scorer? | calibrated null? | VERDICT |
|---|---|---|---|---|---|---|---|
| 3a | signed (ON/OFF) blob polarity | **NO** — `lenses/keypoints.py:491` `alog = np.abs(log)`, and `Keypoint` (`keypoints.py:228`) has fields `kind,x,y,scale,theta,coherence,resp,var_x,var_y,dim,sharp_*,curv_*` and **no sign** | n/a | n/a | n/a | n/a | **EXTEND** the existing record + signature. No new module. |
| 3a | opponent-colour landmarks (rg/by) | **PARTIAL** — opponent energy exists for boundaries (`ColorBoundary`, 668 nodes/8 views) and ON/OFF polarity exists for orientation (`OrientationPol`, `Polarity`), but **no keypoint is detected on opponent energy** | ColorBoundary yes; keypoint-on-opponent **no** | `FE_KEYPOINTS` for keypoints | ColorBoundary accounted, OrientationPol calibrated 0.3347 but emits **1 node / 1 of 8 views** | ColorBoundary 0.8796, OrientationPol 0.3347 | **EXTEND** the keypoint detector to read opponent channels; reuse the existing opponent maps. |
| 3b | figure-ground **gating before matching** | signals **EXIST**: `perception/interior_field.py`, `perception/fragment_ownership.py`, BO log-odds written at `orchestration/binder.py:2863`; consumers are V4 pooling, `placement_pool`, pipeline | yes (BO 791 nodes, 37905 edges) | front-end RECIPE | **NO consumer in `matching/` or `orchestration/`'s matcher weights nodes or edges by figure/ground** — `grep` over `matching/placement_edges.py` and `matching/placement_scorer.py` returns nothing | BorderOwnership 0.9149 | **BUILD the gate on existing signals.** No new signal, no new class. |
| 3c | V4 curvature landmarks | **EXISTS and emits**: `CornerPoint` 236, `EndStopped` 284, `ContourFragment` 521, `CONTOUR_PEAK` 1717, `PEAK_CHAIN` 312; `Contour` 263, `CurveComplex` 58 | yes | front-end RECIPE | accounted | Contour **0.9322**, CurveComplex **0.9387** | **MEASURE, do not build.** The open legs are AUC, repeatability, and effective mass. |
| 3c | effective mass per dense slot | **NO** — `DenseNode.values` has no per-slot mass; the pool is unweighted | n/a | n/a | no | DENSE_FIELD 0.8693 | **MEASURE first**; a mass is only a build if a slot is shown to carry identity. |

## STEP 4 — the defects

| # | item | exists in code? | emits? | gated by | consumed? | null | VERDICT |
|---|---|---|---|---|---|---|---|
| 4a | edge-clique limit (k-NN) | **YES, a k-NN pattern already exists** at `orchestration/binder.py:3243` (`k_nn = CONTOUR_LANDMARK_KNN_K`, default 4) for contour landmarks; the dense pair kinds do **not** use it | n/a | `CONTOUR_LANDMARK_KNN_K` | contour only | n/a | **FIX by reuse**: apply the existing k-NN pattern to TEXTURE_BOUNDARY and BORDER_OWNERSHIP. Counts measured below. |
| 4a | the all-pairs site | `orchestration/binder.py:~3940`: `for i ... for j>i ... if dist > 2.5 * r_scale: continue` — all pairs within a radius | — | — | — | — | confirmed the clique |
| 4b | local-frame coherence gate | **YES** — `matching/placement_edges.py:58` `FRAME_COHERENCE_MIN = 0.50`, abstains at `:174` and `:184`, four sigma rules | yes | parameter | yes | n/a | **NOT A BUILD.** The open question is repeatability across views + the share the gate removes. |
| 4b | frame-relative angles in the binder's edge kinds | to be measured in 4b | — | — | — | — | **MEASURE.** |
| 4c | saturating node content | nulls measured: Contour 0.9322, CurveComplex 0.9387, BorderOwnership 0.9149, Boundary 0.9049, Position 0.8989, Blob 0.8981; OrientationPol 0.3347, Junction 0.6218, IllusoryContour 0.6187 | — | — | — | — | **MEASURE per-class AUC.** A null is a chance level, not an AUC; the AUC is unmeasured. |

## The measured clique, from the tip's own census

`Topology/m60_features.json`: **155,265 edges over the 8 DEV views**, of which

| kind | count | share |
|---|---|---|
| `EDGE_TEXTURE_BOUNDARY` | 61,961 | **39.9%** |
| `EDGE_BORDER_OWNERSHIP` | 37,905 | **24.4%** |

The brief's numbers reproduce exactly. Two kinds are 64.3% of every edge the tree emits.

## STEP 5 — the correspondence layer's inertness

Hypothesis to test first (A4): the abstention mask reaches the **seed**, and refinement and the
final prune re-read the **raw matrix**, so every abstained row is restored. The `>0.0` filters
are at `matching/alignment.py:702` (`_rows_from_candidates`, `>= unmatched_cost and > 0.0`),
`:784` (`v - unmatched_cost > 0.0`), `:853` (`max(0.0, q - unmatched_cost)`), and the fixed-point
prune at `:1567` reads `matrix[idx_a[u]].get(idx_b[v], 0.0)`. **All of them read `matrix`, never
the seed.** VERDICT: **FIX** the mask's reach, then re-measure.

## What is NOT built, by this audit

Nothing in STEP 3 or STEP 4 needs a new module, class or edge kind. 3a EXTENDS an existing
record, 3b BUILDS a consumer over existing signals, 3c/4b/4c MEASURE, 4a FIXES by reusing a
pattern that is already in the file. The two BUILD/FIX items are named as such below and their
absence is proved by the grep quoted in the row.

## The greps that prove the two absences

```
$ grep -rn "figure_ground\|fig_ground\|figure\b" --include=*.py matching/ orchestration/
matching/placement_matcher.py:454   # a docstring about pool_cover
orchestration/binder.py:97,2842,2856,2863,2892   # the BO WRITER, not a matching consumer
→ no matcher-side consumer

$ grep -rn "OrientationPol\|orientation_pol\|polarity" lenses/keypoints.py
→ (no output)
$ grep -n "np.abs(log)" lenses/keypoints.py
491:        alog = np.abs(log)
→ the sign is computed and discarded
```
