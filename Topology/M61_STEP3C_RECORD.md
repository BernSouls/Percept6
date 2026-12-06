# M61 / STEP 3c — LANDMARK REPEATABILITY AND EFFECTIVE MASS (MEASURE ONLY)

Source: `work/tools/m61_step3c_landmarks.py` → `Topology/m61_step3c_landmarks.json`.
8 objects (one per class), 2 views each (`000-000`, `022-090`). No representation change was made.

## The current nulls (cited, not re-measured)

| class | null | source |
|---|---|---|
| **Contour** | **0.93221** | `Topology/M60C_STEP4_CHAIN_NODES.md`, the C4 recalibration (joined view, 36 pairs) |
| **CurveComplex** | **0.93865** | same |

Both were recalibrated when C4's abstention changed the kernel; the null **fell** and that was
reported as a fall, not an improvement. Nothing here moves either null.

## Effective mass per dense slot

| lens class | slots measured / declared | fill |
|---|---|---|
| DENSE_FIELD | 112651 / 112651 | **1.000** |
| CONTOUR_PEAK | 28008 / 28008 | **1.000** |
| Blob | 23605 / 23605 | 1.000 |
| BoundaryArc | 15290 / 15290 | 1.000 |
| COLOR_BOUNDARY | 10656 / 10656 | 1.000 |
| ORIENTATION_GABOR | 10192 / 10192 | 1.000 |
| REGION_SHAPE | 9954 / 9954 | 1.000 |
| BORDER_OWNERSHIP | 6344 / 6344 | 1.000 |
| SURFACE_PATCH | 4438 / 4438 | 1.000 |
| CONTOUR_FRAGMENT | 4172 / 4172 | 1.000 |
| TEXTURE_BOUNDARY | 3904 / 3904 | 1.000 |
| PEAK_CHAIN | 3822 / 3822 | 1.000 |
| **CURVE_COMPLEX** | **3320 / 5500** | **0.604** |
| **CONTOUR** | **4730 / 15768** | **0.300** |

**Two classes carry unmeasured slots and only two.** `CONTOUR` fills **30.0%** of its declared
slots and `CURVE_COMPLEX` **60.4%**; every other lens class fills 100%.

> **CORRECTION (R1.d / F5). The previous sentence here — that the 70%-empty population is what moved
> Contour's null from 0.96694 to 0.93221 in C4 — is WITHDRAWN.** C4 made unmeasured curvature slots
> **ABSTAIN**, so the ~70% empty slots **no longer enter the agreement at all**. The **0.93221** null
> is computed from the **measured slots plus the seven summaries**, and the empty slots contribute
> nothing to it. **Slot fill explains the OLD 0.967, not the current null.** The fall from 0.967 to
> 0.932 is a fall in the measurable population, not a dilution by blanks, and the two must not be
> conflated.

## Named landmarks vs the neutral curvature slots

Over the 8-object sample (`000-000` + `022-090`):

| kind | nodes |
|---|---|
| `CONTOUR_PEAK` | 3501 |
| `PEAK_CHAIN` | 637 |
| `CornerPoint` | 394 |
| `EndStopped` | **0** |
| `ContourFragment` | **0** |

**`EndStopped` and `ContourFragment` emitted ZERO nodes on this sample**, although STEP 0's audit
found them emitting in the census (EndStopped 284, ContourFragment 521 across the wider read). The
difference is the sample and the view: these two are rare kinds, and an 8-object, 2-view sample does
not contain them. That is recorded rather than glossed: **a sample this size cannot measure their
repeatability**, and STEP 3a's extension of `Keypoint` must not assume they are absent from the
corpus — only from this sample.

Identity is therefore carried, where it is carried by landmarks at all, by `CONTOUR_PEAK` +
`PEAK_CHAIN` (4138 nodes) with `CornerPoint` contributing 394 — **not** by the neutral curvature
slots, which are the `CURVE_COMPLEX` population that fills only 60% of its declared slots.

## Landmark repeatability across a gap

Node counts are stable across a 90°-ish view change (2783→2807 apple, 1717→1867 dog, 3010→2800
tomato): **±1–9%**, so the DETECTOR is stable in volume.

**The repeatability the tree can actually use is not measured here and is not claimed.** Landmarks
are view-local node ids; matching them across views is the placement layer's job, and the honest
repeatability number is a proportion of *matched* landmarks, which requires the correspondence —
i.e. the thing this mission is still fixing. The volume stability above is what is established;
a per-landmark identity match rate is left to STEP 4c, where the identity AUC is measured on the
post-4a mass.

## Not done here (recorded so it is not silently assumed)

* **The per-class identity AUC** — STEP 4c, on the post-4a mass. This file does not estimate it.
* **Landmark-level repeatability** — needs the correspondence; see above.
