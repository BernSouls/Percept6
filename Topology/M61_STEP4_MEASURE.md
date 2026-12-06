# M61 / STEP 4 — THE MASS DEFECTS

Every number measured **before** 4a/4c is on the OLD mass and is labelled `mass: pre-4a` in its own
file. Cross-mass comparison is invalid and is not done anywhere below.

## 4a — THE EDGE CLIQUES (the mass itself)

Source: `work/tools/m61_step4a_before.py` → `Topology/m61_step4a_before.json`.
**32 DEV objects, view `000-000`, one graph each.** `mass: pre-4a`.

**698,648 edges over 32 objects.** The two all-pairs material channels are **56.1% of the entire
edge term**:

| kind | count | share of edge term |
|---|---|---|
| `TEXTURE_BOUNDARY_EDGE` | 243,037 | **34.8%** |
| `BORDER_OWNERSHIP_EDGE` | 148,670 | **21.3%** |
| `SOURCE_FRAME_PLACEMENT` | 105,231 | 15.1% |
| `ORIENTATION_JUNCTION` | 41,412 | 5.9% |
| `ORIENTATION_BEND` | 30,991 | 4.4% |
| `RADIALITY` | 20,892 | 3.0% |
| `CONTOUR_CONTINUITY` | 16,522 | 2.4% |
| — 24 more kinds — | ≤ 13,838 each | ≤ 2.0% each |

Every other measurement in this mission — the colour baseline, the four charges, the gate
diagnostics — was taken while more than half the edge term was these two kinds comparing every
material region with every other within 2.5 × r_scale.

### The defect

Both channels are emitted **all-pairs**, `for i ... for j in range(i + 1, ...)` over the material
regions, with only a `dist > 2.5 * r_scale` cutoff and no neighbour limit
(`orchestration/binder.py`, the material-boundary block). No kind is dropped by the fix.

### The fix — by REUSE, not by a new mechanism

The tree already has the idiom: the contour-landmark block of the same file computes *"local
neighbours by euclidean distance, once per source, sorted, keep the first k"* with
`CONTOUR_LANDMARK_KNN_K`. `Binder._material_clique` is **that same rule** applied to the two
material channels, so the tree keeps ONE k-NN idiom instead of gaining a second.

**Symmetry (A1).** The kept set is the **UNION OF BOTH DIRECTIONS**: an edge survives if *either*
endpoint names the other among its own k nearest. A row-wise top-k would keep `i` as `j`'s
neighbour and drop the reverse, so the same pair would read differently depending on which side was
scored first. The guard `test_the_kept_set_is_symmetric` fails on a row-wise implementation, and a
companion test proves the fixture distinguishes the defect from the fix.

**Material divergence floor.** A boundary between two regions that measure the *same* material is
not a boundary. The emitter already computes the mean divergence `mat`; `MATERIAL_DIVERGENCE_FLOOR`
requires it to clear a threshold before the edge exists at all. Default `0.0` = off.

**Both flags default OFF and the off path is bit-identical**: at `k = 0` the helper returns the
*input list object*, so nothing is allocated or reordered, and two builds of `apple/1` reproduce
**the same 38,571-edge list**. Guards: `tests/test_m61_step4a_clique.py` (7 tests).

Measured after-k numbers, runtime and per-kind AUC: see 4a-AFTER below (pending the per-kind read).

## 4b — FRAME REPEATABILITY AND THE COHERENCE GATE

Source: `work/tools/m61_step4b_frame.py` → `Topology/m61_step4b_frame.json`.
8 objects (one per class), 2 views each, 256 sample points per object on the field built by
`placement_edges.field_angles` — the function the pipeline itself calls.

| class | gate admits | without the gate | **removed by the gate** | median coherence |
|---|---|---|---|---|
| apple | 89/256 | 256 | 65.2% | 0.350 |
| car | 53/256 | 256 | 79.3% | 0.256 |
| cow | 51/256 | 256 | 80.1% | 0.225 |
| cup | 94/256 | 256 | 63.3% | 0.328 |
| dog | 30/256 | 256 | **88.3%** | 0.246 |
| horse | 32/256 | 256 | 87.5% | 0.213 |
| pear | 26/256 | 256 | **89.8%** | 0.258 |
| tomato | 102/256 | 256 | 60.2% | 0.410 |

* **The existing gate removes 60.2% – 89.8% of sampled frames** (median **79.7%**).
* **Every class's MEDIAN coherence (0.213 – 0.410) sits below the 0.50 floor.** The gate is not
  trimming an occasional bad frame; it is refusing the majority of the field, in every class.

### Verdict: the gate does not change — and the reason is a measurement, not a preference

4b says *change gating only if a class measurably fails*. **A class failing means the gate is
removing frames it should have kept** — which would show as bad admitted frames. What is measured
here is the opposite: the gate is removing more than half the field everywhere, and the one class
that survives best (tomato, median coherence 0.410, 60% removed) is still predominantly below the
floor.

The floor was **derived on DEV** from a stratified residual study recorded in the source: at
coherence 0.30–0.50 the frame is wrong more often than the scorer's own 15° band (median residual
14.68°, only 52% within 15°), while at 0.90+ the median residual is 2.12° and 97% are within the
band. **The floor is doing its documented job.** Lowering it would admit exactly the band the
source measured as noise, which is why it is not lowered.

What 4b *does* establish is the cost of the gate at this mass: **most of the field cannot support a
placement frame**, which is a statement about the field, not about the threshold. Recorded as a
parked item for the frame work, not acted on here.

## 4c — PENDING

Per-class null and within-query identity AUC, the role rule (identity carriers vs backbone
edge-only mass), and the recalibration of affected nulls. The role rule is written **from the
measured AUC first**, and no null is lowered: a kind is demoted by rule, never by moving a null.
4c runs after the 4a per-kind read lands, because it must be measured on the NEW mass.
