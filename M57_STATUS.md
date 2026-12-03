# M57 — STATUS (Parts 0–4 done; Parts 5–6 not started)

Branch `arena/d3dc82c4-percept6`. Everything below is committed and pushed.

| part | state | last commit |
|---|---|---|
| 0 housekeeping | done (pre-sync stash: none existed) | `e17a576` |
| 1 front-end fixes already started | done | `cdd61c4` |
| 2 §3.2 / §3.3 | done | `25be8dc` |
| 2 §3.4 / §3.8 / §3.9 | done | `9fbeebf`, `223de47` |
| 2 §3.2 rim-vs-window correction, §3.4 wired to the shipped call site | done | `eda7efb` |
| 2 §3.10 content-driven windows | done | `74452bd` |
| 3 the lattice is deleted | done | `82066e9` |
| 4 place term measured, its degenerate slots repaired, its ceiling measured | done | `0712d23`, `6da15d6` |
| 5 recalibration + ONE test on 40 fresh queries | **not started** | — |
| 6 the evaluation | **not started** | — |

## Flags (every fix ON by default; a flag that reproduces an old pin is a test helper only)

| flag | default | what it is |
|---|---|---|
| `CHROMATIC_BANK_RESCALE` | `False` | **test helper**: reproduces the pre-M57 chromatic ruler |
| `TEXTURE_BOUNDARY_GABOR` | `True` | texture-defined boundary enclosure |
| `PLACEMENT_FRAME_KEYPOINT_SIGMA` | `"matched"` | the frame sigma rule that ships (3.5) |
| `FE_KEYPOINTS` | `False` | the keypoint layer of the binder (M6's switch, unchanged) |
| `FIELD_DIVISIVE_THETA_SELECTIVE` | `True` | §3.4: the orientation-selective divisor. On the shipped call site since `eda7efb` |

New §3.10 numbers, all on the shipped path: `CONTENT_WINDOW_ENERGY_FRAC` 0.5,
`CONTENT_WINDOW_MAX_PX` 48, `CONTENT_NODE_CELLS` 6, `CONTENT_CELL_ENERGY_FRAC` 0.30,
`CONTENT_CELL_ENERGY_FLOOR` 0.01, `CONTENT_KEYPOINT_SEP_PX` 8, `CONTENT_NODE_MAX_PER_KIND` 120,
`FE_SOFT_GATE_REACH_PX` 24.

## What each section changed, and the test that fails without it

* **3.2** keypoint sigma ladder and NMS separation scale with `front_end_scale`; the end-stopped
  lens's NMS window scales while its rim does not (the rim is a border guard, a pixel count).
  Terminations at 256/384/512 px: old 0.70/1.00/2.55 relative → new within 2.0x spread.
  `tests/test_m57_scale_invariance.py` (3).
* **3.3** end-stop strength is continuous from the bump's peak and reaches 1.000 (the old
  `bin/8` writer capped at 0.875). `tests/test_m57_endstop_strength.py` (5).
* **3.4** the divisive divisor is orientation-selective (cross-orientation + co-axial pools at the
  weights the unit table already declared and nothing read). Active channel retains 0.542 of its
  input against 0.196 for the flat pool. `tests/test_m57_divisive_selective.py` (5).
* **3.8** the surface hue slot carries the measured opponent angle, not `lum_diff * 2*pi`.
  `tests/test_m57_surface_hue.py` (3).
* **3.9** polarity is read bilinearly at the anchor's sub-pixel position and the signed value is
  the ON/OFF split. `tests/test_m57_polarity_split.py` (3).
* **3.10** the populations are measured on content windows: keypoints (thinned to the material
  scale), contour flanks, and the energy peak of each coarse content cell, with no node where
  there is no content. `tests/test_m57_content_windows.py` (5).
* **Part 3** the V1 lattice is deleted with its two constants; the two soft-gate reaches that
  were expressed in lattice strides are a length on the object. `tests/test_m57_no_lattice.py` (4).
* **Part 4** the place term's log-scale slot was a hard-coded 0 on every vector, a dense node's
  frame was its place's frame, and a place's scale was one median spacing for all 502 places.
  All three now measure. `tests/test_m57_place_frame.py` (4).

All 35 M57 tests pass; every one of them fails on the old tree (verified against a checkout of
`eda7efb` for the Part 3/4 tests and by `git stash` for the section-2 tests).

## Where the place term is, honestly

AUC on the door's own shortlists, 10 queries, 80 pairs (the truth is scored for the 8 queries
whose shortlist contains it):

```
equal-weight  0.5714 [0.304, 0.821]
mass-weighted 0.5536 [0.286, 0.804]
```

Before the repair: 0.5714 / 0.5536 as well.  The repair made the term's three slots actual
measurements (log-scale chosen/chance 0.611 where it was structurally 0.000), and that did not
move the AUC, because the term's ceiling is inside one frame: on the IDENTITY pair its own
bearing slot recovers only 13% of its chance gap.  A dense node's orientation is an axial Gabor
direction of low coherence; the bearing derived from it is close to uniform.  This is the
measured reason the place term is near chance, and it is not a bug in the term.

## Not done

* **Part 5**: the null recalibration on reference objects outside the evaluation set, the term
  combination chosen on the old 32, and ONE measurement on 40 fresh queries.
* **Part 6**: the full record rebuild (k=1 and k=4, n ≥ 80, per-class top-1/top-5/MRR/AUC with
  CIs, and the largest view gap that still lands).  Projected cost, from the measured 32 s warm
  pair on this machine: 80 queries x 8 candidates x 2 k-values ≈ 1,280 warm pairs ≈ **11.4 hours**
  of one core, and 2 cores are available.  It cannot be done from the cached graphs alone: the
  cached graph is per IMAGE, and every fix in Parts 1–3 changes the graph, so the cache is
  invalidated by construction (the front-end byte-key covers it).
