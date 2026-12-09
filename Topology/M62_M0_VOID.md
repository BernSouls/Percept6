# M62 / STEP M0 — STOP AND VOID

Performed first, before any M62 code work or read. The CONFIRM walk was killed and the affected
findings are marked **VOID: tool defect** until redone under the fixed harness.

## What was killed

The **Step 7 CONFIRM baseline walk** (`work/tools/m61_step6_stagea.py --tag cf1 --views
m61_r2_views_confirm.json`), process killed at the user's direction. It had reached query 11/32.

## CONFIRM chunk files — VOID

| file | state |
|---|---|
| `Topology/m61_step6_stagea_cf1.VOID.json` | **VOID.** A partial chunk from the killed run. **Not opened, not analysed.** Renamed with a `.VOID` suffix so it cannot be mistaken for a result. |

**Did anyone look at its results?** No. The only thing read from the CONFIRM walk was the
**progress log** (`work/step7cf1.log`), which prints the query/bin/gap/elapsed line after each query
— a liveness check, not a result. **The CONFIRM JSON was never opened or analysed.** No CONFIRM number
entered any report or ledger.

## Why the CONFIRM walk is void (verified, not assumed)

Two independent tool defects make any CONFIRM (and DEV Stage A/B) number untrustworthy:

1. **F1 — place is None on every pair.** The Stage A/B harnesses call
   `J.joint_mcs(ga, gb, qg.sigs, cg.sigs, placement_images=(qimg, cimg))` **without
   `dense_wiring`** (`work/tools/m61_step6_stagea.py:103`), while the shipped scorer
   (`work/tools/m58_scorer.py:179`) passes `dense_wiring=wiring`. With `dense_wiring=None`,
   `objective.chance_corrected_objective` forces `place_term = None`, so the place channel — 15.1%
   of the graph edges — contributes nothing. `PLACEMENT_DENSE_FIELD`/`PLACEMENT_DENSE_JOIN` are
   already ON; the harness simply dropped the wiring. The M19 matcher (`PLACEMENT_MATCHER_ENABLED`)
   was also never set by the M61 harness.
2. **F5 — one query view for every object.** All 96 DEV and all 96 CONFIRM queries resolved to the
   **single** query view `066-063` (stored labels `090-045`/`090-090`/`045-000`); Stage B resolved all
   16 objects to `090-090`. There is no view diversity, so "per-bin" numbers are three stored labels
   against one pose, not a stratified viewpoint sweep.

## Findings marked VOID: tool defect (until redone)

| finding | prior status | new status | reason |
|---|---|---|---|
| **R5 — the 4a material clique RETIRES** | retired | **VOID: tool defect** | F2: `_material_clique` prunes by `sorted(others)[:k]` — **integer node ID**, not Euclidean distance or salience. The R5 K∈{4,6,8} reads measured a broken prune, so the retirement was reached on a defective instrument. Redone in M2/M4. |
| **R3 — 5d RETIRED** | retired | **VOID: tool defect** | F3: `m61_r3_calib.py` used post-clip `OBJ.corrected_grid`, indexed rows by node ID `grid[int(u)][t]`, and included every cross-lens column, collapsing the row spread (median=MAD=0). The 83.9% cross-class keep was measured on collapsed rows. Redone in M2c/M4. |
| **R1.g — per-slot saturation** | done | **VOID: tool defect** | `m61_r1g_slots.py` computed `1 - |A - B|` on raw circular bin indices including the ABSENT (−1e9) sentinel, producing the negative garbage values; the "measured" flag was also loose. The saturation counts are not trustworthy. Redone in M2d. |

The **R5 cache-key fix and the three pruning guards** are NOT void — they are correct code fixes
(the cache key genuinely moved, the guards genuinely catch the edge-index defect). They stay shipped.
Only the **R5 retirement verdict** is void, because the prune it measured was by node ID.

## What is NOT void

* **R1.e** (the score is the mean of three terms; place is None) — the *observation* that place is
  None is itself the F1 defect, so R1.e's decomposition is correct as a description of the broken
  harness but the place channel was never actually measured. R1.e's "dark by default" framing is
  **removed** (the dense flags are ON; the harness dropped the wiring).
* **R4** (4b frame repeatability, 3c matched counts) — these are structural counts, not score
  channels; they are not affected by F1/F5 and stand, subject to re-confirmation under the fixed
  harness.
* **Stage B best-of-4 gain** (F7) — the multi-view gain is real and cleanly isolated, but it too was
  measured on the single-view plan; it is **re-measured** under the stratified plan in M5, not
  discarded.
