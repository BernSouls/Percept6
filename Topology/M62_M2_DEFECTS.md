# M62 / STEP M2 — CODE DEFECTS (synthetic tests first, then fixes)

Each defect below got a **synthetic unit test BEFORE any read**, per the M62 rule. The shipped
scoring path is **unchanged** unless stated — these fixes correct the *instrument* (the read tools
and the emitters' ABSENT handling), so the re-measurement in M4/M5 is on a correct instrument.

## M2a — Clique ranks neighbours by Euclidean distance (F2) — DONE

**Defect (verified, not blind):** `_material_clique` (`orchestration/binder.py`) pruned via
`sorted(others)[:k]` — **integer node id**, not distance. Across viewpoints node ids reflect
detection order, so it kept long-range accidental edges to low-id nodes and dropped the nearest
neighbours. The R5 K-read measured a broken prune (R5 retired, but VOID until this fix).

**Fix:** `_material_clique` now takes `node_positions` and ranks each node's neighbours by
**Euclidean distance** (`_pos_dist`), with **edge salience** (`c[2]`, descending) as the fallback
when a position is missing, and **node id** only as the final deterministic tie-break. The union
of both directions is kept (A1 symmetry preserved). `k <= 0` still returns the input list object
itself (bit-identical OFF path). **Both call sites** (`_run_border_ownership_edge`,
`_run_texture_boundary_edge`) build `node_positions` from the detections' anchor positions and
pass it.

**Tests (`tests/test_m62_clique.py`, 5):** two-cluster fixture drops cross-cluster edges (FAILS on
the old node-id ranking — confirmed the old ranking keeps (1,3),(1,4)); `k=0` identity; invariant
under node-id permutation; `k` prunes a dense graph; salience fallback. **15 passed** (incl. the
existing STEP 4a clique tests).

## M2b — ABSENT slots: never a fabricated value, never scored as agreement (F4) — DONE

**Defects (verified):**
1. The **graph-arm CURVE_COMPLEX** (`lenses/v4.py`) filled empty arc slots with `4.0` (a "flat
   here" claim) while the **direct-detection arm** correctly used ABSENT — inconsistent, and the
   kernel scored the fabricated flat as agreement on both sides.
2. `_canonical_curvature_measurements` (`lenses/derived_common.py`) returned the flat median level
   (`levels//2`) for an **empty contour** (no turns) instead of ABSENT — same fabricated-flat
   problem at the source.
3. The R1.g null reader computed `1-|diff|` over ABSENT (-1e9) slots, so ABSENT-vs-ABSENT read
   `|diff|=0 -> sim 1.0` — a fabricated agreement that inflated the null mean.

**Fixes:** (1) the graph arm writes ABSENT (and `None` continuous) for empty arc slots; (2) the
empty-contour branch and the defensive `best is None` branch return ABSENT (and `None` continuous)
for every curvature slot; (3) the R1.g reader skips ABSENT slots per (node-pair, slot). The kernel
(`matching/placement_kernel.py`) already masked ABSENT correctly — it was the emitters and the
reader that were wrong.

**Tests (`tests/test_m62_absent.py`, 5):** empty contour -> all ABSENT; zero-turn splats -> ABSENT;
a real turn is NOT absent; the null reader skips ABSENT (changes the mean when real slots differ);
registries ABSENT == kernel ABSENT.

## M2c — 5d rows: PRE-CLIP grid, same-class mask, by POSITION (F3) — DONE

**Defect (verified):** `m61_r3_calib.py` called `corrected_grid`, which **clips to [0,1] and zeros
at-chance** — so the "pre-clip" claim in its docstring was false. Below-null cells vanished, making
a row whose bulk is at chance read `empty`. Rows were also keyed by **node id** and carried
**cross-class** cells (0.0 after clipping), polluting the row's median/spread.

**Fix:** added `unclipped_corrected_grid` (`matching/objective.py`) — **no clip, no at-chance
zeroing** (below-null stays negative), **cross-class cells masked to NaN**, no fabricated baseline
for a class with no null. The **shipped `corrected_grid` is unchanged** (scoring is bit-identical).
`m61_r3_calib.py` now uses the unclipped grid, keys rows by **position** (column index), and
applies the **same-class mask** (cross-class excluded from the row).

**Tests (`tests/test_m62_5d_rows.py`, 4):** below-null stays negative; cross-class masked; rows
keyed by position not node id; shipped `corrected_grid` still clips (separate function).

## M2d — R1.g reader: constitutional ranges + circular wrap (F4/M2d) — DONE

**Defect (verified):** the R1.g reader used raw `1-|diff|` on **bin indices**. The kernel computes
`exp(-(d/sigma)^2)` with `sigma = range/3` from the class's constitutional ranges and **circular
wrap** for circular slots (CONTOUR slot 1, cycle 24). Raw `1-|diff|` mis-reads saturation: a
circular slot 23 vs 0 is 1 step (not 23), and a wide-range slot is penalised like a narrow one.

**Fix:** `pair_null` now computes the **kernel's** per-slot similarity — `exp(-(d/sigma)^2)` with
circular wrap and constitutional ranges — and skips ABSENT per (node-pair, slot). The class
ranges/cycle are fetched from `core.registries` per target. NaN slots (fully ABSENT) are reported
as NaN and excluded from the mean/saturation.

**Tests (`tests/test_m62_r1g_reader.py`, 5):** circular wrap reduces distance; range normalisation
widens tolerance; ABSENT skipped; reader matches the kernel formula; different node counts handled.

**Re-run:** `m61_r1g_slots.py` re-run with the fixed reader → `Topology/m61_r1g_slots.json`
(recalibrated Contour/CurveComplex nulls). **Result (21 s, 8 objects at 068-090):**

- **Contour** 27 slots: 22 measured, 5 fully-ABSENT (slots 8, 14, 23, 24, 25 — the curvature
  sequence slots, correctly skipped). 9 saturated (null ~ 1.0): slots 2, 4, 5, 6, 7, 16, 17, 18, 26.
  Slot 1 (circular, the mean orientation) reads null 0.3302 — **not saturated**, the circular wrap
  now reads it correctly (the old raw `1-|diff|` mis-read it).
- **CurveComplex** 44 slots: 39 measured, 5 fully-ABSENT (slots 25, 31, 40, 41, 42). 21 saturated
  (slots 0-2, 4, 10-24, 35, 43) — the count/template/shape slots that agree between unrelated
  objects. Slot 3 (closure) reads null 0.5670 — the one genuinely discriminating slot.

**The VOID on R1.g is lifted** — the nulls are now measured on a correct instrument (ABSENT
skipped, kernel similarity, circular wrap). The saturated slots are a real property of these two
classes (they carry little identity), not a reader artifact.

## M2e — Dead `rev.get(int(u))` line in the R5 tool — DONE

**Defect (verified):** `m61_r5_4aafter.py` had `w = rev.get(int(u))` where `w` was never read and
`rev` was otherwise unused. Removed the dead line and the unused `rev` construction.

## Summary

| sub | defect | fix | tests |
|---|---|---|---|
| M2a | clique ranked by node id | distance (salience fallback, id tie-break), both call sites | 5 |
| M2b | ABSENT fabricated flat / scored as agreement | emitters write ABSENT; reader skips ABSENT | 5 |
| M2c | 5d rows post-clip, node-id, cross-class | unclipped grid, position keys, same-class mask | 4 |
| M2d | R1.g raw 1-|diff| on bins | kernel exp(-(d/sigma)^2) + circular wrap + ranges | 5 |
| M2e | dead `rev.get` line | removed | — |

All M2 tests green (52 total with the M1 metrics/guards). No shipped scoring path changed except
the ABSENT emitters (which only affect unmeasured slots — the fix makes them abstain instead of
fabricate). The `corrected_grid` scoring path is untouched.
