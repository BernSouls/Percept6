# M61 / STEP 6 v2 — STAGE B RESULT (DEV, 512 alignments)

Source: `work/tools/m61_step6_stageb.py` → `Topology/m61_step6_stageb_{b1,b2,b3,b4}.json`, merged to
`Topology/m61_step6_stageb.json`. **512 alignments (16 DEV objects × 8 candidates × 4 fixed stored
views), 0 errors, 0 identical-image rejections.** Stage B was entered because Stage A passed.

## Design

4 fixed stored views — `000-000`, `045-000`, `066-117`, `066-243` — on 16 DEV objects (2 per class).
For each query object ONE query view was chosen: the never-scored view whose angular gap to its
**nearest** of the four stored views is closest to the M target (37.5°); every object resolved to
`090-090` at a 35.5° nearest gap. Each of the 8 shortlist candidates was scored against **all four**
stored views, so **best-of-4 and the single-view arm are scored from the same recorded pairs** — the
`000-000` score is a subset re-score and therefore free. No alignment is run twice.

## Result: best-of-4 SHIPS

| arm | within-query AUC | top-1 (rankable) |
|---|---|---|
| single-view (`000-000`) | 0.6571 | 5/15 = 0.3333 |
| **best-of-4** | **0.9714** | **12/15 = 0.8000** |

**Retirement check (object-clustered CI on the AUC delta):** delta **+0.3393**, CI
**[+0.1429, +0.5357]** — **excludes zero**. best-of-4 improves the within-query AUC with an
object-clustered CI excluding zero, and rejection does not degrade (the pairs are identical; only the
score changes). **best-of-4 ships.**

## Per-class (single -> best-of-4 AUC)

| class | single | best-of-4 | delta |
|---|---|---|---|
| apple | 0.2857 | 1.0000 | +0.7143 |
| car | 0.9286 | 0.9286 | +0.0000 |
| cow | 0.7857 | 1.0000 | +0.2143 |
| cup | 0.8571 | 1.0000 | +0.1429 |
| dog | 0.0714 | 0.8571 | +0.7857 |
| horse | 1.0000 | 1.0000 | +0.0000 |
| pear | 0.5000 | 1.0000 | +0.5000 |
| tomato | 0.6429 | 1.0000 | +0.3571 |

best-of-4 helps **6 of 8** classes; car and horse were already at ceiling on the single view. The
gain is largest where the single `000-000` view is weakest (dog +0.79, apple +0.71, pear +0.50) —
i.e. best-of-4 recovers exactly the objects a single stored view cannot rank.

## What this is and is not

* **It is a scoring-level arm**, not a graph/representation change: the four stored views are already
  built; best-of-4 changes only how the matcher combines the four scores (max). No new module, class,
  or edge kind (STEP 0 gate holds).
* **n = 15 rankable** objects in Stage B (16 minus one whose truth is absent from its shortlist). The
  CI is wide but excludes zero decisively.
* **The single-view arm is a re-score of a subset** of the same pairs, so the comparison is paired and
  no alignment difference can wear the gain's name.

## Status

**STEP 6 COMPLETE.** Stage A: baseline `off` ships, all charge arms retire. Stage B: **best-of-4
ships** (object-clustered CI excluding zero). STEP 7 (CONFIRM pool, same per-query view rule) is the
next read.
