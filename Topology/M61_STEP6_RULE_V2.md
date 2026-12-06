# M61 / STEP 6 — RE-REGISTERED (v2). Supersedes the bin table in `M61_STEP6_RULE.md`.

**Written and pushed BEFORE any Stage A read.** The split, the pool sizes and the retirement rule
are unchanged from v1. What changes is the **view assignment**, because v1's was based on a claim
that was wrong.

## What is withdrawn from v1

> **The v1 bins `A_68_92` / `B_100_135` / `C_160_225` / `D_240_350` are WITHDRAWN**, and with them the
> claim that "no clean view exists under 68°". That claim was an artefact of how v1 searched: it
> only looked at the 12 views already pooled for the DEV/CONFIRM split. **Every non-null object has
> never-scored views at ≥22° from its stored views** (`view_gap`, `work/tools/m58_labels.py`); the
> corpus has 41 views per object spanning the full azimuth range.

Nothing measured under the withdrawn bins was ever computed, so nothing is deleted or re-labelled:
the bins simply never produced a number.

## Unchanged

* **32 DEV / 32 CONFIRM objects**, object-disjoint, **4 per class per pool**, ≥4 objects/class/pool.
* The **16 null references are excluded from queries AND from galleries** (A3).
* Every query view must be **never-scored**.
* One confirmation read (STEP 7), spent once.
* The **retirement rule**: an arm ships only if the within-query AUC improves with an
  **object-clustered CI excluding zero** AND blank-frame and absent-truth rejection do not degrade.
  A tie is a retirement.
* Everything is under the **shipped RECIPE** (A2).

## The view rule (this is what changed)

**A query view must be never-scored for ITS OWN object only.** It is not required to be unscored
for other objects — the constraint is about not having been seen, per object.

**The stored view is chosen PER QUERY, not per object:**

1. Candidate stored labels are the set of view labels observed for that object.
2. For a bin with ceiling `G` and target `T`, a label qualifies if
   `view_gap(query_view, label) <= G`, it is **different from the query view**, and it is
   **never-scored for that object**.
3. Among qualifying labels, take the one whose gap is **closest to `T`**; ties break on the label
   string, ascending, so the choice is deterministic.
4. **The SAME label is used for all 8 candidates** in that query's shortlist. A gallery whose
   candidates sit at different views is not a gallery.

| bin | ceiling `G` | target `T` | what it asks |
|---|---|---|---|
| **N** (near) | 30° | 15° | easy-ish, small viewpoint change |
| **M** (mid) | 45° | 37.5° | the middle band v1 could not fill |
| **F** (far) | 65° | 55° | large viewpoint change |

If an object has no qualifying label in a bin, that object/bin is **reported as unfillable with the
reason** (no label within the ceiling / all such labels already scored / only the query view
itself), and the query count for that bin drops. It is **never** filled by loosening the bin.

## Stage A (DEV)

32 objects × 3 bins = **96 queries × 8 candidates = 768 pairs**, in chunks of **≤6 h**.

**Arms, from the same alignment (free):** baseline (all flags off) plus every 5b charge variant
(`off` / `delete` / `exclude`) re-scored from the identical alignment, plus `keep_zero` as a
recorded-rejected arm so the rejection stays measured.

**Re-alignment arms cost ≈8.5 h each.** **At most two are pre-registered here**, because R4 says
one heavy job at a time and the total must be stated first:

| arm | what changes | est. |
|---|---|---|
| **A-4a** | `MATERIAL_CLIQUE_KNN_K` = K chosen by R5 | ≈8.5 h |
| **A-5d** | `MATCH_KEEP_DISTINCT` = 1 at the R3-calibrated margin | ≈8.5 h |

**Total Stage A: ≈17 h of re-alignment on top of ~6.4–10.7 h for the baseline walk.** These two
arms run **only after R3 and R5 are complete**, and are **not** part of the Stage A baseline read.

## Stage B (only if Stage A passes)

**4 fixed stored views** — `000-000`, `045-000`, `066-117`, `066-243` — on **16 DEV objects**.
The query view is chosen **within the bin of the NEAREST of the four** stored views, so that
**best-of-4 and the single-view arm are both scored from the same recorded pairs**; the
`000-000`-only arm is a **re-score of a subset of those pairs** and therefore free.

## Door recall (cheap, colour bag only, no graph build)

At **S = 8, 12, 16, 32** on the same queries, per class. This bounds what any matcher arm can
reach: with the S=8 door the maximum achievable top-1 is **27/32 = 84.4%**, because 5 of the 32
DEV queries do not have their truth in an 8-candidate shortlist at all.

## What is reported, per arm and per bin

top-1 **on both denominators** (rankable and all) plus margin-robust at 0/0.005/0.01; within-query
AUC; **pooled AUC, labelled as pooled**; per-query gap table; rejection behaviour (blank frame,
absent truth, all-impostor); the **colour baseline** (the door's own ranking); **edge-scrambled**
and **nodes-only** controls; **mapped-count baseline**; and **per-channel and per-kind normalised
AUCs**.

## Per node class

The **matched-above-null counts** for landmark repeatability, split by **true vs impostor pair**.

## Cost order (unchanged, A5)

Shortlist S=8 → matcher only on the shortlist → cached graphs → controls re-score recorded terms.
If over budget, **speed work comes first**, never a smaller sample.
