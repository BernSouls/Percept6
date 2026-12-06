# M61 / STEP 6 — PRE-REGISTRATION (written, committed and pushed BEFORE any STEP 6 read)

Data: `Topology/m61_split.json`. Scan: `Topology/m61_split_scan.json`
(`work/tools/m61_split_scan.py` read **301** files under `Topology/`, including lost and re-run
sessions, and collected every object token and every view token that appears in the same line).

## (a) The split

**Disjoint by OBJECT.** 80 objects in the corpus, **16 are null-reference objects** and are excluded
from **queries AND galleries** in both pools (A3) — `apple/6, apple/8, car/5, car/7, cow/6, cow/10,
cup/5, cup/8, dog/9, dog/10, horse/5, horse/6, pear/5, pear/6, tomato/7, tomato/10`.

That leaves 8 objects per class. Split deterministically by instance number (no sampling, no seed):

* **DEV pool — 32 objects**, instances 1–5 excluding null references: 4 per class in each of the
  8 classes. (`apple/1-4`, `car/1-4`, `car/6`, `cow/1-4`, `cow/7`, `cup/1-4`, `cup/6`, `cup/7`,
  `dog/1-4`, `dog/7`, `dog/8`, `horse/1-4`, `horse/7`, `horse/8`, `pear/1-4`, `pear/7`, `pear/8`,
  `tomato/1-4`, `tomato/8`, `tomato/9` — the exact list is `split` in `m61_split.json`.)
* **CONFIRM pool — 32 objects**, the other 4 per class.
* **No object appears in both pools.** A CONFIRM-pool object is never a DEV query.
* **Confirm-pool objects appearing as DEV gallery candidates: 0.** The DEV read's gallery is drawn
  from the DEV pool only (the existing 8-query DEV set uses apple/1-4 and car/1-4, all DEV objects).

## The never-scored views — and the bin substitution I am forced to make

Each object has 41 views; the scan finds **13–32 never-scored views per object**. But a STEP 6
query view must be never-scored for **every object in the pool**, because the same view label is
used for all candidates in a bin. Intersecting over the pool leaves **12 usable views per pool**,
and their smallest angular gap is **68.0°**:

| bin (the requested one) | measured equivalent | views (pooled, never scored for every pool object) |
|---|---|---|
| ≤30° | **68–92°** | 1 (`066-027` @ 71.3°) |
| ≤45° | **100–135°** | 2 (`068-090`, `090-068`) |
| ≤65° | **160–225°** | 4 (`022-180`, `090-158`, `068-180`, `068-225`) |
| — | **240–350°** | 5 (`090-248`, `022-270`, `066-297`, …) |

**There is no never-scored view within 30° or 45° of any object's stored views.** The corpus's
views are at 0°, ±22.5°, ±45°, ±66–68°, ±90° … on two axes, and every near-front view has been
scored in some earlier mission at some point (the scan withholds a view if *any* file pairs it with
that object). So the requested bins **cannot be filled from clean data**, and I will not fill them
with contaminated views and call them clean.

**Substitution, registered now, before any read:** the bins become the four measured ones above.
The `≤65°` arm is reported as **`68–92°`**, and this is a **smaller** gap than requested — the
hardest bin becomes harder than planned, not easier. Any comparison with an earlier mission's
`≤65` numbers is invalid and will be labelled as such.

## Stage A (runs first)

* Queries: **DEV pool**, one view from each of two bins (`68–92` and `160–225`) — the two bins with
  enough clean views to give a per-bin CI — plus `100–135` where it exists.
* Candidates: **8 per query**, door shortlist S=8, the whole shortlist from the DEV pool.
* **ONE stored view per bin**, the view closest to the bin middle, **the same label for all
  candidates** in that bin.
* Sizing: 32 objects × 3 bins = **96 queries** × 8 candidates = **768 pairs**. At the measured
  ~30–50 s/pair this is **6.4–10.7 h**; at the STEP 5b measured 40 s/pair, **8.5 h**. Stages of
  ≤6 h, chunked, one heavy job at a time (R4).
* Cost order (A5): door shortlist first (S=8 — already the design), matcher only on the shortlist,
  cached graph builds reused across a query's 8 candidates, controls re-score recorded terms rather
  than re-running.

## Stage B (only if Stage A passes its rule)

The 4-view arm on **16 DEV objects** at the **`68–92°`** bin: 16 × 4 views × 8 candidates = 512
pairs, ~5.7 h at 40 s/pair.

## (b) THE RETIREMENT RULE — written before the read

An arm ships **only if all three hold**:

1. **Within-query AUC improves** over its control, with a CI **clustered by OBJECT** (not by pair,
   not by query) that **excludes zero**. 2,000 bootstrap resamples over objects; report the object
   count beside it.
2. **Blank-frame rejection does not degrade.** The control's blank-frame rejection rate is measured
   on synthetic blank frames; an arm that accepts more blank frames than its control is retired
   regardless of AUC.
3. **Absent-truth rejection does not degrade.** Measured as in STEP 5c.e: the score distribution of
   queries whose truth is absent from the gallery must not move *towards* the truth distribution.

An arm that fails any of the three is **retired with that reason recorded, plus a test that keeps
it retired** (`assert not P.<FLAG>` in `tests/test_m61_retired.py`). A tie is a retirement: an arm
that cannot show an improvement is not shipped on the grounds that it might help later.

This rule applies to: the abstention charge (`off` / `delete` / `exclude`), the STEP 5d arm
(`MATCH_KEEP_DISTINCT`), and every STEP 4 flag (`4a` clique limit, `4c` role rule).

## What is NOT measured here

* No CONFIRM-pool object is scored in STEP 6. STEP 7 spends the confirmation once, later.
* The mass changes in STEP 4a/4c; **every number measured before 4a/4c is on the OLD mass** and
  will be labelled `mass: pre-4a` in every report. Cross-mass comparisons are invalid.
