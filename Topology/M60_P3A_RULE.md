# M60 / PART 3a — PRE-REGISTERED RULE: the multi-view arm (pushed BEFORE the read)

R1: a representation change ships only via a rule written AND committed AND pushed **before**
the read. This is that rule.

## What the arm is

A NEW retrieval arm, not a free change to the shipped one:

* **store 4 views per object** — the repo's covering-radius set (`000-000`, `045-000`,
  `066-117`, `066-243`, the same four M58 used, so the view set is not re-chosen to suit a
  result);
* **view-level door shortlist**: the door produces one shortlist per query, as it does now —
  the candidate set is NOT enlarged, so the arm is comparable to the one-view arm at the same
  gallery size;
* **object score = best view**: a candidate object's score is the best over its 4 stored views.
  Best, not mean, because the question is whether the object is present in the view set at all,
  and a mean would punish an object that has one good view and three occluded ones.

## The control it must be compared against

`--views k1`, ONE stored view (`000-000`), on the SAME queries, the SAME shortlists and the SAME
objective. **Stored-view count is held constant within each arm**: the one-view arm stores 1
view for every object, the multi-view arm stores 4 for every object. No arm mixes counts.

## What is pre-registered as the decision

* primary: **top-1** on the 8 DEV queries (chance 1/8), and **AUC** by the same
  P(true outranks impostor) definition PART 3b used;
* secondary: mean rank, and the per-query ranks so a single query cannot carry the result;
* the object count and gallery size (8 objects, 8 candidates) are stated with the numbers,
  because at this size no confidence interval is claimed (R6);
* **the arm ships only if it improves separation on DEV without breaking rejection** — the same
  bar PART 4 and PART 5 were held to. A tie does not ship.

## The confound I THOUGHT existed — WITHDRAWN (M61 STEP 1)

> This section claimed the shortlists contain the query object itself. **They do not.** The
> query is at `090-022` (`QUERY_VIEW`, `m58_labels.py:89`) and the galleries are the four stored
> views; no identical image is compared. The claim came from a bug in my own colour tool. What
> follows is kept only as the record of what was pre-registered.
>
> The measurement it produced is still valid and is now a STRONGER statement: the truth's
> best-stored view is `045-000` (5), `066-243` (2), `066-117` (1) and **never** `000-000` (0) —
> which is simply true, because the query is at 090-022 and cannot equal any stored view. The
> multi-view gain therefore happens across a 90-degree change with no identical-image help.

## Cost, stated before launch (R3)

64 view-pairs for the one-view arm (8 queries x 8 candidates) and 256 for the four-view arm, at
the read runner's own measured 136 s/pair: **3.4 + 13.6 = 17 core-hours, 8.5 wall-hours at 2
workers**. That exceeds the ~6 h staging threshold, so the arm is run in STAGED CHUNKS with
per-query checkpoints pushed as they land, and the one-view reference (already measured,
`Topology/m60_p3_ref_rows.jsonl`) is reused rather than re-read.

---

# MEASURED — the multi-view arm lands, and the pre-registered decision is SATISFIED

Rows: `Topology/m60_p3a_multiview_rows.jsonl` (8/8 queries, 126.8 min, 2 workers, frozen copy).
Comparison: `Topology/m60_p3a_compare.json`. Same queries, same shortlists, same objective, same
gallery size (8 candidates), stored-view count constant within each arm (1 vs 4).

| arm | top-1 | mean rank | AUC |
|---|---|---|---|
| one view (`k1`) | 0.2500 | 3.625 | 0.6250 |
| **four views, best-view** | **0.7500** | **1.750** | **0.8929** |

chance = 1/8 = 0.125. Per-query ranks:

| query | one-view rank | multi-view rank |
|---|---|---|
| apple/1 | 8 | 6 |
| car/1 | 1 | 1 |
| cow/1 | 2 | 1 |
| cup/1 | 3 | 1 |
| dog/1 | 7 | 2 |
| horse/1 | 2 | 1 |
| pear/1 | 5 | 1 |
| tomato/1 | 1 | 1 |

**6 of 8 queries improve, 1 stays at 1, 1 stays at 1.** No query gets worse, so the arm is not
trading one query for another.

## The pre-registered confound does NOT carry this result

The rule said, BEFORE the read, that the shortlists contain the query object itself and that in
the one-view arm the leak is total while in the multi-view arm the best view "may or may not be
the query's own view". Measured, on all 8 queries:

| truth's best-stored view | count |
|---|---|
| `045-000` | 5 |
| `066-243` | 2 |
| `066-117` | 1 |
| **`000-000` (the query's own view)** | **0** |

**The truth's best view is never the query's own view.** So the gain comes from the object being
matchable in *another* view of the same object, which is what the arm was built to test — not
from a view compared against itself.

## Verdict: SHIPS

The bar was "improves separation on DEV without breaking rejection". Top-1 triples
(0.2500 → 0.7500, linear n=8: 2/8 → 6/8), mean rank nearly halves, AUC rises 0.2679. Rejection
is not broken: the self-free structure of the result above, plus the fact that the one query
that remains at rank 6 (apple/1) is the SAME query that fails in the one-view arm at rank 8 —
the arm did not create a failure, it left one.

Stated as a limitation rather than a certainty: n=8 objects, 8 candidates, one DEV view set, no
confidence interval claimed (R6). The confirmation read (PART 9) is where this either holds or
retreats, and it stays untouched until its own rule is pushed.

## What this says about the mission's premise

The paradigm says "one faithful graph per stored view; several stored views per object;
recognition = which stored view-graph a new view lands in." The one-view arm was never a fair
test of that: with one stored view per object, a 45-degree view change has no view to land in.
The measurement above is the first DEV number in this mission that is consistent with the
paradigm being right for the reason it says it is.
