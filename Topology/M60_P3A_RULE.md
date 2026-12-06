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

## The known confound, stated before the read

The shortlists contain the query object itself (the leak PART 3b measured). In the **one-view**
arm that leak is total: the truth's image IS the query's image. In the **multi-view** arm the
best view may or may not be the query's own view, so the leak's size differs between the arms
and could flatter either one. Nothing is done about it here — changing the candidate
construction changes every historical number and belongs to its own rule — but the ranks are
reported per query so a reader can see whether the result rests on the self-match.

## Cost, stated before launch (R3)

64 view-pairs for the one-view arm (8 queries x 8 candidates) and 256 for the four-view arm, at
the read runner's own measured 136 s/pair: **3.4 + 13.6 = 17 core-hours, 8.5 wall-hours at 2
workers**. That exceeds the ~6 h staging threshold, so the arm is run in STAGED CHUNKS with
per-query checkpoints pushed as they land, and the one-view reference (already measured,
`Topology/m60_p3_ref_rows.jsonl`) is reused rather than re-read.
