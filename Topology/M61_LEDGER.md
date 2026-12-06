# M61 LEDGER

Branch `arena/d3dc82c4-percept6`. Tip at start of M61: `74814c5`.
**No evaluation reads until Steps 0-5 are done and audited read-only.**

| SHA | unit | outcome | tests |
|---|---|---|---|
| (this) | STEP 0 existence audit | F1 + F3 confirmed; my M60 "self-match leak" OVERTURNED (it was a bug in `m60_p3_colour.py`); every STEP 3/4 item has a WIRE/FIX/BUILD/MEASURE verdict with a quoted grep | — |

## Standing facts

- A query is the object at **090-022** (`QUERY_VIEW`); stored views are 000-000, 045-000,
  066-117, 066-243. A query is never a stored image.
- `EDGE_TEXTURE_BOUNDARY` 61,961 + `EDGE_BORDER_OWNERSHIP` 37,905 = **64.3%** of 155,265 edges.
- `PlacementBundle.load()` refuses (digest drifted) — STEP 8, last.
- M60 numbers to keep until a larger read supersedes them: multi-view top-1 0.25 -> 0.75,
  AUC 0.625 -> 0.893 on 8 queries; 16x budget buys 1e-4; edges added nothing at top-1 on 8.

## Next

STEP 1 — correct the record (fix the colour tool, re-run on 090-022 queries, remove the leak claim).

## STEP 5 — A4 CONFIRMED (mechanism only, no evaluation read)

* Refinement (`_assign`) and the fixed-point prune both read the RAW `matrix`; only the seed read
  the masked `seed_matrix`. Hypothesis confirmed at `alignment.py` (pre-fix seed/refinement/prune).
* Before fix: 2979 rows seen, 2020 abstained (68%), seed changed, score == OFF to the last digit
  (0.4008778757913257).
* After fix: OFF 0.4008778757913257 (bit-identical), ON 0.1730940379986383; mapping 1140 -> 410.
* The layer now acts, but by DELETING abstained nodes, contradicting the written zero-credit rule
  in `matching/correspondence.py`. Pre-existing M60 behaviour, hidden until now. Semantics fork
  D (delete) vs B (zero evidence credit) recorded in `M61_STEP5_RECORD.md`; owner decision needed
  before STEP 6.

## STEP 5b — THE REGISTERED CHARGE, IMPLEMENTED AND MEASURED

* Rule `Topology/M61_STEP5B_RULE.md` was committed and pushed BEFORE any implementation or
  number (R1). The owner rejected both earlier readings (delete / keep-at-zero) as "deletion in
  other clothes" and specified: never delete; abstained nodes and their edges out of numerator
  AND denominator; damp by measured share; scoring-level so all variants come from one alignment.
* Implemented in `matching/objective.py` (the objective IS what the tree scores — `chance_corrected`)
  and `matching/charge_lab.py` (one implementation, called by both). Legacy pooled charge retained
  in `joint_mcs` but NOT relied on for `chance_corrected`.
* **Two invisibility defects were found and fixed**, both the same class as STEP 5 itself:
  1. the charge was applied to the pooled formula while the shipped objective is
     `chance_corrected` — record said 0.088, `score_shipped` returned 0.404;
  2. the objective computed only the SELECTED branch, so `delete` reported `off`'s number.
  Guard `test_the_charge_reaches_the_score_the_harnesses_read` is RED on both (mutations run).
* **VOID READ**: the first DEV read compared 7 of 8 queries with their own image (view resolved
  to `000-000` via a stale `.pyc` carrying an old constant). Recorded in `M61_STEP5B_VOID.md`.
* **Clean read** (`M61_STEP5B_MEASURE.md`): 8 queries / gallery 8 / chance 0.125, 7 rankable
  (apple/2's truth is not in its shortlist), 0 identical pairs, one alignment each.

| arm | top-1 | AUC | r(score, mapped) |
|---|---|---|---|
| off = keep_zero | 0.5714 | 0.8647 | +0.779 |
| delete | 0.4286 | 0.8321 | +0.652 |
| exclude (the rule) | 0.2857 | 0.7519 | +0.623 |

* **Answer to the owner's question: it changes the RANKING, not just the scale** (order differs
  from `off` in 7 of 7 queries). The shipped score couples to mapped-pair count at r = +0.779;
  `exclude` lowers that to +0.623 but costs 0.29 top-1 and 0.11 AUC on 7 DEV queries.
* 68% of A-side rows abstain; mean measured share 0.449 (0.336-0.560). The floor and margin were
  NOT touched (standing rule).
* `MATCH_CORRESPONDENCE_CHARGE` defaults `"off"`, bit-identical; 11 guards pass.
