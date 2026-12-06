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
