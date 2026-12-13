# M63-B — FINAL REPORT

Branch `arena/d3dc82c4-percept6`. Mission M63-B: **close the remaining IDs, then measure in
chunks.** All stages A–F complete; bug-fixing/audit work done; bundle re-frozen LAST.

## STAGE A — REGISTER CORRECTIONS — COMPLETE (`f7f0f0a`)

| ID | action | status |
|---|---|---|
| A1 | D21 restored to original subject; chromatic-mask work → NEW ID D23 | DONE |
| A2 | D18 split: gamma-linearization FIXED, constancy DEFERRED | DONE |
| A3 | D8 colour baseline | DELIVERED in Stage E (place AUC 0.6552) |

## STAGE B — INVESTIGATE AND REPORT — COMPLETE (`a9280ff`)

| ID | finding | status |
|---|---|---|
| B1 | Door-recall both denominators | DONE (rankable 87/87=1.0; all 96 query-bins) |
| B2 | CI cluster unit + count — root cause: `ci_object` clustered by CLASS (`q.split("/")[0]`), not full object id | FIXED (B2 root cause) |
| B3 | D14 runtime-bit-identity by measurement | PASS (`m63_b3_d14_bitidentity.json`) |
| B4 | Contour/CurveComplex null movement | DONE |

## STAGE C — PILOT (≤30 min gate) — COMPLETE (`057ecb9`) — GATE PASS

## STAGE D — DEV READ (384 pairs, paired w/ old M4) — COMPLETE

- **D1 (fixed baseline vs old M4):** AUC delta −0.0060, CI [−0.0208, +0.0060], n_qb=45 — no degradation.
- **D1b (clique K=6 vs baseline):** accuracy AUC delta +0.0149; **speed 3.69×, CI [1.3469, 8.1787], n_objects=16** — clears gates. **Fragile: CI lower bound barely clears 1.3.**
- **D2 (corrected):** within-query AUC **0.8952**; top-1 rankable **28/45 = 0.6222**; top-1 all **28/48 = 0.5833** (query-bins; 384 is pair count). Channel AUCs: node_query 0.8603, node_stored 0.8413, edge 0.7937, place 0.6286. Object-clustered AUC CI: [0.8286, 0.9492], n_objects=15.
- **D3 (node-counts + scoring-delta):** 16 DEV query graphs. D14/D18/D23 node counts **identical** to BASELINE (42030) — value-only. D21 **structural** (42030→41511, −519; Contour 641→464, CurveComplex 22→47, Orientation 1584→1217) — null recalibration REQUIRED if D21 ships ON. Scoring-delta (8-pair subset, fixed harness flags): D14/D18/D23 bit-identical on 7/8 pairs (−0.051 on apple/1, value-only); D21 small consistent −0.0013.

## STAGE E — CONFIRM re-measure SECOND LOOK — COMPLETE

768 CONFIRM pairs re-run on the FIXED kernel, paired with old M5 confirm rows.

| metric | value |
|---|---|
| Overall AUC | **0.8736** |
| Per-bin AUC (N/M/F) | 0.9409 / 0.8867 / 0.7931 |
| Door recall (rankable) | **87/87 = 1.0000** at S=8,12,16,32 |
| Door recall (all query-bins) | 96 query-bins, 87 with truth, 9 absent_truth |
| A3 colour baseline (place channel) | **0.6552** |
| Channel AUCs | node_query 0.7718, node_stored 0.7438, edge 0.7931, place 0.6552 |
| Object-clustered CI (full object id) | **[0.8227, 0.9195]**, n_objects=29 |
| Paired delta vs old M5 | **−0.0000**, CI [−0.0004, +0.0003], n=32 — fixed kernel score-identical to old M5 |

Best-of-4 vs single-view: **deferred** per user instruction (results already known from M5.2 Stage B).

## STAGE F — BUNDLE RE-FREEZE (LAST) — COMPLETE (`3edcf7c`)

`Topology/m63_stagef_bundle.json`: 31 files hashed (14 config, 17 artifacts). Final config:
**place wired, clique OFF (RETIRE), charge off.** Full D1–D23 register recorded in the bundle.

## BUG-FIXING / AUDIT WORK

### Audit-flagged harness defects — TESTED (`tests/test_m63_audit_defects.py`, 5 tests)

| defect | fix | test |
|---|---|---|
| charge="exclude" collapse | exclude damps by measured share; exclude ≠ off when abstentions exist | `test_charge_exclude_does_not_collapse_to_off` |
| share damping | a candidate that abstains on everything scores 0 under exclude | `test_charge_exclude_share_damping_zero_when_all_abstain` |
| harness restore ordering (D4) | `_apply_flags` snapshots pre-call state BEFORE mutating P; `_restore` returns pristine | `test_harness_restore_returns_pristine_flags` |
| instance vs class identity | `is_truth` uses instance identity (`object_of` → `apple/1`), not class | `test_is_truth_uses_instance_identity_not_class` |
| M4 sign-inverted CI | `paired_ci(a,b) = mean(b−a)` sign convention pinned | `test_m4_paired_ci_sign_convention` |

Verified: charge exclude ≠ off in all 384 M4 rows (mean −0.2555); M4 Rule 1/2 CI signs correct.

### P0 biological-vision wiring break — FIXED (`88f0315`)

**Defect:** `DENSE_FIELD_CHROMA_EMIT` carried `node.chroma` (theta_c, coh_c) onto the subgraph
as `chroma_of` since M58/F4, but `dense_pair_credit` read ONLY luminance `content` (theta, coh)
— the chromatic channel was computed and stored but **never consumed by scoring**.

**Fix:** `dense_chroma_content_slots` reads `chroma_of`; `dense_chroma_pair_credit` applies the
same axial-agreement arithmetic to chromatic slots; the place term combines the chromatic
credit with the luminance content credit (mean) when measured. The −1.0 sentinel keeps the
**OFF path bit-identical** (verified: pre-edit == post-edit == 0.337026618065307, n_mapped=823).

**Tests:** `tests/test_m63_p0_chroma_wiring.py` (5) — FAIL on pre-fix code.

### GRAPH_STAGE6_RELATIONS

Not a wiring break — a deliberately-OFF registered arm (D21) with properly gated live consumers
(`v4.py:1233`, `binder.py:1489/1497/3350`). Ships inactive by design.

## FOUR CORRECTIONS (Stage D) — APPLIED + COMMITTED

1. **Top-1 "all" denominator:** 28/48 (query-bins), not 28/384 (pairs).
2. **ci_object clustering (B2 root cause):** all object-clustered CIs now cluster by full object
   id (16 DEV / 32 CONFIRM), not class (8). M5 object_clustered_ci n_objects 8→29.
3. **Speedup 1.2993×→3.69× cause:** baseline +159% (D15/D17/D19 front-end fixes) while clique
   −4% — ratio inflated by baseline side. CI lower bound 1.3469 barely clears 1.3 (fragile).
4. **D3 reduction (stated, not silent):** query graph candidate-independent → 16 distinct DEV
   query graphs (not 384 pairs); 21.5 s/query; saves ~11 h.

## KEY RESULTS SUMMARY

- **Final shipped config:** place wired, clique OFF, charge off (M62 frozen, re-confirmed by M63-B).
- **Stage E second-look CONFIRM AUC 0.8736** — the fixed kernel is score-identical to old M5
  (paired delta −0.0000, CI straddles zero), confirming the D3 value-only finding.
- **Door recall 1.0** at all shortlist sizes (rankable denominator) — the door never misses.
- **A3 colour baseline 0.6552** — the place/colour channel is a real but weaker signal.
- **D21 is the only structural arm** (node counts −519); if it ships ON, null recalibration is
  REQUIRED. D14/D18/D23 are value-only (bit-identical node counts, score-identical on 7/8 pairs).
- **P0 chromatic wiring break fixed** with bit-identical OFF path and 5 tests.
- **Bundle re-frozen** with full D1–D23 register and artifact ledger.

## TEST STATUS

- `tests/test_m62_*.py` + `tests/test_m63_*.py`: **all green** (29 M62 + M63 tests).
- New: `test_m63_audit_defects.py` (5), `test_m63_p0_chroma_wiring.py` (5).

## BRANCH TIP

`3edcf7c` (pushed). All M63-B stages complete; no outstanding reads.
