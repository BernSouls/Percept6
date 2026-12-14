# M64-A — A6 REGISTER RECONCILIATION

Branch `arena/d3dc82c4-percept6`. Every number below is checked against the analysis
JSON in `Topology/`, not transcribed from prose. Where the prose report and the JSON
diverge, the JSON wins and the divergence is flagged.

## 1. D-register true status (D7, D8, D10, D14, D23)

| ID | true status | evidence |
|---|---|---|
| **D7** | **DONE.** | Absent-truth query-bins are recorded in both door-recall denominators (rankable 87/87; all 96 query-bins, 87 with truth, 9 absent-truth). Source: `Topology/m63_stagee_analysis.json` door_recall. |
| **D8** | **DONE (corrected).** | Object-clustered CI on the overall AUC clusters by **full object id** (`0410387`), not class. Stage E CI [0.8227, 0.9195] n_objects=29; DEV CI [0.8286, 0.9492] n_objects=15. Source: `m63_staged_analyze.py` / `m62_metrics.py::ci_object`. |
| **D10** | **DONE — keep_zero DIFFERS from off** (M61 "tie" VOID, now RESOLVED). | DEV: off AUC 0.8952 vs keep_zero 0.7937, delta −0.1016, object-clustered CI [−0.1841, −0.0095], n_obj=15. CONFIRM: off 0.8736 vs keep_zero 0.7652, delta −0.1084, CI [−0.1938, −0.0378], n_obj=29. Source: `Topology/m64_a4_charge.json`. Test `tests/test_m63_d10_keep_zero.py` pins the contract. |
| **D14** | **FIXED; runtime bit-identity verified.** | `ORIENTATION_ELONG_ABSENT_EMIT` arm is value-only: node count identical to BASELINE (42030), score-identical on 7/8 pairs (−0.051 on apple/1 only). B3 measurement PASS (`Topology/m63_b3_d14_bitidentity.json`). Test `tests/test_m63_d14_elongation_arm.py` (FAIL on pre-fix code). |
| **D23** | **NOT-A-BUG.** | `CHROMATIC_WINNER_SYMMETRIC`. max is associative: OFF sequential (L→rg→by) and ON symmetric winner produce identical complex_/phase/simple. 3 proofs in `tests/test_m64_a5_d23.py`. Value-only (node count identical to baseline 42030). |
| **D21** | **DEFERRED.** | `CHROMATIC_WINNER_SYMMETRIC` — the ONLY structural arm remaining. Structural behaviour pinned by `tests/test_m63_d21_chromatic_winner.py` (FAILS on old code, 2 passed). Measuring it needs ~2.5 h null recalibration + ~7 h paired DEV read (~9.5 h, 2-core). User deferred 2026-12-03: not worth the compute now; the arm stays OFF (bit-identical default). |

## 2. Number reconciliation (report prose vs analysis JSON)

### Stage D (DEV, 384 pairs) — `Topology/m63_staged_analysis.json`

| metric | report prose | JSON (authoritative) | verdict |
|---|---|---|---|
| D1a baseline vs old M4 AUC delta | −0.0060, CI [−0.0208, +0.0060] | **obs −0.0032, CI [−0.0159, +0.0095]**, n_qb=45 | **STALE** — report used the pre-B2 (flag-mismatch) run. JSON is the fixed-flag run. No degradation either way. |
| D1b clique accuracy AUC delta | +0.0149, CI [−0.0119, +0.0446] | **obs +0.0095, CI [−0.0095, +0.032]**, n_qb=45 | **STALE** — same pre-B2 run. Fixed-flag value is +0.0095. |
| D1b clique speed (mean) | 3.69×, CI [1.3469, 8.1787] | obs 3.6901, CI [1.3469, 8.1787], n_objects=16 | **MATCHES JSON but INFLATEED** — mean includes the 34507 s outlier (horse/2 vs car/3, bin M). See A1 robust numbers. |
| D2 within-query AUC | 0.8952 | 0.8952 | MATCH |
| D2 top-1 rankable | 28/45 = 0.6222 | 28/45 = 0.6222 | MATCH |
| D2 top-1 all | 28/48 = 0.5833 | 28/48 = 0.5833 | MATCH |
| D2 channel AUCs | node_query 0.8603 / node_stored 0.8413 / edge 0.7937 / place 0.6286 | same | MATCH |
| D2 object-clustered CI | [0.8286, 0.9492], n_objects=15 | [0.8286, 0.9492], n_objects=15 | MATCH |

### Stage E (CONFIRM, 768 pairs) — `Topology/m63_stagee_analysis.json`

| metric | report prose | JSON (authoritative) | verdict |
|---|---|---|---|
| Overall AUC | 0.8736 | 0.8736 | MATCH |
| Per-bin AUC N/M/F | 0.9409 / 0.8867 / 0.7931 | same | MATCH |
| Door recall rankable S=8 | 87/87 = 1.0 | 87/87 = 1.0 | MATCH (but see A3: rankable-only) |
| "A3 colour baseline" (place channel) | 0.6552 | place channel AUC 0.6552 | **RENAMED** — now "place channel AUC" everywhere (A2). The real colour-histogram baseline is A2 (DONE): DEV AUC 0.9429 / CONFIRM 0.9376. Source: `Topology/m64_a2_a3_colour.json`. |
| Channel AUCs | node_query 0.7718 / node_stored 0.7438 / edge 0.7931 / place 0.6552 | same | MATCH |
| Object-clustered CI | [0.8227, 0.9195], n_objects=29 | [0.8227, 0.9195], n_objects=29 | MATCH |
| Paired delta vs old M5 | −0.0000, CI [−0.0004, +0.0003], n=32 | −2.14e-05, CI [−0.0004, +0.0003], n=32 | MATCH (−0.0000 is rounding of −2.1e-05) |

### M4 analysis — `Topology/m62_m4_analysis.json`

| metric | report prose | JSON (authoritative) | verdict |
|---|---|---|---|
| Rule 1 place delta | +0.0063, CI [−0.0159, +0.0317] | obs +0.0063, CI [−0.0159, +0.0317] | MATCH |
| Rule 2 clique delta | +0.0032, CI [−0.0254, +0.0381] | obs +0.0032, CI [−0.0254, +0.0381] | MATCH |

## 3. Tests: FAIL-on-old-code vs pin-existing-behaviour

| test file | role |
|---|---|
| `tests/test_m63_p0_chroma_wiring.py` (5) | **FAILS on pre-fix code** — P0 chromatic wiring break (sentinel −1.0). Proves the fix. |
| `tests/test_m63_audit_defects.py` (5) | **FAILS on old code** for the defects it names (D4 restore-ordering, charge exclude collapse, M4 sign-inverted CI, instance identity, P0 wiring). Pins each audit verdict. |
| `tests/test_m63_d14_elongation_arm.py` | **FAILS on pre-fix code** — pins D14 value-only behaviour. |
| `tests/test_m63_d16_illusory_class.py` | **FAILS on old code** — pins D16. |
| `tests/test_m63_d18_chromatic_gabor.py` | **FAILS on old code** — pins D18 gamma-linearization. |
| `tests/test_m63_d21_chromatic_winner.py` | **FAILS on old code** — pins D21 structural behaviour. |
| `tests/test_m63_d789_ledger.py` | **FAILS on old code** — pins D7/D8/D9 ledger contract. |
| `tests/test_m63_d10_keep_zero.py` | **pins existing contract** — keep_zero ≠ off; passes on current code. |
| `tests/test_m63_d11/d12/d13/d15/d17/d19/d20/d22/d1/d4/d5/d6_*` | **pin existing behaviour** — regression guards, pass on current code. |
| `tests/test_m64_a5_d23.py` (3) | **pins D23 NOT-A-BUG** — proves max associativity; passes on current code. |
| `tests/test_m64_a8_bundle.py` (4) | **FAILS on drift** — bundle refusal on wrong/missing digest; drift-failing by construction. |
