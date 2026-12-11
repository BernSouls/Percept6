# M62 / STEP M7 — FINAL STATUS

Branch `arena/d3dc82c4-percept6`. Mission M62: **fix the instrument, then re-measure once.**
This is the final status: existence outcomes, retired/reversed verdicts, voids + why, SHA ledger.

## 1. EXISTENCE OUTCOMES (what exists and its state)

| artifact | state | what it is |
|---|---|---|
| `work/tools/m62_harness.py` | SHIP | the single shared harness (M1) — all M4/M5 arms run through it |
| `work/tools/m62_metrics.py` | SHIP | shared AUC/CI metrics |
| `work/tools/m62_m4_dev.py` | SHIP | M4 DEV re-measure tool |
| `work/tools/m62_m4_analyze.py` | SHIP | M4 analysis (rules 1–3) |
| `work/tools/m62_m5_confirm.py` | SHIP | M5 CONFIRMATION read tool |
| `work/tools/m62_m5_analyze.py` | SHIP | M5 analysis tool |
| `work/tools/m62_m5_stageb.py` | SHIP | M5.2 Stage B CONFIRM tool (best-of-4) |
| `work/tools/m62_m5_stageb_analyze.py` | SHIP | Stage B analysis (fixed: uses `score`, not `score_off`) |
| `work/tools/m62_m6_bundle.py` | SHIP | M6 re-freeze bundle (SHA ledger) |
| `tests/test_m62_*.py` | GREEN (53) | M1/M2/M3 tests |
| `Topology/m62_pilot.json` | DONE | M1c pilot (place 24/24 — F1 fixed) |
| `Topology/m62_m4_dev.json` | COMPLETE (384 rows) | M4 DEV re-measure output |
| `Topology/m62_m4_analysis.json` | COMPLETE | M4 verdicts (rules 1–3) |
| `Topology/m62_m5_confirm.json` | COMPLETE (768 rows) | M5 CONFIRMATION read output |
| `Topology/m62_m5_analysis.json` | COMPLETE | M5 analysis |
| `Topology/m62_m5_stageb_a.json` | COMPLETE (512 rows) | M5.2 Stage B CONFIRM output |
| `Topology/m62_m5_stageb_analysis.json` | COMPLETE | Stage B analysis |
| `Topology/m62_m6_bundle.json` | COMPLETE | M6 frozen bundle + SHA ledger |
| `Topology/M61_LEDGER.md` | UPDATED | full M61+M62 ledger |
| `Topology/M62_M0_VOID.md` | ACTIVE | M0 void record |
| `Topology/M62_M2_DEFECTS.md` | ACTIVE | M2 defect record |

## 2. FINAL CONFIG (frozen by M6)

**place wired, clique OFF (K=0), charge off.** Harness: `m62-harness-1`.

## 3. RETIRED / REVERSED VERDICTS

| verdict | original | M62 re-measure | disposition |
|---|---|---|---|
| **R5 — 4a material clique** | RETIRE (K=4/6/8 AUC 0.72–0.73) | M4 Rule 2: clique K=6 Δ −0.0149 CI [−0.0685,+0.0208], speedup 1.30x | **CONFIRMED RETIRE** on the correct (distance-ranked) instrument. Clique OFF. |
| **R3 — 5d cross-class** | RETIRE (keep 0.8389) | M2c implemented pre-clip grid + same-class mask | **RETIRE CONFIRMED** (code defect fixed; retired) |
| **charge delete** | worse | M4 Rule 3: +0.1190 CI [+0.0208,+0.2202] | **RETIRE** (delete worse) |
| **charge exclude** | worse | M4 Rule 3: +0.4583 CI [+0.2113,+0.6339] | **RETIRE** (exclude much worse) |
| **charge keep_zero** | tie | M4 Rule 3: 0.0000 | **RETIRE** (tie = retirement) |
| **place channel (Rule 1)** | — | M4: Δ −0.0030 CI [−0.0298,+0.0208] straddles zero | **WIRED but no significant AUC change** — the place term is real (contributes ~0.34) but does not change ranking power on DEV. Kept wired (it is the shipped channel). |
| **Stage B best-of-4 (F7)** | KEEP | M5.2: best-of-4 0.9202 vs single 0.7185, Δ +0.2017 | **CONFIRMED KEEP** on CONFIRM with fixed instrument |

## 4. VOIDS + WHY

| void | scope | why |
|---|---|---|
| **M0 — CONFIRM chunk (`m61_step6_stagea_cf1`)** | the original CONFIRM read | **VOID: tool defect.** The pre-M62 CONFIRM chunk was produced by the buggy instrument (F1 place=None, F2/F3 code defects). Never analysed. Renamed to `.VOID.json`. R5/R3-5d/R1.g marked "void: tool defect". All of these were re-measured correctly in M4/M5. |
| **R1.g (original)** | R1.g recalibration | **VOID (M2d): tool defect** in `m61_r1g_slots.py` (pair_null broadcast/ranges). **VOID LIFTED** after M2d fixed the reader and re-ran: CONTOUR slot 1 null 0.3302 (not saturated), CURVE_COMPLEX slot 3 null 0.5670 (discriminating). |

## 5. M62 DEFECTS FIXED (M2) — the instrument was broken before M62

| defect | file | fix |
|---|---|---|
| **F1** place=None (place channel never wired) | `m58_scorer.py` / harness | place wired through M62Harness; pilot 24/24 |
| **F2** clique ranks by node ID | `orchestration/binder.py` | distance rank + salience fallback + id tie-break, union both directions |
| **F3a** ABSENT skipped in CURVE_COMPLEX | `lenses/v4.py`, `derived_common.py` | empty-contour→ABSENT; `_canonical_curvature_measurements` empty→ABSENT; `pair_null` skips ABSENT |
| **F3b** 5d rows pre-clip | `matching/objective.py` | `unclipped_corrected_grid` + position-keyed same-class masked rows |
| **F3c** R1.g reader bug | `m61_r1g_slots.py` | kernel-faithful reader; outer per-cell mask + `_rg = ranges[k] if k < len(ranges) else 8.0` |
| **F4** dead `rev.get` | (dead R5 line) | removed dead `rev.get` + unused `rev` |

## 6. M62 KEY NUMBERS

| read | metric | value |
|---|---|---|
| M1c pilot | place not None | 24/24 (F1 fixed) |
| M4 DEV (384 pairs) | baseline AUC | 0.8921, top-1 26/45 |
| M4 DEV | clique K=6 AUC | 0.8952 (RETIRED) |
| M4 DEV | old Stage A AUC | 0.8857 |
| M5 CONFIRM (768 pairs) | overall AUC | **0.8686**, top-1 51/87 |
| M5 CONFIRM | per-bin N/M/F | 0.9409 / 0.8818 / 0.7833 |
| M5 CONFIRM | channel AUCs | node_query 0.7521, node_stored 0.7422, edge 0.7291, place 0.6667 |
| M5 CONFIRM | door-miss cap | recall 1.0 at S=8,12,16,32 |
| M5.2 Stage B (512) | best-of-4 AUC | 0.9202, top-1 12/16 |
| M5.2 Stage B | single AUC | 0.7185, top-1 9/16 |
| M5.2 Stage B | delta | +0.2017 |

## 7. SHA LEDGER (M6 — authoritative frozen config)

Full SHA256 table in `Topology/m62_m6_bundle.json` (21 files). Config-bearing files:

| file | SHA256 (prefix) |
|---|---|
| parameters/_text.py | d35dd98d… |
| matching/objective.py | d110c17e… |
| matching/placement_kernel.py | 5ad5ebf5… |
| matching/joint_mcs.py | 7943015e… |
| matching/correspondence.py | a5b7652a… |
| orchestration/binder.py | ead85e95… |
| lenses/v4.py | 602c2dd2… |
| lenses/derived_common.py | 81aefc1b… |
| lenses/v2.py | 9ffe1393… |
| work/tools/m62_harness.py | a54a251e… |
| work/tools/m62_metrics.py | 0e7622fe… |

Artifacts (measurement records) also hashed in the bundle.

## 8. CONCLUSION

M62 is COMPLETE. The instrument was fixed (M1–M3), re-measured on DEV (M4) and CONFIRM (M5),
the Stage B best-of-4 was re-confirmed (M5.2), and the config was re-frozen (M6). The final
shipped config is **place wired, clique OFF, charge off**, validated by a correct instrument on
both a DEV subset and a held-out CONFIRM read. No outstanding reads remain.

## D9 — CONFIRM POOL SECOND-LOOK STATEMENT (M63)

**The CONFIRM pool (`Topology/m62_m5_confirm.json`, 768 pairs) was read ONCE, on the
pre-M63-fix pipeline.** That read carried the D1–D10 defects (paired_ci swap, class-level
truth, charge="exclude", harness snapshot order, resume wipe, tie-averaging, keep_zero==off).
It is therefore a FIRST LOOK on a defective instrument, not a confirmation of the fixed code.

**Any post-M63-fix read of the CONFIRM pool is a SECOND LOOK**, not a confirmation. It
re-measures the same objects with the fixed kernel and must be labelled SECOND LOOK in every
report that cites it. The M62 numbers above (AUC 0.8686, top-1 0.5862) are the defective-
instrument first look; they are NOT the fixed-code confirmation.

**No untouched objects remain.** All 80 corpus objects (8 classes × 10 instances) were
processed by the M62 pipeline: 384 DEV pairs (M4), 768 CONFIRM pairs (M5), 512 Stage B pairs
(M5.2). Every object appears in at least one read. There is no unprocessed residual that a
future read could discover; a SECOND LOOK re-reads existing objects, it does not uncover new ones.
