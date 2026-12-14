# M64-A FINAL REPORT — CORRECT THE RECORD AND CLOSE THE CHEAP ITEMS

Branch `arena/d3dc8c4-percept6` (tip `03bdc08`, pushed). No force-push used. Every item
below is marked **DONE**, **NOT-A-BUG** (with evidence), or **DEFERRED** (with reason).
All numbers are taken from the analysis JSON in `Topology/`, not from prose.

## Item register

| item | verdict | headline | evidence |
|---|---|---|---|
| **A1 SPEED RECORD** | **DONE** | SHIP clique K=6 as the SPEED arm. | `Topology/m64_a1_final.json`, commit `9fbebc0`. |
| **A2 REAL COLOUR BASELINE** | **DONE** | DEV AUC 0.9429 / CONFIRM 0.9376. | `Topology/m64_a2_a3_colour.json`, commit `03bdc08`. |
| **A3 DOOR RECORD** | **DONE** | 87/96 = 0.906 @ S=8 (full door). | `Topology/m64_a2_a3_colour.json`, commit `03bdc08`. |
| **A4 CHARGE VARIANTS** | **DONE** | keep_zero DIFFERS from off. | `Topology/m64_a4_charge.json`, commit `3d1a130`. |
| **A5 D14** | **DONE — arm LIVE** | 41168 `_el is None` hits; flag must NOT be removed. | `Topology/m64_a5_d14_instrument.json`, commit `75758d2`. |
| **A5 D23** | **NOT-A-BUG** | max is associative; identical output. | `tests/test_m64_a5_d23.py` (3), commit `3d1a130`. |
| **A5 D18** | **DONE** | value-only distribution shift (365→356 pooled). | `Topology/m64_a5_d18_shift.json`, commit `c1b6752`. |
| **A5 D21** | **DEFERRED** | ~9.5 h (2.5 h null + 7 h read); user deferred. | register row; arm stays OFF. |
| **A6 REGISTER** | **DONE** | D7/D8/D10/D14/D23 reconciled. | `Topology/M64_A_A6_REGISTER.md`, commit `a789cfe`. |
| **A7 FREE ANALYSES** | **DONE** | best-of-k CI + accuracy-vs-gap. | `Topology/m64_a7_free.json`, commit `80d96a3`. |
| **A8 BUNDLE** | **DONE** | `load()` passes; drift test. | `tests/test_m64_a8_bundle.py` (4), commit `1b07c1d`. |

## A1 — SPEED RECORD (DONE)

**Withdrawn:** the "baseline +159% from D15/D17/D19" explanation. The 145.6 s baseline mean
was inflated by ONE outlier.

**Outlier:** horse/2 vs car/3, bin M, `t_baseline_s = 34507 s` (644× the 53.5 s median).
n=384, mean 145.6 → mean without outlier 55.9 s.

**Re-time (48/48 pairs, alignment-only wall time, graphs pre-built, arms alternated):**
- Median per-pair ratio **1.9631** (n=48)
- Ratio-of-medians **2.2241**
- Robust median (excl 1 outlier apple/2 N base=507 s) **1.9439**
- Object-clustered median ratio **2.1144 CI [1.3217, 2.8546] n=16**
- Accuracy non-inferior: +0.0095 CI [−0.0095, +0.032] vs −0.03 margin

**Pre-registered ship rule:** accuracy non-inferior AND median ratio ≥ 1.3 with CI lb > 1.0.
**PASSED → SHIP CLIQUE K=6 AS SPEED ARM.**

**Applied:** `parameters/_text.py` `MATERIAL_CLIQUE_KNN_K` default 0→6;
`Topology/m63_stagef_bundle.json` final_config updated (clique_k=6, verdict SHIP,
speedup 1.9631, object CI [1.3217,2.8546]); bundle re-frozen for digest
`d87d55edd0808e69`. Analyser outlier guard added (`work/tools/m63_staged_analyze.py`:
flag pair > 10× median).

## A2 — REAL COLOUR BASELINE (DONE)

**Rename:** the Stage E "place channel" number (AUC 0.6552) is now called
**"place channel AUC"** everywhere. The real colour-histogram baseline is A2.

**Method:** the bag door's quantile-binned colour Bhattacharyya
(`matching/placement_bag.py` COLOUR arm: ab1, ab2, L1 Hellinger histograms, dot product)
on the same query/stored views / 8-candidate bins as the structural arms.

**Colour content built for all 811 needed DEV/CONFIRM (obj,view) pairs**
(`data/placement_records_m64_a2.npz`, gitignored): 132 cells freshly built
(~28 s/image, 2286 s wall), 680 reused from M32.

| pool | AUC | object-clustered CI | n_obj | top-1 rankable |
|---|---|---|---|---|
| DEV | **0.9429** | [0.8825, 0.9873] | 15 | 36/45 = 0.8000 |
| CONFIRM | **0.9376** | [0.9048, 0.9655] | 29 | 67/87 = 0.7701 |

Per-bin: DEV N 0.9429 / M 0.9714 / F 0.9143; CONFIRM N 0.9507 / M 0.9310 / F 0.9310.

**Stage B (instance-level, n=13 objects):** best-of-4 stored views colour
AUC 0.7802 CI [0.6044, 0.9231] top-1 7/16; 000-000-only colour
AUC 0.7912 CI [0.6154, 0.9341] top-1 6/16. Best-of-4 does NOT beat 000-000 on colour.

## A3 — DOOR RECORD (DONE)

**Corrected:** the old "87/87 = 1.0" was **rankable-only** (9 absent-truth bins excluded).
**87/96 = 0.906 @ S=8** — the 9 absent-truth bins are counted as misses. "The door never
misses" is removed.

| metric | value |
|---|---|
| Full-door recall@8 | **87/96 = 0.9062** (87 rankable, 9 absent-truth) |
| rankable-only (old, misleading) | 87/87 = 1.0000 |
| colour-arm-only @8 (SUPPLEMENTARY, NOT the door) | 67/96 = 0.6979 |

**ALL-objects colour-bag recall@S** (CONFIRM queries ranked over all 80 gallery objects):
| S | recall |
|---|---|
| 8 | 30/32 = 0.9375 |
| 12 | 31/32 = 0.9688 |
| 16 | 31/32 = 0.9688 |
| 32 | 32/32 = 1.0000 |

Per-class @8: apple 3/4, car 4/4, cow 4/4, cup 4/4, dog 4/4, horse 4/4, pear 4/4,
tomato 3/4.

## A4 — CHARGE VARIANTS (DONE)

From 384 DEV + 768 CONFIRM rows, per-(query,bin) top-1 + within-query AUC,
object-clustered CIs. **keep_zero DIFFERS from off** — the M61 "tie" is VOID and
RESOLVED.

| pool | off | delete | keep_zero | exclude |
|---|---|---|---|---|
| DEV AUC | 0.8952 | 0.7937 | 0.7937 | 0.5333 |
| DEV top-1 rankable | 28/45 | — | 16/45 | — |
| CONFIRM AUC | 0.8736 | 0.7356 | 0.7652 | 0.5829 |

## A5 — ARMS

- **D14 (DONE — arm LIVE):** `lenses/base.py` `_run_orientation_gabor` `_el is None`
  fires **41168× over 46178 D14-site calls** on 16 real DEV query graphs.
  `ORIENTATION_ELONG_ABSENT_EMIT` must NOT be removed. (`Topology/m64_a5_d14_instrument.json`)
- **D23 (NOT-A-BUG):** `CHROMATIC_WINNER_SYMMETRIC`. max is associative — OFF sequential
  and ON symmetric winner produce identical complex_/phase/simple. 3 proofs.
  (`tests/test_m64_a5_d23.py`)
- **D18 (DONE):** `CHROMATIC_OPPONENT_LINEARIZED` + `CHROMATIC_COMBINED_SIMPLE_RETAINED`.
  Pooled orientation nodes 365→356, contours 365→356. Value-only at the graph-node level
  (B3 bit-identity holds). (`Topology/m64_a5_d18_shift.json`)
- **D21 (DEFERRED):** the ONLY structural arm remaining. Structural behaviour pinned by
  `tests/test_m63_d21_chromatic_winner.py` (FAILS on old code, 2 passed). Measuring it
  needs ~2.5 h null recalibration + ~7 h paired DEV read (~9.5 h, 2-core). User deferred
  2026-12-03. The arm stays OFF (bit-identical default).

## A6 — REGISTER + REPORT (DONE)

`Topology/M64_A_A6_REGISTER.md` re-states D7, D8, D10, D14, D23 true status; reconciles
every number in `M63_B_FINAL_REPORT.md` against the analysis JSON; lists which tests FAIL
on old code vs which only pin existing behaviour.

## A7 — FREE ANALYSES (DONE, no reads)

- **(a) Stage B instance-level object-clustered CI for best-of-k, all subsets of four
  stored views:** 066117 alone 0.9341; best-of-2 (000000+066117) 0.9451 (10/13).
- **(b) Accuracy vs view gap (degrees):** 20-35° AUC 0.9310, 35-50° 0.8406, 50+ 0.8214.
  Accuracy degrades monotonically with gap. (`Topology/m64_a7_free.json`)

## A8 — BUNDLE (DONE, last after code change)

`PlacementBundle.load()` passes after re-freezing for digest
`d87d55edd0808e69` (the `MATERIAL_CLIQUE_KNN_K` 0→6 change).
`tests/test_m64_a8_bundle.py` (4) — drift-failing by construction.
"SHA ledger" renamed to "artifact ledger".

## Tests: FAIL-on-old-code vs pin-existing-behaviour

| test | role |
|---|---|
| `tests/test_m63_p0_chroma_wiring.py` (5) | FAILS on pre-fix code — P0 chromatic wiring. |
| `tests/test_m63_audit_defects.py` (5) | FAILS on old code — D4/charge/M4/P0 audit verdicts. |
| `tests/test_m63_d14_elongation_arm.py` | FAILS on pre-fix code — D14 value-only. |
| `tests/test_m63_d16_illusory_class.py` | FAILS on old code — D16. |
| `tests/test_m63_d18_chromatic_gabor.py` | FAILS on old code — D18. |
| `tests/test_m63_d21_chromatic_winner.py` | FAILS on old code — D21 structural. |
| `tests/test_m63_d789_ledger.py` | FAILS on old code — D7/D8/D9 ledger. |
| `tests/test_m64_a5_d23.py` (3) | pins D23 NOT-A-BUG. |
| `tests/test_m64_a8_bundle.py` (4) | FAILS on drift — bundle refusal. |
| `tests/test_m63_d10_keep_zero.py` etc. | pin existing behaviour — regression guards. |

## Commits (pushed, no force-push)

`22af06c` (A1 analyser) → `b6b88d7` (A1 retime tool) → `3d1a130` (A4+D23+A7) →
`80d96a3` (A7) → `1b07c1d` (A8) → `a789cfe` (A6) → `75758d2` (A5 D14) →
`c1b6752` (A5 D18) → `9fbebc0` (A1 FINAL+SHIP) → `03bdc08` (A2+A3).

## Summary

All M64-A items closed: **A1, A2, A3, A4, A5-D14, A5-D23, A5-D18, A6, A7, A8 DONE**;
**A5-D23 NOT-A-BUG**; **A5-D21 DEFERRED** (user decision, ~9.5 h compute).
The record is corrected (A1 outlier withdrawn, A3 door corrected, A2 place-channel
relabeled) and the cheap items are closed.
