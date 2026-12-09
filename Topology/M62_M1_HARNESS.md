# M62 / STEP M1 — ONE SHARED HARNESS + PILOT (DONE)

## M1a — the shared harness (`work/tools/m62_harness.py`)

Every M62 read scores through `M62Harness.score_pair`, which:

* passes **`dense_wiring=(qg.subgraph, cg.subgraph)`** when `PJ.join_on()` (the F1 fix), keeping the
  **places-only** graphs for the aligner — so the place channel is no longer None;
* applies **`FE.MATCHER_FLAGS`** (via `FE.matcher_flags(shipped_weight())`) as a **stated arm**
  (`matcher="on"` / `"off"`), recording exactly which flags were applied;
* **restores every flag** it touches (11 names) in a `finally` block, plus `FE.clear_cells()`;
* writes the **configuration** (`harness_version`, `mass_version`, `matcher_arm`, `charge_arm`,
  `dense_wiring`, `matcher_flags_applied`) into every row via `config_block()`.

## M1b — the shared metrics (`work/tools/m62_metrics.py`)

**Groups by (query, bin)**, never by query alone (the F6 fix). `groups()` **asserts every group has
exactly the candidate count** and raises otherwise. Reports per-(query,bin) top-1 on **both**
denominators (rankable and all), within-query AUC, per-bin results, the four channel AUCs, and the
object-clustered CI. `tests/test_m62_metrics.py` (5 tests) **fails if grouping is by query alone**.

## M1c — the pilot (`work/tools/m62_pilot.py` → `Topology/m62_pilot.json`)

3 queries × 8 candidates = 24 pairs, matcher OFF vs ON. **PASSED.**

| arm | pairs | s/pair | place not None | place term (min/median/max) | matcher changed mapping |
|---|---|---|---|---|---|
| off | 24 | 67.3 | **24/24 = 1.000** | 0.2889 / 0.3379 / 0.3896 | 0 |
| on | 24 | 70.2 | **24/24 = 1.000** | 0.3131 / 0.3419 / 0.3862 | 0 |

**place is not None on 100% of pairs for both arms** — the F1 defect is fixed. The place term now
contributes ~0.34 (median), so the score is no longer a 3-term coverage average; it is a 4-term score
with a real place channel. The M19 matcher did **not** change any mapping in this small pilot (0/24
both arms) — recorded, to be re-checked on the larger M4/M5 reads.

## DONE criteria (all met)

* **pilot passes** ✓ (place ≥90% not None — actually 100%)
* **harness guards pass** ✓ (`test_m61_harness_guards` + `test_m62_metrics`: 19 passed)
* **docs corrected** ✓ — `M61_R1E_CHANNELS.md` "dark by default" claim **removed** (the dense flags
  are ON; the harness dropped the wiring); `M61_STEP6_STAGEA.md` headline **replaced by F6**
  (per-(query,bin): off AUC 0.8854, top-1 49/81; the old 20/27 was a query-only pooled number).

## Cost note

The dense wiring does **not** add per-pair time (67–70 s/pair, same as before) — the place term was
missing, not slow. The full M4/M5 reads will therefore run at the familiar ~67 s/pair.
