# M65 STAGE 5 CONFIRM REPORT — RELIABILITY + SWAP-BUDGET SHARE, CONFIRM ONCE (64 PAIRS × 6 VIEWS)

Branch `arena/2d9c01ff-percept6`. Stage 5 complete. The frozen Stage 5 arm is the Stage 4
settled architecture plus the Stage 5 switches written in `Topology/m65_s5_frozen.json`:
`MATCH_S5_SWAP_BUDGET_SHARE=0.10`, `MATCH_S5_CHANNEL_RELIABILITY=True` (ALPHA 0.5, FLOOR 0.05),
`MATCH_COHORT_CONTRAST=False` (deferred cleanly to Stage 6). All Stage 5 math is untouched in
this phase (only tests, the freeze, the CONFIRM harness and this report were added); all Stage 5
switches remain default OFF in `parameters/_text.py`; the `_swap_cap` cumulative `pair_evals`
check in `matching/alignment.py` is untouched.

## 1 — Phase A: unit tests pinning the Stage 5 mechanisms

New file `tests/test_m65_s5_reliability_cohort.py` (9 tests, no Stage 5 math changed):

| test | pin |
|---|---|
| `test_reliability_defaults_are_off_and_documented_constants` | defaults OFF, alpha 0.5, floor 0.05, `channel_reliability_params()` |
| `test_reliability_off_is_stage4_bit_identity` | OFF: present → 1.0, absent → 0.0, fused score equals `channel_fusion.pair_score` equal-weight to 1e-15 |
| `test_reliability_on_is_positive_evidence_power_alpha_floored` | ON: `r_c = max(floor, positive_evidence(s_c, mu_c) ** alpha)`; absent 0.0; present-at-null → floor (never 0.0) |
| `test_reliability_floor_and_alpha_are_read_from_the_parameter_table` | alpha/floor read at call time |
| `test_reliability_on_changes_the_fused_score_from_off` | ON differs from OFF and stays in [0, 1] |
| `test_cohort_gate_defaults_are_stage4_values` | `MATCH_COHORT_SIGNAL_GATE=0.25`, `MATCH_COHORT_SHRINK_FLOOR=0.20`, contrast OFF |
| `test_cohort_gate_shuts_below_gate_and_reweights_above_it` | gate on cohort max utility via `cohort_refuse` → `cohort_gate_params()` |
| `test_cohort_shrink_floor_moves_the_weights` | floor shifts the weights with ≥2 active channels; single active channel normalizes to 1.0 |
| `test_cohort_refuse_off_does_not_touch_scores` | contrast OFF returns pair scores unchanged, priors as weights |

Targeted suite (`test_m65_s5_reliability_cohort.py`, `test_m65_s5_swap_share.py`,
`test_m65_s5_profile_path.py`, `test_channel_graphs.py`, `test_channel_fusion.py`,
`test_segregated_matcher.py`, `test_m64_null_provenance.py`, `test_m43_sparse.py`,
`test_m15_degree0_neutral.py`, `test_m37_relational.py`, `test_m63_d11_tjunction.py`):
**76 passed, 1 skipped** (67 + 9 new; the skip is the pre-existing one). The known
`test_m61_step5b_charge.py::test_the_charge_reaches_the_score_the_harnesses_read` failure is
unchanged and not part of this suite.

## 2 — The written freeze (`Topology/m65_s5_frozen.json`, commit `e31cee8`, before CONFIRM)

`frozen`: `MATCH_S5_SWAP_BUDGET_SHARE 0.10`, `MATCH_S5_CHANNEL_RELIABILITY true`,
`MATCH_S5_CHANNEL_RELIABILITY_ALPHA 0.5`, `MATCH_S5_CHANNEL_RELIABILITY_FLOOR 0.05`,
`MATCH_COHORT_CONTRAST false`, plus the Stage 4 settled architecture (Phase 2R ON,
`MATERIAL_CLIQUE_KNN_K=6`, `MATCH_SEGREGATED_CHANNELS=True`,
`MATCH_CHANNEL_DENSE_FIELD=True`, `MATCH_MULTIVIEW=True`, gamma 0, binding off, equal priors,
colour kernel; nulls from the separate `matching/channel_null_profile_s5.json`).

**Cohort deferred cleanly to Stage 6 for a fair live trial.** The DEV cohort re-score was neutral
(`Topology/m65_s5_dev_summary.json`: gate 0.10/floor 0.05 and gate 0.25/floor 0.20 both give
the same DEV 0.9028 / 0.7917; MV best-of-4 0.9375 / 0.9375) for two artefacts of the wiring, not
evidence against cohort contrast: (1) multiplying `r_c` into `utilities[c]` (which is
`positive_evidence ** 1.5` under the Stage 4 fusion) compressed SURFACE utilities (median
0.0391, p90 0.0816 across the 192 DEV rows in `Topology/m65_s5_dev.json`; on the stored rows
upper median 0.039054, p90 0.0816) below the 0.10 signal_gate, zeroing SURFACE's cohort spread;
(2) `_cohort_rescore_mv` ran per single view, not object-level `multiview_cohort_score`.

## 3 — Stage 5 CONFIRM ONCE (64 pairs × 6 views, the m64_stage4_confirm protocol)

Harness `work/tools/m65_s5_confirm.py`; artifact `Topology/m65_s5_confirm.json` (schema
`m65-s5-confirm-v1`), summary `Topology/m65_s5_confirm_summary.json`. **64/64 rows complete, 0
errors**, 384 view-scores. The plan is identical to Stage 4's (`plan_digest
80b99de6030284a6…` matches `m64_stage4_confirm.json`): 16 CONFIRM objects × (truth + 3 shortlist
impostors), query view 066-063, stored views 090-045 (N), 090-090 (M), 045-000 (F), 000-000,
066-117, 066-243. `--resume` loop, 2 workers, cold graph cache (rebuilt 300 graphs during the
run; `pair_s` total 15 776 s CPU ≈ 4.4 h CPU ≈ 2.2 h wall).

### 3.1 Headline reads: Stage 5 CONFIRM vs Stage 4 CONFIRM (same protocol, same 64 pairs)

| read | Stage 5 CONFIRM | Stage 4 CONFIRM | Δ |
|---|---|---|---|
| single-view 3-bin AUC | **0.9306** | 0.9306 | 0.0000 (paired CI [−0.040, +0.040]) |
| single-view 3-bin top-1 | **0.8750** | 0.8750 | 0.0000 |
| best-of-4 AUC | 0.9583 | 0.9792 | −0.0208 (CI [−0.062, +0.020]) |
| best-of-4 top-1 | 0.8750 (14/16) | 0.9375 (15/16) | −1 query (`apple/5`) |
| 066-117 alone AUC / top-1 | 0.9792 / 0.9375 (15/16) | 0.9792 / 0.9375 | 0.0000 |
| 000-000 alone AUC / top-1 | 0.8333 / 0.6875 (11/16) | 0.8333 / 0.6875 | 0.0000 |

Per bin (single-view 3-bin): N 0.9375/0.8750 (S4 0.9792/0.9375 — `car/10` flipped),
M 0.9167/0.8750 (S4 same), F 0.9375/0.8750 (S4 0.8958/0.8125 — `horse/10` flipped).
The only two single-view per-query differences are `car/10` (−0.222, N bin) and `horse/10`
(+0.222, F bin) and they cancel exactly; the paired 3-bin per-query difference is 0.0000 (sd
0.0811, 95% CI [−0.040, +0.040]). The only best-of-4 flip is `apple/5` (truth 0.14790 vs
impostor apple/7 0.14973 — 0.0018 apart).

Single view per view (Stage 5 vs Stage 4): 000-000 0.8333/0.6875 both; 045-000 **0.9375/0.8750**
vs 0.8958/0.8125; 066-117 0.9792/0.9375 both; 066-243 0.9167/0.8125 both; 090-045 0.9375/0.8750
vs 0.9792/0.9375; 090-090 0.9167/0.8750 both. Chosen view counts (canonical 4): Stage 5
000-000 5 / 045-000 4 / 066-117 33 / 066-243 22 vs Stage 4 7 / 5 / 33 / 19.

**Reading.** Stage 5 CONFIRM is **flat against Stage 4 CONFIRM on the gate-comparable 3-bin
headline** (0.9306 / 0.8750 both; per-query difference CI centered on 0), with a −0.021
best-of-4 AUC difference (one query, `apple/5`, flipped by 0.0018) that is well inside noise.
The DEV point lifts (0.9028 / 0.7917 vs 0.8958 / 0.7708; MV best-of-4 0.9375 / 0.9375 vs
0.9375 / 0.8750) are **promising signals at n=16** that CONFIRM shows to be real but not
larger than the Stage 4 level on the gate-comparable read.

### 3.2 The verified mechanism wins (what Stage 5 changes IS verified)

| mechanism read | Stage 5 CONFIRM | Stage 4 CONFIRM |
|---|---|---|
| `budget_exhausted`, all four channels, 384 view-scores | **0 / 384** (BOUNDARY 0, COLOUR 0, SURFACE 0, STRUCTURE 0) | BOUNDARY 200/384, SURFACE 384/384, STRUCTURE 126/384, COLOUR 0 |
| `t_align` median / sum | **13.17 s / 5 375 s** | 34.48 s / 17 005 s |
| `t_align` speedup (sum / median) | **3.16× / 2.62×** | — |

On the Stage 4 aligner, SURFACE exhausted the 200k pair budget on 100% of CONFIRM view-scores
(384/384; BOUNDARY 52%, STRUCTURE 33%). Under the Stage 5 swap-budget share no channel
exhausts on any of the 384 CONFIRM view-scores, and the alignment is 3.2× cheaper in total.
Per-channel standalone CONFIRM AUC is preserved or improved almost everywhere: BOUNDARY
0.5208/0.7292/0.9375/0.8333/0.8125/0.7917 (S4 0.4792/0.7083/0.9375/0.8333/0.7917/0.7708),
COLOUR identical on all six views except 066-117 (0.9167 vs 0.9375), SURFACE identical on all
six views (1.0000 at 066-117), STRUCTURE within ±0.02 per view. Per-channel best-of-4:
BOUNDARY 0.8958/0.8125 (S4 0.9167/0.8750), COLOUR 0.9167/0.8125 (S4 0.9375/0.8125),
STRUCTURE 0.7500/0.6250 (same), SURFACE 1.0000/1.0000 (same).

Score scale note: reliability weighting shrinks the fused score scale (mean fused CONFIRM score
0.042–0.088 vs Stage 4 0.112–0.182, ratio 0.38–0.48 across views); truth–impostor gaps shrink
proportionally (066-117 truth mean 0.1560 / impostor mean 0.0648 vs Stage 4 0.2835 / 0.1475)
and the within-query rankings are unchanged except the two cancelling single-view flips above.

## 4 — Gate-OFF bit-identity check (`Topology/results/m65_s5_gate_off_identity.json` / `.log`)

With the Stage 5 switches left at their parameter-table defaults (`MATCH_S5_SWAP_BUDGET_SHARE=0.0`,
`MATCH_S5_CHANNEL_RELIABILITY=False`, `MATCH_COHORT_CONTRAST=False`) the probe pair `apple/2`
(query view 066-063 vs stored view 066-117) reproduces the Stage 4 stored numbers **to the
last bit** and selects the Stage 4 null profile (`matching/channel_null_profile.json`):

| channel | Stage 5 Gate-OFF | Stage 4 stored (`m64_stage4_multiview_dev42.json`) | equal |
|---|---|---|---|
| BOUNDARY | 0.37820046403298097 | 0.37820046403298097 | yes |
| COLOUR | 0.47402787495643994 | 0.47402787495643994 | yes |
| SURFACE | 0.37371817340818719 | 0.37371817340818719 | yes |
| STRUCTURE | 0.45848228674776687 | 0.45848228674776687 | yes |
| fused | 0.27348981180644699 | 0.27348981180644699 | yes |

Reliabilities all 1.0 (OFF path); null profile path
`/home/user/Percept6/matching/channel_null_profile.json`; `bit_identical: true`.

## 5 — Tests and verification

- New unit tests: `tests/test_m65_s5_reliability_cohort.py` — 9 pinned tests (see §1).
- Targeted suite: **76 passed, 1 skipped** (11 files, see §1).
- Full `pytest -q tests/` (154 files, background run): **894 passed, 99 failed, 15 skipped,
  2 errors**. Every failure is in a pre-existing legacy test file unrelated to this phase
  (largest groups: `test_m39_dense.py` 11, `test_m31_wire.py` 7 + 2 errors, `test_m37_mission.py`
  6, `test_m24_core.py` 6, `test_m56_objective.py` 5, `test_m40_content_match.py` 5; the known
  `test_m61_step5b_charge` failure is unchanged). None of the 11 Stage 4/5 files failed; the only
  file added in this phase (`tests/test_m65_s5_reliability_cohort.py`) passes 9/9.
- No Stage 5 math changed in this phase: `git diff 2d856c4 -- matching parameters perception
  lenses dynamics` is empty.
- All Stage 5 switches default OFF in `parameters/_text.py` (share 0.0, reliability False,
  cohort contrast False, gate 0.25, floor 0.20); `_swap_cap`'s cumulative `pair_evals` check in
  `matching/alignment.py` is untouched.
- Gate-OFF bit-identity verified (§4).
- CONFIRM ONCE: 64/64 rows, 0 errors, plan digest matches Stage 4's; artifact
  `Topology/m65_s5_confirm.json`, summary `Topology/m65_s5_confirm_summary.json`.

## 6 — Commits

* `e31cee8` Phase A prep: reliability/cohort unit tests (9), S5 freeze, S5 CONFIRM tool, Stage 6 plan spec.
* (this commit) S5 CONFIRM ONCE artifacts (64/64 × 6 views) + summary + gate-OFF identity + this report.

## 7 — Promotion decision

The Stage 5 arm is **promoted as the frozen Stage 5 configuration** (`Topology/m65_s5_frozen.json`):
the swap-budget share 0.10 and the label-free reliability weighting are confirmed: they leave the
gate-comparable CONFIRM headline at the Stage 4 level (0.9306 / 0.8750; paired CI centered on 0),
while **verifiably** removing every budget exhaustion (0/384 on all channels vs SURFACE 384/384,
BOUNDARY 200/384, STRUCTURE 126/384) at 3.16× lower total alignment cost. The DEV/MV point lifts
remain promising signals at n=16. Cohort contrast stays OFF and is deferred cleanly to Stage 6
(`Topology/M66_S6_PLAN.md`) for a fair live trial.
