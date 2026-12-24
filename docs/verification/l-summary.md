# Build L — audit fixes (Part A) + clean re-evaluation (Part B)

Branch `arena/ef3fc38b-percept6` from Build K (`d82c258`). All K fixes
kept intact (smoothed L2, L3 `mean_normalize`/`counts_out`, L4
non-crushing modes, fair n=24 pool-parity mv benchmark).
`READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346` untouched; #12
(empty-sector masking) remains deferred by instruction.

## Part A — direct bug fixes (no A/B needed)

| # | Fix |
|---|---|
| #1 CRITICAL | `verify3d`: near-planar clouds (`sv[2] <= 1e-4*sv[0]`) get EXACT closed-form ±tilt twin candidates from the SVD plane basis; RANSAC scores analytically only (LM refine on winner + per-sign bests, never in the 512 trials); optional `depth_order_edges`/`points_by_id` disambiguate twins (wired through `verify_cloud`). |
| #15 | `verify3d._cloud_arrays` rejects non-finite cloud points loudly. |
| #16 | (same RANSAC restructure as #1) |
| #2 | `correspondence._refine` `diag_out`: finite-masked (`nanmax`/skip, 0.0 default) — no more NaN-poisoned assignment diagnostics; empty rows report 0.0. |
| #3a | `_score` diagnostics exclude abstained COLOUR v2 pairs (`colour[7]>0.5`) from `feature_mse`/pair_dz — kills `(1/0.05)^2=400` spikes and fake 0.0 matches in the vsim_v2 fit. |
| #3b | `variable_similarity`: COLOUR v2 slots [6,7] (`conf`,`abstain`) masked in `_eval_mse` and zeroed in `fit_variable_similarity`; weights stay length 8; v1 bit-identical; raw `dim_agreement` untouched. |
| #4 | `calibration.fit_combo_weights`: undamped Newton + post-clip replaced by bounded L-BFGS-B on the summed NLL (bounds enforced *during* the fit). |
| #5 | `query_weighting.query_self_weights`: COLOUR v2 reliability from chromatic slots 0:6 only; with <2 measured Places, `stds=0` and `rel["COLOUR"]==0.0` exactly (no dispersion over abstained placeholders). |
| #6 | `pipeline.fit_channel_weights_from_scores` (+`fit_stored_object_weights`): `mean_normalize=True` is now the DEFAULT (bounds [0.25, 2.5] applied via `_cap`); `mean_normalize=False` is the legacy opt-out only. |
| #7 | `pipeline.run_query(unified_fusion=True)`: SINGLE pass-1 `match_pair` per candidate; cohort LLRs from pass-1 `by_channel`; ONE `condition_confidence(..., mode=config.condition_mode)` (never silently cohort); unified sum scored once from stored pass-1 terms. Strict non-stacking preserved. |
| #9 | Unified fusion never multiplies by coverage, even with no coverage curve (`coverage_llr is not None or unified_fusion` skips the multiply). |
| #17 | Under `unified_fusion=True`, legacy post-sigmoid modifiers (`use_struct_floor`, motif blend) are bypassed; `warp_*` diagnostics recomputed from the FINAL accepted pairs, not round-0 proposals. |
| #10 | `condition_confidence`: non-finite knob scales ignored; non-finite `visibility_fraction` clamps to 0.0. |
| #18 | `bounded_knobs.decide_channel_scales`: non-finite confidences filtered before the secondary-cue `max()`. |
| #14 | `placemap`: comment documenting why `grey_world` keeps its clip (pinned by `test_m70_frontend_isolation`) while `border_illuminant` (v2 default) is deliberately unclipped. No behaviour change. |
| Bridge | `"sample"` Hough bridge already guarded by `BRIDGE_SAMPLE=50` top-up only — documented in code, unchanged. |
| #19/#13 hygiene | `chain_formation`: `Any` imported (`get_type_hints` now resolves). `chain_polylines`: ring-order memo key now includes `link_order` (geometry and link-order traversals no longer cross-serve). `chain_flanks.planes_from_rgb`: `linear_chroma=False` default documented as deliberate (lens consumers built on it; `local_difference` passes True explicitly) — aligning it would silently change lens flank planes. `dorsal.analyze`: docstring now states `rigidity_floor`/`tolerance` are px/frame, not static epipolar px. |

Two older tests were updated to the new contracts (the behaviours
they pinned were intentionally changed by #3b/#6/#7): the Build K L3
legacy leg now passes `mean_normalize=False` explicitly; the Build K
L4 non-stacking test asserts the invariant directly (vsim
channel-weight rescaling cannot move the unified score) instead of
via the now-false `default-vsim == fixed` fixture equality; the
Build J pipeline-wiring test asserts the single-pass contract.

## Part B — clean re-evaluation (`l-results.json`)

Fresh `l_*` checkpoints only (no J/K record reuse — the COLOUR fixes
change the vsim fit and every record). `geoms=True` on every view.
FIT objects 1–3 fit L1/L2 strictly; CONFIRM objects 4–6 (n=24,
cats 1–8); `maps/` excluded. Enrollment/arm view dicts freed before
the (serial) multi-view phase.

### FIT

- **L1 clean vsim**: COLOUR weights
  `[1.116, 0.955, 1.129, 0.933, 1.185, 0.892, 0.0, 0.0]` — slots [6,7]
  exactly zeroed by the fitter.
- **L2**: legacy combo (now L-BFGS-B) B0.055 C0.815 S0.431 ST0.903;
  smoothed combo B0.850 C1.015 S0.770 ST0.931; smoothed max|LLR| ≈
  0.92–0.96 vs legacy 2.999 (tail detectors gone, as in K). B↔S corr
  on same-cat hard negatives 0.620 (n=72).

### CONFIRM single-axis chain (n=24)

| cond | BAG | L0 | L1 | L2 | L3 | L4a | L4b | (K best-comparable) |
|---|---|---|---|---|---|---|---|---|
| rot90 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | all 1.000 |
| warm | 0.917 | **0.958** | **0.958** | **0.958** | 0.917 | 0.917 | 0.917 | K0/K1 0.958 |
| oop | 0.333 | 0.250 | 0.292 | 0.292 | 0.292 | 0.250 | 0.250 | K2 0.375 |

(L1_combined_reference with coverage LLR: warm 0.625, oop 0.292 —
the coverage cliff is still there if you buy it.)

Honest read: the clean-vsim step (L0→L1) buys +1 oop query, neutral
on warm. Smoothed L2 is neutral on clean records (L1 already carries
the fix). The zero-overlap L3 prior costs 1 warm query vs L2 and is
neutral on oop. L4 confidence modes cost 1 oop query vs L3. Nothing
beats BAG on oop (0.333). Warm legacy-cohort STRUCTURE confidence
still crushes to 0.0 in the reference mode; smoothed_agreement keeps
it at 0.155 (colour_suppressed: L4b 0 queries, legacy 1).

### L3 zero-overlap enrollment

Views `{022,045,068,090}-000` only (never 000-000/warm/rot90/090-022
query views). Audited counts uniform: `n_pos=6, n_neg=32` per object.
Channel std over 24 models: B0.046 C0.066 S0.047 ST0.073 (K, with
000-000 enrolled: B0.069 C0.101 S0.046 ST0.095) — differentiation is
present but smaller from the orbit-only views. [Build M correction]
5/24 objects are exact saturation-guard uniforms (1.0 on all four
channels: `eth_1_4`, `eth_1_6`, `eth_3_5`, `eth_5_5`, `eth_7_5`) —
up from 3/24 in Build K under the smaller zero-overlap
`n_pos=6, n_neg=32` pool — while all 24 still pass per-object
mean = 1.0. (An earlier draft of this paragraph wrongly claimed
there were no uniforms; `l-results.json["l3"]["weights"]` is the
source of truth and is unchanged.)

### Fair multi-view benchmark (n=24, 0 parity violations everywhere)

| condition | verify rank1 | scale=1 ablation | combined rank1 | accepted | resid med | BAG short/full | depth agree |
|---|---|---|---|---|---|---|---|
| interpolation | 0.500 | 0.542 | 0.500 | 0.292 | 3.22px | 0.833/0.833 | 2102/2132 (98.6%) |
| extrapolation_4view | 0.292 | 0.375 | 0.292 | 0.083 | 5.20px | 0.667/0.667 | 3160/3252 (97.2%) |
| wide_delta90 | **0.250** | 0.250 | 0.250 | 0.125 | **4.09px** | 0.292/0.292 | 0/0 (by construction) |

vs Build K: interpolation resid 3.25→3.22px, accepted 0.250→0.292,
depth 2096→2102 agree (flipped 36→30). Extrapolation resid
5.42→5.20px, depth totals identical. **Wide Δ90 improves with the
exact planar pose: rank1 0.208→0.250, accepted 0.042→0.125, median
residual 6.04→4.09px** — the broken-saddle poses are largely gone.
Still honest: with equal pools, multi-view BAG ≥ pure verify3d
rank-1 in every condition, and the combined appearance+3D
re-ranking (verify LLR + logit(BAG)) does not beat pure verify rank-1
anywhere here. The scale=1.0 ablation interestingly *beats* the
extent-ratio scale on interpolation/extrapolation rank-1
(0.542/0.375 vs 0.500/0.292); free-scale fits put extent ratio off by
a median factor 1.039 / 0.961 / 0.944 — the extent ratio is a ~±4%
scale estimate, worth revisiting. Wide depth edges are 0 by
construction (single fronto-parallel z=0 enrollment; no fabricated
depths), exactly as labelled.

## Corrections to Build J summary wording (historical JSONs untouched)

1. Two different normalizations were conflated. The Build J
   `pos/pos.max()` description is correct for the **cohort** path
   (`query_weighting` cohort scoring: per-channel
   `fac = pos / pos.max()` over cohort column maxima — since
   Build O via `_cohort_colmax`). The **enrollment** path
   (Build K L3-fix, `pipeline._normalize_mean_one` — since
   Build O the exact `_cap` projection) is mean-1.0 and has no
   max-normalization. The previous wording of this correction
   ("there is no max-normalization") was wrong for the cohort
   path: both normalizations coexist and are not interchangeable.
2. "pairs ⊆ cloud" and "pairs ⊆ allowed" are two different
   invariants that the J summary conflated: the Build I Step-0 gate
   is **pairs ⊆ allowed** (epipolar-band candidate filter under
   `pose_known_views`), while verify3d asserts matched roots are
   members of the enrolled **cloud**. Both hold; they are not the
   same statement.

## Tests

`tests/test_build_l.py`: 16 tests (planar z=0 + arbitrary tilted
plane exact recovery, depth-order twin disambiguation, NaN cloud
rejection, finite pose-known diagnostics, abstained-COLOUR
exclusion, unified coverage/modifier bypass, vsim masking/fit,
L-BFGS-B combo, query-weight COLOUR guard, finite guards,
single-pass `run_query`, mean-normalize default, hygiene).
Full suite: **551 passed, 1 skipped, 4 xfailed, 1 pre-existing
deselect** (Build G binder test), including
`test_build_c1_real_stability.py`.

## Deferred / carried

- #12 empty-sector masking: deferred by instruction
  (`READOUT_TEMPERATURE_V2["STRUCTURE"]` untouched).
- CO3D readiness as recorded in Build K (explicit camera table
  adapter; `verify3d` remains tag-free).
- Scale calibration: the extent-ratio scale is measurably ~4% off on
  interp/extrapolation (free-scale medians above) — candidate
  follow-up, not changed here.
