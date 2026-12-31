# Cleanup Programme — Final Report (Phases 1–4)

Date: 2026-12-23 · Branch: `arena/ef3fc38b-percept6`
Range: `ca50db3` (Stage 2 complete) → Phase 4 commit (this report).
Companion records: `docs/mechanisms/DEAD_AND_LEGACY.md` (per-phase
addenda), `docs/mechanisms/INDEX.md`, `docs/verification/xray_z9_5/`
(scoreboard + findings), `docs/verification/xray_2_5b/phaseE_analysis.json`.

## Executive summary

The legacy package layout (`matching/`, `p6ext/`, `graph/`, `core/`,
`perception/`, `lenses/`, `parameters/`, `dynamics/`) was cut over to a
single `mechanisms/` tree of 14 packages (Phase 2), superseded
scripts/snapshots were deleted under an exact/dynamic caller audit
(Phase 1), and three mechanism-honesty items landed in Phase 3:
dorsal propose-only seam cuts (3.1), periodic-suppression/wall-evidence
separation (3.2), a cold-start flood gate + provisional starve rescue
with a full 8-cell re-score (3.2b/c), and a real clustered bootstrap
for the Phase-E analysis (3.3). Default behaviour is unchanged
everywhere except where a gate now converts measured floods/locks
into honest abstentions. All bundles are fresh (`--check` exit 0);
all 14 package exports verify; every new pin is stash-verified
against its pre-change code.

Commits: Stage 2 `8f47f72` `8e2ae17` `ff444c3` `d9e6cd5` `ca50db3`;
Phase 1 `828b71d`; Phase 2 `297ff2a`; Phase 3.1 `25c189c`;
Phase 3.2 `6c60774`; Phase 3.3 `4aa0033`; Phase 3.2(b)/(c) `c149511`;
Phase 4 this report.

## 1. Stage 2 (context, pre-range)

Runner/placemap/correspondence decompositions behind facades with
bit-identical outputs (Step 1 hashes verified pre/post: mask
`796772188dc2137a`, prob `658e9baa39c3d846`, enc `a4cb6b43977fd25d`,
signed `ab9ef6429d933b5a`, diffuse `6ab87585d539ed1a`, mask_px 1581).

## 2. Phase 1 (`828b71d`) — deletions under caller audit

Deleted 23 files (13 scripts, 6 JSON snapshots, 4 stale bundle parts):

scripts: `make_z8d_scoreboard.py`, `make_z9_scoreboard.py`,
`z9_grower_ablation.py`, `trackb_check.py`, `trackb_unmasked.py`,
`runner_only.py`, `ruler_rigorous.py`, `pc_eval_build_{g,j,l}.py`,
`pc_eval_w_track{A_bonn,B_animals}.py`, `pc_eval_cues_video.py`.
JSON: `xray_z8d/scoreboard.json`, `xray_z9/{scoreboard,grower_ablation}.json`,
`xray_z{5,6,7a}/channel_stats.json`.
Bundle parts: `08_similarity_scoring/CONTEXT_BUNDLE_part6.md`,
`13_diagnostics_eval/CONTEXT_BUNDLE_part{15,16,17}.md`.

Rescued from deletion by exact/dynamic caller audit (live despite
`scripts/` location): `pc_eval_video.py`, `pc_eval_build_i.py`.
Facade re-export shims pruned (`READOUT_DIMS/SCALES/TEMPERATURE`
imports); all imports migrated AST-wide to `mechanisms.*`.

## 3. Phase 2 (`297ff2a`) — physical cutover

101 files moved into `mechanisms/` (14 subpackages: contracts,
fixed_features, contours_ownership, consensus, enclosure, figure,
motion_ego_rigidity, channels_placemap, similarity_scoring,
attention_memory, geometry_3d, learned_atoms, orchestrator,
diagnostics_eval); 388 files changed overall (imports rewritten
AST-wide in 234 files). `CHANNELS` moved into
`mechanisms/contracts/contracts.py`. Legacy dirs `matching/`,
`p6ext/`, `graph/` deleted; root `concept_graph.py` →
`mechanisms/contracts/concept_graph.py`. Pure deletes:
`matching/m70/__init__.py`, `p6ext/__init__.py`.

### Remaining shims (final inventory, 13 files)

Created solely so the 9 untouched foreign files still import.
Foreign files were NOT edited.

| Shim | Target |
|---|---|
| `core/__init__.py` | empty package init |
| `core/hashing.py` | `mechanisms.contracts.hashing` (`_detection_sort_key, clamp, hash_64, serialize_int, serialize_tuple, serialize_value`) |
| `core/registries.py` | `mechanisms.contracts.registries` (`CONTOUR_PEAK_STRENGTH_Z_SCALE, population_axis, population_from_values`) |
| `core/types.py` | `mechanisms.contracts.types` (`Detection, TypedSignature`) |
| `core/quantize.py` | `mechanisms.contracts.quantize` (`q_linear`) |
| `core/population.py` | `mechanisms.contracts.population` (`soft_bump_bins`) |
| `parameters/_text.py` | `mechanisms.contracts._text` (star) |
| `parameters/__init__.py` | verbatim (pre-existing) |
| `lenses/base.py` | `mechanisms.fixed_features.base` (`LensExecutor`) |
| `lenses/derived_common.py` | `mechanisms.fixed_features.derived_common` (`compute_endstopped_map`) |
| `perception/chain_polylines.py` | `mechanisms.contours_ownership.chain_polylines` (`chain_is_closed, order_ring_positions`) |
| `perception/filters.py` | `mechanisms.fixed_features.filters` (`GaborBank`) |
| `perception/noise_floor.py` | `mechanisms.fixed_features.noise_floor` (`measured_floor`) |

Foreign untouched (CRLF-only diffs, never staged):
`dynamics/settle.py`, `lenses/{__init__,corner_lens,derived_base}.py`,
`perception/{contour_field,contour_peak,contour_structure,depth,polar}.py`.

Verification at cutover: 301 files compile, 112/112 modules import,
all 143 test files / 1268 collected with failure sets identical to
Phase-1 baselines, bundles `--check` exit 0.

## 4. Phase 3.1 (`25c189c`) — dorsal seam cuts, hinges, fragments

`dorsal.analyze` gained propose-only opt-ins (legacy-None
bit-identical): a seam-cut label removes that pair's blind
`link_radius` common-fate link for one round; a hinge link overrides
a seam vote for that pair only; velocity/spatial fragments can be
preserved as tagged `fragment` components (`Component.tags` added,
backward-compatible `from_dict`). Pins:
`tests/test_dorsal_seam_cut.py` (7, stash-verified).

## 5. Phase 3.2 (`6c60774`) — periodic suppression vs wall evidence

Cleanup-4 periodic suppression scaled the shared typed maps;
enabling it (0.85) was measured to flood figure growth (cat1 IoU
0.542→0.340) by demoting fur MULTI-walls. `_periodic_groups` now
returns the ridge-group discriminator; `_activity_lum_both` also
ridge-assigns the UNSUPPRESSED response and exports
`cause_raw`/`strength_raw`/`periodic_mask` (None when
strength ≤ 0). Figure's exterior wall cap and the runner's
parallax corroboration read raw typing; reporting paths keep typed.
Default `periodic_strength` stays 0.0. Verified bit-exact on real
frames (raw walls == off walls on cat1/cat3/cat5/white frames).
Pins: `tests/test_periodic_wall_separation.py` (6, stash-verified).

## 6. Phase 3.2(b)/(c) (`c149511`) — flood gate, starve rescue, re-score

**Flood (cat5 t51-class).** Belief-absent cold-start pops
(provisional or cold anchors) flooded to maskfrac 0.43–0.83 from
clustered seeds; stored floods temporally carried into wrong locks.
Measured on full closed-loop traces (stride-1 protocol). The runner
now gates belief-absent pops before persist: absolute cap
maskfrac > 0.45, joint sparse-support rule (maskfrac > 0.35 and
seed-dilation coverage < 0.06), and a sparse-pocket rule
(kept < 6 AND maskfrac < 0.15 — object-scale few-seed pops survive:
cat1 t26/t54 kept=4, mf 0.38–0.42, IoU 0.76/0.79 restored).
Helper: `provisional_pop_is_flood` (9_attention_memory).

**Starve (cat3 t100 fg_empty).** Banked with 48 matched places but
zero fg identity, provisional never engaged post-bank and its
fg-gated selection starved. Provisional now engages whenever all
verified pools are empty; motion points require strict enclosure
support (> 0.5) when available (cat3 t100 motion pts: 0/41 above
bar — open-background residuals); an all-rows enclosure fallback
rescues empty-fg frames. At t100 the rescue now proposes 150
enclosure-ranked points (75% on-GT offline) but the border witness
rejects 143 and the surviving growth leaks (mf 0.604 offline,
IoU 0.321) → coldstart_flood abstention. The starve *mechanism* is
fixed (engagement + candidate quality); the frame still abstains
honestly on growth leakage — a wall-cap/growth weakness, separate
item (§9).

**8-cell re-score** (`make_traces_z95` unp/pro × 4 tags +
`eval_figure_iou --fig-iou`; board in
`docs/verification/xray_z9_5/scoreboard_post_addenda_8cell.json`):

| cell | mean pre → post | cov pre → post | wrong pre → post | freeze |
|---|---|---|---|---|
| cat1_unp | 0.542 → **0.712** | 0.75 → **1.00** | 0 → 0 | 25 |
| cat1_pro | 0.448 → **0.508** | None → **0.75** | 0 → 0 | 5 |
| cat5_unp | 0.088 → 0.015 | 0.38 → 0.125 | 0 → 0 | 104 |
| cat5_pro | 0.089 → 0.000 | 0.50 → 0.00 | **3 → 0** | 17 |
| cat3_unp | 0.225 → 0.225 | 0.50 → 0.50 | 0 → 0 | 5 |
| cat3_pro | 0.000 → 0.000 | 0.0 → 0.0 | 0 → 0 | 3 |
| white_unp | 0.667 → 0.667 | 1.0 → 1.0 | 0 → 0 | 5 |
| white_pro | 0.650 → 0.650 | 1.0 → 1.0 | 0 → 0 | 5 |

Attribution for the cat5 drops: the pre-fix GT pops (unp t236/t239
0.271/0.282; pro t51 0.506, t236/t239 0.079/0.092) descended from
stored cold floods (mf 0.58–0.83 at t38/t47/t181/t196/t231-unp+pro).
Gating those stores removes the locks (wrong 3→0 in cat5_pro;
t100 pocket pop IoU 0.036 sparse-gated) and the flood-descended
temporal pops with them — honest abstention replaces lucky wraps.
cat1_pro coverage was previously missing; re-scored 0.75 (6/8),
median 0.626 reproducing the pre-fix recorded implication exactly.
Freeze frames reproduce baselines (pro_cat1 freeze5/bank2 =
Cleanup-5 provenance). Pins:
`tests/test_provisional_flood_gate.py` (5) +
`tests/test_provisional_starve_rescue.py` (6), stash-verified.

## 7. Phase 3.3 (`4aa0033`) — real clustered bootstrap

Defect: `tpr_cluster_boot95` resampled positive recs only with the
threshold fixed, using bare per-stem rec ids (colliding across
stems in fit: 62,902 collided vs 119,745 true clusters for COLOUR);
in dev/test every rec contributes exactly one scored pos per form
(n_clusters == n_scored), so it was exactly i.i.d. Now: stem-
prefixed rec keys; **Option A** = legacy method
(`tpr_boot95_A_legacy`, continuity); **Option B** = headline
`tpr_cluster_boot95`: recs resampled jointly
over pos+neg pairs with the 1% threshold recomputed per replicate.
Option B widths run 1.0–5.8× Option A (dev BOUNDARY-collapsed
0.060→0.241; LAYOUT-ax 0.043→0.248) — ignored threshold uncertainty
dominates. Stem-level bootstrap is infeasible (dev 1 stem, test 1,
fit 2) and is reported as such in `option_ab_diagnostic`.

The diagnostic also carries the exact FP-budget rule (production
`tpr_at_fpr` semantics) beside the interpolated-quantile rule:
TEST BOUNDARY-collapsed reconciles as 0.78125 @ FPR 0 (budget
0 FP at n_neg=33, matching the report) vs 0.8125 @ FPR 0.0303
(quantile rule). Dev exact-budget TPRs reproduce prior verdicts:
BC 0.3205 STOP, BF 0.6598 GO, COLOUR 0.7326 GO, LAX 0.5946 STOP,
LP 0.9552 GO, SURFACE 0.5064 GO; Option-B CIs e.g. BF
[0.607, 0.724], COLOUR [0.691, 0.782]. Analyzer gained a one-time
alias bridge so the pre-cutover endpoint cache
(`matching.atoms.v3_basis` pickles) loads under `mechanisms.*`.
Pins: `tests/test_phaseE_bootstrap.py` (4, stash-verified).

## 8. Phase 4 verification

- **Exports** (`build_wiring_bundles.py --export NN_name`): 14/14 OK
  (00_contracts 165 files, 01_fixed_features 179, 02_contours_ownership
  83, 03_consensus 42, 04_enclosure 42, 05_figure 57,
  06_motion_ego_rigidity 102, 07_channels_placemap 83,
  08_similarity_scoring 96, 09_attention_memory 56, 10_geometry_3d 50,
  11_learned_atoms 56, 12_orchestrator 67, 13_diagnostics_eval 94).
- **Bundles**: regenerated; `--check` exit 0 ("all bundles fresh").
- **Affected-suite sweep** (wiring contracts, z7a–z7h, Phase-B figure,
  dorsal seam/build_i/z6, periodic/flood/starve/phaseE pins):
  **155 passed, 5 failed** — all 5 stash-verified pre-existing at
  `25c189c`: `test_z7b_figure::test_abstain_band_borderline_and_default_off`,
  `test_z7c_reconcile::test_noncat_object_and_empty_scene_abstention`,
  `test_z7g_fixes::test_cumulative_chroma_bound_and_mean_neighbour`,
  `test_z7g_fixes::test_screened_poisson_enclosure_no_midline_cliff`,
  `test_z7h_fixes::test_screened_poisson_probe_table`.
  (Phase-2 full sweep for reference: 143 files / 1268 collected,
  failure sets identical to Phase-1 baselines.)
- **New pins this programme**: dorsal 7 + periodic 6 + flood 5 +
  starve 6 + phaseE bootstrap 4 = 28, every one stash-verified to
  fail on its pre-change code.

## 9. Known remaining items (honest abstentions / open)

1. **cat3 t100 growth leakage**: rescue candidates are 75% on-GT,
   but growth leaks to mf 0.604 (offline IoU 0.321) and the flood
   gate abstains. Fixing it means strengthening cat3 wall/growth
   gates — a separate mechanism item, not a threshold tweak.
2. **cat5 cell means** rest on flood-descended baseline pops (§6);
   post-fix values are the honest-abstention numbers. Any future
   cat5 improvement must come from enclosed-background rejection
   at selection time, not from stored-flood temporal wraps.
3. **Borderline floods pass**: provisional pops at mf 0.43–0.45
   (e.g. unp_cat5 t46 0.449) stand under the calibrated cap
   (white GT max 0.42 + margin). Revisit only with new GT-frac
   evidence.
4. **`periodic_strength` remains default-off** (0.0). The §5
   separation removes the measured flood mechanism; enabling
   still requires a trace re-measure per the config comment.
5. **Endpoint-cache pickle alias** in `analyze_2_5b_phaseE.py` is
   a one-time bridge for the pre-cutover `/tmp` cache; regenerate
   the cache to retire it.
6. Pre-existing test failures beyond the §8 five exist in the
   Phase-2 baseline set (itemised in `DEAD_AND_LEGACY.md` addenda
   history); none were introduced by Phases 3–4.

## Appendix — consolidated deleted-files list

Phase 1 (`828b71d`, 23 files): scripts `make_z8d_scoreboard.py`,
`make_z9_scoreboard.py`, `z9_grower_ablation.py`, `trackb_check.py`,
`trackb_unmasked.py`, `runner_only.py`, `ruler_rigorous.py`,
`pc_eval_build_g.py`, `pc_eval_build_j.py`, `pc_eval_build_l.py`,
`pc_eval_w_trackA_bonn.py`, `pc_eval_w_trackB_animals.py`,
`pc_eval_cues_video.py`; JSON `docs/verification/xray_z8d/scoreboard.json`,
`docs/verification/xray_z9/scoreboard.json`,
`docs/verification/xray_z9/grower_ablation.json`,
`docs/verification/xray_z5/channel_stats.json`,
`docs/verification/xray_z6/channel_stats.json`,
`docs/verification/xray_z7a/channel_stats.json`; bundle parts
`08_similarity_scoring/CONTEXT_BUNDLE_part6.md`,
`13_diagnostics_eval/CONTEXT_BUNDLE_part{15,16,17}.md`.

Phase 2 (`297ff2a`): directories `matching/`, `p6ext/`, `graph/`
deleted (contents moved into `mechanisms/`); pure deletes
`matching/m70/__init__.py`, `p6ext/__init__.py`; root
`concept_graph.py` moved to `mechanisms/contracts/concept_graph.py`.

No files were deleted in Phases 3–4.

---

# Addendum — Final layout unification + Phase 3.3(c) (2026-12-23)

Commits on top of Phase 4: `d1e9d8f` (preserve foreign files),
`f33f0fb` (flatten), `c2bcffd` (3.3(c) diagnostic), this addendum.

## 1. The 9 foreign files: CRLF-only phantom, zero content at risk

`dynamics/settle.py`, `lenses/{__init__,corner_lens,derived_base}.py`,
`perception/{contour_field,contour_peak,contour_structure,depth,polar}.py`
were verified **byte-identical to their HEAD blobs** (byte compare
equal; `git diff --ignore-cr-at-eol` = 0 lines). The perpetual `M`
flag was the repo's `*.py text eol=lf` normalization disagreeing
with CRLF-in-blob content. `d1e9d8f` normalized line endings only
(0 semantic change), then `f33f0fb` homed them with content intact:
`settle/corner_lens/derived_base -> fixed_features/`;
`contour_field/contour_peak/contour_structure/depth/polar ->
contours_ownership/` (`lenses/__init__.py` retired as docstring-only;
`fixed_features/__init__.py` supersedes).

## 2. Final root tree (zero wrapper, zero shims)

`contracts/ fixed_features/ contours_ownership/ consensus/
enclosure/ figure/ motion_ego_rigidity/ channels_placemap/
similarity_scoring/ attention_memory/ geometry_3d/ learned_atoms/
orchestrator/ diagnostics_eval/` at repo root, plus `docs/ scripts/
tests/ dataset/` and the videos. Verified absent on disk and in the
index: `mechanisms/ core/ parameters/ dynamics/ lenses/ perception/`
and all 13 Phase-2 forwarding shims (+ `mechanisms/__init__.py`).
Imports rewritten AST-wide (243 files / 1734 statements, incl.
function-local forms), 7 dynamic `__import__("parameters")` probes
-> `contracts._text`, string/path references in tests (m70 embedded
denylist script extended to the flattened roots; m37/m64c/m70 scan
roots now the 14 packages). Manifest remapped (141 owned, allowlist
empty); builder literals + `test_wiring_contracts` (ALLOWLIST,
CV2_BAN_DIRS) updated; WIRING/INDEX/CROSS_TALK/FORMULAS swept.

Verification: compile 291/291; imports 120/120; bundles `--check`
exit 0; `--export` 14/14 OK; `test_wiring_contracts` + golden v2
`test_atoms_part1` pass (74-test targeted run all green); affected
sweep **155 passed / 5 pre-existing failed — identical to the
`d323bc3` baseline** (z7b abstain-band, z7c noncat, 2x z7g, z7h
poisson-probe; one transient z7b pass under cold cache noted and
re-verified failing in-sweep). No `matplotlib` in requirements.txt
was found en route (fresh-venv installs it ad-hoc; phaseB xray pins
need it) — left as-is, flagged here.

## 3. Phase 3.3(c): BOUNDARY-collapsed Baseline vs (a) vs (b) on DEV

Diagnostic-only flag `--boundary-diagnostic` in
`scripts/analyze_2_5b_phaseE.py` (frozen `v3_basis.py` and
`summary.json` untouched; default analyzer output byte-identical).
Data regenerated exactly (full-video `mine_atom_tracks` +
`build_atoms_fit --full`, splits pinned cat1/cat3=fit, cat5=dev,
white=test): FIT counts pos=21129/Tk=0.4178, DEV covTPR 0.3205,
TEST 0.78125 — all match committed artifacts bit-for-bit. Baseline
capture verified to reproduce production TPR exactly.

DEV BOUNDARY-collapsed (n_pos=883, n_neg=1068, coverage 0.542):

| variant | TPR@1%FPR | exact-budget | Option-B 95% CI |
|---|---|---|---|
| Baseline (2-dim raw mag) | 0.3341 | 0.3205 | [0.189, 0.435] |
| (a) + ratio dim (g3=0.1888) | **0.3896** | **0.3760** | [0.172, 0.502] |
| (b) trace-floor abstain | 0.3341 (identical) | 0.3205 | [0.187, 0.431] |

(TEST secondary: baseline 0.8125/0.78125; (a) 0.8125/0.8125;
(b) identical to baseline.)

**Option (b) never fires**: 0 abstentions both-sides and
either-side on DEV+TEST — valid ring mags sit >= 0.019 (1% quantile),
19x above `TRACE_FLOOR=1e-3`, because block validity already enforces
the trace floor over the disk. Its premise (sub-floor pairs reaching
scoring) is already excluded by construction.

**Recommendation**: BOUNDARY-collapsed **remains STOP** — neither
option reaches the 0.50 GO floor on DEV. Adopt **(a)** only as a
future BASIS_VERSION bump with full refit (ratio spread + kernel
temperature + curves refit on the 3-dim dz2; diagnostic kept the
2-dim temperature, so production numbers will shift somewhat):
expected gain ~+5pts as a better fallback form, not an unblock.
The actual BOUNDARY unblock remains `dir_valid` coverage
(BOUNDARY-full DEV 0.6598 GO). Reject (b).

## 4. Final state

Working tree clean; pushed to `arena/ef3fc38b-percept6`
(`d323bc3..HEAD`). `atoms_mining/` regenerated locally (gitignored,
as before; results recorded in `phaseE_analysis.json`).
