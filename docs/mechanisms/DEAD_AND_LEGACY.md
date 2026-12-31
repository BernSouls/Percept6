# Dead & Legacy Registry (Stage 1)

> Verified against live code at HEAD `0da90bd`. "Dead" = no live production caller / retired by design; "legacy" = live but superseded-shaped. Do not delete without checking the pin tests named.

## Deleted / Retired (history, do not resurrect blindly)

| Item | Where | Status |
|---|---|---|
| v2 compact descriptor (`READOUT_DIMS_V2`) | `mechanisms/contracts/contracts.py:78-81` | **DELETED** (Part 3). `descriptor_version` plumbing kept, only `"v1"` valid. Width checks `==8`/`==17` elsewhere = legacy stubs. |
| Binder (`orchestration/binder.py`) | `mechanisms/fixed_features/build.py` docstring | Deleted; minted ~500k typed edges/view (~98% discarded). m70 reads anchors + node_positions only. |
| `geometry_ops` dead helpers (`axial_wrap`, `axial_mean`, `assoc_pair_geometry`, `footprint`, `containment_values`) | `mechanisms/contracts/geometry_ops.py` docstring | Removed Part 2C-GEO (no production caller). `size_ratio` sole survivor. |
| EMA link rule for CurveComplex | `mechanisms/contours_ownership/complex_links.py` docstring | Replaced by one-step geometry (EMA 0.0-on-first-frame → singletons; weighted → mechanisms.fixed_features-swallowing). |
| Z5 STRUCTURE-only relax rule (<0.66) | `mechanisms/attention_memory/memory_attention.py` docstring | Replaced by multi-cue median rule (0/90 false-relax vs 14/90). |
| Symmetric log-odds ownership fusion | `mechanisms/figure/figure.py` `_fuse_gain` docstring (Z7f) | Replaced: enclosure unipolar-positive, consistency clipped ±0.95. Old "orange glow" 0.50 plateau = this bug. |
| Runner opt-in flags (`enable_l7_full_guards`, `enable_cf_smoothing`, `enable_robust_belief_bbox`, `enable_local_ordinal`, `enable_ref2d_population`, `enable_motion_gated_places`, `enable_figure_gain`, `enable_persist_ego_exclusion`, `enable_anisotropic_kp`, `enable_instant_cut_set`, `enable_l9_static_readmit`) | `mechanisms/orchestrator/runner.py:941+` | **Params deleted** (Part 4); now unconditional sole paths. Passing them = TypeError by design. |
| Chamfer enclosure (Z7f/Z7g) as figure path | `mechanisms/enclosure/interior_field.py` vs figure slice | Superseded by screened-Poisson (Z7h) in figure; chamfer remains for `interior_field_for` consumers. "Mondrian box shadows" retired. |

## Unwired / Dark (exists, deliberately not live)

| Item | Location | Gate |
|---|---|---|
| `tier_agreement` | `mechanisms/learned_atoms/v3_basis.py:879` | Report-only (Phase-E STOP). Scripts reference it; no production wiring. |
| Learned atoms package | `mechanisms/learned_atoms/__init__.py:9` | `learned_atoms = False` until Prompts 2-6 gates. |
| Keypoint lens | `mechanisms/fixed_features/keypoints.py` docstring | DARK (1.08-1.48px localisation vs 0.50px gate). |
| Periodic suppression lever | `mechanisms/consensus/consensus.py:159/:382` | `periodic_strength=0.0` both sites (Cleanup-4/4b; enabling floods IoU 0.542→0.340). |
| Chroma-diff variant | Cleanup-3 (rejected) | Measured 0.514 vs 0.542 — not shipped; `_activity_col_both` is live. |
| Border-ownership occlusion edges | `mechanisms/motion_ego_rigidity/dorsal.py` `occlusion_order_cue` | `bo_sign=None` default = OFF. |
| `ego.split_tracks_bg_fg` | `mechanisms/motion_ego_rigidity/ego.py:276` | Legacy test-only helper; canonical splitter is `fg_split.split_bg_fg` (06). |
| BO_WEIGHTS reserved keys (`enclosure`, `convexity`, `symmetry`) | `mechanisms/contracts/_text.py` (via interior_field docstring) | DEFINED but never consumed. |

## Duplicate / Divergent Constants (audit flags)

| Constant | Sites | Note |
|---|---|---|
| Chain min polyline | `mechanisms/contours_ownership/chain_polylines.py:40` (=3) vs `mechanisms/contracts/_text.py:51` (=8) | Two consumers, two values — do not "unify" blindly. |
| Gabor params | `mechanisms/contracts/_text.py:317-333` vs `contour_field.py:89-97` mirrors | Mirrored via `_p()` lookups; drift risk if `_text` changes without mirror check. |
| Enclosure work size | `INTERIOR_WORK_SIZE=64` (`_text.py:501`) vs `_SP_WORK=128` (figure.py:799) | Deliberately different paths (chamfer vs Poisson). |
| Dims 58/61/33/29 | `contracts.py:74-86` (source) + placemap aliases :92-95 | Aliases documented as mirrors of the contract. |

## Superseded Scripts (provenance only)

| Script | Superseded by | Note |
|---|---|---|
| `make_z8d_smechanisms.contractsboard.py`, `make_z9_smechanisms.contractsboard.py` | `make_z95_smechanisms.contractsboard.py` | Z9.5 = corrected retraced masks, L10 OFF. Z8a.1 hand masks were wrong (chopped backs/spikes/missed heads). |
| `pc_eval_video.py` (fg_split home) | `mechanisms/motion_ego_rigidity/fg_split.py` | Thin re-export remains; canonical code in 06. |
| `contours.py` shock-mechanisms.fixed_features | `contour_field.py` (peaks) + `contour_structure.py` (moved verbatim) | Shim re-export keeps imports working. |
| `diag_atoms_curves.py` variants | production (unchanged) | sim_cal==sim_inv==raw measured; dspace smechanisms.contracts-only 0.0. Diagnostic only. |

## Known Dead Signals (measured, Phase D)

- **BOUNDARY[28] t_junction ≡ 0 on tracked-z4 cat1 t15–26** (full std 0.205): sidecar positions froze at enrollment; S2.2-5 propagation fix in runner slice (signatures stale by design).
- **cat5_t0051 flood** (frac 0.752) logged in xray_channels — a live false-positive region, not dead code, but a standing audit target.

## Addendum (Stage-2 Step 0): legacy width sites — live status confirmation

Verified at HEAD `0da90bd`+Stage-1 (`06cf2f5`). The `==8`/`==17`
width checks below are **v2-stub-only branches**: live v1 widths are
COLOUR=61 / BOUNDARY=58 (`contracts.py:74`), so the `==8`/`==17`
paths never fire on production v1 mats. They are kept (not deleted)
because legacy stub mats still flow through tests/replays. Line
numbers are the live ones (the Stage-1 tasking lines had drifted).

| Site | Live line | Status |
|---|---|---|
| `shape[1] == 8` COLOUR row filter (v2-stub-only) | `mechanisms/attention_memory/memory_attention.py:493` | DEAD on v1 (61 dims); live only for legacy 8-dim stub mats |
| `_colour_stripped` (`shape[1] == 8` → `m[:, :6]`) | `mechanisms/attention_memory/memory_attention.py:566` (:558 def), used :597,:663 | No-op on v1; strips v2 conf/abstain slots 6:8 on stubs |
| `shape[1] == 8` prototype row filter (slot7<0.5, slot6≥0.2) | `mechanisms/attention_memory/memory_attention.py:590` | v2-stub-only; v1 path unfiltered ([Phase A] note :581) |
| `_mv.shape[1] == 8` branch | `mechanisms/attention_memory/memory_attention.py:659` | v2-stub-only |
| `shape[1] == 17` branch | `mechanisms/attention_memory/memory_attention.py:673` | Legacy STRUCTURE stub width; dead on v1 (29) |
| `shape[1] == 58` branch | `mechanisms/attention_memory/memory_attention.py:681` | **LIVE** — v1 BOUNDARY width (58) |
| `shape[1] == 8` cue guard | `mechanisms/attention_memory/memory_attention.py:1172` | v2-stub-only |
| `SIGMA_FLOOR_PX = 1.0` | `mechanisms/orchestrator/runner.py:56` (used :5204,:5246,:5618-5619) | **LIVE**; pinned by `tests/test_z95_phaseA_sigma.py:67` |

Rigidity outlier-exclusion history (context for the `==`-style
legacy guards above): `_affine_cost` evolved unweighted sum →
Huber IRLS fit-only ([Build Z]: one gross outlier flipped verdicts)
→ winsorized cost at cap2=25 (5σ) ([Z9.5 F15]) → fractional-trim
attempt REJECTED (broke hinge detection, slipped split t=4→t=5;
trimmed sum is not χ²-distributed) → winsorize + exclude r²>cap2
points up to `max_out_frac=0.1` with refit ([Phase A3],
`mechanisms/motion_ego_rigidity/rigidity.py:188-245`). `perspective_relief_px` similarly
moved max→p90 ([Build V], rigidity.py:36-58: one z=30 pin had
inflated the acceptance gate to 26.2px).

## Addendum (Cleanup Phase 1, from `ca50db3`): deletions & shim removal

Whole-repo reference audit (code + tests + scripts; build bundles and
historical findings prose excluded) before every deletion. Git history
is the archive; no `_old/` copies made.

**Deleted scripts (zero live callers/test imports after audit):**
`scripts/make_z8d_smechanisms.contractsboard.py`, `scripts/make_z9_smechanisms.contractsboard.py`
(only a docstring mention in `make_z95_smechanisms.contractsboard.py`, updated),
`scripts/z9_grower_ablation.py`, `scripts/trackb_check.py`,
`scripts/trackb_unmasked.py`, `scripts/runner_only.py`,
`scripts/ruler_rigorous.py` (referenced nothing live; its only
`pc_eval_w_trackA_bonn` mention was a comment),
`scripts/pc_eval_build_g.py`, `scripts/pc_eval_build_j.py`,
`scripts/pc_eval_build_l.py`, `scripts/pc_eval_w_trackA_bonn.py`
(only comment mentions in the two deleted scripts above),
`scripts/pc_eval_w_trackB_animals.py`, `scripts/pc_eval_cues_video.py`
(only docstring/comment mentions in `inspect_memory.py`).

**Deleted JSON snapshots (superseded by Phase D/E outputs; no live
readers):** `xray_z8d/smechanisms.contractsboard.json` and `xray_z9/smechanisms.contractsboard.json`
(superseded by `xray_z9_5/smechanisms.contractsboard.json`), `xray_z9/grower_ablation.json`
(generator deleted), `xray_z5/channel_stats.json`,
`xray_z6/channel_stats.json`, `xray_z7a/channel_stats.json`
(superseded by `xray_channels/channel_stats.json`). Kept baselines:
`xray_z9_5/smechanisms.contractsboard*.json`, `xray_channels/channel_stats.json` + PNGs,
`xray_2_5b/summary.json` + `phaseE_analysis.json`, and all per-build
`stats.json` records (unique historicals, not duplicates).

**Kept scripts with exact live callers (verified):**
`pc_eval_video.py` — imported by `tests/test_build_t.py`,
`test_build_u.py`, `test_build_v.py`, `test_z9_phase2.py`; path-loaded
by `test_z7a_consensus.py`. `pc_eval_build_f.py` — path-loaded by
`test_build_f2_v2_invariants.py`, `test_build_f3_audit_fixes.py`.
`pc_eval_build_h.py` — path-loaded by `scripts/co3d_eval_adapter.py`;
absolute-path string in `tests/test_build_q.py`. `pc_eval_build_i.py` —
path-loaded by kept `pc_eval_build_k.py` / `pc_eval_build_m.py`.
`pc_eval_build_k.py` — path-loaded by `tests/test_build_k.py`.
`pc_eval_build_m.py` — path-loaded by `tests/test_build_m.py`.
`co3d_eval_adapter.py` — live harness (loads `pc_eval_build_h`).
`make_z95_smechanisms.contractsboard.py` — live generator of the z9_5 smechanisms.contractsboard.
`analyze_2_5b_phaseE.py` — Phase 3 fix target.

**Facade re-export shims removed (callers/tests migrated to owning
modules first):** `mechanisms.figure.figure` → `mechanisms.enclosure.enclosure` (figure keeps
only its internally-used `_enclosure_map` import; `_diffuse_enclosure`,
`_texture_ridge`, `_sp_assemble`, `_SP_*`, and the unused
`planes_from_rgb` re-export are gone — `tests/test_l7_l8_l9_l15b_flags.py`
still patches `mechanisms.figure.figure._enclosure_map` because that is where
`build_figure` looks the name up). `mechanisms.orchestrator.runner` → `tracking_view` /
`ego_cohort` (runner keeps internal imports it actually calls).
`placemap.py` keeps only `build_place_map` / `build_foveated_place_map`
(+ genuinely used imports); pass helpers/constants now imported from
`placemap_v2_precompute` / `placemap_frame` / `placemap_readouts`.
`correspondence.py` keeps only `match_pair` / `NoCorrespondence`;
helpers now imported from `correspondence_proposals` / `_assign` /
`_smechanisms.contracts` / `_refine`. Unused contracts re-exports (`READOUT_DIMS`,
`READOUT_SCALES` in placemap; `READOUT_TEMPERATURE` in correspondence)
also removed; test migrated to `contracts`.

**Legacy helper deleted:** `mechanisms.motion_ego_rigidity.ego.split_tracks_bg_fg` (documented
legacy/test-only). Sole caller `tests/test_new_cues.py` migrated to
the canonical `mechanisms.motion_ego_rigidity.fg_split.split_bg_fg` (fixture-verified identical
mask, mode `static`).

**Wiring baseline:** two deliberate new ALLOWED edges from the direct
imports — `12_orchestrator -> 04_enclosure` (runner) and
`13_diagnostics_eval -> 04_enclosure` (`make_xray_z8b.py`).

## Addendum (Cleanup Phase 2): physical cutover to `mechanisms/` packages

All 101 non-foreign live modules moved (git mv) into importable
packages under `mechanisms/<bare_name>/` (folder keys unchanged):
`mechanisms/contracts/` (ex `core/*`, ex `matching/m70/{contracts,
geometry_ops,graph_keys}`, `concept_graph.py`, `parameters/_text.py`),
`mechanisms/fixed_features/` (ex `graph/*`, non-foreign `lenses/*`,
non-foreign `perception/*` frontend files, ex `matching/m70/frontend.py`),
`mechanisms/contours_ownership/` (non-foreign contour/chain/ownership
perception files), `mechanisms/consensus/`, `mechanisms/enclosure/`,
`mechanisms/figure/`, `mechanisms/motion_ego_rigidity/` (ex `p6ext`
motion files + ex `matching/m70/dorsal.py`),
`mechanisms/channels_placemap/`, `mechanisms/similarity_scoring/`,
`mechanisms/attention_memory/`, `mechanisms/geometry_3d/`,
`mechanisms/learned_atoms/` (ex `matching/atoms/*`),
`mechanisms/orchestrator/` (ex `p6ext/runner.py`),
`mechanisms/diagnostics_eval/` (ex `matching/m70/{diagnostics,
evaluation}.py`; scripts stay in `scripts/`).

Name-collision resolution: ex `matching/m70/digests.py` →
`mechanisms/contracts/m70_digests.py` (ex `core/digests.py` keeps
`digests.py`). `CHANNELS` (was defined in `matching/m70/__init__.py`
and re-exported via contracts) is now defined in
`mechanisms/contracts/contracts.py`. The `matching.atoms` package flag
`learned_atoms = False` moved with the package `__init__.py`.

Deleted legacy dirs: `matching/`, `p6ext/`, `graph/` (emptied) and
root `concept_graph.py` (moved). Surviving legacy-path files are
exactly: the 9 untouched foreign files (`dynamics/settle.py`,
`lenses/{__init__,corner_lens,derived_base}.py`,
`perception/{contour_field,contour_peak,contour_structure,depth,polar}.py`)
plus these 12 minimum single-import shims required by them
(foreign files were NOT edited):
`core/__init__.py` (empty package init),
`core/hashing.py` → `mechanisms.contracts.hashing`
(`_detection_sort_key, clamp, hash_64, serialize_int, serialize_tuple,
serialize_value`), `core/registries.py` → `mechanisms.contracts.registries`
(`CONTOUR_PEAK_STRENGTH_Z_SCALE, population_axis, population_from_values`),
`core/types.py` → `mechanisms.contracts.types` (`Detection,
TypedSignature`), `core/quantize.py` → `mechanisms.contracts.quantize`
(`q_linear`), `core/population.py` → `mechanisms.contracts.population`
(`soft_bump_bins`), `parameters/_text.py` →
`mechanisms.contracts._text` (star; `parameters/__init__.py` kept
verbatim), `lenses/base.py` → `mechanisms.fixed_features.base`
(`LensExecutor`), `lenses/derived_common.py` →
`mechanisms.fixed_features.derived_common` (`compute_endstopped_map`),
`perception/chain_polylines.py` →
`mechanisms.contours_ownership.chain_polylines` (`chain_is_closed,
order_ring_positions`), `perception/filters.py` →
`mechanisms.fixed_features.filters` (`GaborBank`),
`perception/noise_floor.py` → `mechanisms.fixed_features.noise_floor`
(`measured_floor`).

All imports rewritten AST-wide (234 files; incl. `import parameters`
→ `mechanisms.contracts._text`, `from matching.m70 import CHANNELS`
→ `mechanisms.contracts.contracts`). Wiring cv2 ban now covers
`mechanisms/learned_atoms/` + all former-matching mechanism packages.
`mechanisms/__init__.py` and each package `__init__.py` added
(folder-owned except the root marker, allowlisted).

Phase 3 addendum (25c189c, 6c60774, 4aa0033, c149511; no deletions):
dorsal propose-only seam cuts/hinge links/fragment preservation
(`mechanisms/motion_ego_rigidity/dorsal.py`); consensus/figure
periodic-suppression wall-evidence separation (`cause_raw`/
`strength_raw`/`periodic_mask` exports; figure wall cap + runner
parallax corroboration read raw typing); cold-start flood gate +
provisional starve rescue (`mechanisms/attention_memory/
provisional_seeds.py`, runner gate before persist); Phase-E real
clustered bootstrap (Option B headline, Option A legacy, exact
FP-budget diagnostic) in `scripts/analyze_2_5b_phaseE.py`.
Full record: `docs/verification/cleanup-final-report.md`.

Final-layout addendum (flatten commit; wrapper + legacy roots retired):
the `mechanisms/` wrapper is flattened to the repository root (14
flat packages: contracts/ fixed_features/ contours_ownership/
consensus/ enclosure/ figure/ motion_ego_rigidity/
channels_placemap/ similarity_scoring/ attention_memory/
geometry_3d/ learned_atoms/ orchestrator/ diagnostics_eval/).
The 9 formerly-foreign files are homed (content byte-identical to
their pre-cutover blobs; CRLF normalized in d1e9d8f):
fixed_features/{settle,corner_lens,derived_base}.py and
contours_ownership/{contour_field,contour_peak,contour_structure,
depth,polar}.py.  ALL 13 Phase-2 forwarding shims and the emptied
legacy roots (core/ parameters/ dynamics/ lenses/ perception/)
are deleted; imports rewritten AST-wide (incl. dynamic
__import__("parameters") probes -> contracts._text).  Manifest +
wiring contracts updated (allowlist now empty); bundles fresh.
