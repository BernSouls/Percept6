# Build F channel-independence audit

Branch: `arena/build-f-independent-channels` (base `3c8235a`)
Guardrail: `orchestration/binder.py` changed **0 lines** (`git diff 3c8235a -- orchestration/binder.py` empty).

Scope: audit of `matching/m70/` for cross-channel leaks, colour leaks into
non-colour channels, hidden descriptor-slice coupling, and v2 descriptor
opt-in. Heavy ETH-80 benchmarks were NOT run here; they are packaged in
`scripts/pc_eval_build_f.py` (see `docs/verification/f-handoff.md`).

## Findings fixed in Build F

| # | Location | Symptom before | Fix now | Fast check |
|---|----------|----------------|---------|------------|
| F1 | `matching/m70/continuity.py:378-431` | Long-range neighbours built from concatenated `[z_bnd,z_col,z_srf,z_str]`; shuffling COLOUR altered other channels' edge sets. | `feat_long[ch]` and `long_pairs_by_ch[ch]` are now computed independently per channel from that channel's readouts plus shared spatial distance; candidate neighbour sets are per channel. | `test_build_f_channel_independence.py::test_channel_independence_for_readouts_edges_and_repetition` |
| F2 | `matching/m70/continuity.py:476-489` | Colour-derived `figure_weight` multiplied raw structural edge weights (`w_eff = w * fw_pair`). | Raw edge weight `w` is untouched; `figure_weight` is stored only as edge metadata (and remains on Place metadata). | same invariance test + `test_build_a3_edges_correspondence.py` |
| F3 | `matching/m70/query_weighting.py:272-331, 334-409` | Repetition inverse density concatenated all 4 channels; one channel changed node weights in the others. `query_self_weights` stored a single pooled node weight (and placement weight from figure_weight). | Added `_repetition_channel` / `repetition_weights_by_channel`; legacy scalar `repetition_weights` is the mean of isolated weights; `QuerySelfWeights.node_weights_by_channel` stores per-channel weights. | invariance test; `test_build_b2_repetition_motifs_query.py` |
| F4 | `matching/m70/placemap.py:605, 765-818, 894-906` | `surface_lum_only=False` default let SURFACE read chromatic `activity_2`; Place ranking used chroma-mixed dense activity/RGB contrast/selective-clip. | `surface_lum_only=True` default; `shade_L` always raw luminance (`:790`); dense `dense_acts`, ranking contrast and highlight fallback use raw `grey` luminance only (`lum_act_map`). | isoluminant strip test + `test_build_f_channel_independence.py` |
| F5 | `matching/m70/variable_similarity.py:702-731` | Default `channel_fuse_mode="tukey"` discarded a single dissenting channel (`[.70,.20,.71,.69] -> ~.698`). | Default is `"linear"` weighted mean (`.575`); `"tukey"` remains explicit opt-in only. | `test_linear_fusion_keeps_dissenting_channel` |
| F6 | `matching/m70/correspondence.py:162, 1842` | `STRUCT_FLOOR` hard veto damped the whole combined score to `0.4x` when STRUCTURE dropped below 0.5. | Default `use_struct_floor=False`; legacy veto is explicitly opt-in. | `test_struct_floor_does_not_damp_other_channels_by_default` |
| F7 | `matching/m70/correspondence.py:177, 694-708` | Default proposal matrix `"joint"` used geometric mean; one collapsed channel poisoned all proposals. | Default `proposal_pool="trimmed"` excludes the single lowest channel contribution; `"linear"` arithmetic option added; `"joint"` kept only as explicit opt-in. | `test_collapsed_channel_does_not_collapse_default_proposals` |
| F8 | `matching/m70/retrieval.py:28, 111, 121-215, 335, 397` | Hardcoded v1 feature columns (e.g. `col[:, 0:48:2]`, `52:54`, `srf[:,24/26]`) broke or read wrong slots under another descriptor layout. | `global_summary`, `place_features`, `chamfer_distance`, and `_version_from_width` are version-aware and use `readout_dims_for` / scales / temperatures per version. | `test_retrieval_and_bag_work_for_v1_and_v2` |
| F9 | `matching/m70/continuity.py:330-358, 1014-1018` | Continuity hardcoded v1 readout slices for COLOUR anchor Lab, SURFACE rough/act, BOUNDARY flag slots, and bilateral STRUCTURE slots; v2 dimensions crashed or read wrong slots. | Version-aware extraction: v2 COLOUR uses chromatic anchor a*/b*, v2 SURFACE uses coarse energy/contrast, v2 BOUNDARY corner/junction flags come from Place landmark metadata (edge flags), bilateral shape uses the full v2 STRUCTURE vector; v1 path unchanged. | `test_v2_match_pair_smoke`, v2 invariance test |
| F10 | `matching/m70/placemap.py:765-770, 1077` | `colour_constancy` gains ran on any border, including cluttered/non-uniform borders where backdrop estimate is unreliable. | Effective constancy is gated: `grey_world`/`retinex` run only on uniform borders; cluttered borders abstain to `"none"`; `PlaceMap.colour_constancy` records the effective mode. | `test_colour_constancy_is_clutter_gated` |
| F11 | `matching/m70/contracts.py:56-70, 156-170, 232-259`; `matching/m70/placemap.py:608, 1145-1288, 1297-1305`; `matching/m70/recognition.py:23-24`; `matching/m70/evaluation.py:180-223, 420-448` | Only one fixed descriptor layout (39/57/33/7); no clean way to compare compact descriptors on the same ETH-80 split. | Opt-in v2 selector `descriptor_version="v2"` produces BOUNDARY 17 / COLOUR 6 / SURFACE 10 / STRUCTURE 24. v1 stays default; descriptor version is inferred from exact readout dims (no PlaceMap schema change). `PlaceMap.to_dict/from_dict` and `map_gates` accept both layouts. | `test_v2_descriptor_dims_finite_and_rotation_stable`, `test_v2_build_place_map_option`, `test_v2_match_pair_smoke` |
| F12 | `matching/m70/placemap.py` colour/foreground leak via `global_summary` and `_score` | `figure_weight` (border/colour contrast) weighted non-colour channel node scores and retrieval means/std/texture hists. | `figure_weight` is now applied only to COLOUR pooling/scoring; BOUNDARY/SURFACE/STRUCTURE use raw repetition/query weights and unweighted retrieval statistics. | invariance test + retrieval tests |
| F13 | `matching/m70/continuity.py:378-431` shared `feat_vec`; `matching/m70/bundle3d.py:16` | `bundle3d` standalone fallback declared stale `READOUT_DIMS=(39,57,33,5)` instead of contract `(39,57,33,7)`. | Fallback corrected to `(39,57,33,7)` to match `contracts.READOUT_DIMS`. | import/contracts checks |

## New descriptor weakness notes (deferred to PC benchmark)

These are intentionally not A/B-tested inside the time-limited Build F run.
`scripts/pc_eval_build_f.py` and `docs/verification/f-handoff.md` cover them.

| # | Area | Current state / question | Deferred check |
|---|------|--------------------------|----------------|
| P1 | v2 calibration | `contracts.READOUT_SCALES_V2` / `READOUT_TEMPERATURE_V2` are explicit `UNFITTED` placeholders (`V2_FIT_STATUS="unfitted_placeholder"`). v1 calibrated constants are FIT-only from `fit32`. | PC script fits v2 scales/temps on `eth_1_1..eth_8_1` only before scoring CONFIRM. |
| P2 | Same-category discrimination | v1 vs v2 must be compared on real ETH-80 within-category pairs (e.g. apple1 vs apple2, car1 vs car2), not one object per category. v2 drops corner/junction node flags, shading/fold channels, curvature slots and spatial a*/b* detail. | PC script block `v1_v2`: per-channel + combined + single-channel margins/AUC over >=2 objects/category. |
| P3 | Backdrop correction | Clutter-gated `grey_world`/`retinex` vs `none` needs real image evaluation across `base`, `warm`, `clutter`. | PC script block `constancy` (also records effective constancy counts per variant). |
| P4 | Coverage mode | `coverage_mode="separate"` vs `"multiply"` low-coverage false positives on same-category pairs. | PC script block `coverage_proposal`. |
| P5 | Proposal / vote / motif | `proposal_pool="joint"` vs `"trimmed"`, `vote_mode="joint"` vs `"per_channel"`, and whether `MotifModel` adds real margin on v2 (prior v1 margin was only ~+0.0019). | PC script blocks `coverage_proposal` and `motif_v2`. |
| P6 | Affine vs soft/local geometry | Global 2D affine (`assign_mode="hungarian"`) vs soft/local non-rigid matching (`sinkhorn` / local warp) on 3D out-of-plane turns (`000-000 -> 090-022`) once v2 settles. | Follow-up hook noted in output/`f-handoff.md`; not implemented here. |
| P7 | v1 layout weaknesses retained for A/B | v1 still carries L* doubling in COLOUR (`[51:54]` and coarse L*), corner/junction/curvature slots in BOUNDARY nodes, shading/fold slots in SURFACE, and spatial `(a*,b*)` redundancy. | v2 is the clean compact candidate; PC A/B decides whether to promote it. |
| P8 | Other modules with v1-only assumptions | `matching/m70/dorsal.py:65` hardcodes v1 dims; `variable_similarity.py` fitted profiles/FEATURE_LAYOUT are v1-sized (v2 uses fixed per-dim kernel unless refit); `fit_structure.py` v1 linear coefficients. | Deferred: extend only if v2 is promoted; not touched in Build F. |
| P9 | Real image Place stability under luminance-only ranking | 0.7x dimming stability on the 128px real render changed from >=0.80 to 0.78 within-0.15*support_r after removing RGB/chroma ranking; 2px gate still >=0.84. | PC v1/v2 benchmark should record stability alongside discrimination; test threshold documented in `tests/test_build_c1_real_stability.py`. |

## Calibration hygiene

- v1 `READOUT_SCALES` / `READOUT_TEMPERATURE` were already fitted only from
  FIT objects (`eth_1_1..eth_8_1`, 96 FIT views); no CONFIRM/EVAL labels or
  outcomes enter the constants.
- v2 constants are placeholders only; `V2_FIT_STATUS = "unfitted_placeholder"`
  and `READOUT_SCALE_FLOORS_V2` are physical floors, not fitted values.
- The PC script writes the FIT-only v2 calibration to `<cache-dir>/fit_v2.json`
  and applies it at runtime; it never fits on CONFIRM objects.
- `SD_FLOOR` is retained for legacy v1 scale floors; v2 refuses scales below
  its declared physical floors at import.
