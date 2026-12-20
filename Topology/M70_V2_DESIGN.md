# M70 v2 — design, fixes and Arena handoff

Branch: `deepseek/m70-v2-arch`, based on `arena/d8442001-percept6` at `93658fa`.
No measured result JSON (`m70_llr_profile.json`, `m70_dev_eval.json`,
`m70_dev_diag.json`, `m70_ablation_fit32.json`) was edited. `CONFIRM` is never
read, written or referenced. `parameters.MATCH_M70_ENABLED` still defaults to
`False`; every new public entry point calls `_require_enabled`.

## 0a. v2.2 representation pass (verified empirical audit)

Keeps `MATCH_M70_ENABLED` default `False`, Stage 4/5 and
`placement_recognise` untouched, never touches `CONFIRM`; no new dependency,
no DNN, no per-view z-scoring, no `pooling.py` rewrite.  Two commits:
Batch 1 (wiring/flags/geometry) and Batch 2 (cues/selection/scales).

**v2.2 exact readout slot layout (134 dims):**

| Channel | Slots | Contents |
|---|---|---|
| BOUNDARY (39) | 0-23 | 24 sector gradient densities (extent-scaled) |
| | 24 | corner presence `1-exp(-count)` |
| | 25 | junction presence `1-exp(-count)` |
| | 26 | signed figure-side border ownership strength-weighted mean [-1,1] |
| | 27 | signed isophote curvature (coherence + gradient-magnitude gated) |
| | 28 | T-junction occlusion presence |
| | 29 | 3D-vertex Y/L/ARROW presence |
| | 30 | contour termination (end-stopped) presence |
| | 31-38 | 8-bin axial oriented-energy histogram (weighted by gradient magnitude) |
| COLOUR (57) | 0-47 | interleaved (a*, b*) polar sector pairs |
| | 48-50 | axial chroma `(cos 2theta, sin 2theta, coherence)` |
| | 51-53 | anchor Lab (L*, a*, b*) |
| | 54-56 | coarse L* mean, coarse L* contrast, coarse chroma mean |
| SURFACE (33) | 0-23 | sector dense activity |
| | 24-29 | roughness, isotropy, mean activity, mean coherence, cos2phi, sin2phi |
| | 30-32 | smooth-shading gradient magnitude (extent-scaled), frame-relative direction `(cos, sin)` |
| STRUCTURE (5) | 0-2 | r_norm, cos theta, sin theta |
| | 3 | local landmark density `1-exp(-n_local)` (replaces local extent) |
| | 4 | elongation |

**Batch 1 — wiring, flags, broken geometry rules**
1. **Side-car wiring** — `eth80_frontend.ImageGraph.node_positions` keeps the
   (x, y) of EVERY graph node from `ConceptGraph.pattern_node_position_map()`
   (already populated for higher-tier detections); `placemap._sidecar_positions`
   reads it without touching `subgraph.anchor_of_node` or Stage 4/5.  Higher-tier
   detections feed Place candidates (in-core), `_graph_flags` and readouts.
   `work/tools/m70_audit_slots.py` is a read-only slot-occupancy audit.
2. **Bounded flags** — BOUNDARY 24/25/28/29 (and new 30) are saturated presence
   `1 - exp(-count)`, not sparse-count/all-node fractions; `border_own` (26) is
   still the strength-weighted signed mean in [-1, 1].  Junction subtype still
   reads `Detection.k` (`s[0]`) with `class_` fallback.  Triggers use
   `FLAG_PRESENT_MIN = 0.30`.
3. **Collinear V-shape rejection + weight match** — mutual tangent alignment
   `turn <= 35 deg` required in addition to per-endpoint chord alignment;
   emitter weight multiplied by `cos(turn)^2` (matches geometry_only_weight).
   Optional `termination` kind added (disjoint vocabulary, `KIND_FAMILY`,
   geometry_only_weight), fed by end-stopped flags.
4. **Step weights** — `contrast_step`, `texture_boundary`, `fold_step` weight by
   step strength x gap decay (`decay * (1-exp(-delta/thr))`), NOT endpoint
   agreement; SURFACE 1.5x boost removed; `chroma_share` kept for contrast_step.
5. **Mirror symmetry + long-range STRUCTURE** — bilateral symmetry is a true
   bilateral mirror about the estimated principal object axis alpha:
   `theta_i + theta_j == 2*alpha (mod 2*pi)` and `|d_r| <= 0.05` (replaces the
   180-deg point-reflection check).  `part_offset` decays `exp(-gap_n/4)`, and
   STRUCTURE selection reserves `STRUCTURE_BAND_MIN = 2` slots per distance band
   (near <0.25, mid 0.25-0.5, far >=0.5 extent) before filling TOP_K = 8.

**Batch 2 — cues, channel-distinct selection, scales**
6. **BOUNDARY orientation + curvature gate** — 8-bin axial oriented-energy
   histogram over the Place support (slots 31-38); `isophote_curvature` gated
   by gradient magnitude floor `CURVATURE_GRAD_MIN = 0.5` as well as coherence.
7. **SURFACE shading + STRUCTURE[3]** — smooth-shading gradient of the coarse
   L* pass in the Place directed frame (slots 30-32); STRUCTURE[3] is now local
   landmark density `1-exp(-n_local)` (not the tautological local extent).
8. **Channel-distinct neighbour selection** — BOUNDARY prioritizes contour-
   aligned/low-turn chains; COLOUR low-dE continuous links plus strong contrast
   steps; SURFACE normal-consistent shading plus texture/fold steps; STRUCTURE
   stratified distance bands.  `continuity.edge_overlap_diagnostics` reports
   pairwise undirected edge Jaccard overlap as a diagnostic (no forced zero).
9. **Contracts/tools lockstep** — dims `39/57/33/5 = 134`, new scale floors
   (BOUNDARY 31-38 -> 0.10; SURFACE 30 -> 0.25, 31-32 -> 0.50), schema bumps
   `m70-readouts-v5`, `m70-channel-geometry-v4`, `m70-place-map-v4`; scales for
   new slots are placeholders until the Arena refit.

**v2.2 audit follow-up:** BOUNDARY orientation bins are rotated into
`place.frame_angle`; STRUCTURE[3] is `len(loc) / N_view_nodes` (never pegs
at 1.0 on dense patches); `node_positions` is filtered to live `subgraph`
nodes and side-car ids without a signature are skipped; the mirror axis is
chosen by reflection score over both eigenvectors plus vertical pi/2 for
near-circular clouds; `mirror_err` tolerance is `pi/6` in
`EDGE_MAGNITUDE_TOLS`.

**v2.2 Arena refit order:** `python work/tools/m70_fit_readouts.py --all-places`
-> `python work/tools/m70_patch_contracts.py` -> rebuild caches (LLR fit) ->
`m70_fit_vsim.py` -> vsim LLR refits -> `m70_ablation_fit32.py` -> `m70_dev_diag.py`
-> `m70_dev_eval.py` arms -> `m70_compare_arms.py` -> pytest.  Run
`python work/tools/m70_audit_slots.py` read-only before/after to confirm slots
24-38 and 30-32 are non-zero on real images.  No Arena eval was run in this pass.

## 0b. v2.3 matching, calibration and fusion fixes (Blocks A-H)

Code-only pass on `deepseek/m70-v23-arch` (branched from
`arena/6093a6e4-percept6 @ 6b49136`); no ETH-80 refit or Arena eval yet.

- **Block A**: `contracts.READOUT_SCALES` applies its physical floors with
  `max(fitted, floor)` and has an import-time invariant. All 11 fitted slots
  above their floor keep their literals (`SURFACE[30] == 69.78`).
  `m70_patch_contracts.py` writes `max(val, floor)` and never clobbers a
  fitted value above its floor.
- **Block B**: `m70_fit_vsim.py` keeps per-matched-Place per-dim `dz^2`
  (`feature_mse_pairs`) and scores `mean_place mean_d exp(-dz^2/T)` like
  runtime; never `exp(-mean(dz^2)/T)`. `m70_fit_vsim.py --dump-dz2 PATH`
  writes the `m70-dz2-v1` dump consumed by `work/tools/m70_tune_temps.py`
  (object-level LOO AUC selects per-channel `T_ch` + sharpening, searching
  both sides of the old literals; `e^-1` is reported only as a diagnostic).
- **Block C**: `m70_llr_fit.py` adds the fit32-only test-matched pair pool
  builder (`--pair-mode test_matched`, `--pool-meta PATH`, `--max-pairs N`,
  `--time-budget S`). Queries use views the library lacks across tilt
  families 000/035/045/066; negatives are `coarse_gate` top candidates
  including same-class siblings; `va != vb` is enforced (no identical-view
  negatives); two disjoint fit32 object folds; zero dev16 / zero CONFIRM;
  report counts by view gap, tilt family and same/cross class. Old pair mode
  stays available via `--pair-mode old`.
- **Block D**: `_refine` computes one vectorized A x B feature matrix; the
  default `assign_mode="union_best"` unions nearest-by-geometry with mutual
  best-by-feature partners (including counterparts outside the old gate);
  `assign_mode="local"` preserves the old gate-only behavior. Match output
  includes `assignment_efficiency` and `in_gate_frac`.
- **Block E**: calibration/evidence consume coverage-aware `node_cov` /
  `topology_cov` plus `matched_pair_count` and `coverage`; coarse-gate
  chamfer is calibrated as `BAG`; GEOM is dropped from calibration (raw
  diagnostic only); a direct pairwise relational term (bearing + distance
  ratio between matched pairs, no typed B edge required) is exposed; a pure
  NumPy L2 logistic fusion (`matching/m70/fusion.py`) is fit strictly on the
  Block C cross-fit fit32 folds over `BAG + 4 node + 4 edge + coverage +
  matched_count + relational` with `use_bag` / `use_relational` toggles,
  applied per view and soft-pooled across stored views.
- **Block F**: per-channel Hough votes for the vote-conflict diagnostic use
  ALL proposals (not just the joint `COARSE_KEEP` top), and agreement is
  within +-1 pose bin instead of exact cell equality.
- **Block G**: `m70_dev_eval.py` saves predicted instance AND class per
  scorer per query, reports instance top-1, class top-1, within-top-3 AUC,
  full AUC (random baseline 0.9333), per-view breakdown, matched pair count,
  coverage, assignment efficiency, in-gate fraction, and a `coarse_gate` row;
  supports `--assign-mode`, `--use-bag`/`--no-bag`,
  `--use-relational`/`--no-relational`, `--frame-mode`, `--vsim-mode`,
  `--llr-profile`, `--vsim-profile`, `--out`. `m70_compare_arms.py` carries
  the new columns (class top-1 and coarse-gate metrics). dev16 remains
  report-only; model selection stays strictly on cross-fit fit32.
- **Block H**: `variable_similarity.py` docstring dims are 39/57/33/5 (134);
  this section records the v2.3 Arena CLI order below.

**v2.3 Arena refit + eval CLI order (with ETH-80, no CONFIRM/dev tuning):**
```bash
# 0. rebuild maps/geoms under the current contracts digest (cache invalidated)
python work/tools/m70_warm.py
# 1. refit readout scales/temperatures (label-free, all Places), inspect and patch
python work/tools/m70_fit_readouts.py --all-places
python work/tools/m70_patch_contracts.py
# 2. variable-similarity refit (per-matched-Place dz^2 dump for the tuner)
python work/tools/m70_fit_vsim.py --refit --dump-dz2 /tmp/m70_dz2.json
python work/tools/m70_fit_vsim.py --verify
python work/tools/m70_tune_temps.py --dz2 /tmp/m70_dz2.json --out /tmp/m70_tuned_temps.json
#    paste tuned temps only if they improve fit32 cross-fit LOO AUC; e^-1 value is diagnostic only
# 3. prepare the fit32 test-matched pool metadata JSON (queries on views the
#    library lacks, gate candidates, folds) and refit LLR + BAG + logistic fusion
python work/tools/m70_build_pool_meta.py --max-queries 128
python work/tools/m70_llr_fit.py --refit --pair-mode test_matched \
  --pool-meta Topology/m70_fit32_pool_meta.json --max-pairs 600 --time-budget 1800
python work/tools/m70_llr_fit.py --verify
#    the --no-bag --no-relational arm fits its OWN profile (never reuse the full fusion model)
python work/tools/m70_llr_fit.py --refit --pair-mode test_matched \
  --pool-meta Topology/m70_fit32_pool_meta.json --no-bag --no-relational \
  --out Topology/m70_llr_nobag.json
# 4. optional vsim LLR refit to its own --out profile
python work/tools/m70_llr_fit.py --refit --out Topology/m70_llr_vsim.json \
  --vsim-profile Topology/m70_vsim_profile.json --vsim-mode learned_static \
  --pair-mode test_matched --pool-meta Topology/m70_fit32_pool_meta.json
# 5. DEV evaluation (report-only; keep llr_soft, logistic_soft, raw and vsim side by side)
python work/tools/m70_dev_eval.py --assign-mode union_best \
  --llr-profile Topology/m70_llr_profile.json --out Topology/m70_dev_eval_v23.json
python work/tools/m70_dev_eval.py --assign-mode local \
  --llr-profile Topology/m70_llr_profile.json --out Topology/m70_dev_eval_v23_local.json
python work/tools/m70_dev_eval.py --no-bag --no-relational \
  --llr-profile Topology/m70_llr_nobag.json --out Topology/m70_dev_eval_v23_nobag.json
python work/tools/m70_compare_arms.py Topology/m70_dev_eval_v23.json \
  Topology/m70_dev_eval_v23_local.json Topology/m70_dev_eval_v23_nobag.json \
  --baseline Topology/m70_dev_eval_v23.json --out Topology/m70_arms_v23.md
# 6. synthetic test ladder
python -m pytest tests/test_m70_v2_*.py tests/test_m70_placemap.py \
  tests/test_m70_contracts.py tests/test_m70_calibration.py -q
```

## 0. v2.1 representation hardening (after the geometry/feature audit)

This pass fixes the verified channel-geometry and feature bugs found in the
code audit. No new dependency, no DNN / pretrained embedding, no per-view
z-scoring, no `CONFIRM` access; `MATCH_M70_ENABLED` still defaults to
`False` and `modulation_scale` keeps its `2*c - 1` sign.

### Batch A — must-fix representation bugs
1. **Bounded per-dim similarity kernel (default)** — `KERNEL_MODE =
   "per_dim"`: `mean_d exp(-dz_d^2 / T_ch)` in `continuity.dim_agreement` /
   `_agr`, `correspondence.comb` / per-channel vote / `_score` raw node /
   `_place_feature`, and `retrieval.chamfer_distance` (distance `1 - mean_ch
   mean_d exp(...)`); `kernel_mode="legacy"` keeps the old `exp(-mean
   dz^2/T)` for ablation. One outlier dimension can no longer collapse a
   channel to 0. `match_pair(..., kernel_mode=...)` validates the mode.
2. **Physical scale floors for bounded/sparse slots** —
   `contracts.READOUT_SCALE_FLOORS`: BOUNDARY 24/25 corner/junction 0.25,
   BOUNDARY 26 signed ownership 0.5, BOUNDARY 28/29 T / 3D-vertex 0.25,
   SURFACE 26 mean activity 0.25, STRUCTURE 3 local extent 0.25; the 0.05
   floor stays only for genuinely continuous small dims. `m70_fit_readouts`
   applies the floors; `m70_patch_contracts` validates them slot by slot.
3. **Temperature re-calibration for per-dim kernel** — `m70_fit_readouts`
   solves T_ch by bisection so the mean random-pair per-dim agreement is
   e^-1; the legacy T = mean random-pair dz^2 is written to
   `/tmp/m70_temperatures_legacy.json`. Meta records `kernel="per_dim"`
   (required by `m70_patch_contracts`).
4. **Real signed isophote curvature + flat-patch tangent gating** —
   `placemap.isophote_curvature` replaces the Laplacian trace:
   `kappa = -(gy^2 gxx - 2 gx gy gxy + gx^2 gyy) / |grad|^3`, gated to 0.0
   below `CURVATURE_COHERENCE_MIN` / zero gradient, scaled by extent and
   clipped to [-5, 5]. `continuity.build_channel_geometries` computes per-
   Place gradient coherence and gates contour / cocircular / parallel edges
   by `min(coh_i, coh_j)` (flat patches no longer collide at tang = pi/2).
   `contour_cocircular` stores `curv_agree` / `bend_sign` and is weighted by
   curvature-sign agreement (C-curve vs S-curve).
5. **STRUCTURE bilateral_symmetry fixed** — compares ONLY reflection-
   invariant slots `(r_norm, local_extent, elongation)` = 0, 3, 4; it fires
   on mirrored synthetic pairs. The duplicate weak BOUNDARY
   `symmetry_axis` kind is removed so symmetry is counted once (STRUCTURE).
6. **BOUNDARY order + collinear tightness + geometry_only_weight** — true
   pairwise geometry (collinear / cocircular / parallel) is tested BEFORE
   endpoint flags (corner_turn / junction_link); collinear requires BOTH
   endpoints aligned (`min(cos^2) >= 0.25` AND `cos^2 sum >= 1.2`, the
   ±60 deg Field-Hayes-Hess tolerance). `geometry_only_weight` now matches
   the emitter: collinear/cocircular `exp(-gap)*cos(turn)^2`, corner_turn
   `exp(-gap)*(1 - 0.5*turn/(pi/2))` (90 deg corner keeps ~0.5, not 0),
   parallel_edge `exp(-gap)*sin_chord^2`, junction_link `exp(-gap)*0.7`.
7. **Step floors, roughness, isotropy, opponent deadband, part_offset** —
   step thresholds use absolute floors (`COLOUR_STEP_MIN_LAB = 8.0`,
   `SURFACE_ROUGH_STEP_MIN = 0.10`, `SURFACE_ACT_STEP_MIN = 0.05`) so a
   uniform image emits ZERO contrast_step / texture_boundary / fold_step;
   `contrast_step` extras split `d_l` / `d_chroma` / `chroma_share` and the
   weight favours chromatic (material) over luminance (shadow) steps;
   roughness denominator uses `RGH_FLOOR = 0.05`; isotropy strength is
   shrunk by `n/(n+3)`; `d_opponent_a/b` gets a ±1.0 Lab neutral deadband
   (score 0.5, never a hard sign 0); `part_offset` decays `exp(-gap_n/3)`
   so part offsets survive `W_MIN = 0.05`; schema bumped to
   `m70-place-v3`, `m70-readouts-v3`, `m70-place-map-v2`,
   `m70-channel-geometry-v2`.

### Batch B — high-value perceptual upgrades
8. **Junction type split** — BOUNDARY 28/29 (dims 28 -> 30): T-junction
   (occlusion) fraction vs Y/L/ARROW (3D-vertex) fraction; the old
   all-junction slot 25 stays backward-compatible.
9. **Edge reciprocity flag** — every emitted `GeometryEdge` carries
   `extra["reciprocal"]` (1.0 when a reverse edge survives in the same
   channel); edges stay directed. Correspondence compares it via extra
   agreement (soft penalty only).
10. **Coarse low-frequency colour** — COLOUR 54 -> 57: coarse pass
    `sigma = support_r / 2` (`gaussian_filter`) adds coarse L* mean,
    coarse L* contrast (std over the 24 sites) and coarse chroma mean.
11. **Smooth frame blend** — `_directed_frame` blends polarity and radial
    by `atan2` of weighted cos/sin over `r_norm in [0.06, 0.24]`
    (smoothstep), so crossing 0.12 never flips a patch by 180 degrees.

### Audit follow-up (second pass on 2460830)
- `placemap._graph_flags` reads junction subtype from `s[0]` (`Detection.k`:
  "T", "Y", "L", "Arrow", "Corner") because `lenses/v2.py` keeps
  `s[1].class_ = "JUNCTION"`; `class_` is only a fallback for synthetic
  inputs. Corner/junction counts stay class_-based, so `k="Corner"` from
  JunctionLens remains a junction.
- `correspondence.comb` per_dim uses the geometric mean of per-channel
  agreements (`_geometric_mean`, 1e-6 floor), restoring the cross-channel
  soft-min veto in Hough proposals.
- `correspondence._extra_agreement`: `bend_sign == 0.0` (flat / below
  `CURV_MIN`) is neutral 0.5, not a C-curve sign.
- Reciprocity now requires the reverse edge to have the **same kind**
  (`(b, a, kind)`), matching the comment; `retrieval.global_summary`
  docstring says 122-dim.

**Invalidation:** every cached PlaceMap / ChannelGeometry / readout-derived
file is stale (code digest + schema changed). Arena MUST run the refit
order below, including `m70_fit_readouts.py --all-places` followed by
`m70_patch_contracts.py` before any cache build.

## 1. Bugs verified and bugs found/fixed

### Verified already in place at `93658fa`
- `matching/m70/digests.py`: LF-normalized `_sources_digest`, `m70_code_digest`,
  `frontend_closure_digest`; `provenance(pkg_root, kind, repo_root=...)` split.
- `work/tools/m70_cache.py`: key carries `(realpath, mtime_ns, tag, view_id, object_id)`;
  envelope stores identity and rejects mismatched / legacy / stale entries.
- `matching/m70/retrieval.py`: anchor Lab slice `[52:54]`; dual-angle hue decoding.
- `matching/m70/calibration.py`: curve-level neutral guard, Jeffreys smoothing,
  total-object shrinkage, weighted PAVA, continuous midpoint `score()`, frozen
  `chance == 0.0`, dense-grid monotone on all stored curves.
- GEOM `1 - mismatch` polarity consistent in `m70_llr_fit.py`,
  `m70_dev_eval.py`, `m70_dev_diag.py`.
- `matching/m70/retrieval.py` `coarse_gate` aligns scores to all candidates.

### Fixed in this branch
1. **Scratch JSON removed** — `Topology/m70_dev_eval.partial.json` deleted; the
   resume scratch path now lives in gitignored
   `work/cache/m70/m70_dev_eval.partial.json`.
2. **Retrieval tie variation hardened** — root cause could not be reproduced
   live without ETH-80, but the only plausible source on identical content is
   last-ULP float summation differences in `chamfer_distance` / `pre_gate`
   breaking `argsort` ties (`kind="stable"` only fixes ties *after* the float
   comparison). Both sorts now quantize the score to 1e-12 and then use an
   explicit candidate-index tie-break via `np.lexsort`. Deterministic by
   construction; ranking changes only for sub-1e-12 ties.
   Also `_legacy_keys` no longer crashes on a cross-drive Windows path
   (`ValueError` from `relpath`), which broke cache tests in temp dirs.
3. **`gate_plus_llr` made an honest diagnostic** — replaced the 3-point
   z-score stack (unstable, worse than either input on m61) with a bounded
   [0, 1] mean of min-max ranks over the 3 selected objects; the row and row
   flag `diagnostic_only` now say so explicitly.
4. **Signed border ownership (M6)** — `BOUNDARY` slot 26 is now the mean
   *signed* figure-side ownership, decoded from the second quantized slot of
   nearby `BORDER_OWNERSHIP` detections exactly as
   `perception.ownership.ownership_signed` (bin centre in [-1, 1]; 0.0 absent).
   Previous code counted class presence only. Readout schema bumped to
   `m70-readouts-v2`.
5. **Fovea ROI (`region`)** — `object_frame`, `build_place_map`,
   `active_anchors`, `_global_scale`, `global_summary` accept
   `region=(cx, cy, extent)` (disk radius `extent/2`). Anchors/Places outside
   the ROI cannot move the frame, scale, or summary. `region=None` is the old
   behaviour.
6. **Area pooling (M5)** — `build_place_map(..., pool_mode="point" | "area")`:
   `area` averages a small integer box at each of the 24 polar sites instead of
   a single bilinear sample. Default stays `point`.
7. **Frame mode** — `build_place_map(..., frame_mode="radial" | "polarity_gated")`.
   Default stays `radial` (object-radial); `polarity_gated` lets coherent
   gradient polarity win at every radius, opt-in for fit32 ablation.
8. **Place 3D extensibility** — `Place` carries optional `z`, `sigma_z`
   (default 0.0, schema `m70-place-v2`) as an inert hook for the future
   motion-grouped constellation. No 3D machinery is built.
9. **Cache key coverage** — `m70_cache` key/envelope carry a build tag for
   `region`, `pool_mode`, `frame_mode`; default tag is empty so old entries
   with shipped defaults still verify.

## 2. Architectural changes (all opt-in/ablatable)

| Mechanism | Where | Flag / default |
|---|---|---|
| Per-feature weights + tolerances | `matching/m70/variable_similarity.py` | `vsim_mode="fixed"` (default) / `"learned_static"` / `"structure_modulated"`; params object fitted on fit32 only |
| Per-dim tolerance/weight fit | `fit_variable_similarity`, `fit_loo_variable_similarity`, `work/tools/m70_fit_vsim.py` | smoothed Cohen's d, shrunk toward uniform; bounded weights `[0, 4]`, tolerances `[0.25, 4]`; zero-signal -> exact uniform |
| Global-structure modulation | `channel_similarity(..., confidence=...)` + `modulation_scale` | tolerance widens/narrows by a bounded scale inside `[min_scale, max_scale]` (default `[0.75, 1.25]`); gain 0 / other modes -> exactly 1.0; config driven by independent relational evidence (`typed` + `co_present_frac`), never node readouts; raw `node`/`topology` stay unmodulated for LLR |
| Reliability-aware fusion | `reliability_from_auc`, `robust_fuse_channels` | Tukey downweighting on residuals; reliabilities from fit32 LOO AUCs, never a hardcoded channel exemption |
| Explicit co-presence signal | `_score` (`edge_similarity` terms) | `co_present_frac` enters as a term when vsim is active; fixed mode keeps old behaviour |
| Per-channel pose voting | `correspondence.match_pair` | `vote_mode="joint"` (default) / `"per_channel"`; each channel votes independently (`fam_bonus * exp(-(dr/0.25)^2) * ch_comb`, no joint `comb` veto), reports `channel_votes`, `vote_conflict`; still ONE `SharedAlignment` |
| Edge weight decoupling | `_score` | `edge_weight_mode="coupled"` (default) / `"geometry_only"` (drops readout-embedded salience weight) |
| Soft typed edge kind | `continuity.kind_affinity`, `_edge_agreement` | `kind_mode="strict"` (default) / `"soft"`; fixed physical-geometry matrix, no classifier |
| Robust refinement | `_refine`, `_robust_affine`, `_affine_within_bounds` | `refine_mode="robust"` (default: Huber IRLS + cond `<= 4.0`, shear `<= 60 deg`) / `"ls"` |
| Diagnostics for fitting | `match_pair(..., diagnostics=True)` | per-dim `feature_mse`; `edge_terms[ch]` (always present) has the real `bearing` / `distance_ratio` / `extra` means + `co_present_frac`; explicit `vsim_node` / `vsim_node_mod` / `vsim_edge` in `scores` when vsim is active, raw `node` / `topology` untouched |
| Soft emitter top-2 (opt-in) | `continuity.build_channel_geometries(..., emit_mode=...)` | default `"hard"` (top_k strongest per source); `"top2"` keeps at most 2 edges per distinct kind per source, still capped at `TOP_K` total (never bloats the graph) |

Design commitments kept: no black-box model, no per-view z-scoring, one shared
`PlaceMap` and one `SharedAlignment`, raw agreements stay in `[0, 1]`, LLR
curves stay calibrated in `calibration.py` with `chance == 0.0`, divisive
normalisation stays ranking-only, `matching/m70` imports no `Topology`.

## 2b. Review fixes applied after the first push

1. `m70_fit_vsim._channel_score` sign bug: rows store `v = -mse <= 0`; the old
   `exp(-max(v,0)/t^2)` was 1.0 for every pair (all LOO AUC 0.5000). Now it
   uses `VS.similarity_from_mse(max(-v, 0), params, ch)`.
2. `placemap._readouts_for` now raises on `len(nodes) != len(dense_pts)`;
   `build_place_map` passes the same region-filtered population for both.
3. `VS.channel_similarity` / `VS.similarity_from_mse` now share ONE kernel
   `exp(-mse_d / (READOUT_TEMPERATURE[ch] * tol_d^2))`, so the default model
   equals the fixed temperature kernel. `edge_similarity` takes ONE dict.
   `_fit_block` clips, normalizes, and rescales if needed so weights stay in
   `[0, 4]` in a well-defined order.
4. Structure modulation no longer multiplies similarity. It modulates the
   per-dim tolerance with a bounded scale computed from unmodulated relational
   evidence (`typed` agreement + `co_present_frac`). Raw `node` and
   `topology` outputs stay unmodulated for the LLR curves.
5. Signed border ownership convention documented and checked against
   `perception/ownership.py` / `lenses/v2.py`: the scalar is entity-vs-neighbour
   ownership of each detection (same convention for every orientation), now
   averaged as a strength-weighted mean; conflicting detections cancel toward
   0 by design.
6. `edge_weight_mode="geometry_only"` no longer scores missing B edges into
   `typed`; both edge modes keep `typed` co-presence-conditional and
   `co_present_frac` is the single missing-edge signal. `m70_fit_vsim.py`
   marks `edge_weights` / `edge_tolerances` as uniform placeholders v1 and
   records the zero-signal / res16 note.

## 2c. Polish/completion pass (items 1–6 + 4-channel discrimination)

1. **vsim wired into LLR eval** — `matching/m70/correspondence.py::_score`
   now exposes `vsim_node` (unmodulated vsim node similarity),
   `vsim_node_mod` (tolerance-modulated, equal to unmodulated for
   `learned_static`), and `vsim_edge` (4-term edge similarity) inside
   `res["scores"]` whenever vsim is active. Raw `node` and `topology`
   stay the untouched shipped kernels in every mode. `m70_dev_eval.py`
   passes `use_vsim` into `view_evidence` so `llr_*` / `llrw_*` are scored
   on `vsim_node_mod` + `vsim_edge` when a vsim profile is active, reports
   `vsim_node` / `vsim_edge` / `vsim_combined` rows, and logs mean
   `vote_conflict` and mean `co_present_frac` per query and suite.
   `m70_llr_fit.py --vsim-profile ... --vsim-mode ...` fits the LLR curves
   on the same vsim features (`feature_source` recorded in the profile).
   The stale `GEOM (0.3664)` comment was corrected (post polarity-fix LOO-21
   is ~0.52; GEOM still stays out of fusion).
2. **True independent per-channel voting** — `cells_ch[ch][key] += base *
   ch_comb` with `base = fam_bonus * exp(-(dr/0.25)^2)`; the joint
   all-channel `coarse`/`comb` no longer pre-suppresses a dissenting
   channel. Every channel still converges to ONE `SharedAlignment`.
3. **Real `edge_similarity` terms** — `_edge_parts` splits affinity,
   bearing, distance-ratio and extra agreement; `_score` accumulates
   per-channel means and feeds the single dict `{bearing, distance_ratio,
   extra, co_present_frac}` to `VS.edge_similarity`. The composite `typed`
   agreement is no longer mislabeled as `"extra"`.
4. **`_refine` rollback** — `prev_pairs = list(pairs)` saved before each
   round; a round with `< 3` pairs or a rejected affine (`det <= 0`,
   non-finite, `not _affine_within_bounds`) restores `pairs = prev_pairs`
   before `break`, so returned pairs always match the returned `(A, t)`.
5. **Complete Arena tooling** — all ablation flags (`--pool-mode
   --frame-mode --vote-mode --edge-weight-mode --refine-mode --kind-mode
   --vsim-profile --vsim-mode`, defaults = shipped modes) accepted by
   `m70_llr_fit.py` and `m70_fit_vsim.py` (shared parser in
   `m70_llr_fit.py`). `m70_fit_vsim.py` has a `feature_mse` stats cache
   keyed by pairs + fit-relevant flags (`work/cache/m70/vsim_fit_stats.json`,
   `--refit` to bypass), fused LOO-21 AUC (uniform mean over the 4 channels
   under fold params) alongside per-channel AUCs, and a `res16_unseen`
   true-unseen cross-pair distribution block matching `m70_llr_fit.py`.
   `m70_llr_fit.py` stats cache payloads are keyed by pairs + ablation +
   feature source (non-default runs use a separate cache file).
   `m70_fit_readouts.py` accepts `--pool-mode` / `--frame-mode` and
   `--all-places` (refits `READOUT_SCALES` on ALL Places instead of the
   `[:100]` salience subset, closing M11; default stays first-100 for
   comparability). `retrieval.coarse_gate(..., region=None)` restricts
   query Places (and the stage-1 query summary) to the ROI; `place_features`
   accepts the same `region`.
6. **Border-ownership sign + emitters** — verified against
   `perception/ownership.py` (`combine_ownership_logodds` doc: owner on the
   LEFT of travel) and `lenses/v2.py` (`ContourLens` uses the same signed
   scalar with neighbour side `cross = tangent x d`): the producer walks
   chains in TRAVEL order and emits `+` when the figure is on the left.
   Two nearby detections with opposite figure side, or opposite travel
   direction across the same physical boundary, produce opposite signed
   values; `placemap._graph_flags` averages by strength and they cancel to
   0.0 by design (synthetic test added). Emitters stay hard by default;
   `emit_mode="top2"` is opt-in and capped at `TOP_K` (see table).
7. **4-channel 32-object discrimination** — recorded as LOO-21 per-channel
   AUC over all 4 channels (incl. `STRUCTURE`) plus fused in
   `m70_llr_fit.py` (`loo21`) and `m70_fit_vsim.py` (`loo21_auc` with
   `"fused"`). The old 5-object `cross_view_discrimination` stays a fast
   smoke test only.

## 2d. Intentional non-changes (do NOT "fix" these)

- **`comb` (geometric) vs `_score`/LLR (additive)**: `comb` weights a
  proposal in the Hough vote and MUST veto a collapsed channel
  (`exp(-mean_c d_c/T_c)`); `_score` / LLR pool complementary evidence
  arithmetically in probability/log-likelihood space. Different roles, kept
  separate on purpose (see the M13 note in `correspondence.py`).
- **`global_summary` cohort z-scoring**: unchanged; it is stage-1
  ranking-only, computed over the candidate cohort, and never enters the
  calibrated evidence score.
- **Gate-as-feature reranking**: NOT built into the core matcher.
  `gate_plus_llr` stays a bounded `[0,1]` reference diagnostic in
  `m70_dev_eval.py` only; the core matcher emits one raw score.
- **Hard emitters by default**: `continuity.py` emits `top_k` strongest
  edges per source (`emit_mode="hard"`). Soft `top2` is opt-in (per-kind
  cap of 2, still capped at `TOP_K`), wired into `m70_cache._build_tag` /
  `load_geoms` and the `--emit-mode hard|top2` CLI flag on the fit/eval/
  diag tools (Batch 3). Default `hard` keeps default cache keys byte-for-
  byte unchanged; `top2` appends `;emit=top2` to the cache tag. It is not
  the default and not a graph-bloat risk. A per-pair soft secondary kind
  was rejected: `GeometryEdge.kind` is a single string with no confidence
  slot, so storing top-2 confidences would break schema compatibility.
- **`modulation_scale` sign**: keeps `1 + gain * (2*c - 1)`; do NOT flip it
  unless explicitly told to.
- **`edge_weights` / `edge_tolerances`** in the vsim profile are now
  FITTED on fit32 (v2 Batch 2); they are no longer placeholders.

## 3. Invalidation — what Arena MUST rebuild

Because readout slot 26 changed semantics and `SCHEMA_READOUTS` /
`SCHEMA_PLACE` were bumped, and because `matching/m70/*.py` changed:

- every cached `PlaceMap` / `ChannelGeometry` is stale (digests refuse them
  automatically; a cold rebuild is required);
- `READOUT_SCALES` (especially `BOUNDARY[26]`) and `READOUT_TEMPERATURE` were
  fitted on the old readout and must be re-fitted on fit32
  (`work/tools/m70_fit_readouts.py`) and pasted back into
  `matching/m70/contracts.py`;
- `Topology/m70_llr_profile.json` is stale: re-run `m70_llr_fit.py --refit`;
- `Topology/m70_vsim_profile.json` does not exist yet: run `m70_fit_vsim.py`
  (res16_unseen and fused LOO-21 are now part of that profile);
- `work/cache/m70/diag/` cached raw scores are old-code scores: delete that
  directory before `m70_dev_diag.py`;
- `Topology/m70_dev_eval.json` / `m70_dev_diag.json` / `m70_ablation_fit32.json`
  need a fresh run after the refit.

## 4. Ordered commands for the Arena agent (with ETH-80)

Run from the repo root. Never touch `CONFIRM`.

**v2.1 exact run order (use this one):**
`m70_fit_readouts.py --all-places` -> `m70_patch_contracts.py` ->
`m70_llr_fit.py --refit` + `--verify` -> `m70_fit_vsim.py` + `--verify` ->
separate vsim LLR refits `m70_llr_fit.py --refit --out
Topology/m70_llr_profile_vsim_static.json --vsim-profile
Topology/m70_vsim_profile.json --vsim-mode learned_static` and `..._vsim_mod.json
... --vsim-mode structure_modulated` (each with `--verify`) ->
`m70_ablation_fit32.py` -> `rm -rf work/cache/m70/diag` + `m70_dev_diag.py` ->
dev_eval arms (`--out` per arm, see below) -> `m70_compare_arms.py` ->
`python -m pytest tests/test_m70_*.py -q`.

```bash
# 0. corpus present at data/ETH-80-master (real directory or valid link)
python -c "import os; assert os.path.isdir('data/ETH-80-master/1/3')"

# 1. re-fit frozen readout scales for the new signed-ownership readout,
#    update READOUT_SCALES / READOUT_TEMPERATURE in matching/m70/contracts.py.
#    --all-places closes M11 (uses ALL Places, not the [:100] salience subset);
#    pass --pool-mode area / --frame-mode polarity_gated if you paste those
#    ablation contracts instead of the defaults.
python work/tools/m70_fit_readouts.py --all-places
#    IMPORTANT: patch contracts.py right after fit_readouts (before step 2),
#    because contracts bytes feed m70_code_digest and every cache key:
python work/tools/m70_patch_contracts.py

# 2. rebuild caches by running the LLR fit (cold build ~70 min), then verify
python work/tools/m70_llr_fit.py --refit
python work/tools/m70_llr_fit.py --verify

# 3. fit per-feature variable similarity on fit32 + per-channel/fused LOO-21
#    + res16 true-unseen check (stats cached by pairs + ablation flags;
#    add --refit to bypass the feature_mse stats cache)
python work/tools/m70_fit_vsim.py
python work/tools/m70_fit_vsim.py --verify

#    optional LLR curve refits on vsim features.  IMPORTANT: each vsim_mode
#    has a DIFFERENT feature_source (learned_static -> vsim_node+vsim_edge,
#    structure_modulated -> vsim_node_mod+vsim_edge), so each mode needs
#    its OWN --out profile.  dev_eval fails loudly on a mismatch:
python work/tools/m70_llr_fit.py --refit \
    --out Topology/m70_llr_profile_vsim_static.json \
    --vsim-profile Topology/m70_vsim_profile.json \
    --vsim-mode learned_static
python work/tools/m70_llr_fit.py --verify \
    --out Topology/m70_llr_profile_vsim_static.json
python work/tools/m70_llr_fit.py --refit \
    --out Topology/m70_llr_profile_vsim_mod.json \
    --vsim-profile Topology/m70_vsim_profile.json \
    --vsim-mode structure_modulated
python work/tools/m70_llr_fit.py --verify \
    --out Topology/m70_llr_profile_vsim_mod.json

# 4. fit32 ablations (clear diag cache first: it stores old-code raw scores)
python work/tools/m70_ablation_fit32.py
rm -rf work/cache/m70/diag
python work/tools/m70_dev_diag.py

# 5. DEV + MV DEV evaluation with 2,000-resample paired bootstrap CIs.
#    Use --out per arm so arms NEVER overwrite each other:
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval.json
#    variable similarity + global-structure modulation (dev_eval fails loudly
#    if the LLR profile's feature_source does not match the active mode; use
#    the vsim-refit profile with --llr-profile):
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval_vsim_static.json \
    --vsim-profile Topology/m70_vsim_profile.json \
    --llr-profile Topology/m70_llr_profile_vsim_static.json \
    --vsim-mode learned_static
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval_vsim_mod.json \
    --vsim-profile Topology/m70_vsim_profile.json \
    --llr-profile Topology/m70_llr_profile_vsim_mod.json \
    --vsim-mode structure_modulated
#    per-channel voting:
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval_perch.json \
    --vote-mode per_channel
#    edge-weight decoupling:
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval_geom.json \
    --edge-weight-mode geometry_only
#    soft typed edge kinds:
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval_soft.json \
    --kind-mode soft
#    area pooling / polarity-gated frames (rebuilds maps under new cache keys):
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval_area.json \
    --pool-mode area
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval_pol.json \
    --frame-mode polarity_gated
#    robust vs plain LS refinement:
python work/tools/m70_dev_eval.py --out Topology/m70_dev_eval_ls.json \
    --refine-mode ls
#    one comparison table across arms (paired bootstrap deltas vs baseline):
python work/tools/m70_compare_arms.py \
    Topology/m70_dev_eval.json Topology/m70_dev_eval_vsim_static.json \
    Topology/m70_dev_eval_vsim_mod.json Topology/m70_dev_eval_perch.json \
    --baseline Topology/m70_dev_eval.json \
    --out Topology/m70_arms.md

#    apple-to-apples refits under ablation flags (same CLI on both tools):
#      --pool-mode point|area --frame-mode radial|polarity_gated
#      --vote-mode joint|per_channel
#      --edge-weight-mode coupled|geometry_only
#      --refine-mode robust|ls --kind-mode strict|soft
#      --emit-mode hard|top2
#      --vsim-profile <path> --vsim-mode fixed|learned_static|structure_modulated
python work/tools/m70_llr_fit.py --refit \
    --out Topology/m70_llr_profile_ablate.json \
    --vote-mode per_channel --edge-weight-mode geometry_only --kind-mode soft
python work/tools/m70_fit_vsim.py --pool-mode area --frame-mode polarity_gated

#    border ownership: verify the signed readout is live in BOUNDARY slot 26
#    (opposite detections cancel to 0 by design; see perception/ownership.py)
#    continuity emitters are HARD by default; emit_mode="top2" is opt-in,
#    wired through --emit-mode and still capped at TOP_K (no Arena command
#    needs it unless ablating).

# 6. full M70 test ladder (synthetic + corpus)
python -m pytest tests/test_m70_*.py -q
```

Each `m70_dev_eval.py` run writes `Topology/m70_dev_eval.json` with
`ablation_cfg`, `feature_source`, `delta_vs_gate` CIs and `diagnostic_only`
markers; copy the JSON aside between arms if you want to keep every table.
The resumable partial cache (`work/cache/m70/m70_dev_eval.partial.json`)
carries a tag of `ablation_cfg` + `llr_profile` + `feature_source` and is
only resumed on an EXACT tag match, so back-to-back arms never mix rows.
`vsim_combined` joins the side-by-side scorer table and bootstrap deltas
when vsim is active.  The optional vsim LLR refit uses `--out
Topology/m70_llr_profile_vsim.json`; the raw baseline
`Topology/m70_llr_profile.json` stays untouched.

## 4c. Batch 2 — edge-parameter fitting + arm comparison

- `VS.fit_edge_parameters(edge_matrix, labels, objects)` fits the four
  edge terms with the same bounded, shrunk Cohen's d as the node fitter and
  returns exact uniform `(1.0, ...)` on zero-signal / low-support input.
  Missing-edge rule (explicit): geometric terms (`bearing`,
  `distance_ratio`, `extra`) are fitted ONLY on pair-channel rows with
  `co_present_frac > 0`; `co_present_frac` uses ALL rows (0 is its real
  missing-edge value).
- `m70_fit_vsim.py` keeps the collected `edge_terms` as an `(n, C, 4)`
  tensor, caches it (`stats_schema: 2`; old caches miss cleanly), fits edge
  weights/tolerances inside EVERY LOO-21 fold, and reports `edge` and
  `fused` (mean_ch((node+edge)/2)) LOO-21 AUCs alongside per-channel node
  AUCs; `edge_fit` is stored in the profile and checked by `--verify`.
- `work/tools/m70_compare_arms.py` prints one markdown table over
  `m70_dev_eval*.json` arms (`--baseline`, `--out`), refuses arms without
  provenance parity (`alloff.off_refuses == True`, `feature_source`,
  identical `dev16` / `stored_views` / suite query keys), and adds paired
  bootstrap deltas vs gate and vs baseline from per-query metrics.

## 4d. Batch 3 — real geometry-only weights, emit wiring, E2E harness

- **Real geometry-only edge weights**: `CT.geometry_only_weight(edge)` computes
  `exp(-gap_n) * cos(turn_rad)^2 * (0.5 + 0.5 * normal_agree)` from geometric
  attributes only (bounded `[0, 1]`, ignores `edge.weight`). Under
  `edge_weight_mode="geometry_only"` `_score` uses
  `min(geometry_only_weight(ea), geometry_only_weight(eb))`, so readout swaps
  cannot move the weight while coupled mode still responds. Coupled remains
  the default and is untouched.
- **`emit_mode` wired**: `m70_cache._build_tag(..., emit_mode="hard")` and
  `load_geoms(..., emit_mode="hard")` pass the mode to
  `build_channel_geometries`; `emit_mode` is in `ABLATION_DEFAULTS`,
  `ABLATION_ALLOWED`, `m70_dev_eval` (`--emit-mode`), `m70_llr_fit`,
  `m70_dev_diag`, `m70_fit_vsim.fit_key` (hashed non-default stats cache).
  Default `hard` cache keys are byte-identical to before; `top2` appends
  `;emit=top2`.
- **E2E synthetic harness**: `tests/test_m70_v2_e2e_synthetic.py` (2 tests,
  no ETH-80). Part A builds 4 deterministic 32 px images in `tmp_path` and
  runs `build_place_map` (point/area x radial/polarity_gated) ->
  `build_channel_geometries` (hard/top2) -> `match_pair` for every ablation
  knob, including a `learned_static` profile forced to
  `vsim_mode="structure_modulated"` (asserts `modulated=True` and
  `vsim_node_mod != vsim_node`). Part B drives `m70_fit_vsim` (node + edge
  params + LOO-21 + `res16_unseen`), `m70_llr_fit` raw & vsim profiles to
  separate `--out` paths + `--verify`, `m70_dev_eval` (partial resume, tag
  mismatch rejection, feature_source mismatch failure, vsim-mode-without-
  profile failure, `--out`), and `m70_compare_arms` over the produced arms.
- **Bug fixed by the E2E run**: `m70_dev_eval.main()` now resets `CFG` to
  `DEFAULT_CFG` and `PATHS["llr_profile"]`/`PATHS["out"]` to `PROFILE`/
  `OUT` at entry (`_reset_cfg()`), so a failed/rejected in-process run can
  no longer leak `--vsim-mode` / `--vsim-profile` into the next arm.

## 4b. Late P0/P1/P2 fixes

1. **P0 explicit vsim_mode now effective**: `correspondence.match_pair`
   replaces the profile's stored mode with the explicit `vsim_mode`
   (`dataclasses.replace(vsim, mode=vsim_mode)`) when they differ, so a
   `learned_static` profile run with `--vsim-mode structure_modulated`
   really modulates (`_dim_scale` / `modulation_scale` no longer return 1.0
   while reporting `modulated=True`). Regression test added.
2. **P1 partial cache tag**: `m70_dev_eval.py` PARTIAL JSON stores
   `tag = {ablation_cfg, llr_profile, feature_source}` and only resumes on
   exact equality (old/other-arm rows are ignored with a log line).
3. **P1 profile path isolation + mismatch check**: `m70_llr_fit.py --out
   <path>` (default `Topology/m70_llr_profile.json`; `--verify --out` too)
   and `m70_dev_eval.py --llr-profile <path>` (default the same).
   `m70_dev_eval.py` checks the profile's `feature_source` against the
   active use_vsim/vsim_mode (legacy key-less profiles count as
   `raw_node_topology`) and fails loudly on mismatch. Non-default LLR stats
   caches also include the vsim profile content digest.
4. **P2 polish**: `vsim_combined` added to scorer table + paired bootstrap
   deltas when present; per-flag allowed values validated in both
   `m70_dev_eval._parse_cfg` and `m70_llr_fit.parse_ablation` (and
   hyphen/underscore spellings both accepted — previously `--vote-mode`
   was silently ignored by dev_eval because it compared underscores only);
   non-default `m70_fit_vsim.py` stats cache hashed like the LLR cache;
   `res16_unseen` in the vsim profile no longer claims `chance: 0.0` (it
   is a raw `[0,1]` similarity distribution, not a 0-centred LLR);
   `m70_fit_readouts.py` docstring says `point|area`.
   `modulation_scale` keeps the intentional `2*c - 1` sign (do not flip it,
   unless explicitly requested). `emit_mode="top2"` stayed Python-only
  until Batch 3, which wires it into the cache tag and CLI (§4d).

## 5. Checks run in this branch (no ETH-80)

- `python -m py_compile` on all changed/added Python files: passed.
- `tests/test_m70_v2_synthetic.py` (42 tests, synthetic only): passed
  (includes Batch 3 geometry-only weight, cache tag `emit_mode` and
  `m70_fit_vsim.fit_key` coverage).
- `tests/test_m70_v2_e2e_synthetic.py` (2 tests, synthetic only): passed
  (Part A real 32 px image chain, Part B full tooling chain).
  (includes `_channel_score` same-vs-cross separation, node/dense length
  mismatch, dense-grid LLR monotonicity, tolerance-modulation checks,
  independent per-channel voting under a vetoing channel, `_refine`
  rollback sync, real 4-term `edge_terms`, vsim output exposure vs raw
  node, `view_evidence` vsim wiring, `coarse_gate(region=...)`, opposite
  border-ownership cancellation, ablation CLI defaults and `emit_mode`
  validation).
- `tests/test_m70_contracts.py`, `test_m70_calibration.py`,
  `test_m70_cache_identity.py`, `test_m70_llr_fit.py`: 42 passed, 1 pre-existing
  environment failure (`kernel_digest` parity vs the m58 calibrator on this
  Windows CRLF checkout; m58's copy does not LF-normalise, `core_digests` does
  by design — unrelated to this branch).
- Unit tests of placemap/continuity/correspondence that need no images: 16
  passed, 1 skipped; corpus-backed tests and `test_m70_retrieval.py` were
  `[not run — needs ETH-80]`.

## 6. Risks / decisions to audit before the full refit

- `refine_mode="robust"` is the new default (per the redesign brief), so the
  raw matcher changes even with `vsim_mode="fixed"`. Run `--refine-mode ls` if
  you want the exact old LS behaviour for comparison.
- `BOUNDARY` slot 26 changes from `[0, 1]` presence to `[-1, 1]` signed
  ownership. `READOUT_SCALES["BOUNDARY"][26]` is still the old 0.05 placeholder
  until step 1 above re-fits it.
- The variable-similarity fitter fits on negated per-dim MSE (pair-level
  separation) while runtime scoring uses per-Place squared differences; both
  now share the same temperature-and-tolerance kernel. The exact calibration
  should still be checked against LOO-21 before trusting `learned_static`
  over `fixed`.
- Edge weights/tolerances are fitted on fit32 inside every LOO-21 fold
  (Batch 2); the real ETH-80 numbers remain `[not run — needs ETH-80]`.
  `m70_fit_vsim.py` computes the `res16_unseen` true-unseen distribution
  block (needs ETH-80; `[not run — needs ETH-80]` here).
- `vote_conflict` and per-channel voting add compute; measure runtime in step 5.
- `edge_weight_mode="geometry_only"` now uses real geometry-only weights
  (`exp(-gap_n) * cos(turn_rad)^2 * (0.5 + 0.5 * normal_agree)`) and ignores
  the stored readout-coupled `edge.weight`; it is a drop-in re-weighting at
  score time, not a rebuild of cached graph weights.
- `[not run — needs ETH-80]` all metric claims, cache rebuilds, refits, DEV/MV
  numbers, `m70_fit_readouts.py --all-places` refit, `m70_fit_vsim.py` res16
  numbers, and tie-variation reproduction.
