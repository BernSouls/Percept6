# M70 v2 — design, fixes and Arena handoff

Branch: `deepseek/m70-v2-arch`, based on `arena/d8442001-percept6` at `93658fa`.
No measured result JSON (`m70_llr_profile.json`, `m70_dev_eval.json`,
`m70_dev_diag.json`, `m70_ablation_fit32.json`) was edited. `CONFIRM` is never
read, written or referenced. `parameters.MATCH_M70_ENABLED` still defaults to
`False`; every new public entry point calls `_require_enabled`.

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
| Per-channel pose voting | `correspondence.match_pair` | `vote_mode="joint"` (default) / `"per_channel"`; reports `channel_votes`, `vote_conflict`; still ONE `SharedAlignment` |
| Edge weight decoupling | `_score` | `edge_weight_mode="coupled"` (default) / `"geometry_only"` (drops readout-embedded salience weight) |
| Soft typed edge kind | `continuity.kind_affinity`, `_edge_agreement` | `kind_mode="strict"` (default) / `"soft"`; fixed physical-geometry matrix, no classifier |
| Robust refinement | `_refine`, `_robust_affine`, `_affine_within_bounds` | `refine_mode="robust"` (default: Huber IRLS + cond `<= 4.0`, shear `<= 60 deg`) / `"ls"` |
| Diagnostics for fitting | `match_pair(..., diagnostics=True)` | per-dim `feature_mse`, `edge_terms` |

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
- `Topology/m70_vsim_profile.json` does not exist yet: run `m70_fit_vsim.py`;
- `work/cache/m70/diag/` cached raw scores are old-code scores: delete that
  directory before `m70_dev_diag.py`;
- `Topology/m70_dev_eval.json` / `m70_dev_diag.json` / `m70_ablation_fit32.json`
  need a fresh run after the refit.

## 4. Ordered commands for the Arena agent (with ETH-80)

Run from the repo root. Never touch `CONFIRM`.

```bash
# 0. corpus present at data/ETH-80-master (real directory or valid link)
python -c "import os; assert os.path.isdir('data/ETH-80-master/1/3')"

# 1. re-fit frozen readout scales for the new signed-ownership readout,
#    update READOUT_SCALES / READOUT_TEMPERATURE in matching/m70/contracts.py
python work/tools/m70_fit_readouts.py

# 2. rebuild caches by running the LLR fit (cold build ~70 min), then verify
python work/tools/m70_llr_fit.py --refit
python work/tools/m70_llr_fit.py --verify

# 3. fit per-feature variable similarity on fit32 + LOO-21
python work/tools/m70_fit_vsim.py
python work/tools/m70_fit_vsim.py --verify

# 4. fit32 ablations (clear diag cache first: it stores old-code raw scores)
python work/tools/m70_ablation_fit32.py
rm -rf work/cache/m70/diag
python work/tools/m70_dev_diag.py

# 5. DEV + MV DEV evaluation with 2,000-resample paired bootstrap CIs
#    baseline / shipped modes:
python work/tools/m70_dev_eval.py
#    variable similarity + global-structure modulation:
python work/tools/m70_dev_eval.py --vsim-profile Topology/m70_vsim_profile.json \
    --vsim-mode learned_static
python work/tools/m70_dev_eval.py --vsim-profile Topology/m70_vsim_profile.json \
    --vsim-mode structure_modulated
#    per-channel voting:
python work/tools/m70_dev_eval.py --vote-mode per_channel
#    edge-weight decoupling:
python work/tools/m70_dev_eval.py --edge-weight-mode geometry_only
#    soft typed edge kinds:
python work/tools/m70_dev_eval.py --kind-mode soft
#    area pooling / polarity-gated frames (rebuilds maps under new cache keys):
python work/tools/m70_dev_eval.py --pool-mode area
python work/tools/m70_dev_eval.py --frame-mode polarity_gated
#    robust vs plain LS refinement:
python work/tools/m70_dev_eval.py --refine-mode ls

# 6. full M70 test ladder (synthetic + corpus)
python -m pytest tests/test_m70_*.py -q
```

Each `m70_dev_eval.py` run writes `Topology/m70_dev_eval.json` with
`ablation_cfg`, `delta_vs_gate` CIs and `diagnostic_only` markers; copy the
JSON aside between arms if you want to keep every table.

## 5. Checks run in this branch (no ETH-80)

- `python -m py_compile` on all changed/added Python files: passed.
- `tests/test_m70_v2_synthetic.py` (18 tests, synthetic only): passed
  (includes `_channel_score` same-vs-cross separation, node/dense length
  mismatch, dense-grid LLR monotonicity, and tolerance-modulation checks).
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
- Edge weights/tolerances are uniform placeholders v1 (not fitted yet); the
  res16 true-unseen chance check for the fitted vsim model is left to Arena.
- `vote_conflict` and per-channel voting add compute; measure runtime in step 5.
- `edge_weight_mode="geometry_only"` uses uniform edge weights rather than
  recomputing geometry-only weights, so it ablates the readout coupling
  cleanly but is not a drop-in re-builder of the edge weights.
- `[not run — needs ETH-80]` all metric claims, cache rebuilds, refits, DEV/MV
  numbers and tie-variation reproduction.
