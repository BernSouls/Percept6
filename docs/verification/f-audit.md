# Build F2 channel-independence & atomic-v2 audit

Branch: `arena/build-f-independent-channels` (base `163589f`, original Build F base `3c8235a`)
Guardrail: `orchestration/binder.py` changed **0 lines** versus both `163589f` and `3c8235a`.

Scope: audit and repair of Build F (`163589f`) gaps, completion of the two
remaining Phase 1 items, and one atomic opt-in descriptor `v2` schema
(`descriptor_version="v2"`). v1 remains default 39/57/33/7. Heavy ETH-80
sweeps were NOT run here; `scripts/pc_eval_build_f.py` runs one atomic
FIT-only v2 calibration plus two diagnostics and a compact same-category
smoke check on the PC agent.

## Build F2 fixes

| # | Location | Symptom before | Fix now | Fast check |
|---|----------|----------------|---------|------------|
| F2-1 | `correspondence.py` (`match_pair`), `recognition.py` (`match_views`) | Default `vote_mode="joint"` hid `vote_conflict` and kept geometric-mean channel vetoing. | Default `vote_mode="per_channel"` everywhere; `vote_conflict` and `channel_votes` populated on results. | `test_vote_mode_default_per_channel_and_vote_conflict` |
| F2-2 | `placemap.py` (`smoothed_grey_grad`, candidate ranking) | Linear-luminance gradients were not exposure-invariant; 0.7x dimming dropped within-0.15-support stability to 0.78. | `log(linear_grey + eps)` with shadow/clip SNR mask; candidate ranking local contrast also log-luminance. 0.7x stability recovered to **0.86** (within 2 px 0.9267). | `test_v2_exposure_invariance_log_luminance_and_snr_guard`, `test_real_128_place_stability_and_scale_normalized_drift` |
| F2-3 | `placemap.py` COLOUR v2 | 6-dim chroma had no SNR confidence/abstention, and `grey_world` was biased by large coloured objects. | Atomic COLOUR v2 = 8 dims: inner/outer a*,b* + spread + SNR confidence + abstain. Valid low-chroma white/gray/black measured (distinct confidence, no abstain); clipped/ultra-dark abstain. Added clutter-gated `border_illuminant` direct border-pixel illuminant estimate; v2 default. | `test_v2_achromatic_measurements_and_snr_abstention`, `test_v2_border_illuminant_beats_grey_world_and_clutter_abstains` |
| F2-4 | `placemap.py` SURFACE v2 | Linear DoG and chromatic/denominator-coupled contrast/patchiness. | Log-luminance DoG bands, contrast and continuous patchiness, scaled to object size; brightness-only directionality; free of `shade_grad` and chromatic activity. | exposure/isoluminant tests |
| F2-5 | `placemap.py` BOUNDARY v2; `continuity.py` | Brightness-only boundary missed isoluminant colour edges; `boundary[16]` multiplied by `place.extent`; continuity hardcoded v2 flags to zero and faked `L=0.0` / `dL=0`; curvature was not border-owned. | Di Zenzo max-eigenvalue tensor over log-luminance + log-opponent gradients (`∇(log r − log g)`, `∇(log((r+g)/2) − log b)`), SNR gated, soft circular orientation bins, pure strength without extent. Place `edge_flags` side-car carries `corner/junction/border_own/t_junction/vertex_junction/termination`; v2 edges receive actual values (plus metadata on every BOUNDARY edge). Curvature gated by border ownership. `_emit_colour` handles chroma-only `[a*,b*]` with `dL=None` and no `d_l` field. | `test_v2_isoluminant_red_green_boundary_and_surface_isolation`, `test_v2_edge_flags_populated_and_chroma_only_colour_edges` |
| F2-6 | `placemap.py` STRUCTURE v2 | Local `rr <= r` gradient histogram duplicated BOUNDARY inside the same disk. | Deleted local histogram. STRUCTURE v2 = non-local object-scale 3 rings x 8 directions of log-luminance contours strictly beyond BOUNDARY's support radius `r` (annulus starts `r+2`), canonical-frame layout with no self-position term. | `test_v2_scale_separation_structure_ignores_local_disk` |
| F2-7 | `contracts.py`, `retrieval.py`, `dorsal.py`, `variable_similarity.py`, `fit_structure.py` | Updated v2 dims required atomic wiring; v1-only fitted profiles/fits could silently read v2 indices. | Atomic v2 dims **BOUNDARY 17 / COLOUR 8 / SURFACE 10 / STRUCTURE 24**; scales/floors/temps updated and import-time validated; retrieval v2 colour slices use 8 dims with confidence/abstention; v1-only dorsal fallback, vsim profiles and `fit_structure` fail loud on v2 dims. | `test_v2_descriptor_dims_finite_and_rotation_stable`, `test_v2_build_place_map_option`, `test_retrieval_and_bag_work_for_v1_and_v2` |
| F2-8 | `calibration.py`, `correspondence.py` | Coverage multiply + arbitrary hard floor and uncalibrated 0.5/0.25/0.25 dustbin cost (`c_out=0.5`). | Added `CalibratedLLRProfile`, `fit_coverage_llr`, `fit_dustbin_llr`. With profile: coverage enters as `logit(base) + LLR(coverage)` after fusion (no multiply/floor), and dustbin cost is `-LLR(pair_quality) + topology_penalty` at calibrated `c_out=0`. Unprofiled fallback behavior preserved. | `test_pava_coverage_and_dustbin_llr_hooks` |
| F2-9 | `scripts/pc_eval_build_f.py` | Old script contained bloated multi-axis sweeps. | Compact disk-cached runner: one FIT-only v2 calibration (`eth_1_1..eth_8_1`, writes `fit_v2.json` with scales/temps/PAVA curves), Motif `|LLR|` diagnostic, post-affine residual distribution diagnostic, and compact same-category smoke check (`--per-category 3`) with channel correlation matrix + `vote_conflict` rate. | `python scripts/pc_eval_build_f.py --help`; discovery smoke |

## Preserved Build F decisions

- Per-channel `long_pairs`, per-channel `repetition_weights_by_channel`,
  `figure_weight` metadata only, `surface_lum_only=True`, raw-luminance
  `shade_L`, linear channel fusion default, `use_struct_floor=False`,
  `proposal_pool="trimmed"`, clutter-gated colour constancy.
- v1 remains default 39/57/33/7; v2 is opt-in `descriptor_version="v2"`.
- Zero `orchestration/binder.py` diff versus `163589f` and `3c8235a`.

## Pre-PC review fixes (after 43cb1e6)

- `diagnose_motif_llr` now fits a real PAVA LLR with
  `calibration.fit_evidence` on FIT same-object vs different-object motif-key
  Jaccard pairs; removed the fake `log((1+w)/(1-w))` recurrence proxy.
- BOUNDARY v2 masks log-opponent gradients with a separately eroded per-channel
  RGB `valid_col_grad` and uses normalized smoothing over valid chromatic
  pixels; luminance gradients keep luminance-only `valid_grad` so SURFACE v2
  stays chroma-free.
- `figure_weight_map` and `colour_fields("border_illuminant")` share one
  CIELAB `_uniform_border_stats` gate; removed the global peak rescale in
  `grey_world`/`border_illuminant` that shifted a*/b*.
- Calibrated dustbin LLR always forces `c_out = 0.0` (in `match_pair` and
  `_refine`) and disables the uncalibrated 0.25 topology penalty.
- Script metadata marks `fit_v2.json` provisional on multi-object
  same-category lookalikes because FIT has one object per category.

## Fast verification

- `tests/test_build_f_channel_independence.py` + `tests/test_build_f2_v2_invariants.py`:
  exposure 0.5x/0.7x, isoluminant red/green Di Zenzo edge, warm-cast
  invariance, SURFACE isolation, achromatic confidence/abstain, border
  illuminant vs grey_world/clutter, scale separation, v2 flags/chroma-only
  edges, vote defaults/conflict, PAVA hooks, v2 dims/finite/rotation,
  retrieval v1+v2, channel independence (readouts, long-range edges,
  repetition weights).
- `tests/test_build_c1_real_stability.py`: 90deg drift 0.000; 0.7x dimming
  `within_scale = 0.86` (>=0.80), `within2px = 0.9267`.
- Full suite: **477 passed, 4 xfailed in 675.76s**; after the final guard
  edits the fast F2/hygiene/frontend-isolation checks passed (19 F2 + 36
  targeted).
