# Build Z — cue-code draft integrated (all hooks opt-in, default OFF)

Base: `be24eaa` (Build Y). The draft was **appended** to the existing
files (no new folders/modules, no duplicated code):

- `p6ext/ego.py` — `EgoRegime`/`EgoObs`, `classify_ego_regime`
  (static / planar / translation-parallax / unobservable),
  `filter_tracks_by_mask`, `split_tracks_bg_fg`.
- `matching/m70/dorsal.py` — `OrdinalEdge`/`CueResult`,
  `motion_parallax_order`, `looming_scale_cue`, `occlusion_order_cue`,
  `common_fate_fg_weights` (pause-holds weights), and
  `resolve_depth_order_edges` (conflict/cycle-abstaining fusion).
- `matching/m70/continuity.py` — `FormCueSummary`, `extract_form_cues`
  (channel-segregated; texture-gradient edges only with an explicit
  surface convention).
- `p6ext/rigidity.py` — `rigidity_2d_test` (Persist-confirmed,
  split-ready labels); `p6ext/partgraph.py` — pose-less `build_2d`.

**Hooks (all default OFF → behaviour bit-identical):** placemap
`FgMaskAbstain` + `gate_candidates_by_fg_mask` (abstains below
`PLACE_MIN`, never lowers it or upsamples); keyframe
`Ports.accumulate_2d` (separate 2D sink, no ledger commit on
`REFRESHED_2D`); runner `enable_ego_gate` /
`allow_ordinal_depth_edges` / `enable_rigidity_2d` with
`map_ordinal_edges_to_cloud`, `nearest_place_by_tid` (→
`_head_pid_by_tid`, flag-gated), and full cue-state clearing on reinit.
No cue writes Evidence; ordinal edges touch pose verification only,
only when enabled.

## Fixes/adaptations vs. the draft (details in `z-results.json`)

- **looming:** growth = `sign(size_ratio(...))` (already log2); dropped
  the never-firing probe logic. `gm.ttc` is a property here — read,
  not called.
- **form cues:** `surface[4:6]` are stored rotated by `2*frame_angle`
  (verified in placemap) — `frame_angle` is added back; new test case
  at `frame_angle=π/2`. Surface bands verified in-repo (0=finest,
  2=coarsest); convention default still abstains. Border-own sign
  verified (positive = owner side) — `bo_sign` default stays `None`.
- **common fate:** valid `Flow` samples pass `state="measured"`.
- **ego RANSAC:** degenerate samples skipped, never crash.
- **rigidity2d:** optional `place_to_tid` for dorsal components;
  unweighted-chi2 outlier sensitivity documented.
- **Tests:** `landmark="sample"` (contracts), id-indexed routing
  (`PlaceMap` sorts places), runner hooks adapted to `obs_list` +
  `_positions2d`.

## Validation

- `tests/test_new_cues.py`: **10 passed** (1.97s).
- Targeted regressions: y+x+w+m70 placemap/hygiene/contracts **51
  passed**; `test_build_v` + `test_p6ext` **27 passed**. No full
  suite (standing instruction).
- Defaults verified live: all three runner flags `False`,
  `_ordinal_pairs=()`, `accumulate_2d=None`, `Drift.update({}) → 0.0`.

Caveats unchanged from the draft: planar drift can rest on ~30%
background; parallax ordering is rotation-sensitive; thresholds are
uncalibrated (fit on FIT data only); ablate ordinal edges before
trusting L5 comparisons on enabled runs. Invariants re-verified
(binder absent, `STRUCTURE == 0.0241346`, `verify3d.py` untouched,
zero cv2 outside scripts, dataset untouched).
