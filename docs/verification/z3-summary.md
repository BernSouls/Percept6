# Build Z3 — closed-loop links + cat-video comparison

Base: `b7685d9` (Build Z2). All new flags default **OFF**.

## What was wired (`p6ext/runner.py`, `p6ext/keyframe.py`)

1. **cf starvation fix**: identity linking (pm place → TrackIDMap tid → caller LK tid recorded at assembly) replaces the 2px nearest-place link (probe on cat1: linked 0–8 of ~70 fg tracks/frame at 2px; identity links ~110 registered places). Geometry fallback kept at support-capped 12px; `_head_pid_by_tid` still wins. No thresholds lowered: genuinely fg-less frames still abstain `insufficient_tracked_places`.

2. **`_ref2d` grace hysteresis**: refresh only after 2 consecutive low-overlap (<6) frames or overlap <3; `split_ready` still immediate. `ref2d_grace_hits` counts absorbed dips.

3. **2D split -> parts + Stage 3**: `split_ready` registers `part:a`/`part:b` in `_parts2d` (mirroring `_stage2_split` naming, no `observable_z` needed) and matches successive 2D graphs 2D-vs-2D only (`_is_2d_graph` NaN-channel guard); scores in `stage3_2d_scores`/`stage3_log`, never Evidence.

4. **Internal video→3D build** (`enable_video_depth_build=False`): end-of-frame window (≤3 PlaceMaps + real poses) → `dorsal.orbit_depth` per pair → `bundle3d.reframe_depth` into current frame → `fuse_chained_points` → metric conversion via caller `ref_dist`/`focal_px`; pending depths consumed next frame through the normal epoch-gated path. Abstains `"no_camera_pose"` / `"no_metric_scale"` honestly.

5. **2.5D model**: `ObjectModel2D` (`last_object_model_2d`: parts, 2D graph, fused ordinal pairs+confidences, common-fate fg weights/bbox, form summary) + `ordinal_depth_agreement` diagnostic (checked/agree/frac over depth-anchored correspondences; never gates).

6. **Top-down feedback** (`enable_top_down_feedback=False`, `ablate_top_down=()`): frozen `TopDownBelief` in `p6ext/keyframe.py` (active only at confidence ≥0.6 AND confirmed within 3 frames; ×0.7 decay per unconfirmed frame, sanitized empty when inactive). Channels: → ego (suppress object tids/rows from bg witnesses by tid + expected-point proximity; bg rows carry no ids in the step_frame API), → grouping (seed common-fate `prev_fg_weights` 0.9 for labelled tids), → attention (`top_down_attention_mask` pure helper; inactive → all-False).

Tests: new `tests/test_closed_loop_z3.py` **6 passed** (decay ≤3 frames; ego suppression restores STATIC on poisoned witnesses; internal orbit+bundle3d build with `depths=None` verifies + writes Evidence; 2D split→parts→Stage3 with empty L5; grace hysteresis; ego-channel ablation). Targeted batch (new_cues + closed_loop_z3 + build_y + build_x + p6ext + hygiene): **46 passed, 0 failed** (13+6+2+5+8+12). No full suite.

## Cat comparison (stride 2, width 128; OFF / cues_on / closed_loop_on)

### cat1 — 336 frames

| metric | off | cues_on | closed_loop_on |
|---|---|---|---|
| ego UNOBSERVABLE | 23 | 24 | 24 |
| ego TRANSLATION_PARALLAX | 0 | 0 | 0 |
| tracked_map_frames | 312 | 312 | 312 |
| common_fate observable | 0 | 90 | 90 |
| common_fate static_object_hold | 0 | 0 | 0 |
| ref2d_refreshes | 0 | 189 | 189 |
| ref2d_grace_hits | 0 | 18 | 18 |
| rigidity rigid/non_rigid/unknown | 0/0/0 | 84/19/232 | 84/19/232 |
| rigidity split_ready frames | 0 | 4 | 4 |
| Stage3 2D matches | 0 | 3 | 3 |
| parts_2d registered | 0 | 2 | 2 |
| TopDown active frames | 0 | 0 | 111 |
| TopDown decay events | 0 | 0 | 12 |
| accumulate_2d_n (separate) | 0 | 0 | 0 |
| fused ordinal mean edges | 0.000 | 1.250 | 1.250 |
| motion_parallax observable | 0 | 0 | 0 |
| occlusion observable | 0 | 44 | 44 |
| texture_gradient observable | 0 | 108 | 108 |
| ordinal_consistency checked/agree | 0/0 | 0/0 | 0/0 |
| Evidence totals / n | {} / 0 | {} / 0 | {} / 0 |
| crashes | 0 | 0 | 0 |

### cat3 — 284 frames

| metric | off | cues_on | closed_loop_on |
|---|---|---|---|
| ego UNOBSERVABLE | 191 | 192 | 192 |
| ego TRANSLATION_PARALLAX | 0 | 0 | 0 |
| tracked_map_frames | 92 | 92 | 92 |
| common_fate observable | 0 | 17 | 17 |
| common_fate static_object_hold | 0 | 3 | 3 |
| ref2d_refreshes | 0 | 54 | 54 |
| ref2d_grace_hits | 0 | 3 | 3 |
| rigidity rigid/non_rigid/unknown | 0/0/0 | 82/119/82 | 82/119/82 |
| rigidity split_ready frames | 0 | 1 | 1 |
| Stage3 2D matches | 0 | 0 | 0 |
| parts_2d registered | 0 | 2 | 2 |
| TopDown active frames | 0 | 0 | 18 |
| TopDown decay events | 0 | 0 | 1 |
| accumulate_2d_n (separate) | 0 | 0 | 0 |
| fused ordinal mean edges | 0.000 | 0.116 | 0.116 |
| motion_parallax observable | 0 | 0 | 0 |
| occlusion observable | 0 | 13 | 13 |
| texture_gradient observable | 0 | 19 | 19 |
| ordinal_consistency checked/agree | 0/0 | 0/0 | 0/0 |
| Evidence totals / n | {} / 0 | {} / 0 | {} / 0 |
| crashes | 0 | 0 | 0 |

### cat5 — 327 frames

| metric | off | cues_on | closed_loop_on |
|---|---|---|---|
| ego UNOBSERVABLE | 138 | 139 | 140 |
| ego TRANSLATION_PARALLAX | 0 | 0 | 0 |
| tracked_map_frames | 188 | 188 | 187 |
| common_fate observable | 0 | 125 | 124 |
| common_fate static_object_hold | 0 | 0 | 0 |
| ref2d_refreshes | 0 | 67 | 67 |
| ref2d_grace_hits | 0 | 17 | 17 |
| rigidity rigid/non_rigid/unknown | 0/0/0 | 78/158/90 | 78/158/90 |
| rigidity split_ready frames | 0 | 5 | 5 |
| Stage3 2D matches | 0 | 4 | 4 |
| parts_2d registered | 0 | 2 | 2 |
| TopDown active frames | 0 | 0 | 146 |
| TopDown decay events | 0 | 0 | 8 |
| accumulate_2d_n (separate) | 0 | 0 | 0 |
| fused ordinal mean edges | 0.000 | 2.853 | 2.755 |
| motion_parallax observable | 0 | 0 | 0 |
| occlusion observable | 0 | 99 | 98 |
| texture_gradient observable | 0 | 14 | 14 |
| ordinal_consistency checked/agree | 0/0 | 0/0 | 0/0 |
| Evidence totals / n | {} / 0 | {} / 0 | {} / 0 |
| crashes | 0 | 0 | 0 |

## Honest verdict: is the loop closed end-to-end?

- **Mechanically yes, perceptually modest.** Every link now fires on real footage: common-fate unstarved (cat1 observable 18→90 frames vs Z2, cat5 60→125, cat3 14→17 — remaining abstentions are genuinely fg-less frames), grace hysteresis cut wasted refreshes (cat3 77→54, cat5 78→67, cat1 225→189; cat1 still churns via the overlap<3 immediate path under stride-2 track churn), 2D splits register parts and match 2D-vs-2D in Stage 3 (cat1 ×3, cat5 ×4; cat3 splits once so no pair to match), and TopDownBelief activates/decays on cats (active frames cat1 111, cat3 18, cat5 146).

- **Top-down effect on cats is small**: ego/track counts move by ≤1 frame (cat5) because these clips rarely poison bg witnesses the way the synthetic test does — the channel is proven by unit test, not by cat deltas. Grouping seeding likewise leaves cf/rigidity counts essentially unchanged on cats.

- **`accumulate_2d` attached but logged 0 on cats**: no REFRESHED_2D events occur pose-less (parallax-gated anchor abstains upstream), so the separate sink stays empty here — wired and type-correct, exercised only when 2D refreshes actually fire.

- **3D internal build is synthetic-proven only** (dense rotating object with real poses, `depths=None` → orbit depths → verify → Evidence>0). Cats have no poses, so the 3D path abstains by design; metric conversion rests on caller-supplied `ref_dist`+`focal_px` (stated assumption, not measured range).

- Still true from Z2: no TRANSLATION_PARALLAX frames on cats (parallax cue silent), Evidence empty in all modes (2D-only), ordinal edges never reach pose verification here, thresholds uncalibrated.


Invariants re-verified: binder absent, `STRUCTURE == 0.0241346`, `verify3d.py` untouched, `projectors.py:77`/`views.py:50` untouched, zero cv2 in `p6ext/`+`matching/m70/`, cat videos untouched, CRLF churn uncommitted.
