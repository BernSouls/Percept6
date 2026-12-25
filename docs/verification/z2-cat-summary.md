# Build Z2 — follow-up wiring + cat-video evaluation

Base: `db7f717` (user upload adding `cat1.mov`/`cat3.mov`/`cat5.mov` at repo root; videos already tracked upstream, unmodified here). All new flags still default **OFF**.

## Wiring changes (`p6ext/runner.py` only)

1. **Ego gate moved ahead of `_ego_ok`**: `classify_ego_regime` now runs beside `estimate_ego` (gate ON only); `_ego_ok = regime is not UNOBSERVABLE or _pose_trusted`; `ego_T` replaced by `transform_2d` when `drift_valid`; `drift_residual_px={}` stamping kept at assembly; `last_ego_obs` exposed. Gate OFF = legacy path bit-identical (classify never called).

2. **`_ordinal_pairs` populated before `controller.step`**: new `_update_ordinal_cues` runs on current-frame maps only (stale/no map → `()`, cleared on `_reinit`): raw `dorsal.tracked` field by persistent tid (linked via `_pred2d` predictions, `_head_pid_by_tid` wins) → common-fate weights (only when `drift_valid`, passed to parallax only when observable) → `motion_parallax_order` (ego regime or UNOBSERVABLE) → `occlusion_order_cue` (`bo_sign=+1`, verified in-repo) → `extract_form_cues` (`surface_convention=(0,2,True)`, verified bands) wrapped as `texture_gradient` cue (confidence = SURFACE coverage; per-edge confidences carry strength — mean-edge confidence double-shrank fusion, fixed) → `resolve_depth_order_edges(..., ablate_cues=...)`. Stored in `_ordinal_pairs`/`last_ordinal_conf`/`last_cue_results`/`last_common_fate` (diagnostics only, never L5 Evidence). New ctor kwarg `ablate_cues: Sequence[str] = ()`.

3. **`_ref2d` refresh**: re-anchors (fresh `Persist(3)`, counted in `ref2d_refreshes`) when `split_ready` fires or live overlap < 6 after ≥1 frame; `place_to_tid` (inverted `_head_pid_by_tid`, else nearest-place) + a dorsal scene are passed to `rigidity_2d_test` so components link to tracks. Cat-probe fix: an empty frame-0 anchor previously never aged (age only incremented on evaluated frames) and pinned forever — age now advances every hook frame.

Tests: `tests/test_new_cues.py` **13 passed** (10 Build Z + 3 new wiring gates: (a) ego gate unblocks map build on TRANSLATION_PARALLAX with `drift_residual_px=={}`; (b) ordinal pairs populated + `ablate_cues` empties fusion; (c) `_ref2d` refresh on overlap < 6). Mandated batch `pytest tests/test_new_cues.py tests/test_build_y.py tests/test_build_x.py tests/test_p6ext.py tests/test_m70_hygiene.py -q` → **40 passed, 0 failed** (13 + 2 + 5 + 8 + 12). No full suite.

## Cat evaluation config

- Videos: `cat1.mov` (672 frames in file), `cat3.mov` (567), `cat5.mov` (653) — searched on-machine; found at repo root in `db7f717` (nothing downloaded, nothing committed by this build).

- Command: `.venv/bin/python scripts/pc_eval_cues_video.py --videos cat1.mov cat3.mov cat5.mov --cues both --stride 2 --width 128 --out docs/verification/z2-cat-results.json` (run as three parallel per-video processes, same config; results merged).

- Stride 2 used for tractability (~2–4 s/frame placemap rebuilds; stride-1 both-modes would be ~4 CPU-hours). Effective ≈15 fps. ON mode: `enable_ego_gate=True, enable_rigidity_2d=True, allow_ordinal_depth_edges=True`, no ablation.

- Honest 2D contract: `depths=None, R_cam_part=None, c_cam=None, ref_dist=None, fg_mask=None`. OFF-mode ego regimes from a read-only driver-side `classify_ego_regime` diagnostic (runner gate untouched).

- CLI smoke-tested first on a tiny synthetic clip in `/tmp` (both modes, 0 crashes) before the real videos.

## Results (OFF vs ON, per video)

### cat1 — 336 frames processed (of 672 in file, stride 2)

| metric | OFF (legacy) | ON (cues) |
|---|---|---|
| ego regimes | STATIC 30 / PLANAR_2D 282 / TRANSLATION_PARALLAX 0 / UNOBSERVABLE 23 | STATIC 30 / PLANAR_2D 282 / TRANSLATION_PARALLAX 0 / UNOBSERVABLE 24 |
| tracked_map_frames | 312 | 312 |
| drift_valid_frames | 312 | 312 |
| ref2d_refreshes | 0 | 225 |
| rigidity_2d verdicts | — | rigid 87 / non_rigid 21 / unknown 227 (split_ready 4 fr) |
| rigidity top abstains | — | insufficient_motion×158, fewer_than_6_tracks×68, collinear_reference×1 |
| common_fate observable | 0 | 18 (evaluated 312; static_object_hold 1) |
| motion_parallax observable | 0 | 0/312 fr, mean edges 0.000 (top abstain: no_translation_parallax×312) |
| occlusion observable | 0 | 7/312 fr, mean edges 0.131 (top abstain: no_occlusion_evidence×305) |
| texture_gradient observable | 0 | 108/312 fr, mean edges 0.923 (top abstain: no_texture_gradient×204) |
| fused_ordinal_edges | 0 | mean 0.786/frame, 102 frames with edges |
| Evidence totals / n | {} / 0 | {} / 0 |
| crashes | 0 | 0 |
| step-loop seconds | 1866.8 | 1286.5 |

### cat3 — 284 frames processed (of 567 in file, stride 2)

| metric | OFF (legacy) | ON (cues) |
|---|---|---|
| ego regimes | STATIC 20 / PLANAR_2D 72 / TRANSLATION_PARALLAX 0 / UNOBSERVABLE 191 | STATIC 20 / PLANAR_2D 72 / TRANSLATION_PARALLAX 0 / UNOBSERVABLE 192 |
| tracked_map_frames | 92 | 92 |
| drift_valid_frames | 92 | 92 |
| ref2d_refreshes | 0 | 77 |
| rigidity_2d verdicts | — | rigid 81 / non_rigid 121 / unknown 81 (split_ready 2 fr) |
| rigidity top abstains | — | fewer_than_6_tracks×59, insufficient_motion×22 |
| common_fate observable | 0 | 14 (evaluated 92; static_object_hold 3) |
| motion_parallax observable | 0 | 0/92 fr, mean edges 0.000 (top abstain: no_translation_parallax×92) |
| occlusion observable | 0 | 5/92 fr, mean edges 0.424 (top abstain: no_occlusion_evidence×87) |
| texture_gradient observable | 0 | 19/92 fr, mean edges 0.424 (top abstain: no_texture_gradient×73) |
| fused_ordinal_edges | 0 | mean 0.194/frame, 13 frames with edges |
| Evidence totals / n | {} / 0 | {} / 0 |
| crashes | 0 | 0 |
| step-loop seconds | 631.4 | 584.4 |

### cat5 — 327 frames processed (of 653 in file, stride 2)

| metric | OFF (legacy) | ON (cues) |
|---|---|---|
| ego regimes | STATIC 25 / PLANAR_2D 163 / TRANSLATION_PARALLAX 0 / UNOBSERVABLE 138 | STATIC 25 / PLANAR_2D 163 / TRANSLATION_PARALLAX 0 / UNOBSERVABLE 139 |
| tracked_map_frames | 188 | 188 |
| drift_valid_frames | 188 | 188 |
| ref2d_refreshes | 0 | 78 |
| rigidity_2d verdicts | — | rigid 80 / non_rigid 167 / unknown 79 (split_ready 8 fr) |
| rigidity top abstains | — | insufficient_motion×55, fewer_than_6_tracks×19, collinear_reference×5 |
| common_fate observable | 0 | 60 (evaluated 188; static_object_hold 0) |
| motion_parallax observable | 0 | 0/188 fr, mean edges 0.000 (top abstain: no_translation_parallax×188) |
| occlusion observable | 0 | 43/188 fr, mean edges 0.872 (top abstain: no_occlusion_evidence×145) |
| texture_gradient observable | 0 | 14/188 fr, mean edges 0.420 (top abstain: no_texture_gradient×174) |
| fused_ordinal_edges | 0 | mean 0.495/frame, 37 frames with edges |
| Evidence totals / n | {} / 0 | {} / 0 |
| crashes | 0 | 0 |
| step-loop seconds | 1234.5 | 812.5 |

OFF-mode ego counts start at t=1 (frame 0 has no tracks); ON counts frame 0 as UNOBSERVABLE — hence the ±1 UNOBSERVABLE difference.

## Honest findings

- **No TRANSLATION_PARALLAX frames on any cat clip** (0 in both modes): the cats are STATIC/PLANAR_2D/UNOBSERVABLE. Gap-1 unblocking is therefore proven by unit test (a), not by these videos; `tracked_map_frames` is identical OFF vs ON on all three.

- **Motion-parallax cue never observable on cats** (abstains `no_translation_parallax` every evaluated frame). Fused edges come from occlusion + texture_gradient (texture is the strongest on cat1: 108 observable frames). Ordinal wiring is exercised end-to-end (pairs populated before `controller.step`) but no depth ordering is validated against ground truth — none exists here.

- **Evidence is empty both modes** (`{}` totals, n=0): 2D-only contract (no depths → `_build_inputs` abstains → no L5 observations). Cue outputs never write Evidence, by design; with `depths=None` the fused edges also never reach pose verification — their consumption path is covered by unit test (b), their production on real footage by the counts above.

- **Rigidity2d is live on real footage**: verdicts on most ON frames, `split_ready` fires (cat1 4, cat3 2, cat5 8). Refresh counts are high (cat1 225) because stride-2 track overlap decays fast; each refresh restarts Persist, which inflates `unknown` (cat1 top abstain `insufficient_motion`×158 right after re-anchoring). Treat verdict mixes as diagnostics, not behaviour truth — thresholds remain uncalibrated (fit on FIT data only, per Build Z caveats).

- Common-fate: observable on a minority of evaluated frames; `static_object_hold` observed on cat1 (×1) and cat3 (×3), never cat5.

- Zero crashes across all 6 runs (947 processed frames per mode total; 1894 mode-frames).


Invariants re-verified: binder absent, `STRUCTURE == 0.0241346`, `verify3d.py` untouched, `projectors.py:77`/`views.py:50` untouched, zero cv2 in `p6ext/`+`matching/m70/` (cv2 only in `scripts/`), no `p6ext/cues/` folder, cat videos untouched, CRLF churn uncommitted.
