# Build T — Real-sequence end-to-end evaluation, debugging & fixes

Base: `ce71e15` (Build S). Driver: `scripts/pc_eval_video.py` (new).
Records: `docs/verification/t-results.json`. Gates: `tests/test_build_t.py` (8).

## 1. What data actually ran (honesty statement)

**No true dense 1–3° video (and no RGB-D sequence) was obtained.** Local
disk had no video; the allowed hosts (github.com / codeload /
api.github.com) were searched — including an apparent TUM RGB-D
freiburg1 mirror that turned out to be an empty repo. Per Build T
Step 1 the fallback was executed and is labelled as such:

| Sequence | Kind | Steps | Frames run |
|---|---|---|---|
| COIL-20 obj14, obj12 (turntable stills, GitHub mirror) | real image sequence | 5° | 72 / 36 |
| Herz-Jesu-P8 (8 views, EPFL mirror) | real image sequence | sparse (~4–10°) | 8 |
| ETH-80 apple#1 elev-90 ring | real image sequence | 22.5° | 16 |
| COIL-14 + seeded jitter/exposure/blur/jpeg/occlusion/handheld | synthetic stress on real frames | 5° | 24 each |

Driver inputs are honest camera-free estimates only: pyramidal LK
tracks seeded from the enrollment graph anchors + Shi–Tomasi
replenishment, driver-estimated bg/fg split (static consensus, else
dominant-motion RANSAC consensus), tracking-only photometric
normalisation. `depths=None`, `fg_mask=None`, `R_cam_part=None`
throughout — no oracle poses (Herz `.P`/`.camera` files were not
read), no GT depth, no GT masks. All runs: 128px working width,
`enable_stage2=True`, `enable_stage3=True`. Raw data lived only in
`/tmp/build_t_data/` and was deleted after the runs; nothing committed.

## 2. Bugs found on real data — root cause, fix, before→after

All four fixes are in the new driver (`scripts/pc_eval_video.py`);
no production module was changed (gates were not loosened anywhere).

| # | Location | Root cause | Before → After (same sequence/seed) |
|---|---|---|---|
| T1 | `LKTracks.step` :176 | OpenCV patch SSD (`err<3`) used as pixel error drops ~93% of valid real-photo tracks | COIL-14 probe: 137 tracks t1 → **1452** (FB-consistency ≤1px) |
| T2 | `_detect` :148 | replenishment q=0.01/min-dist 4 found only ~166/frame; population decayed 1452→~300 | first-24 median tracks 362.5 → **856.5** (q=0.001, md 2); final 72f median 821.5 |
| T3 | `split_bg_fg` :233 | static-only bg consensus ⇒ empty witness set on moving-camera data | Herz ego unobservable 8/8, maps 0/8 → **moving 4/8, maps 4/8** (split-fix run) |
| T4 | `_track_gray` :213 | raw grays violate LK brightness constancy under ±40% gain steps | exposure stress: unobservable 17/24, maps 7/24, resid 2.34px → **7/24, 17/24, 1.29px** |

### Priority 1 trace — L4 acceptance & the `0.0` LLR (exact cause, no fix applied)

On every real run `verify_cloud` was **never called** (0 attempts,
0 channel-sum calls, Evidence `{}` with 0 entries). Two stacked,
honest gates — fabricating depth to force L5 would violate the
no-fabricated-depths constraint, so neither was loosened:

1. **Parallax gate**: `parallax_rad` stays 0.0 (`runner.py:935`;
   only computed when `z_by_place` exists, `runner.py:1008`) because
   `depths=None` ⇒ `allow_3d=False` (`keyframe.py:213`) ⇒
   `adapters.py:35` never runs the 3D verify.
2. **Cloud gate**: `_build_inputs` returns `None` (`runner.py:591`,
   cloud < `min_correspondences`) because stored places have
   `observable_z=False` (no depth sensor on these sequences).

Consequence: L4 = `REFRESHED_2D` on drift / `ABSTAINED` otherwise;
`Evidence.accumulate` never fires; `_unified_channel_sum`
(`correspondence.py:1952`) is never called — so the Build S
synthetic `0.0` entries (scored entries whose fused channels all
abstain) do not arise on real RGB data. The honest real-data
outcome is stricter: **no entries at all**, pinned to the two lines
above.

## 3. L0–L6a summary (final driver)

- **L0 ego**: COIL-14 72f — moving 50 / static 2 / unobservable 20
  (featureless black background starves spread witnesses); Herz 3/8
  moving (rest warm-up/spread); ETH ring 10/16 moving.
- **L1 placemap**: tracked maps built on 52/72 COIL-14, 26/36
  COIL-12, 3/8 Herz, 10/16 ETH frames; 150 places/map on COIL.
- **L2**: Phase-B (`DeformGraph`) never steps without depth
  (`deform_steps=0`, `prior_driven_frac` n/a) — honest abstention.
  Phase-A median-of-medians: COIL-14 **1.27px**, COIL-12 1.18px,
  Herz 1.32px, ETH 3.59px @128.
- **L3**: 0 splits on both rigid COIL objects — but also 0 verdicts
  (enrollment abstains without depth), i.e. abstention, not a
  rigidity pass. Depth-bearing false-split evidence remains the
  Build R/S harness gates.
- **L4**: trigger = drift only (9× COIL-14, 10× ETH, 1–5× per
  stress run); statuses `REFRESHED_2D` only; REJECTED/ACCEPTED/
  ABSTAINED = 0 by the two gates above. No `_reinit` fired on real
  data; unit gate `test_repeated_rejection_triggers_reinit` covers
  the recovery path. Keyframe buffer bounded (deque maxlen 8,
  ≤8 retained everywhere).
- **L5 Evidence**: `{}` / 0 entries on all real runs (no ACCEPTED
  anchor ⇒ no accumulation). Zero `0.0` entries — see §2 trace.
- **L6a partgraph**: abstains `fewer_than_2_parts` on all real runs
  (no confirmed parts); `stage3_scores={}`; separation from
  `Evidence.totals()` asserted in
  `test_stage3_scores_never_stack_into_evidence`.

Stress (COIL-14, 24f each, final driver): jitter 21/24 maps,
handheld 18/24, exposure 17/24, occlusion 16/24, blur 15/24,
jpeg 15/24 — **zero crashes** on every perturbation.

## 4. Stage-0b verdict

**Not wired.** Best real Phase-A residual (COIL-12 1.18px,
COIL-14 1.27px @128) is ~2.4× above the ≈0.5px gate; Herz 1.32px,
ETH 3.59px. The residual-vs-0.5px gap is open; `p6ext/stage0b.py`
remains unwired per Priority 4.

## 5. Remaining limits & suite counts

- No dense-video / RGB-D / articulated real sequence was run;
  L2-Phase-B, L3 seam/split, L4-3D-acceptance and L5 remain
  exercised only by the synthetic harness (Builds R/S gates).
- Ego unobservable on 20/72 COIL-14 frames (featureless background);
  ETH apple residuals 3.6px (textureless + 22.5° steps).
- Driver needs `opencv-python-headless` (not in requirements.txt);
  Build T tests skip cleanly without cv2.
- Full suite: **703 passed, 1 skipped, 4 xfailed** in 1793.41s
  (Build S baseline 695/1/4 + 8 Build T gates, no regressions).
  No production module changed in Build T — driver, tests and
  records only.
