# Build U — Real End-to-End 3D Execution (no `depths=None` bypass)

**Branch:** `arena/ef3fc38b-percept6` from `1be21cf` (Build T).  
**Suite:** 712 passed, 1 skipped, 4 xfailed in 3510.46s (Build T baseline 703/1/4 + 9 new Build U gates, zero regressions).  
**Records:** `docs/verification/u-results.json` (this build only; historical records untouched).

Build T passed `depths=None` everywhere on real photos, so `verify_cloud`,
`DeformGraph`, `rigidity_test`, `seam_test` and L5 `Evidence` ran **0 times** on
real RGB. Build U feeds **real triangulated geometry only** (no fabricated `z`,
no GT depth as input): Herz-Jesu poses from the EPFL calibration files
(`real-calibrated-3D`), COIL-20 relative 5° ring rotations
(`real-turntable-5deg`).

## Before (Build T, depths=None) vs After (Build U, real 3D)

| Metric | Before (Build T) | After (Build U) |
|---|---|---|
| `verify_cloud` calls on real RGB | **0** (parallax gate stacked on cloud gate) | Herz 1/1 ACCEPTED · COIL obj14 29/29 ACCEPTED (72f) · COIL obj12 25/25 ACCEPTED (36f), all `reason=ok`, det(R)=+1.0 |
| `Evidence.totals()` on real RGB | `{}` (zero entries) | Herz `+0.067` · obj14 seq: own `+15.26` vs obj12 `−2.20` · obj12 seq: own `+9.85` vs obj14 `−0.92` (discrimination both ways) |
| COIL-14 ego `moving` (72f) | 50/72 | **0/72** (48 unobservable, 24 static) |
| Herz ego | {5U, 3M} | {5U, 3M} — unchanged (textured border, real motion) |
| Real depths fed to runner | 0 | Herz 73 · obj14 3904 · obj12 2272 (all `orbit_depth`/`reframe_depth` triangulated) |
| L3 false splits (rigid objects) | n/a (never ran) | Herz **0** (exact calibration) · COIL 2 per sequence (assumed-ring model error, see Track B) |
| `channel_sums` zero/all-None | n/a | 0 in all three runs |

## Step 1 — ego audit (COIL `moving` 50/72 → 0)

Instrumented audit corrected the brief's first hypothesis: of 15 spurious
`moving` verdicts on COIL-14 24f, **13 came from the static set itself** —
slow rotating-object points (disp ≤1px near the axis) pass the legacy static
test and their coherent drift fits a `moving` ego; only 2 came from
dominant-motion promotion. Fix (driver only):

- **Strict zero-motion witnesses** when border info is supplied:
  `disp ≤ 0.35px` (the ego estimator's own noise) & age ≥2. Genuine static
  surround passes; slow foreground drift does not.
- **Featureless-border promotion refusal**: border texture = fraction of
  12px-band pixels with Sobel magnitude >60. COIL-20 black surround measures
  0.10–0.23 (72f max 0.228) vs Herz-Jesu street/sky 0.28–0.44; threshold 0.25.
  On featureless borders, dominant-motion promotion (which promoted the
  rotating object itself to "background") is refused → honest
  `unobservable`. Intensity-std was rejected as the metric (backdrop gradient
  inflates std to ~40 with zero trackable detail); border-band-restricted
  witnesses were rejected (COIL border tracks strip-concentrate on the top
  backdrop, ill-conditioning ego fits).

Result: COIL-14 72f ego {48U, 24S, **0M**}, COIL-12 36f {15U, 21S, 0M};
Herz {5U, 3M} unchanged. Herz t2–t4 stay `unobservable`: the production ego
estimator's spread gate rejects facade-concentrated dominant inliers
(≤4/9 cells) — conservative estimator behaviour, not a driver bug; estimator
gates untouched.

## Track A — Herz-Jesu-P8 `real-calibrated-3D`

Real poses via EPFL `.P` decomposition (RQ, verified det(R)=+1.0 all 8,
f≈2760px@3072) → COLMAP txt → `camera_adapter.from_colmap_txt`. Enrollment
lift: 86/150 places via direct+sequential `orbit_depth`/`reframe_depth`/`fuse`,
DLT ortho→metric fit `a=12.8545, b=0.0490`. Per-step depths via two-view
`orbit_depth` on real LK correspondences (driver passes
`min_sin_angle=0.10`; production default 0.15 untouched — admits Herz's last
8.22° pair while COIL adjacent 5° pairs, sin≈0.087, still abstain honestly).

- `verify_cloud`: 1 attempt, ACCEPTED (`reason=ok`, median residual 5.74px,
  det=1.0, depth-order 16/16 vs flipped 0/16; nvis=86, nvis_m=73).
- Evidence: `herz_real3d = +0.06736525181113173` (1 channel call, no
  zero/all-None sums) — first non-empty L5 total on real photos.
- L3: `rigid` ×2, seams none, **splits 0**.
- DeformGraph steps: `{n_obs:3, prior_frac:0.8, M:5, cut:0}`,
  `{n_obs:25, prior_frac:0.5, M:8, cut:0}`.
- Stage 3: abstains `fewer_than_2_parts` (correct for the single-part probe).

## Track B — COIL-20 `real-turntable-5deg` (obj14 72f + obj12 36f)

Assumed ring: dist=10, focal=110px@128 (stated assumption). Sign/bsign picked
by lowest L3 non_rigid ratio among the 4 combos probe (−1,−1). Sequential
two-step (10°) `orbit_depth` supplies depths (adjacent 5° abstains on
`min_sin_angle`, as designed); full 360°/180° incl. unseen 180° backside.

- obj14 72f: ego {48U, 24S, 0M}; depths 3904; verify_cloud 29/29 ACCEPTED
  (`ok`, det∈[1−1e−15, 1+1e−15]); Evidence obj14 **+15.259** vs obj12 **−2.196**.
- obj12 36f: ego {15U, 21S, 0M}; depths 2272; verify_cloud 25/25 ACCEPTED;
  Evidence obj12 **+9.847** vs obj14 **−0.924**. Discrimination holds both ways.
- DeformGraph healthy (obj14: 63 steps all with obs, `prior_frac=0.0`, M=10;
  obj12: 30 steps, M=11). One `_reinit` (`mostly unattached`) on obj12 — forced
  occlusion recovery exercised, no crash.
- **False splits: 2 per sequence** (target 0 — NOT met; gates not loosened).
  Diagnosis: the first obj14 split fires at ~45° rotation in **every**
  sign/focal combination probed (f=55/110/140/220 all split exactly once on
  24f; f140 worse, 2 splits) and rigidity residuals grow monotonically with
  rotation angle — the signature of assumed-ring relief/axis model error
  (LK focal fits are pair-dependent, 90–140px, inconclusive), not production
  logic. Control: the exact-calibration Herz run has 0 splits. COIL-20 ships
  no calibration, so a zero-split claim on an assumed ring would require
  fabricating geometry — refused.

## Track C — dense 1–3° / RGB-D search

Brief search on allowed hosts: `tum-vision/rgbd_demo` is a code-only skeleton
(no data files); `boqiuphd/rgbd_dataset_freiburg1_xyz` is size-0 (as in Build T).
No dense 1–3°/RGB-D sample obtainable on allowed hosts — not run.

## Step 3 — production bugs exposed by real 3D (fixed)

1. **`p6ext/runner.py` Phase-B observation starvation**: obs matching took
   only the single nearest previous node; when it was a dead short-lived
   replenishment track, alive generating nodes ∉ current fg rows caused the
   obs to drop (Herz t6: 32/33 lost, `n_obs=1`). Fix: try candidates in
   distance order, first alive in current fg rows within the same support
   radius. Herz t6 `n_obs` 1 → 25.
2. **`p6ext/runner.py` static-turntable verify starvation**: ego-translation
   parallax is identically zero on a static-camera turntable, so
   `verify_cloud` never ran on COIL despite correct depths+poses. Fix:
   `_par_R_anchor` — for `state=="static"` with caller `R_cam_part`, parallax
   = angle of `R_cur @ R_anchor^T` since last ACCEPTED anchor (reset on
   ACCEPTED and `_reinit`). Ego-moving frames keep the legacy proxy
   bit-identical. COIL verify calls 0 → 29 ACCEPTED.
3. **Driver discrimination bug**: both stores' enrollment maps used
   `view_id="raw:0"`, colliding a runner pass-1 cache key → obj14 and obj12
   Evidence were byte-identical (+17.083 both). Fix: per-tag stored view ids
   (`<tag>:stored`). Discrimination restored (above).

No `chi2`/`verify_cloud`/`margin` gates loosened anywhere. Stage-0b remains
unwired (best Phase-A residual ~1.19px@128 vs the 0.5px gate — unchanged).

## Step 4 — gates & records

- `tests/test_build_u.py`: 9 gates (strict-witness/refusal semantics,
  border-metric separation, static-turntable caller-pose parallax running
  `verify_cloud`, Phase-B observation smoke, ring chirality, RQ contract).
- `docs/verification/u-results.json`: full per-run aggregates.
- Temporary data under `/tmp/build_u_data/` deleted before commit; only clean
  Build U files committed (pre-existing CRLF churn excluded).

## Invariants (unchanged)

`binder.py` deleted · `READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346` ·
verify3d tag-free · `pose_known_views` hard gate · `projectors.py`
`dw = -np.cross(...)` and `views.py` `s["n"] += 1` untouched ·
`StoredObject [0.25, 2.5]` · zero dataset files committed.
