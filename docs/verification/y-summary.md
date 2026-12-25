# Build Y — Drift abstention honoured, consistent verify feed, Bonn eval repairs

Base: `802deca` (Build X `c2bb1b2` + PC-agent script re-upload + user Bonn
slice in `dataset/`). Two production bugs fixed at the root in
`p6ext/runner.py`; the Bonn eval scripts prepped for a clean PC-agent run.
**No full test suite was run** (per instruction) — targeted gates + probes
+ the provided dataset slice only. Pinhole-first stays **NO-GO**;
`verify3d` remains orthographic and unmodified.

## Production fixes

1. **Drift abstention no longer bypassed.** `step_frame` (Build X) abstains
   per-tid when no anchor prediction exists, but `_assemble_part_obs`
   silently refilled abstained tids with the post-L2 residual `r`,
   negating the abstention. Now absent tids stay absent (`Drift.update`
   iterates dict items, so absence *is* abstention).
2. **`_build_inputs` feed made consistent with the verifier.**
   `verify_cloud` projects orthographically (weak perspective, scale
   `f/zbar`), but the focal branch fed per-point *perspective*
   backprojection `(u-cx)·z/f`, injecting radial error
   `(u-cx)(z/zbar−1)` — measured **4.63px median residual at zero motion
   with exact depths**, rejecting true anchors on deep relief. The feed
   is now the weak-perspective embedding `(u−cx)·zbar/f` (identity-exact;
   6.3° rotation: 4.60px → 0.77px). No gate was loosened; the verifier
   was not touched.

## Eval-script repairs (for the PC agent)

- **Loader (all three Bonn scripts):** GT poses interpolated (linear +
  quaternion SLERP, 0.05s gap cap) instead of nearest-row; RGB
  undistorted at full resolution *before* downscaling; depth undistorted
  (NEAREST remap) instead of never. `trackA --width` now actually works
  (was hardcoded 128); `--seq` override added.
- **trackA DLT:** two-sided residuals/depths + both-camera gate
  (`0.5<z<6` both views, `rmax<2px`) in `case_c`, the enrollment fit,
  and `reprojection_check`; diagnostic scopes unified (was t=1..5 vs
  t=1..n). Step-frame depth association is now identity-based
  (place → track at t−1 → same id at t2) and **never skips
  `step_frame`** (was: raw-distance matching + `continue` dropping
  frames).
- **ruler:** per-pair correlations reported (pooled signed orbit-z
  cancels across handheld steps — expected, not a failure) and
  unambiguous `slope`/`intercept` JSON keys.

## Validation (fast only, per instruction)

- `tests/test_build_y.py` **2/2** (both fixes, incl. real `verify_cloud`).
- Targeted regressions: `test_build_x` + `test_build_w` **10 passed**;
  `test_build_v` (staged-accept, child-live) **2 passed**;
  `test_build_s` (require-frame) **1 passed**. Full-suite confirmation
  outstanding by design.
- Provided Bonn slice: loader yields correct shapes/K/depths;
  interpolation corrects poses by ~3.6mm on in-track frames (first two
  frames precede the GT track — honest nearest fallback). Consecutive
  33ms frames have ~6mm baseline: DLT there is signal-free regardless
  of gating (physics). On the audit's stress benchmark against the
  fixed code: r² **0.010 → 0.391** gated.

## Honest limits (unchanged, reported not hidden)

`orbit_depth` ignores camera translation (sign flips under ±0.15m steps)
— model limitation, not fixed here; 128px depth SNR σ_Z≈0.87m (use
`--width 256/320`); `ego.py` gate untouched. Details and numbers in
`y-results.json`. Invariants re-verified: binder absent,
`STRUCTURE == 0.0241346`, `verify3d.py` unmodified, zero cv2 outside
`scripts/`, `projectors.py:77`/`views.py:50` untouched, `dataset/`
untouched, CRLF churn uncommitted.
