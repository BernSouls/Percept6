# Build X — five live-verified production bugs (runner.py)

Branch base: `6dd500b` (Build W `93e5dfe` + user-uploaded eval scripts).
All five fixes are root-cause in `p6ext/runner.py`; **no gate was loosened**
(chi2 / verify_cloud / margin / band_margin / p90-relief untouched) and every
hard invariant holds. Gates: `tests/test_build_x.py` (5 tests, all passing).

## The five fixes

1. **`cov_ref` sigma double-scaling removed** — per-pin enrollment
   covariances (built from actual `sigma_z²`) now enter chi2 **unscaled**.
   The old `(sigma/2)²` factor conflated live 2D tracking noise with frozen
   depth variance (whitener already adds `σ²·I₂` for live noise), inflating
   3D uncertainty 4× at σ=4px and attenuating chi2 on non-rigid motion.
   Pins without `sigma_z` keep the legacy `reference_cov(sigma)` row.
2. **`_refresh_2d` preserves mask + view** — `step_frame` records
   `_cur_view_id`; the 2D refresh now passes `fg_mask=self._frame_fg_mask`
   and the current `view_id` to `build_tracked_map`, instead of overwriting
   masked STRUCTURE v2 maps with unmasked ones under a stale id.
3. **Phase-B `Z<=0` guard** — the metric `Pinhole` rest is kept whenever
   `focal_px` is set or all rest depths are positive; uncalibrated centered
   depths (`z<=0` from `orbit_depth`) fall back to `Ortho(1.0)` on raw pixel
   coords instead of hitting Pinhole's `1e-6` clamp (~1e8 px blowup). The
   incremental `DeformGraph` rebuilds when the projector class changes.
4. **Shared `_mask_place_map` helper + `<3` floor** — one helper recomputes
   figure-weighted centroid and p90 extent (`max(2·p90, 8.0)`) for masked
   maps, used by both `_child_masked_map` and split-keyframe replay;
   floors unified at 3 places (match_pair parity). `_score` still passes
   full-frame geoms only for the full-frame map.
5. **Unobservable hygiene + opt-in `trust_caller_pose`** — Drift now
   *abstains* per-tid when no anchor prediction exists (the silent post-L2
   `rvec` fallback — already deform-absorbed — is gone); PartObs assembly
   is skipped against a stale-epoch `_pm` on unobservable frames; and a new
   opt-in `trust_caller_pose=False` (default OFF, legacy bit-identical)
   lets a *validated* caller pose carry map building + parallax when the
   2D ego abstains — unblocking handheld 3D indoor motion (Bonn/CoP3D)
   without loosening `ego.py`.

## Verification (Before = Build W → After = Build X)

- **Herz-Jesu-P8 (default): byte-identical** — verify ACCEPTED med
  5.7388px, Evidence +0.06736525181113173, splits 0, 73 depths.
- **COIL obj12:** false split **gone** (1→0, seams `{}`), anchors ACCEPTED
  6→11, Evidence persists across 5 reinits ({+0.752 self, −0.947 cross},
  signs correct), p90 gate still rejects the worst pair (med 6.84px of the
  changed attempt stream).
- **COIL obj14 — honest trade-off:** the stale-map assembly guard removes
  V/W-era attempts that leaned on frozen-map association over 48
  unobservable frames: attempts 121→17 (all 16 remaining accepts are
  current-map honest), 3 new `anchors lost` reinits with re-segmentation
  (splits 4→5 across segments; first two frames identical to V), Evidence
  signs hold at reduced volume ({+0.069, −0.199}, n=70 across reinits).
  This is the mandated root-cause behavior; flagged: warp-by-Phase-A
  association as a future middle path for slow-turntable sequences.
- **Build S sweep:** rigid 0 splits in both protocols. Hinge/bend absolute
  counts differ from V's sweep (V script deleted with `/tmp`; protocol
  rebuilt and documented in `x-results.json`), but **A/B on identical
  rebuilt sequences proves no X-attributable regression**: restoring the
  `(σ/2)²` scaling, and separately reverting the Fix #4/#5 hot spots,
  leaves hinge50 splits byte-identical (@25/30/34).

## Eval scripts (user-uploaded)

See `x-results.json` → `eval_scripts` (Bonn pose-transform / ruler fixes
from the Build W audit, applied with synthetic gates).

## Invariants (verified)

Binder deleted; `STRUCTURE == 0.0241346`; `verify3d.py` tag-free and
unmodified; zero cv2 in `p6ext/`+`matching/m70/`; `projectors.py:77` and
`views.py:50` untouched; historical `{g..w}-results.json` untouched; CRLF
churn uncommitted; no dataset files staged; `/tmp/build_x_data/` deleted
before commit.

Full suite: **741 passed, 1 skipped, 4 xfailed** (3989.63s) — includes the
Build V per-pin stress gate (Fix #1 recheck), Build S sweep gates, the
Build-W-updated `test_build_q` (its full-suite confirmation completes
now), updated `test_build_w`, and the 5 new `test_build_x` gates.
