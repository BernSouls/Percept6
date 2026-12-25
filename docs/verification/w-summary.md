# Build W — Evidence persistence + split-replay correctness (Parts A + D)

Branch base: Build V `b0b2482`. **Scope note:** Tracks A (Bonn RGB-D Dynamic
GT-depth ruler) and B (SegTrack v2 / FBMS-59 masked animal clips) are
**deferred until the real dataset slices are uploaded** — `uni-bonn.de` and
`ics.forth.gr` are unreachable from this sandbox (network allowlist) and no
GitHub data mirror exists for either (PRBonn/refusion is code pointing back to
uni-bonn.de; chenxin-dlut/SeqTrackv2 is the unrelated SeqTrack *tracking*
framework, not SegTrack v2 *segmentation*). Per user decision (a), Parts A + D
were executed now. No data was fabricated for the deferred tracks.

## Part A — the two remaining Build V code bugs (+ retry guards)

1. **Degenerate keyframe replay skipped** (`runner.py:_stage2_split`) —
   keyframes contributing <2 pins to a split child are now skipped during
   replay. Previously such a keyframe was scored with `place_map=None`,
   which fell back to scoring the *current* split frame as if it were that
   historical keyframe (double-counting the split view). When a masked
   child map *is* built, its `centroid`/`extent` are now recomputed over
   the masked places (figure-weighted centroid, weighted p90 radius,
   `extent = max(2·p90, 8.0)` — the floor keeps the PlaceMap `extent > 0`
   invariant), instead of inheriting the unmasked parent's frame.
2. **Evidence persists across `_reinit`** (`accumulate.py`, `runner.py`,
   driver) — `Evidence` now keeps an immutable `archive` of finalized
   segments. `_reinit` calls `archive_segment()` (moves, never copies) so
   `totals()` keeps pre-reinit observations while the live segment restarts
   clean; `drop_part()` prunes only the live log, so recycled part ids can
   never delete or recount archived evidence. All transient geometry still
   resets (`tracks`, `_parts`, `_track_part`, `_split_children`, `_deform`,
   `_par_R_anchor`, `_head_*`, `child_keyframes`, depths vintage, Stage-3
   prev state) — zero stale state crosses a reinit.
3. **`>80°` retry guards** (`runner.py:_verify_staged`) — the depth-order
   retry now explicitly checks `np.isfinite` and `det > 0` on both the seed
   pose `r.pose.R` and the retry pose `_r8.pose.R` before trusting either.

Gates: `tests/test_build_w.py` (5 tests) — Evidence survival in `totals()`
across repeated reinits; zero-stale-geometry reset with preserved totals;
exact-once archive/live partition under recycled part ids; real
`_stage2_split` replay with a spied scorer (1-pin keyframe → no call;
masked maps carry the child's recomputed weighted centroid/extent);
finite/det guards on the >80° retry (positive, det<0-retry, NaN-seed,
det<0-seed cases).

## Part D — COIL / Herz re-verification (Before = Build V → Build W)

| run | key change |
|---|---|
| COIL obj12 (36f) | Evidence `{}` → **`{obj12: +0.143, obj14: −0.239}`** (persists across all 3 `mostly unattached` reinits; `evidence_n` 0→16). The p90 gate **still rejects** the byte-identical med=7.377649453343651px pair. Signs hold; anchors/splits/verdicts identical to V. |
| COIL obj14 (72f) | No reinits → persistence no-op. Evidence +0.44386818 / −0.17241383 (Δ ~5e-8 from child-local masked frames in replay). Verify 110/110, splits at the same frames (tracked:16/19/61/62). |
| Herz default | **Byte-identical to V**: verify ACCEPTED med 5.7388px, det≈1, depth-order 16/16, Evidence +0.06736525181113173, splits 0, 73 depths. Part A does not perturb the calibrated path. |
| Herz `--causal` | **Honest negative**: causal (t−1→t−2) enrollment produces zero staged depths on Herz-Jesu-P8 → no verify attempts, Evidence `{}`, 2D tracking unchanged (resid 1.5964px). Causal readiness on real calibrated data is *not* established; default remains the production path. |

## Deferred (pending uploaded slices)

- **Track A — Bonn RGB-D Dynamic:** real RGB + mocap poses + intrinsics;
  Percept6 depths only via `dorsal.orbit_depth` + `bundle3d.reframe_depth` +
  `fuse_chained_points`; sensor depth strictly as a read-only GT ruler
  (triangulated-depth median/RMSE/Pearson/SNR → pinhole-first readiness
  verdict).
- **Track B — SegTrack v2 / FBMS-59:** real `fg_mask=`, `depths=None`,
  `R_cam_part=None`; tracked-rate / Phase-A resid / ego / STRUCTURE v2 /
  2D-anchor behaviour with honest Stage-2/3 abstention.

## Invariants (verified)

Binder deleted; `STRUCTURE == 0.0241346`; `verify3d.py` tag-free and
unmodified; zero cv2 in `p6ext/`+`matching/m70/`; `projectors.py:77` and
`views.py:50` untouched; historical `{g..v}-results.json` untouched; CRLF
churn left uncommitted; no dataset files staged; `/tmp/build_w_data/`
deleted before commit.

Full suite (first run): **735 passed, 1 failed, 1 skipped, 4 xfailed**
(2625.98s). The one failure was the stale pre-W contract test in
`test_build_q.py` (asserted `totals() == {}` after `_reinit`), updated to
the Build W archive contract; affected files re-run green (30 passed,
1 skipped). The confirming full rerun (expected 736/1/4) was stopped at
user request before completion and is not claimed. Details in
`w-results.json`.
