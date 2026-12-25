# Memory X-Ray — visual audit notes (Build Z3 closed-loop, read-only)

Inspector: `scripts/inspect_memory.py` (new file only; zero production edits —
`git diff --ignore-cr-at-eol` over `p6ext/ matching/ perception/ graph/ core/
tests/ scripts/pc_eval_*` and the cat videos is empty; `orchestration/binder.py`
still absent). Setup is exactly `pc_eval_cues_video.py --cues both --top-down on`
(stride 2, width 128): ego gate + rigidity-2D + ordinal edges + top-down
feedback + separate `accumulate_2d` sink, strict 2D contract
(`depths=None, R_cam_part=None, c_cam=None, fg_mask=None`).

Runs reproduced the Z3 closed-loop counters exactly, which validates the rig:
cat1 336 frames, cf-observable 90, split frames 4, belief-active 111, max fused
28, UNOBSERVABLE 24, tracked 312; cat5 327 frames, cf 124, splits 5,
belief-active 146, max fused 55, UNOBSERVABLE 140, tracked 187. **0 crashes.**

## What jumps out visually

1. **Places tile the whole frame; the cat is not segmented.** In every
   PlaceMap/Pure-Memory panel the 150 places form a near-uniform lattice over
   cat, blanket, tiles and window alike. `figure_weight` is 1.00 min/mean/max
   on the key frames (figure gate abstains), so sizing carries no figure/background
   information. Without the photo underneath, you cannot tell where the cat is
   from Pure Memory alone — there is no cat-shaped silhouette in the holdings.
2. **Split seams do not trace body/limb boundaries.** cat1 `split_ready t=20`
   (rigidity panel): the 50 labelled tracks form two small clusters at the
   head/ear/cheek only; the white dashed "seam" is the perpendicular bisector
   of those two tiny centroids extended ±90 px, slicing horizontally across
   the whole torso. It reads as a head-motion cluster split, not an articulated
   part boundary. cat5 `t=49` is similar: split dots are sparse/local in the
   compare view while dorsal-component hulls dominate.
3. **Common-fate hulls are giant triangles, not blobs.** Dorsal components are
   mostly 2–3-place fragments; their convex hulls become frame-spanning
   translucent triangles (cat5 peak-fused compare). They visually claim huge
   regions that have nothing to do with a moving part.
4. **Ordinal (near→far) arrows are mostly long-range.** Fused white arrows
   (cat5 t=48: 55 pairs) crisscross floor→window and across the whole frame,
   driven largely by occlusion edges between distant places. Locally sensible
   depth ordering on the cat's body is hard to pick out; conflicts (red ✕) are
   rare in the rendered key frames.
5. **Belief boxes/points are over-spread.** cat5's magenta bbox covers ~90% of
   the frame (expected points land on tiles and window, not just the cat);
   cat1 t=20's bbox is instead a tiny box at the ear. `expected_fg_points`
   (magenta diamonds) sprinkle background in both.
6. **Channels are honest but noisy.** BOUNDARY strength dots + contour web
   cover everything (edges exist everywhere, including blank blanket);
   SURFACE `surface_fold` creases scribble across background as well as fur;
   COLOUR dots are valid almost everywhere (few grey abstentions) but inner/
   outer chroma looks near-uniform beige-brown — little discriminative
   structure at this size. STRUCTURE is dominated by `part_offset` (hundreds
   of edges); `bilateral_symmetry` ≈ 11–12 edges, `containment` = 0.
7. **Front-end lenses are degenerate in places.** `mask_0`/`mask_4` render as
   flat grey (constant), `mask_2` is sparse dots; activity maps are busy
   everywhere, including featureless blanket — the front end fires broadly.
   ImageGraph (enrollment) has **0 edges** by construction (3717 nodes,
   2941 anchors) — the panel shows a dense dot field, no relational structure.
8. **Tracks look right.** LK tracks hug the cat/blanket texture; bg (cyan) vs
   fg (orange) separation and magenta belief-suppressed ✕ marks are legible in
   panel 1 and the MP4s. Ego is STATIC/PLANAR_2D with `ok`; UNOBSERVABLE key
   frames abstain with `insufficient_background_tracks` (cat5 also
   `insufficient_spread` at times).
9. **`accumulate_2d_n = 0` everywhere** (visible in panel 6 text): no
   REFRESHED_2D events occur pose-less — consistent with Z3, shown here as a
   live counter rather than a claim.

## Files

Per video: 6 full X-rays (`*_xray_<key>_t*.png`, ~2.2–2.7 MB), 6 Real|Pure
compares (`*_compare_<key>_t*.png`, ~0.4–0.6 MB), one animated MP4
(`*_xray.mp4`, cat1 t=11–85 / cat5 t=44–118 strided, 75 frames, 6.0/6.9 MB —
first encode exceeded 8 MB and was downscaled 75% by the script's guard),
` *_xray_stats.json` (per-frame table + key selection rationale).
Keys: cat1 first_tracked t=2, peak_common_fate t=15, split_ready t=20,
peak_fused_ordinal t=15, belief_transition t=19, ego_unobservable t=81;
cat5 t=5 / 297 / 49 / 48 / 6 / 47 respectively.

## Regenerate

```bash
.venv/bin/python scripts/inspect_memory.py --video cat1.mov --stride 2 --width 128 --out-dir docs/verification/xray
.venv/bin/python scripts/inspect_memory.py --video cat5.mov --stride 2 --width 128 --out-dir docs/verification/xray
# one frame (runs strided frames 0..20, renders only t=20, no animation):
.venv/bin/python scripts/inspect_memory.py --video cat1.mov --stride 2 --width 128 --max-frames 21 --only-frame 20 --mp4-frames 0 --out-dir docs/verification/xray
# one animation window:
.venv/bin/python scripts/inspect_memory.py --video cat1.mov --stride 2 --width 128 --window-start 11 --mp4-frames 75 --no-key-frames --out-dir docs/verification/xray
```
