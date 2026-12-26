# X-Ray Z7a — determinism + hygiene + dense typed boundary layer B(x,y)

Branch `arena/ef3fc38b-percept6`, base `ae000d3` (Z6). One clean
deterministic replay per video (cat1 336f, cat5 327f, untouched cat3
284f, stride-2 width-128, Z5 fixes + Z6 attention on), slot-0-relative
PairScores recomputed offline vs each runner's frozen anchor snapshot
(same methodology as the Z6 calibration), plus a dense per-pixel typed
boundary layer rendered beside — never conflated with — the 150-place
coverage web. Raw numbers: `trace_summary.json`; per-frame inspector
stats: `cat1_xray_stats.json`, `cat5_xray_stats.json`,
`channel_stats.json`.

## Step 0 — blockers/hygiene (all landed)

- **LK determinism:** `cv2.setNumThreads(1)` added to
  `scripts/pc_eval_video.py`, `scripts/inspect_memory.py` (top-level)
  and `scripts/inspect_channels.py` (its sole cv2 import site).
  Probe (cat1 t0–26, twice, per-frame hashes of places/extent/
  centroid/components/verdict): **IDENTICAL, 27/27 frames.** Residual:
  probe covers t0–26 on this machine; threaded-numpy reduction risk is
  theoretical only — no divergence observed anywhere in the full
  traces below (which are themselves single deterministic replays).
  All other RNG sites were audited seeded (`default_rng(seed)` only).
- **verify() fall-through fixed** (`p6ext/memory_attention.py`):
  slot-0 abstain + merely-adequate non-anchor hold previously fell
  through to `relax`/`"verified"`; now `abstain` /
  `anchor_unscorable_weak_keyframe`. Strong keyframe rescue
  (median ≥ 0.72) unchanged. Regression tests pin all three shapes.
- **`regime_guarded` documented** as defence-in-depth for direct
  `score_against` callers only (unreachable via `verify()`: bank
  entries require `gated=True`, mismatch abstains wholesale).
- **Inspector titles:** BOUNDARY/COLOUR/SURFACE/STRUCTURE suptitles +
  t0-vs-tracked label now print the active mode via `_tracked_mode()`
  ("Z6 tracked map" under `--enable-z5`); STRUCTURE legend shortened
  at size 7.5 (no overflow — see `channel_surface_cat5_t0239.png` and
  the structure panels); stale meta head replaced dynamically.
- **`docs/verification/README.md`** folder map written (CURRENT →
  `xray_z7a/`; `dataset/` at repo root is the separate Bonn RGB-D
  balloon sample, not cat footage).

## Step 1 — distribution overlap (slot-0-relative, fresh frames)

Percentiles are min / p5 / median / p95 / max. `hold` = live verdict
hold; `pause` = non-fresh coast frames (live verdict medians, no new
build to rescore); `sway` = cat5 t193–215; `wronglock` = the former
Z6 wrong-build point (see note under cat5).

**cat1** (312 fresh of 336; hold n=301, abstain n=1, relax/veto n=0)

| cue | min | p5 | median | p95 | max |
|---|---|---|---|---|---|
| MED5 | 0.706 | 0.772 | 0.823 | 0.900 | 0.951 |
| COLOUR | 0.901 | 0.908 | 0.937 | 0.977 | 1.000 |
| SURFACE | 0.712 | 0.774 | 0.861 | 0.937 | 0.992 |
| BOUNDARY | 0.343 | 0.522 | 0.627 | 0.764 | 0.948 |
| STRUCTURE | 0.706 | 0.779 | 0.852 | 0.913 | 0.951 |
| COVERAGE | 0.433 | 0.460 | 0.513 | 0.913 | 0.967 |

Pause-coast live medians (n=22): 0.828 / 0.853 / 0.866 / 0.866 / 0.866.

**cat5** (187 fresh of 327; hold n=184, abstain n=2, relax/veto n=0;
pause-coast n=135 live medians 0.734 / 0.757 / 0.800 / 0.843 / 0.911)

| bucket | n | MED5 min/p5/med/p95/max |
|---|---|---|
| hold | 184 | 0.655 / 0.734 / 0.834 / 0.929 / 0.980 |
| sway t193–215 | 9 fresh | 0.729 / 0.731 / 0.784 / 0.799 / 0.800 |
| wronglock t238 | 1 fresh | 0.800 (all cues healthy) |
| wronglock t239 | 0 fresh | coast; live verdict repeats hold 0.800 |

Hold-bucket cue medians (min–max): COLOUR 0.941 (0.847–0.998),
SURFACE 0.858 (0.726–0.994), BOUNDARY 0.681 (0.485–0.968),
STRUCTURE 0.787 (0.495–0.951), COVERAGE 0.807 (0.627–0.987).
Sway medians: COLOUR 0.946, SURFACE 0.759, BOUNDARY 0.579,
STRUCTURE 0.714, COVERAGE 0.800 — healthy-looking vs slot-0, exactly
as Z6 found; the bank-distinctness guard, not the slot-0 score, is
what keeps sway poses out of the bank.

**Wrong-lock note (honest change vs Z6):** in the Z7a replay the Z6
wrong build never forms. At t238 the fresh build scores slot-0
MED5 0.800 with STRUCTURE 0.819 (Z6 wrong pm: MED5 0.61,
STRUCTURE 0.38) and the centroid stays frozen at the correct lock
through t245. Memory-verified seeding + bank hold the correct map;
there is no live wrong-lock distribution left to overlap — the
comparison point is now a single healthy frame.

**cat3 — untouched generalization check** (92 fresh of 284; hold
n=55, relax n=1, abstain n=2, no-verdict-yet n=34; pause-coast n=118
live medians 0.693…0.737). Hold-bucket MED5: min 0.607 / p5 0.689 /
median 0.762 / p95 0.848 / max 0.947. Cue medians: COLOUR 0.962,
SURFACE 0.783, BOUNDARY 0.559, STRUCTURE 0.793, COVERAGE 0.693.
One live `relax` frame (slot-0 MED5 0.718 — mean-branch relax, not
median). One hold frame has slot-0 MED5 0.607 < τ_relax 0.62 rescued
by the bank — the anti-hostage path working as designed. Early
`no_verdict_yet` frames score STRUCTURE=None honestly (pre-gate
ungated builds vs the gated anchor: regime guard abstains, never
scores 0).

**Abstain-band evidence (propose-only, NOT implemented):** healthy
hold slot-0 MED5 minima are cat1 0.706, cat5 0.655, cat3 0.607; the
historical wrong-pm point sits at 0.61. Frames inside a hypothetical
[0.60, 0.66] abstain band: cat1 0/301, cat5 2/184, cat3 1/55.
The distributions touch at ≈0.61–0.66 (cat3's minimum is inside the
band); a small abstain band there would trade 3 healthy holds for
ambiguity coverage of the wrong-lock region. Zero thresholds were
tuned on cat3 for this build.

## Step 1 — frame stability (fresh frames, dt=1 steps)

| video | centroid step med/p95/max (px) | extent min/med/max | support (const) | places |
|---|---|---|---|---|
| cat1 | 1.24 / 18.3 / 34.5 | 124.1 / 234.6 / 252.5 | 30.54 | 150 always |
| cat5 | 1.63 / 28.1 / 64.9 | 121.2 / 172.1 / 223.1 | 27.79 | 150 always |
| cat3 | 0.00 / 25.7 / 39.1 | 140.0 / 219.1 / 236.2 | 27.39 | 150 always |

Support radius is pinned per video (zero drift). Within-regime
centroid steps are ~1–2px median. The large maxima are **build-regime
transitions**, not mis-centering: cat1 t12 and t172 switch from
full-frame extent (≈244, frame-centred) to subject-only extent
(≈124–132) — centroid "jumps" because the frame centre leaves the
average. One genuine transient: cat1 **t53** (extent 230→145→189→212
over t52–55, bbox ymin 14→56.5→2.9) — a one-frame partial build
missing the cat's top, recovering within two frames; the persistent
t19-style empty-top defect does **not** recur (t54 compare + consensus
panel inspected). cat3's zero median step is a long near-static
opening segment reproducing identical builds (69/91 consecutive fresh
pairs byte-identical geometry). cat5's 64.9px max step is a
post-coast re-acquisition.

## SURFACE `texture_boundary` share (every-10th fresh frame)

| video | texture_boundary / total SURFACE edges | per-frame ratio p5/med/p95 |
|---|---|---|
| cat1 | 3292 / 37099 = **8.9%** | 0.027 / 0.092 / 0.145 |
| cat5 | 2119 / 22800 = **9.3%** | 0.014 / 0.063 / 0.226 |
| cat3 | 1724 / 11938 = **14.4%** | 0.101 / 0.134 / 0.204 |

Dominant SURFACE kinds everywhere are `shading_continuity` +
`fold_step`; `texture_boundary` is a minority kind (on cat5 t239 it is
8 of 1200 edges). The dense B texture cue is therefore not redundant
with the SURFACE readout graph — different object (per-pixel local-std
difference vs place-graph typed edges), measured independently.

## Step 2 — dense typed B(x,y) (`p6ext/consensus.py`, new, pure)

`compute_boundary_layers(image, flow=None)` → per-pixel cause codes
{none, luminance_only, colour_only, texture_only, motion_only,
multi_cue} + summed capped strength. Reuses placemap's single
`_rgb_to_lab` and the same gaussian/gradient machinery; dense Lab
fields are computed per placemap build but retained nowhere on
`PlaceMap`, and Gabor maps exist only on enrollment/keyframe views —
so B recomputes cheap Lab gradients rather than re-running a Gabor
bank per frame. Cue semantics: luminance = shadow/specular candidate
(kept, never erased, never upgraded at the centreline); colour =
reflectance discontinuity (isoluminant edges survive); texture =
two-sided local-std difference (material change; a narrow halo
around strong steps is documented in-module); motion = dense-flow
divergence, honest `None` abstention when flow is absent. Nothing is
deleted from B — interior reflectance stripes remain (suppression is
Z7b `F`'s job). Typed errors only; all thresholds in `ConsensusConfig`
(defaults from synthetic cause separations, not fitted to any video).

Honest visual walkthrough (panels in this folder, inspected
personally): cat1 t26 — multi_cue traces the cat outline and blanket
stripes, texture_only bands the fur/back, luminance_only is sparse
amber on paws/folds, colour_only rare (1.2%); t54 — motion_only forms
a clean ring at the moving head during the t53-dip recovery.
cat5 t239 — multi outlines cat + tree platform, texture bands the
platform edge, motion_only strong at the pole/platform (real motion).
cat3 t100 — fur stripes stay luminance/texture in B (not erased, per
spec), blanket pattern edges are texture_only lime, body outline is
multi_cue white. Cause inventories (channel_stats.json `consensus`):
multi 11–33%, texture 9–17%, luminance 4–14%, motion 2–26%
(spikes exactly when the animal moves), colour_only 0.7–1.7% —
isoluminant reflectance edges are simply rare in these scenes.
Dual rendering labels the two objects explicitly ("150-place coverage
web (PlaceMap + support)" vs "dense typed B(x,y)"); the
AttentionVerdict strip is on every consensus panel.

## Tests

- New `tests/test_z7a_consensus.py` (13): fall-through fix (weak
  keyframe abstains; strong still rescues), consensus bitwise
  determinism, eval-script single-thread pin, isoluminant colour-only,
  shadow centreline not upgraded, texture-only at matched mean/hue,
  motion-only observable vs abstain, multi > single strength, interior
  stripe preserved, flat/unseen-object honesty, greyscale abstention,
  typed errors.
- Targeted set (z7a + z6 + z5_fixes + z4_flags + new_cues +
  closed_loop_z3 + p6ext): **75 passed**.
- Full suite on frozen library code: **810 passed, 1 skipped,
  4 xfailed** (797 Z6 + 13 new), 3489s. Disclosure: three
  inspector-only rendering fixes (a `_text(size=)` parameter the
  STRUCTURE legend already called, TARGETS list, stats key) landed
  after that run while bringing the visual pass up; they touch no
  library code, and `test_z7a_consensus.py` was re-run green (13/13)
  afterwards.

## Guardrails honoured

No standalone Z6-only MP4s (single final run into this folder);
150-place PlaceMap sample untouched (coverage-fill as shipped);
`p6ext/projectors.py`, `p6ext/views.py`,
`READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346` byte-identical to
`ae000d3`; zero per-video constants; cat3 used read-only (abstain
band is propose-only); Z7b `F(x,y)` not started. Separate scoreboards
unchanged and still separate: ETH-80 rotation, Stage-0b perspective,
PC SegTrackv2 mask IoU (Z7b) — none of those numbers appear here.

## Residuals / next

- Dense B is visualisation-grade typing, not yet consumed downstream;
  wiring B into place seeding/readouts is Z7b territory (with `F`).
- Texture halo ±few px around strong luminance steps (documented
  in-module); centreline texture coverage is partial by design.
- cat1 t53 one-frame partial build (self-recovers; no persistent
  mis-centering). Build-regime extent switches (t12/t172) make raw
  extent/centroid series bimodal — consumers should be regime-aware.
- Density-aware common-fate remains separate future work (noted, not
  started).
