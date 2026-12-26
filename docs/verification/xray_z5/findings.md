# X-Ray Z5 — fix verification (support pin, tracking persistence, channel hygiene)

Branch `arena/ef3fc38b-percept6`, base `647ddbe` (Z5 audit). All Z5 behaviour is
opt-in (`enable_z5_fixes=True` on `Stage1Runner`, `--enable-z5` on inspectors);
legacy paths are bit-identical (guarded by `tests/test_z4_flags.py` +
`tests/test_z5_fixes.py`).

## Root causes found (traced in code + probes)

1. **Support halving.** `build_place_map` set `support_r = SUPPORT_FRAC * extent`
   where `extent` came from the *region-gated* anchor cloud, so a Z4-gated
   rebuild pooled at ~15px instead of the enrollment ~29px. BOUNDARY drift
   full-vs-tracked cos 0.73–0.93 (legacy) degraded to 0.47–0.75 (Z4);
   STRUCTURE slot stability collapsed to 0.24–0.56 at support-regime
   transitions; outer STRUCTURE slots 16/17 went identically zero because the
   belief-bbox STRUCTURE mask starved the outer annulus at the shrunk support.
2. **FULL peak bias.** Grid sites could only pick from the top-`GRID_MAX_NODES`
   (300) activity-ranked candidates, so smooth object interiors (torso) lost
   to blanket edges / chair leg.
3. **Pause collapse.** The Z4 motion gate coasted ≤20 calls at ×1.07/call
   relaxation; a motion pause (common-fate abstains, belief inactive) outlasted
   it → ungated full-frame rebuild → uniform lattice (cat1 t≈38/78 in Z4 video).
4. **Vertical sprawl.** Border-hugging blanket/floor tracks during pans
   inflated the gate's r90 aperture in one update.
5. **Amodal/border cues swallowed.** `_emit_boundary` returned from
   collinear/parallel/cocircular before the amodal block; 52% of
   conjunction-true directed pairs were classified first (probe: cat1 730,
   cat5 1464 pairs reach the amodal test only under additive order).
   `amodal_link` edges: 0 in all four Z5-audit targets.
6. **Containment never enumerated/selected.** Qualifying directed pairs
   existed (cat1 144, cat5 76) but were absent from hybrid candidates
   (LOCAL_K + feature-similar lists) and, under `all_pairs`, lost selection to
   part_offset (higher `exp(-gap/4)` decay). `containment` edges: 0.
7. **COLOUR steps suppressed.** v2 is chroma-only; the step threshold was the
   view-global p75 of ALL pairwise chroma distances (9.2–10.3) while local
   neighbour dE p90 ≈ 7 — genuine material steps sat below the global scale.
   cat5 t239: 1129/1152 `colour_smooth`, 10 `contrast_step`.

## Fixes (all general; no positions/colours/names hardcoded)

- `placemap.build_place_map(support_radius=..., coverage_fill=...)`: pinned
  pooling support (validated finite > 0); grid sites may pick any candidate.
- Runner: pin captured from the first ungated tracked build and threaded
  through gated/fallback rebuilds (`_z5_pin_support`); STRUCTURE mask is the
  fovea disk; pause coast extended (≤90 calls, ×1.03 relaxation) and
  MEMORY-VERIFIED: the gate scores the current map against a frozen
  reference snapshot from the first motion-seeded gated build (median
  STRUCTURE cosine over proximity-matched places); a coast holds only
  while the score ≥ 0.66, motion-seeded proposals are vetoed below
  0.50, and a failed coast relaxes immediately (stored region cleared,
  ungated rebuild). Abstention (no reference yet / ungated-regime map /
  <8 matchable pairs) keeps legacy behaviour — never fabricated
  (see t239 note);
  border-strip point rejection for region stats (≥8 interior remain);
  aperture growth capped ×1.35/update. All under `enable_z5_fixes`.
- `continuity.build_channel_geometries(typed_structure, additive_first,
  colour_step_mode="local")`: border_ownership/amodal evaluated additively
  before geometric early returns (marked `additive_cue`); STRUCTURE same-ray
  outward + mirror-partner candidates for the STRUCTURE channel, specific
  kinds suppress the generic part_offset fallback for the same pair, per-kind
  selection reserves; COLOUR threshold capped at local scale
  `min(legacy, max(5.0, 3 × local-neighbour median dE))`.

## Termination saturation — adjudicated intentional (not a gate bug)

BOUNDARY slot 6 is soft presence `1-exp(-0.25·cnt)` of ENDSTOPPED detections
in the support disk. The EndStoppedLens emits at local flank-suppression
peaks (`lenses/derived_base.py`), a dense texture detector: measured
cnt_term median 7 (cat1) / 5 (cat5), share of contourlets median 0.44,
cnt≥1 on 149–150/150 places. Presence > 0.2 is therefore a *correct
measurement* of a dense detector, not a counting or gating bug; the
`termination` edge kind is already capped (≤1/source, ≤15% global in
selection). Changing the slot to dominance semantics would diverge from the
corner/junction presence convention shared by the other flags; left as is,
documented here with the probe numbers (`/tmp/probe_z5_term.py`).

## Guardrails honoured

`p6ext/projectors.py:77`, `p6ext/views.py:50`, and
`READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346` untouched. Lenses untouched
(verified visually: activity maps unchanged in character). `PLACE_MIN` never
lowered. No cv2 outside `scripts/`. Strict 2D (`depths=None`).

## Before → after (measured; audit = docs/verification/xray_channels)

Drift full-vs-tracked median cosine (n = matched pairs); z4_support pinned:

| target | BOUNDARY | COLOUR | SURFACE | STRUCTURE |
|---|---|---|---|---|
| cat1 t15 | 0.660 → 0.670 | 0.962 → 0.996 | 0.886 → 0.916 | 0.641 → 0.765 |
| cat1 t26 | 0.749 → 0.787 | 0.975 → 0.995 | 0.879 → 0.976 | 0.802 → 0.898 |
| cat5 t51 | 0.567 → 0.786 | 0.934 → 0.998 | 0.813 → 0.978 | 0.657 → 0.917 |
| cat5 t239 | 0.474 → 0.449 | 0.972 → 0.998 | 0.738 → 0.798 | 0.784 → 0.771 (see note) |

z4_support: 15.4/16.0/14.6/15.1px (audit) → 30.5/30.5/27.8/27.8px (Z5) vs
full-build 28.1/30.4/30.0/29.1px — halving eliminated.

Edge kinds (tracked maps, panel counts; cat5 t239 is the post-relax
ungated build, so its counts sit below the gated v2 build's):
amodal_link 0 → 27 (cat1 t26) / 23 (cat5 t239; gated v2 read 123);
border_ownership ~11–21 → 86 / 81; containment 0 → present at all
targets (cat5 t239: 10); bilateral_symmetry 0–14 → 27 / 78 / 34;
contrast_step 10 → 133 (cat5 t239; gated v2: 273), 37ish → 69
(cat1 t26). Dead STRUCTURE slots 16/17/18/22/23
in z4 builds → none (only COLOUR[7] abstain is zero-variance when no place
abstains — by design).

cat5 t239 STRUCTURE note (trace-proven from one saved replay,
`/tmp/z5_trace_cat5.pkl`): **bad seed lineage, not drift.** During the
sway segment (ego wrongly `drift_valid`, parallax_score 0.0) the belief
locked onto upper tree/window motion (fg-point medians y≈27–31) and
fresh-seeded regions marching (69,17)→(109,31) at t193–203; builds into
them succeeded (places median already (101,52) by t203). The gate then
went silent through the pause (ego abstains; no gate calls t211–237),
and the first post-pause coast rebuild at t238 materialised places at
(102,55) into the stale region — while the cat had settled outside its
disk. Decomposition of STRUCTURE cos 0.345 at t239: wrong location
(only 47/150 places coincide with the same-frame full build; the
coincident places match exactly — COLOUR cos 0.996) amplified by the
stale fovea-disk annulus mask + gated object frame (the frame-relative
STRUCTURE/BOUNDARY channels collapse: 0.345 / 0.641); support_radius is
innocent (27.8 vs 29.1px, rematching at runner support identical); no
gating toggle (coast-rebuild at t238; gate not even called at t239).

Fix (final): **memory-verified attention** (`_z5_mem_score`): a frozen
reference snapshot (anchors + STRUCTURE readout) from the first
motion-seeded gated build, scored by median STRUCTURE cosine over
proximity-matched places (the audit's own correspondence semantics).
Measured on the trace: healthy gated tracking ≥ 0.58 (cat1 coast
frames p5 0.66, median 0.78), the t238 wrong lock 0.646 pre-build /
0.378 post-build, cat1 t38 (a pause where anchor evidence is empty —
0/37 anchor tracks alive, survivors' median at the floor — so
coordinate medians are meaningless there) 0.78. Coast therefore
relaxes at t238 below the 0.66 threshold (region cleared → ungated
rebuild) instead of rebuilding into the stale disk; proposals are
vetoed only on egregious mismatch (< 0.50; sway seeds scored
0.68–0.78, so motion still governs proposals). Final replay: t238
relaxes → ungated rebuild → t239 STRUCTURE 0.345 → **0.771** (audit
ungated level 0.784; BOUNDARY/SURFACE at audit level 0.449/0.798 —
the honest-relax path, not a gated on-cat build), other targets
unchanged (table above). **Removed en route:**
the stacked coordinate heuristics (absolute anchor-median
re-centring — regressed cat1 t38 to a floor cloud; displacement vs
acceptance baseline; joint drift+displacement hybrid; frozen-anchor
set) — all deleted, none survive. The reference is never updated
after bootstrap: a rolling verified reference measured 0.85 recall on
the wrong lock itself (it ratchets with the lock).

Video continuity (personally viewed on the final run; cat1 frames
extracted from the MP4 window [11,86] at true stamps): cat1 t22 tight
head/paws belief box (belief=True@1.00), constellation on the head;
**cat1 t38 pause: belief honestly False@0.00, constellation centred
on the cat (centroid (27,86)) — no floor cloud** (the absolute-median
variant regressed exactly here); cat1 t54 tight muzzle box with the
ring constellation on the head. cat5 (327 frames, 0 crashes; the
animation window [19,94] excludes t238, so inspected via the t239
channel panels): places over the whole cat in STRUCTURE / BOUNDARY /
COLOUR panels, typed edges present (amodal_link 23,
border_ownership 81, containment 10, bilateral_symmetry 78,
contrast_step 133); stats show tracked builds at t238/t239 with
belief re-seeded on the cat (conf 0.75 → 0.89). Residuals, honestly:
(i) on the trace ~3/27 cat1 coast calls score below the 0.66 relax
threshold (t20/21/45) — brief ungated frames that self-recover via
re-seed (proposal abstains under the ungated regime, then accepts);
(ii) after a relax the map stays ungated until the next motion seed,
so post-relax channel numbers sit at audit level, not gated level;
(iii) a false lock whose pre-build map still scores ≥0.66 relaxes one
gate call later than ideal — bounded, never permanent.

## Tests

`tests/test_z5_fixes.py` (16 tests, incl. 6 synthetic
memory-verification scenarios: pause-hold, false-lock coast relax,
proposal veto, occlusion relax / empty-map abstain, Z5-off and
no-reference abstention, off-centre small-object) +
`tests/test_z4_flags.py` (10) + `tests/test_build_x.py` (5):
**31 passed**. Full suite on frozen code: **788 passed**,
1 skipped, 4 xfailed (2063s).
