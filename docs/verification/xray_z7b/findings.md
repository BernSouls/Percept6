# Z7b findings — activity-cue B, figure F, abstain band

Branch `arena/ef3fc38b-percept6` on top of Z7a (`2c31b79`). This folder
(11 files, ~5.3 MB) holds side-by-side sheets (old Z7a Lab-gradient B vs
new activity-cue B vs F silhouette vs 150-place web), two short F clips,
`stats.json`, and this file. Per-frame numbers are in `stats.json`;
sheets are `sheet_{tag}_t{NNNN}.png` for cat1 t15/t26/t38/t53/t54,
cat5 t51/t239, cat3 t100 (untouched check).

## 1. B(x,y) upgraded with exact activity cues

- `activity_col` is an **exact replica** of the front-end's opponent
  centre-surround computation (signed rg/by DoG over a magnitude
  denominator; pure Gaussians, no Gabor bank). Max abs diff vs
  `perception.local_difference.dense_field`: **1.6–2.1e-07** on all five
  comparison frames (float32 rounding).
- `activity_lum` is the exact energy-DoG ratio. Cheap proxies were
  measured and rejected (signed-DoG corr ≈ 0 vs true; grad-energy DoG
  corr 0.37–0.55); the exact Gabor path costs ~0.15 s/frame at 128×228
  with a cached bank, so no proxy is used.
- Thresholds `lum_thr = chroma_thr = 0.25` (the front-end's own
  `DENSE_TAU`); scales (2, 4). Centre-surround maps are bandpass and
  null on a step centreline (measured peaks ±2–3 px), so peak evidence
  is assigned back to the ridge by a 5×5 max-pool — the maps themselves
  are unchanged measurements, only the typing assignment is pooled.
- Typing counts independent cue **groups**: colour, motion, and the
  luminance family (activity_lum + texture share the L* channel, so
  they are one group; texture takes the single-cue label inside it).
  `multi_cue` requires ≥2 groups. Cause codes and strength scheme are
  unchanged from Z7a; `ConsensusConfig.sigma` is gone (replaced by
  `activity_scales`).
- Stale `BoundaryLayers.texture` docstring fixed to the exact two-sided
  offset formula. `texture_offset=4` re-confirmed on synthetic steps
  (d=4 is the smallest offset whose centreline types luminance_only on
  a pure shadow step; larger offsets only widen the halo).

Old-vs-new cause fractions (from `stats.json`, motion available):

| frame | old colour_only | new colour_only | old luminance | new luminance | new multi |
|---|---|---|---|---|---|
| cat1 t26 | 0.014 | **0.244** | 0.111 | 0.071 | 0.256 |
| cat1 t53 | 0.013 | **0.197** | 0.104 | 0.064 | 0.266 |
| cat5 t51 | 0.069 | 0.106 | 0.058 | 0.129 | 0.461 |
| cat5 t239 | 0.023 | **0.186** | 0.094 | 0.111 | 0.323 |
| cat3 t100 | 0.014 | **0.210** | 0.076 | 0.112 | 0.186 |

(Typed coverage also rises: `none` falls from 0.37–0.63 (old) to
0.19–0.43 (new) — the pooled ridge assignment and the scale-normalised
activity ratios type flank/ridge neighbourhoods the Lab gradient
missed. Old `texture_only` bands (0.12–0.22) shrink to 0.06–0.13 as
material steps are re-typed colour/multi.)

Visually (sheets): the new colour cue traces the cat's reflectance
silhouette as a coherent cyan mass and drops the horizontal blanket
stripes that the old Lab gradient typed as colour/texture; old B is
dominated by texture bands. Shadow/specular pixels remain
`luminance_only` (amber, sparse); interior fur stripes stay typed in B
(stripe suppression is F's job, §2).

## 2. Figure region F(x,y) (`p6ext/figure.py`)

Growth is by **interior consistency**, not B-barrier walls — measured
necessity: furry interiors saturate B's texture/activity cues (median
strength ~2.5 on synthetic fur; 36–48% of interior pixels above a hard
barrier under every cause weighting tried), so any pixelwise
barrier-stop seals the inside of textured objects (two barrier
variants were built and measured failing: one seals the head interior
at 147 px, the other leaks the whole brown-on-brown frame). A frontier
pixel therefore joins iff its Lab colour is within `colour_gate` of
the running region prototype (and within 2× of the seed prototype),
its local L* std (SURFACE statistic) matches the eroded-region local
reference within `texture_gate`, and it is not a parallax-hard pixel.
B barriers are still computed and used for contour attribution
(`contributions`); `luminance_only` is down-weighted there. Documented
limitation: a camouflage outline visible only as a motion
discontinuity (same colour/surface both sides) is typed by B
(`motion_only`, a flow-gradient map) but not sealed by F, because
growth stops are consistency gates only.

Seed experiments (sheets use disclosed diagnostic seeding: homography-
residual foreground components ≥60 px; production seeds must be the
runner's temporal fg split / Z6 memory anchors — **F is not yet wired
into the runner**, it is a pure layer plus inspector panel):

- **cat1 t26/t53/t54: silhouette pops** (seeds land on the animal;
  t53/t54 also grow small seeded blanket patches). Red contour traces
  head, back and belly; interior stripe pixels are inside F
  (hole-filled) while remaining typed in B. Place capture 0.18–0.36
  (27–54/150) — the 150-place web is mostly background by design (Z6
  recall was 14–41/150 on the cat), and F reports that honestly.
- **cat1 t15/t38: seeds land on blanket beside the head**, so F grows
  blanket territory instead (t38: strip above the cat, correctly
  sealed at the back outline; t15: patch left of the head, frac
  0.035). The consistency gates seal at the cat outline in both cases
  — growth mechanics are validated; single-frame seed selection is
  the failure. This is precisely why production seeds must be
  temporal (runner fg split / Z6 anchors), not per-frame flow.
- **cat5 t51 (brown-on-brown): partial pop.** Contour traces the cat
  but over-includes the scratching post/platform (seeded there; similar
  surface statistics). Fur-vs-post separation is incomplete.
- **cat5 t239: honest abstention** (`insufficient_seeds`) — sway frame,
  no verified-motion component survives; F fabricates nothing.
- **cat3 t100: seeding failure.** F faithfully grows a top-edge junk
  patch (frac 0.116) instead of the still cat; B's colour cue does
  outline the cat (0.21). Single-frame seeding on a near-static animal
  is unreliable — exactly why the contract demands verified seeds.
- Parallax: synthetic wall seals perfectly (0.000 leak) and
  `available["parallax"]=False` abstains cleanly when no map is
  supplied. No real parallax map is generated this build (the ego
  layer does not yet emit one), so the cue is dormant on real frames.

## 3. Memory-attention abstain band

`AttentionConfig.abstain_band` (library default **0.0 = disabled**, Z6
contract bit-for-bit; the runner opts in with 0.04). Entry medians in
[0.58, 0.66] abstain as `borderline_band` with the median preserved for
memory-expansion consumers. Offline reclassification of the Z7a traces
(frozen verdicts; cat3 untouched by tuning — band width came from
cat1/cat5 healthy minima 0.706/0.655 and the historical wrong-pm point
0.61):

- cat1: 0/323 holds affected, min hold median 0.706.
- cat5: 2/319 holds would abstain (t22–23, medians 0.655/0.657) — a
  two-frame abstention cost, no action issued.
- cat3 (untouched check): 0 holds affected; the single live relax
  (t220, median 0.627) would abstain instead — the band catching
  exactly the borderline case it exists for. (Slot-0 rescoring in Z7a
  measured a 0.607 healthy-hold minimum on a different bucket —
  pre-gate frames; final verdict medians here min 0.673.)

## 4. cat1 t53 transient — diagnosed, no change

Extent 230→145 (t52→53), ymin +43 px, self-recovers by t55; all
verdicts `hold/verified` (medians 0.80–0.88). Replay shows the
motion-gate region aperture flickering to its floor (136 px) at t53
when only the head moves and the belief bbox shrinks; the gated build
then legitimately covers less extent for one frame. Scoring is
unaffected; changing the aperture floor risks the Z4/Z5 gate behaviour
for a one-frame cosmetic dip. Documented, left as-is.

## 5. SURFACE texture_boundary

Z7a shares (unchanged code paths in the readout): cat1 8.9%, cat5 9.3%,
cat3 14.4% of edges typed `texture_boundary`. With the new dense B,
`texture_only` outlines cat-vs-tree on cat5 t239 and the blanket
pattern on cat3 (sheets), and F's local-std gate separates fur from
flat background on cat1 — but fur vs carpeted post on cat5 t51 is only
partially separated (§2). No SURFACE readout invariants were touched
(placemap unchanged); `texture_boundary` remains a minority kind
dominated by shading_continuity/fold_step as in Z7a.

## 6. Inspector hygiene

`scripts/inspect_channels.py`: every tracked-mode title/label now
derives from `_tracked_mode()` / `_tracked_short()` (the remaining
hardcoded "Z4" strings are comments/docstrings only — grep-verified),
and a `panel_figure` (F contour/mask/prob + capture audit, motion-only
seeding disclosed in-panel) runs beside `panel_consensus`.
