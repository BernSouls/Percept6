# X-Ray Z7f findings — info-content freeze guard, audit-correct colour/figure gates, adversarial regressions

**Question:** does the independent audit's repair list (Part A), the
two behaviour changes (Part B: bottom-up freeze guard; shading/
orientation-aware figure consistency), and the adversarial test
battery (Part C) hold together in the live runner — and what do the
four trace videos (cat1/cat5/cat3 + the new white-background cat,
validation-only) actually do under the repaired code?

**Answer:** the unit/synthetic contracts all pass exactly as
specified (Part C measurements in §4). On the live traces the
picture is mixed and is reported without tuning: cat5's sway-window
fusion persists (larger), cat3's late window now abstains instead of
popping the blanket, the white-background validation cat is cleanly
segmented early and degrades to a partial temporal figure late —
and **cat1 regresses**: the figure now grows the light blanket/
front cluster (frac 0.49–0.84) with the dark body as an excluded
hole, where Z7e produced body-scale temporal masks (frac ≈0.22).
That is an arming/seed-pool effect amplified by the new adjacent-
step path; no cat1-specific retune was applied (see §3).

## 1. What shipped (Parts A/B/C)

- **COLOUR v2 honesty** (`memory_attention.py`): cosine over slots
  0–5 only (inner/outer a*b* means + chroma stds); slot 6 (conf) and
  slot 7 (abstain) are metadata, excluded from the vector and gated
  by `_colour_pair_valid`: abstained places never pair, conf ≥ 0.2,
  inner chroma ≥ 3.0 on both sides. Applied at `score_against` and
  `matched_anchor_pairs`, gated on `shape[1] == 8` exactly (legacy
  wider stubs keep the old path). Asymmetric recall COVERAGE for
  gated-ref vs ungated-candidate (matched/ref.n); symmetric Dice
  same-regime. `verify()` slot0 veto emits
  `veto/slot0_floor_failed` instead of leaking `_classify`'s hold
  reason as `relax/verified`.
- **Figure fusion/enclosure** (`figure.py`): `_fuse_gain` enclosure
  unipolar [0, 0.85]×2 gated on growth>0.01, consistency bipolar
  ±0.95, parallax gated growth>0.05 — no exterior glow plateau, no
  interior holes. `_diffuse_enclosure` work floor 128 + scale
  `0.02·penalty·min(shape)` (the audit's 0.20 coefficient was
  measured to crush closed-ring interiors to 0.104 and was
  rejected; 0.02 keeps ring contrast 0.73-in/0.00-out while a
  single open ridge peaks at 0.347 with 0.0000 clip1).
  `_sample_bilinear` returns 0.0 outside the domain (absent, not
  border-smeared); `rasterize_depth_order` returns None only when
  nothing landed.
- **Shading/orientation growth** (Part B.2/B.3): adjacent-step OR
  path (`step_l_gate=15`, chroma neighbours bounded by
  `colour_gate`, cumulative `shade_l_gate=35` from the seed
  prototype); multi-scale L* std gates (bilateral 5×5 σ=20 + plain
  9×9) vs eroded-interior references with the seed core always in
  `ref_src`; 9×9 term abstains inside the dilated typed-B-edge
  band only (5×5 never abstains — blanket abstention was measured
  to reopen seam creep and is not shipped). Ridge block: sustained
  outward probes at +6/+16 px, blocked only when the eroded-
  interior double-angle resultant < `texture_coh_min=0.35`; no
  own-pixel coherence term (measured to carve dead bands), no
  dominant-angle matching. Closing hygiene: morphology runs only
  inside the grown region's bbox expanded by `close_radius`;
  strong un-shadowed MULTI/COLOUR_ONLY wall additions within
  `close_radius` of exterior-connected background are removed
  post-fill (enclosed interior stripes still fill — the Z7b/Z7c
  stripe contracts pass).
- **B consensus** (`consensus.py`): `_shadow_likelihood` returns
  0.0 when both sides are achromatic (no chromaticity evidence ≠
  shadow) + attenuation-linearity ramp; ridge pooling is the
  sqrt(5) disk (21 taps) replacing the 5×5 square — both stripe
  edges of an isoluminant colour band type colour-group, a grey
  luminance step stays luminance_only.
- **Input normalisation** (`figure.py`, `runner.py`,
  `TemporalFigurePersistence.store`): every Lab path goes through
  raw `_rgb_to_lab` (uint8 preserved, `_rgb01` owns scale);
  `_to_u8` safe-casts instead of wrapping. A grey scene rendered
  as float [0,1] and uint8 [0,255] grows bit-identical masks.
- **Runner wiring** (`runner.py`): `_last_place_to_tid` cleared on
  the ordinal early-return; cold pool is fg∩matched only and
  abstains outright when no fg identity exists (pre-fix it seeded
  unfiltered bank matches); `_origin_lut` (module-level, cold
  wins exact-coordinate collisions) drives corroboration; seed
  filter `link_radius=max(12, support_radius)`; temporal-only
  stored masks are validated in Lab against the persisted
  prototype (counts in `seed_info`), `preserve_lab=True` only for
  validated pops, else `note_outcome(False)`.
- **Freeze guard** (Part B.1, `memory_attention.py` + runner
  opt-in `freeze_min_info=1.8`, `freeze_warmup_frames=3`,
  `freeze_proto_gate=15.0`): richness = stripped-COLOUR MAD/3.0 +
  SURFACE legacy/0.12 + neighbour-local BOUNDARY/0.12 (no double-
  counting of the same L* energy); freeze needs 3 consecutive
  qualifying snapshots, a low-info snapshot resets the streak, a
  prototype jump >15 restarts it. Library default
  `freeze_min_info=0.0` preserves the legacy Z6 contract.
- **Harness/fingerprint** (`scripts/eval_figure_iou.py`,
  `perception/interior_field.py`): seed protocols return origins
  (cold/temporal), `_run_frame` recovers kept origins cold-first
  and returns them; production store/outcome semantics (was a
  bare `store(mask, img)` that refreshed TTL and re-anchored the
  prototype on temporal-only pops); `interior_fingerprint`
  includes `INTERIOR_TEXTURE_BARRIER`.

## 2. Live traces (all four videos, 0 crashes)

Trace windows: cat1 t0–58, cat5 t0–244, cat3 t0–100, white t0–120
(128-px-wide runner protocol, honest flags, figure gain on).
Parallax depth-order observable: **0/526 frames** across all four
videos — `motion_parallax_order` abstains unless the ego regime is
translation-parallax (unchanged dorsal contract; every sheet shows
the honest "unobservable", the observable path is unit-tested).

| video | freeze | info@freeze | bank | pops | clip outcome |
|---|---|---|---|---|---|
| cat1 | t43 | 3.075 | 2 | 15/59 | t12–58: 15/47 (cold 2, both 5, temporal 8), median frac .506 |
| cat5 | t40 | 3.178 | 1 | 149/245 | t232–244: 13/13 (both 11, temporal 2), median frac .607 |
| cat3 | t5 | 2.319 | 2 | 52/101 | t90–100: 0/11 (`empty_candidates`) |
| white | t5 | 2.399 | 2 | 116/121 | t0–120: 116/121 (both 99, temporal 15, cold 2) |

Freeze-guard notes (honest): cat1's first qualifying gated
snapshots arrive t41–43 (3.426/2.857/3.075) and freeze on the third
— the warm-up works as designed. **cat3 (2.479@ t3) and white
(2.225@ t3) are NOT deferred**: their richness clears the 1.8 floor
and freezes at t5. That is the pre-registered honest negative — the
floor does not catch a uniformly-textured-but-wrong arming; no
retune was done on either video (white is validation-only).

### cat1 — regression vs Z7e (reported, not tuned away)

Sheets t15/t26/t28/t38/t40/t52 abstain `insufficient_seeds`
(pre-bank / empty cold pool), matching Z7e. But the pops from t43
grow the **blanket/front cluster, not the body**: clip frames t43,
t53, t54 show the orange gain/figure covering the light blanket
with the dark cat body/head as excluded holes (t53 cold frac .626
cap .647 encΔ +0.02; t54 both frac **.819** cap .833 encΔ −0.185,
vs Z7e t53 temporal .233 / t54 .222 body masks). Median popped
frac .506 (Z7e .260). Mechanism (from the trace, not a new tune):
the frozen bank arms on the moving front cluster whose Lab is
light-fur/blanket-adjacent; the adjacent-step OR path then walks
the gradual blanket shading (exactly what it is for) while the
seed-drift bound keeps the dark body out. The figure is faithfully
growing what memory armed — the defect is upstream seed-pool
composition, now more visible because growth no longer stalls at
the median. Fixing it belongs to enrollment/seed purity, out of
Z7f scope; recorded here as the build's main negative.

### cat5 — sway recovery intact, fusion larger

t51 abstains `empty_candidates` (Z7e popped a temporal .186 front
mask there — the stricter temporal Lab validation now withholds
it). The sway window still recovers: t236 temporal frac .587 cap
.567, t239 both .606 cap .560, clip t232–244 13/13 popped — all
visibly fusing perch/carpet (larger than Z7e's .457/.506), as on
the sheets. encΔ +0.02/+0.05, clip1 .09/.08 (plateau area down
from Z7e; placement still mostly outside the cat).

### cat3 — late window abstains (mechanism changed)

t100 abstains `insufficient_seeds`/`empty_candidates` (sheet +
clip t90–100 all abstain), where Z7e popped the armed blanket
(frac .268). Freeze still arms at t5 on the blanket-spanning
build (honest negative above); the late abstention comes from the
empty fg∩matched candidate pool, not from the freeze guard. Early
pops (t5–~t89, 52 total) remain, so this is not a blanket-fix
claim — only the t90–100 outcome changed.

### white (validation-only, never tuned on)

t5 cold frac .244 cap **.960** encΔ **+0.823** clip1 in .87/out
.05 — a clean sealed cat on seamless white. t60 both frac .239
cap .547 encΔ +0.782 (body covered; head/front-legs partial). t115
temporal frac .136 cap .273 encΔ +0.475 — only tail/rear-body is
carried; as the subject turns, the temporal figure does not
follow the head (partial-figure limitation, honestly abstaining
would be preferable to a half mask). Clip frames t0–120 confirm
early full coverage degrading to the rear-half carry late.

## 3. Verdict census (regime contract)

Zero `regime_mismatch` reasons anywhere. cat1: 18 verdicts (hold
15, abstain 3 `no_bank`, guarded 0). cat5: 240 (hold 99, relax 34,
veto 4, abstain 103 incl. 66 `borderline_band`; 6 regime-guarded,
1 downgraded `regime_guarded_abstain`). cat3: 98 (hold 58,
abstain 40 incl. 36 borderline). white: 118 (hold 114, abstain 4).
The slot0-veto path fires only in the unit construction (§4) on
these traces — no `slot0_floor_failed` verdicts occurred live.

## 4. Part C adversarial measurements (current code)

- **Colour pair validity**: black-vs-white neutrals invalid →
  gated cosine `None` (pre-fix 8-dim cosine scored +0.9627);
  abstain-flagged rows never pair; a pair differing only in the
  conf slot cosines at exactly 1.0 on slots :6.
- **Fuse**: saturated-enclosure/no-growth plateau max 0.0250
  (bound 0.25; pre-fix symmetric log-odds gave exactly 0.50);
  unenclosed grown interior min 0.9750; depth-order alone 0.0250.
- **Enclosure**: single ridge e=0.5 → max 0.347, clip1 frac
  0.0000; closed ring r=30 → interior mean 0.732, exterior 0.000.
- **Bilinear**: outside-domain samples return exactly 0.0.
- **Grey scale**: uint8 1→L* 0.27, 10→2.74, 128→53.59, 255→100.00;
  float/uint8 renderings of one scene grow identical masks.
- **Shadow**: achromatic 60|170 step centreline median 0.000;
  warm ×2 step median 0.856 (both contract halves pass).
- **Pooling**: isoluminant colour stripe edges type MULTI 1.00,
  luminance step LUMINANCE_ONLY 1.00 — ridges stay distinct.
- **Coverage**: gated-ref/ungated-cand recall exactly 0.50
  (50/100 ref) vs same-regime Dice 0.625 (2·50/160).
- **Slot0 veto**: perfect-match keyframe + vetoing anchor →
  `veto/slot0_floor_failed` (slot0 median 0.013, keyframe 1.0).
- **Shading trio**: brown ramp ΔL*=32 over fur unites (right-side
  coverage 0.971 at gate 35 — the bilateral 5×5 std removed the
  measured straddle-spike stall: 61% of the stalled frontier had
  failed the plain-window texture gate at the disk arc);
  sharp black-on-grey seals (leak 0.0); rotating tabby bands
  unite (coverage >0.85).
- **Orientation**: iso|stripe seam leaks 0.0 under the ridge
  block; iso|iso control unites; interior stripe fills in F and
  stays typed in B.
- **Cold pool**: no fg identity → `insufficient_seeds` abstention;
  with fg identity the same frame pops `cold_anchors`.
- **Origin LUT**: cold wins exact-coordinate collisions in both
  orders; the corroborated pop resets persistence age 2→0.
- **Eval harness**: oracle synthetic IoU median 0.995 pop 1.00
  (growth rule intact). The cold-then-temporal synthetic now
  follows production TTL semantics — with no cold corroboration
  after t0 it correctly expires (pop 7/24, deaths from t7); the
  8-frame smoke still passes (median .994, pop .875). Z7e's
  24-frame pop-1.00 was the harness refreshing age on every
  temporal pop, which Part A removed deliberately.
- **Richness synthetics**: uniform 0.064 / textured 1.167 /
  structured 6.574 (floor 1.8 separates structured from the rest).

## 5. Guardrails (quoted, git-clean)

```
p6ext/projectors.py:77:        dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x
p6ext/views.py:50:            s["n"] += 1                  # frames outside the key, not frames in one new bin
matching/m70/contracts.py:182:    "STRUCTURE": 0.0241346,
```

`git diff` on all three files is empty. 150-place PlaceMap coverage
sample untouched (panel 7 of every sheet). Zero hardcoded
cat coordinates/colours/filenames in production code; the white
video and cat3 were not tuned on (all thresholds are general:
freeze floor 1.8/warm-up 3/proto gate 15, step/shade 15/35,
coherence 0.75/0.35, bilateral σ=20). `xray_z7e/` untouched;
unrelated CRLF-only working-copy churn in
`dynamics/lenses/perception-contour` files predates this build
and is excluded from the commit.

## 6. Tests

`tests/test_z7f_info_consistency.py` (23 tests): freeze-guard
archetypes + warm-up reset/proto-jump + legacy default; shading
step vs hue step; orientation seal/control + interior-stripe
contract; default-config bit-identity spot checks; Part C battery
(colour validity, fuse bounds, ridge/ring enclosure, bilinear
border, grey normalisation, shadow halves, pooling typing,
asymmetric coverage, slot0 veto, harness persistence wiring,
origin LUT + TTL chain, cold-pool abstention with control pop,
shading trio, rasterize/fingerprint/persist bundle).
Targeted suites (z5/z6/z7a–z7f) green before the final run.
Full pytest: **871 passed, 1 skipped, 4 xfailed, 0 failed
(876 total)**, completed without overlap in two segments — the
initial single-process run was stopped at 678/876 collected order
(673 passed, 1 skipped, 4 xfailed, no failures shown), and the
exact remaining 198 nodeids were then run to completion
(198 passed in 179.43s, exit 0). No test was re-run and none was
skipped by the split.
