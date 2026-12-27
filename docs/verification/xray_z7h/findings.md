# Build Z7h findings — screened-Poisson enclosure, single-diffuse
# runner wiring, stale-prob clear, encΔ alignment

Base: `arena/ef3fc38b-percept6` HEAD `18b44fd` (Z7g). Z7h is Phase-0
completion only: no L1–L15 cross-talk links, no threshold was tuned
on cat3/white (strictly report-only; separate scoreboards below).
Videos: `cat1.mov`, `cat5.mov` (calibration), `cat3.mov` and the
white-background cat (report-only). `docs/verification/xray_z7f/`
and `xray_z7g/` untouched. Zero hardcoded cat coordinates/colors/
filenames in production code.

## 1. `p6ext/figure.py` — screened-Poisson enclosure (replaces `_chamfer_wall_excess`)

The Z7g 4-wall chamfer removed the Z7f midline cliff but its
axis-aligned geodesic propagation painted sharp rectangular
"Mondrian" box shadows on Panel 4 of real frames (xray_z7g: cat1
t40/52/53, cat3 t100, cat5 t236/239) at 8 chamfer passes/frame.
`_chamfer_wall_excess` and `_chamfer_from` are deleted; the
enclosure is now the tail of a screened-Poisson solve on the same
block-MAX coarse grid (`_downsample(..., _SP_WORK=128)`, bilinear
`_upsample` — interior_field's own helpers, file untouched):

- solve `-div(c·grad(v_edge)) + λ·v_edge = 0`, Dirichlet `v=1` on
  all four borders; `c = 1/(1+_SP_KAPPA·clip(edge,0,1))` with
  `_SP_KAPPA = 60` (dedicated local constant — deliberately NOT
  `INTERIOR_EDGE_PENALTY=6.0`, whose chamfer cost semantics this
  solver does not share); 4-neighbour harmonic-mean links
  `2·c_a·c_b/(c_a+c_b+1e-12)`, border-node conductivity 1.0;
  `λ = _SP_K_LAM/min(H_w,W_w)²`, `_SP_K_LAM = 36` (screening
  length `min/6`).
- free-space solve (`c=1`) cached by `(H_w, W_w, λ)` in
  `_SP_FREE_CACHE` — one sparse solve per frame steady-state;
  output `clip(1 − v_edge/max(v_free,1e-9), 0, 1)` float32.
  Maximum principle ⇒ `v_edge ≤ v_free` pointwise: bounded,
  smooth, no Voronoi switch, no box shadow, no wake behind a bar
  beyond the screening length. Non-finite solve ⇒ honest zeros.

**Mandatory synthetic probe BEFORE locking constants** (synthetics
only; full table in `stats.json: synthetic_enclosure_probe` and
`synthetic_enclosure_strip.png`; grid κ∈{10..80} ×
k_lam∈{4,9,20,36,64} run first, κ=60/k_lam=36 chosen mid-range for
small-ring response at modest clutter sensitivity): empty
max=0.0000; bars behind-region p95 0.0000 (h) / 0.0008 (v),
whole-map p95 ≤0.006; rings r6/r15/r28 interior means
0.687/0.825/0.861 with p95−p5 plateau spread 0.002/0.004/0.006
(≤0.15 required) and outside max 0.0000; off-centre r15 flat
(spread 0.031), out mean 0.0035 (<0.02), out p95 0.0213 (<0.05);
open-C r15 interior 0.579 vs closed 0.825, smooth at the opening;
soft rings e=0.5/0.25 contrasts +0.674/+0.491; 3px-gap ring
interior 0.684 (honest, below closed); border-touch r18 interior
0.798, no cliff; speckle clutter (e=0.15–0.30) mean 0.018 /
p95 0.060 / max 0.126 — background not inflated.

**Benchmarks** (720×1280 synthetic edges, median of 3): work=128
steady-state 48–71 ms/frame vs Z7g 4-wall chamfer 80–84 ms;
work=96 was ~32–44 ms but clutter out-mean rose 0.053→0.085, so
128 keeps the Z7f resolution floor at chamfer-parity-or-better
cost. Live Panel 4 inspected on cat1 t40/52/53/54, cat3 t100,
cat5 t236/239: rectangular box shadows gone; `clip1` (frac≥0.999)
is 0.000 on all 15 sheets (Z7g: 0.030–0.295) — the Poisson field
never saturates. One honest behavioural difference vs the chamfer
min: with an asymmetric barrier (left wall e=1.0, right e=0.25)
the interior now tilts smoothly toward the leakier wall
(0.78→0.68 over 20 px, max |∇| 0.006) where the 4-wall min was
flat — that is real leakage physics, not a cliff (migrated Z7g
test asserts smoothness + tilt bound).

## 2. `p6ext/figure.py` — `build_figure(enclosure=...)`, no double diffuse

`_enclosure_map` ran twice per frame (runner:2124 for its temporal
publish, figure:927 internally). Audit verified `enc_signed` is
consumed nowhere in `build_figure` (only the Z7f comment; ownership
at the fusion uses `enclosure`), so a single optional parameter
suffices: `enclosure: Optional[np.ndarray] = None`, validated like
parallax/depth_order (shape, finite) and normalised to the
production float32 dtype. Foundation test: passed-map vs
internally-computed region are bit-identical (mask/prob/ownership/
enclosure `array_equal`), and a counting patch shows
`_enclosure_map` calls == 0 when passed, == 1 when None.

## 3. `p6ext/runner.py` — pass-through + stale-region clear

- `build_figure(..., enclosure=enc_map)`: the runner's
  precomputed map is reused verbatim. Test: counting patch on
  `p6ext.figure._enclosure_map` == exactly 1 per
  `_update_figure_gain` (step_frame's only caller path).
- `temporal_validation_empty` else-branch now matches
  `build_figure._abstain`: `region.prob` zeroed with dtype
  preserved (`np.zeros_like` — float32 in production, asserted),
  `region.ownership = None`, alongside the existing mask/
  mask_pixels/contour zeros and abstain_reason. Forced-branch unit
  test (stub runner + preloaded persistence + recoloured disk
  where temporal seeds survive the filter but the whole grown
  mask fails the stored-prototype trim) asserts all of it. Live:
  0 `temporal_validation_empty` frames in the 526 Z7h trace frames
  (also 0 in Z7g) — latent branch, now safe; no stale-prob
  violation in any stored trace frame.

## 4. encΔ vs Panel-4 — one definition, visibly verifiable

Traced both formulas: production defines the contrast in
`contributions` as mask-pixel means (`enclosure_mean_in_mask −
enclosure_mean_out_mask` over the published post-trim mask — that
pair already existed; no production change needed). The Z7g
renderer used that mean-difference for the sheet-title encΔ but
Panel 4's "(in … / out …)" showed **clip fractions** (frac≥0.999)
— a different statistic under a near-identical label (white t115:
title encΔ=0.51 vs panel 0.46/0.24 → apparent 0.22). Z7h renderer:
title reads `encΔ(μin−μout)=…` and Panel 4 shows the same means at
3dp (`μin=… μout=… Δ=title encΔ`). Verified on sheets: white t115
0.843−0.253=0.590 = title 0.59; cat5 t236 0.558−0.345=0.213 ≈
title 0.21; cat1 t53 0.290−0.367=−0.077 ≈ title −0.08. Full
precision in `stats.json` (`enc_mean_in_mask` etc.). Panel 3 title
shortened (`share@tau` = fraction of pooled≥τ pixels reaching τ in
colour_pre, definition kept in the stats key) to end Panel-3/4
title collisions.

## 5. `p6ext/memory_attention.py` — prototype needs ≥2 valid rows

`_colour_prototype`: v2 (8-dim) mats now return None when fewer
than two rows pass `(slot7<0.5 & slot6>=0.2)` (was `<1` i.e. a
single-row median). No legacy test mandates the 1-row behaviour
(the Z7g test's valid minority is 10 rows; asserted in the new
test: 1 valid → None, 2 valid → their median). Legacy non-8-dim
stub path unchanged. Live effect measured below: freeze frames
identical on all four videos.

## 6. White freeze t5 → t10 (Z7f→Z7g shift, now documented; Z7h unchanged)

Freeze logs are byte-identical between Z7g and Z7h white traces:
t3 info=1.762 <1.8 → deferred_low_info (streak reset); t4 info
1.852 streak 1 (warm-up 1/3); t5 info 1.832 streak 2 (warm-up
2/3); t6–t9 info/streak frozen at 1.832/2 (snapshots exist but no
gated snapshot advances the warm-up); t10 info 2.079 streak 3 →
freeze. Against Z7f (white popped t5, cap 0.960): the Z7g
magnitude-weighted BOUNDARY richness removed the flat-JPEG-noise
inflation that cleared the 1.8 floor spuriously (unweighted cat3
t5 measured 2.319 in the Z7g probe), and the ungated-streak reset
+ 3-frame prototype-coherence warm-up defer completion. **Zero
threshold loosening on white/cat3**: floor 1.8 / warm-up 3
unchanged; cat3 (report-only) infos 1.741/1.778/1.795 <1.8 defer
×3, freeze t20 at info 1.823. No white/cat3 number was tuned on.

## 7. Live outcomes (same flags/windows as Z7g; 0 crashes, 526 frames)

Freezes identical everywhere: cat1 t43 (info 2.403, bank 2),
cat5 t63 (2.295, bank 1), cat3 t20 (1.823, bank 2; report-only),
white t10 (2.079, bank 1; report-only). Verdict census identical
to Z7g (0 `regime_mismatch`): cat1 hold15/abstain3; cat5
hold75/relax32/abstain133 (+7 guarded); cat3 hold39/abstain59;
white hold109/abstain9. Pops: cat1 15 (Z7g 13), cat5 129 (111 —
Poisson point_enc admits more temporal/both seeds; both 61 vs 40),
cat3 51 (51), white 111 (111). Clips popped: cat1 15/47, cat5
13/13, cat3 0/11, white 111/121. Live parallax still 0/526
observable (honest abstention); synthetic strip observable=True,
edges=59, F mask bit-identical with/without depth (near ≠ figure).

| sheet | Z7h frac/cap | Z7h encΔ | Z7g frac/cap | Z7g encΔ |
|---|---|---|---|---|
| cat1 t53 cold | .368/.620 | −0.077 | .556/.600 | −0.115 |
| cat1 t54 both | .343/.480 | −0.090 | .619/.640 | −0.133 |
| cat5 t236 both | .511/.507 | +0.213 | .498/.480 | −0.081 |
| cat5 t239 both | .586/.560 | +0.198 | .563/.547 | −0.068 |
| cat3 t100 abst (fg_empty) | — | — | — (same) | — |
| white t60 both | .230/.553 | +0.801 | .224/.540 | +0.812 |
| white t115 both | .134/.300 | +0.591 | .137/.307 | +0.511 |

All other sheets abstain as in Z7g (cat1 t15/26/28/38/40
pre_bank, t52 fg_empty; cat5 t51 pre_bank; white t5 pre_bank).
Honest residues, reported not tuned: cat1 blanket-inclusive masks
persist but smaller (t53/t54 frac .37/.34; encΔ still negative —
the Poisson enclosure now visibly disagrees with the leaked mask,
which is the diagnostic working as intended); cat5 perch/floor
fusion persists (frac .51/.59) though encΔ flipped positive
(+0.21/+0.20 — enclosure separates the grown region from far
background); white t115 partial head/torso (frac .134, cap .300)
and white paws/black tail tip remain the multi-albedo limit —
`shade_l_gate`/`step_l_gate` NOT loosened (white wall ncol
0.065–0.080, multi 0.238–0.361, vs Z7g ablation context).

Survival chains on every sheet now use explicit pool math
(`matched/fg/tmp/pool=fg+tmp/app/enc/lab/clus/kept`), e.g. cat5
t239: `matched=59 fg=53 tmp=48 pool=101 app=101 enc=70 lab=58
clus=57 kept=57`. Clip text labels truncate at the 128px frame
edge (inherited renderer cosmetic; overlays themselves verified
on extracted frames).

## 8. Tests + guardrails

Full suite **893 collected — 888 passed / 1 skipped / 4 xfailed /
0 failed**, run as file-disjoint shards (6 round-robin shards +
completion runs for the heavy dense-harness files; exact nodeid
union = the 893 collected, overlaps only on 6 build_r nodeids
executed in an aborted-prefix run and the final build_r run —
7 passed in 1094 s alone). Baseline arithmetic: Z7f 876 nodeids
(871/1/4/0) + 12 Z7g + 5 Z7h. New: `tests/test_z7h_fixes.py`
(5 tests: Poisson probe table, bit-parity + validation,
exactly-once counting, temporal_validation_empty clear,
<2-row prototype). `tests/test_z7g_fixes.py` enclosure test
migrated off the deleted chamfer helpers (empty→0 exact assert,
range/dtype assert, smooth-tilt bounds). Guardrails verbatim
unchanged: `projectors.py:77` `dw = -np.cross(...)`; `views.py:50`
`s["n"] += 1 ...`; `contracts.py:182` `"STRUCTURE": 0.0241346,`;
`perception/interior_field.py`, `parameters/_text.py`
(`INTERIOR_EDGE_PENALTY=6.0` et al.) and `xray_z7f/`/`xray_z7g/`
git-clean. All 9 Do-NOT-Connect rules intact; no Z7g fix weakened
(probe floors 6/16, `_COL_DENOM_FLOOR=0.02`, cumulative chroma
bound, bilateral 9×9 σ20, `is_cold`, weighted richness, outer-ring
pair validity, `note_ungated_frame`, ≥3 corroboration,
unconditional stale clear — all untouched).
