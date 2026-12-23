# Build H — warm dilution, pose-known oracle, BND↔SURF check, JunctionLens (2026-12-23)

Command (repo root, fresh cache outside the repo):

```
.venv/bin/python scripts/pc_eval_build_h.py --eth-path /tmp/ETH-80-master \
  --cache-dir /tmp/pc_eval_h_cache --size 128 --per-category 3 --workers 2
```

Same disjoint split as G (FIT objects 1–3, CONFIRM 4–6, `maps/` excluded).
Machine-readable numbers: [`h-results.json`](h-results.json).
FIT refitted on the H code digest (clip fix changed COLOUR readouts):
temps BOUNDARY 0.2090, **COLOUR 0.1701** (was 0.2551), SURFACE 0.2928,
**STRUCTURE 0.0241 (bit-identical — untouched)**; coverage LLR
−0.950→+1.062, dustbin LLR −0.350→+0.577 (10 knots, `c_out=0`).

## 1. `warm` COLOUR collapse — root cause (diagnosed, one fix landed)

Measured on real CONFIRM views (24 warm + samples):

- **Effective constancy: `border_illuminant` on 24/24 warm views** (and
  24/24 base) — `uniform_border` never abstained to `"none"`.
- **Border clipping: none.** Fraction of border pixels ≥ `V2_CLIP_MAX` is
  0.000 on every sampled view — the backdrop is dark (linear means
  R≈0.04–0.12, B≈0.15–0.53), and the estimated gains match the ideal
  cast-undoing gains to <0.008. The R-clip hypothesis does not hold.
- **Real distortion found & fixed:** the F3b post-gain saturation clip
  (`clip(lin*gains, 0, 1)` in `_rgb_to_lab`). Gains are view-dependent
  (base R×2.83 because the backdrop is dark blue), so the clip saturated
  ~30% of pixels on a *different set* in base vs warm — an asymmetric
  a*/b* distortion. **Removed the clip** (linear light >1 is legitimate
  radiance; sensor saturation belongs to the image, upstream). Measured
  a*/b* readout-shift improvement on 5 CONFIRM objects (e.g. eth_1_4
  1.079→0.838 scale-normalized); warm COLOUR top-1 (qw off) rose
  0.458 → **0.583**, warm COLOUR readout shift 0.729 → 0.680.
- **Dominant residual is not fixable by constancy mode:** the synthetic
  cast is an sRGB-space multiply ×[1.25, 1.02, 0.80] with uint8 clipping
  (18–30% of warm pixels have R==255), while correction acts in linear
  light. `none` / `border_illuminant` / `grey_world` shifts agree within
  ~0.1 on sampled objects. A real illuminant cast acts in linear light,
  where the estimator is exact (verified above) — the residual is a
  synthetic-cast artifact, mitigated at fusion by §2, not by constancy.

## 2. `query_weighting=True` — single before/after (COMBINED top-1 / margin)

| turn | qw=False (A) | qw=True (B) | BAG |
|---|---|---|---|
| rot90 | 1.000 / 0.573 | 1.000 / 0.597 | 1.000 / 0.464 |
| warm | 0.583 / 0.278 | **0.625 / 0.289** | **0.917** / 0.228 |
| 000→090-022 | 0.250 / 0.115 | **0.292 / 0.117** | 0.333 / 0.076 |

qw is a small consistent win (dilution reduced, STRUCTURE warm 0.875→0.958)
but does **not** beat BAG on warm. Why: `query_self_weights` measures
**query-side** dispersion only — mean channel weights on base queries are
BOUNDARY 1.093, SURFACE 1.024, COLOUR 0.955, STRUCTURE 0.929. COLOUR is
only mildly down-weighted because the *query* (base) COLOUR is healthy;
the candidate-side cast corruption is invisible to it. (Build G didn't
pass the flag — `_match_v2_pair` never forwarded it; H forwards it in the
eval and the synthetic non-dilution case is unit-tested.)

## 3. `pose_known` oracle arm (`filter_candidates` upstream) — oop

Explicit opt-in `match_pair(pose_known_views=...)`: agreement matrices are
masked to epipolar bands **before** proposals/pose/assignment (invalid
angles raise `ValueError`; result carries a `pose_known` diag only when on).
Band half-width calibrated on FIT pairs: `width_extent_frac=0.2` (smallest
width containing geometrically-consistent FIT pairs — containment 1.00 on
eth_3_3/eth_4_3; the engine default 0.05 excludes true mates through
percept-centroid shift).

| arm (oop) | top1 | margin | orbit obs. frac | vote_conflict (pos) |
|---|---|---|---|---|
| A camera-free qw=False | 0.250 | 0.115 | — | 0.646 |
| B camera-free qw=True | 0.292 | 0.117 | — | 0.708 |
| C B + local_warp | 0.292 | 0.114 | 0.072 | 0.781 |
| **D pose_known + warp + orbit (oracle)** | **0.292** | 0.103 | **0.153** | **0.333** |
| D-narrow ablation (@0.05) | 0.167 | 0.101 | 0.317 | 0.281 |

Oracle verdict: with true mates provably inside the bands (37 candidates/
query, 36% allowed), **top-1 does not exceed camera-free** — the
000→090-022 failure is descriptor/appearance-bound, not 2D-pose-proposal-
bound. The filter does make pairs geometrically consistent
(`vote_conflict` 0.78→0.33, `orbit_depth` observable 0.072→0.153 vs
camera-free warp; G's camera-free was 0.053) at no top-1 cost. Rot90 has
no elev-azim pose (in-plane roll is outside the model) — D is oop-only by
construction; camera-free arms keep rot90 at 1.000 (no regression).
`proposal_pool="trimmed"` / `vote_mode="per_channel"` stayed on throughout.

## 4. `BOUNDARY ↔ SURFACE` decoupling check — checked, NOT landed

SURFACE[4:7] is the log-luminance structure tensor over BOUNDARY's exact
disk (`rr<=r`). Single clean check (dims neutralized via infinite scale;
same maps/FIT; warm+inplane same-category pool, n=96):

- BND↔SURF |corr|: **0.7055 → 0.6395** (still ≥ 0.5); COL↔SURF 0.583→0.618.
- SURFACE top-1: warm **0.875 → 0.750**, inplane 1.000 → 1.000
  (margin 0.604→0.443).

The [4:7] dims are not the main coupling (shared log-luminance DoG/
patchiness dims + category-difficulty confound remain), and neutralization
costs real SURFACE discrimination. **Not landed.** Cross-category
correlations remain clean (≤0.32, arm A).

## 5. `JunctionLens` 3τ-grid verification — PASS (7/7 views)

Grid vs brute-force all-pairs candidate sets compared exactly (same
filters/predicates/signals) on 7 real views (`eth_1_1` base, `eth_2_4`
base, `eth_5_5` base, `eth_7_6` base, `eth_3_4` inplane/rot90, `eth_6_4`
oop, `eth_8_5` base): **identical on all 7** — 0 missed / 0 extra across
94k–321k candidate pairs per view (~1.22M total), including 4,291 +
5,343 border-touching pairs (oop / eth_8_5). No boundary cell-index bug.

## 6. Tests & verification

- New `tests/test_build_h.py` (6 tests): no-post-gain-clip Lab equality,
  query-weighting non-dilution on a corrupted-channel synthetic,
  pose-known upstream restriction (pairs ⊆ bands, mate accuracy ≥0.8),
  invalid-angle loud failure + default-off, pose+orbit degenerate
  abstention (never observable z=0.0), JunctionLens grid≡brute-force
  incl. border/negative/exact-reach anchors.
- Suites: placemap/F2/F3/correspondence/hygiene batches **117 passed**;
  H+G+hygiene+contracts+placemap **56 passed**; C1 + correspondence +
  retrieval + v2-synthetic **45 passed**. `test_build_c1_real_stability`:
  **5 passed**, numbers identical to F3b/G (90° drift 0.000, within-2px
  1.0000; 0.7× within-2px 0.9467).

## 7. Errata

- Arm D headline uses the calibrated band width (0.2×extent); the
  engine-default 0.05 result (top1 0.167) is kept as
  `arm_D_narrow_band_ablation` in `h-results.json`.
- §4 first-pass pool was empty (relation-string typo in the throwaway
  helper); recomputed from restricted reruns that reproduced the
  full-run warm/inplane numbers bit-exactly.
- BAG oop moved 0.292→0.333 vs Build G (clip fix changed COLOUR readout
  features the BAG chamfer consumes); all other BAG numbers unchanged.
