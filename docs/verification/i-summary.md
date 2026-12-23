# Build I — canonical-frame 3D chaining, verification, controls, weighting

Branch `arena/ef3fc38b-percept6`.  Split unchanged: FIT objects 1–3,
CONFIRM 4–6 per category, `maps/` excluded; Build H v2 fit reused
(STRUCTURE temperature untouched).  Full numbers:
`docs/verification/i-results.json` (eval runtime 1000 s).

## Step 0 — `pose_known_views` leak fix (done first)

Bug (confirmed by a failing test before the fix): pose-known masking
wrote finite `0.0` into `feat_mat` outside the epipolar bands.
`_refine` skips only non-finite features, so out-of-band pairs inside
the affine gate scored `pair_q = 0.5*(1-dj)` and could beat the
calibrated dustbin (`c_out=0` under `llr_profile`).  A second path
existed via the `union_best` mutual-best `argmax` over the masked
matrix (NaN would win argmax).

Fix (`matching/m70/correspondence.py`):
- `feat_mat = NaN` outside `_allowed` (was finite `0.0`).
- `_allowed` passed into `_refine` as a hard gate at every admission
  point: union mutual-best, `_collect` row candidates,
  local-consistency mutuals, Hungarian assignment cost loop.
  `argmax` lookups run over a finite-masked copy.

Unit test (`test_pose_known_llr_profile_no_out_of_band_leak`):
`llr_profile` active (dustbin zero-crossing ~0.30), true mate removed,
identical-readout distractor 6 px perpendicular off-band at
`dj ≈ 0.15`.  Pre-fix the distractor was matched; post-fix every
returned pair satisfies `qb ∈ allowed[qa]`.

Arm D re-verification (pose-known oracle, oop, warp+qw, width 0.2,
24 CONFIRM queries, protocol identical to Build H):

| metric | Build H (pre-fix, leaked) | Build I (post-fix) |
|---|---|---|
| COMBINED top-1 | 0.292 (7/24) | 0.292 (7/24) |
| BAG top-1 (same pool) | 0.333 | 0.333 |
| orbit_depth observable_frac | 0.153 | 0.153 |
| vote_conflict (positives) | 0.333 | 0.333 |
| `pairs ⊆ allowed` violations | (leak present) | **0 / 24 pairs** |

The leak was real but headline-neutral on this arm: no top-1 decision
flipped and the orbit fraction is unchanged at reported precision.
Build H Arm D numbers therefore stand, with the subset invariant now
asserted on real ETH-80.

## Step 1 — preconditions & Recall@K gate

- BAG purity verified: `retrieval.place_features` is readout-only
  (anchors enter nowhere; `PRE_GATE_KQ=None`, so no truncation order
  either).  Unit test: anchor permutation and joint place-order
  permutation both move `bag_score` by < 1e-12 (in the eval's
  descriptor-tier control the delta is exactly 0.0).
- Place-then-bind confirmed: `PlaceBundle3D` stores v2 slots
  separately (17/8/10/24, dims enforced), `summary_sig` = per-slot
  mean/std (8 dims; masked slot → (0,0) + mask False),
  `retrieval_only=True` enforced.  Slots never blended.
- Shortlist gate (CONFIRM 4–6, categories 1–3, 13 hemisphere-spanning
  views/object, leave-self-out, object-level hit): **Recall@1 0.650,
  @3 0.795, @5 0.855, @8 0.880**, mean first-hit rank 4.68 (117 gallery
  views).  The appearance shortlist retains the true object in the
  top-8 for 88% of queries — usable as the coarse stage, with the
  remaining 12% a hard ceiling for the coarse-to-fine pipeline.

## Step 2 — canonical-frame multi-view chaining

Adjacent ~22° pairs on the azimuth-0 meridian
(000-000 → 022-000 → 045-000 → 068-000 → 090-000).  Elevation-90
azimuth steps are roll-only under `bundle3d._camera`
(sin_angle ≈ 0 in `orbit_depth`), so they cannot serve as parallax
pairs; the meridian elevation steps have sin ≈ 0.37.

Gallery-only known poses.  Every triangulated observation
(`dorsal.orbit_depth`) is reframed into the `000-000` canonical frame
via `C_ref @ C_a.T` (`bundle3d.reframe_depth`); the full 3×3
covariance is retained in `ChainedObservation.cov_ref`, with
off-diagonals dropped only in the scalar Depth-facing
`sigma_z = sqrt(cov_ref[2][2])` (documented at the dataclass).  All
observations carry `frame_view_id = ref`, so `fuse_depths` never
raises `mixed_z_frames` (genuinely mixed frames still refuse —
unit-tested).  `overlap_inflation = sqrt(2)` throughout (adjacent
pairs share interior views in their provenance tags).

- Pins fused: 862 across 9 objects (71–115/object), **all** fused
  observable — zero mixed-frame failures.
- Rigidity residuals (epipolar-perpendicular triangulation error;
  matcher noise + correspondence error floor, **not** non-rigidity —
  ETH-80 objects are rigid), n=5806: **median 2.50 px, p90 8.51 px,
  p99 16.23 px**, max 23.42 px.  (Includes gate-rejected >3 px errors;
  they are counted here because they measure the matcher floor.)
- Adjacent ~22° camera-free `orbit_depth` observable_frac: **0.429**
  (per-object 0.283–0.605) vs Build G blind-90° 0.053 — an 8.1× gain
  from chaining at adjacent angles instead of demanding wide-baseline
  depth in one pair.

## Step 3 — coarse-to-fine 3D verification (`matching/m70/verify3d.py`)

Fixed-scale orthographic pose (5 DOF; ≥4 non-collinear floor enforced;
`det(R)=+1` by construction, Gauss–Newton-refined on SO(3) so planar
clouds work).  The `det=-1` depth-sign twin projects identically and
is scored against `depth_order` edges — never by point count.  In this
eval the dorsal depth-order edge set was empty (edges require lifted
depths via `camera_motion`, which the pair pipeline does not supply),
so sign resolution fell back to the `det=+1` construction; the
agreement mechanics are unit-tested synthetically (proper pose agrees
3/3, twin disagrees).  Visibility: pins occluded by a strictly nearer
pin within the radius abstain; predicted-visible pins must
correspond.  Visibility-conditioned dustbin is opt-in
(`visibility_dustbin=True`): occluded-unmatched neutral,
visible-unmatched pays calibrated `dustbin_llr(0)`; default off =
legacy all-unmatched-penalised (unit-tested both modes — score delta
equals exactly `-LLR(0)` per occluded pin).

Reported separately (never blended with BAG), n=9 queries
(categories 1–3 × objects 4–6):

- **Interpolation** (held-out `045-000`; cloud built with no pair
  touching the held-out view): true object in shortlist 9/9,
  **rank-1 3/9 (0.333)**, accepted 2/9 (0.222).  True-object median
  residuals 1.8–6.4 px against a 3.0 px acceptance threshold — the
  Step 2 matcher-noise floor (median 2.5 px) is the binding
  constraint, not the pose machinery.
- **Wide-baseline head-to-head** (`090-000` query vs `000-000` gallery
  ref, Δ90°, camera-free): **BAG top-1 5/9 (0.556) vs verify top-1
  3/9 (0.333)**; no true object accepted under the 3 px rule.  As
  implemented, coarse-to-fine verification does **not** beat BAG at
  wide baseline — the score ranking is dominated by
  correspondence-count/visibility terms under matcher noise.
  Reported as measured; the pipeline components (pose, det+1,
  visibility, dustbin conditioning) are unit-verified, the end-to-end
  ranking is not yet competitive.

## Step 4 — two-tier scrambled-parts controls (object's own parts)

- **Descriptor-level** (anchor permutation on real maps):
  `|ΔBAG| = 0.0` exactly on all 3 objects; 3D verification rejects
  (median residual 32.5–33.8 px).  BAG is exactly blind to this tier
  (Step 1 purity) while geometry rejects it.
- **Image-level** (4×4 patch permutation of the real image, features
  re-measured by a full placemap build): BAG 0.446 / 0.482 / 0.470
  (patches still present as a bag) vs 3D verification rejects all
  (median residual 10.5–22.5 px).  Reported separately per tier.
  (The unit test models re-measurement at PlaceMap level; synthetic
  textures make real placemap builds pathologically slow, so the true
  pixel-level control runs here in the eval.)

## Step 5 — rigidity-split hook (`dorsal.analyze`)

Thin opt-in (`rigidity_split=False` default = bit-identical): within
one common-fate component, split once along the principal
residual-velocity axis when max deviation from the component median
exceeds the caller-supplied floor (no invented angles/constants);
accepted only if both halves ≥2 places and each half's max deviation
strictly shrinks.  Measured Step 2 floor fed to the hook: **p99 =
16.23 px** (residual-speed units at dt=1).  Unit tests: synthetic
rigid whole-object → `components == []` (asserted len ≤ 1, not ==1);
synthetic 2-part hinged → 1 component hook-off, exactly 2 zone-pure
components hook-on.

## Step 6 — corruption-aware weighting (isolated warm arm)

`query_weights(reliability_mode="agreement_scaled")` (new opt-in mode;
default untouched): scales `rel*spread` by each channel's relative
top-candidate LLR (max positive cohort LLR, best-channel-normalised);
all-collapse → clean abstention (`all_channels_collapsed`, weights
returned abstained).  Unit tests on LLR rows prove the mechanism:
high-spread/zero-agreement COLOUR dominates under standard mode, is
suppressed (weight < 0.6×) under agreement-scaled, STRUCTURE gains;
all-nonpositive cohort abstains cleanly.

Warm CONFIRM arm (n=24; cohort rows = per-candidate channel
agreements; matches run without channel geometries — BAG is
geometry-free and reproduces Build H exactly):

| method | warm top-1 |
|---|---|
| BAG | **0.917** (= Build H, exact pool reproduction) |
| COMBINED (match_pair, no geoms) | 0.667 |
| STRUCTURE alone | 0.917 |
| COLOUR alone | 0.667 |
| fused, equal weights | 0.958 |
| fused, standard query_weights | 0.958 |
| fused, agreement_scaled | 0.958 |

Honest read: agreement-averaged fusion beats match_pair COMBINED on
this pool, but the three weighting modes **tie** — on agreement rows
(in [0,1], always positive) the max-positive scaling ratios compress
toward 1, so agreement-scaled ≈ standard (mean COLOUR weight 1.006 vs
1.022).  The mode's bite needs LLR rows (where a corrupted channel's
max can be ≤ 0), which is exactly what the synthetic unit test
exercises.  One-query margin over BAG (23/24 vs 22/24) — not
overclaimed.  Synthetic sRGB-clipping caveat applies (Build H §1:
residual warm distortion lives in the cast itself).

## Tests

`tests/test_build_i.py` — 14 tests: Step 0 leak under `llr_profile`
(fails pre-fix, passes post-fix); BAG permutation purity;
PlaceBundle3D separate-slots contract; canonical-frame covariance
rotation (off-diagonals retained) + fusion (no `mixed_z_frames`, √2
inflation vs 1.0, mixed frames still refuse); orthographic
`det(R)=+1`, ≥4/non-collinear floors, depth-sign resolution via
depth-order edges; visibility-conditioned dustbin both modes (score
delta = −LLR(0)); descriptor-level scrambled control (BAG Δ≈0 +
3D rejects); image-level patch-permutation control (BAG high + 3D
rejects); rigid no-split vs 2-part hinged split; corruption-aware
synthetic (suppression + all-collapse abstention).

Suites rerun post-change: test_build_i + test_build_h +
test_build_g_warp_orbit + test_build_c1_real_stability +
test_m70_correspondence + test_m70_retrieval +
test_build_b2_repetition_motifs_query + test_m70_v2_synthetic
(77 passed) and test_m70_pack1 + test_m70_wiring_smoke +
test_build_f3_audit_fixes + test_m70_stress_clutter +
test_m70_contracts + test_m70_placemap +
test_build_a3_edges_correspondence + test_build_a1_contracts
(123 passed).  C1 identical to F3b/Build H (drift criteria unchanged).
