# Build K — K0 promotion, fair multi-view benchmark, L2/L3/L4 fixes

Base: Build J `c46963b`. Branch `arena/ef3fc38b-percept6`.
Results: `docs/verification/k-results.json` (eval: `scripts/pc_eval_build_k.py`).
Constraints honoured: `orchestration/binder.py` stays deleted;
`READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346` untouched; Build I
Step 0 `pose_known_views` hard gate (`pairs ⊆ allowed`) retained; no
fabricated `z=0.0` depths (the single-view wide cloud is an explicit
flat enrollment, labelled as such); no test-time elev–azim angles or
true labels in camera-free headline metrics; no ETH-80 images/caches
committed. Split unchanged: FIT objects 1–3, CONFIRM 4–6 (n=24).

## K0 — J1-no-coverage promoted to baseline

`v2 variable_similarity` (L1) + `coverage_llr_weight=0.0` is the Build K
headline baseline; it reproduces Build J's J1-no-coverage exactly
(rot90 1.000, warm 0.958, oop 0.292 — seeded from the J pass-B records,
verified bit-identical arms). The legacy `coverage_llr_weight=1.0`
path remains available behind the opt-in flag (Builds G–J reproducible;
K0-combined reference row: warm 0.667, oop 0.250).

## Single-axis chain (CONFIRM n=24, always vs BAG)

| arm | rot90 | warm | oop |
|---|---|---|---|
| BAG | 1.000 | 0.917 | 0.333 |
| K0 (J1 no-coverage) | 1.000 | 0.958 | 0.292 |
| K1 (+ smoothed L2) | 1.000 | **0.958** | **0.333** |
| K2 (+ normalized L3) | 1.000 | 0.917 | **0.375** |
| K3a (+ reliability-only conf) | 1.000 | 0.917 | 0.333 |
| K3b (+ smoothed-agreement conf) | 1.000 | 0.917 | 0.333 |

(Build J for comparison: J2 warm 0.708 / oop 0.125; J4 warm 0.458 /
oop 0.083.)

## L2 fix — smoothed PAVA channel LLRs (`calibration.py`, opt-in)

`fit_channel_llr(..., smooth=True)` (default off = exact Build J curve):
pseudo-count `α = max(1, 0.25·√min(n_same,n_cross))` = 2.121 on FIT,
knot shrinkage `SHRINK 8 → 24`, one monotone-preserving 3-tap knot
smoothing pass, and a FIT-support bound `|LLR| ≤ log1p(min(n)/α)` =
3.554 — all derived from FIT support only, never tuned on CONFIRM.
Real FIT result: `max|LLR|` 2.999 → **0.92–0.98** on all four channels;
knots ramp (e.g. STRUCTURE `−0.53 … −0.08×5, +0.25, +0.92`) instead of
stepping. Ridge combo refit on the smoothed FIT LLRs (hard negatives
included; BOUNDARY↔SURFACE corr 0.557, n=72): B 0.64 / C 1.28 / S 0.68 /
ST 0.94 (legacy raw-PAVA combo: B 0.06 / C 1.10 / S 0.45 / ST 0.80).
**Effect: the J2 regression is fully repaired** — warm 0.708 → 0.958
(= K0), oop 0.125 → 0.333 (= BAG, > K0's 0.292). K1 is the only arm
that is ≥ K0 in every condition.

## L3 fix — enrollment pairs, mean-1.0 normalization (`pipeline.py`)

Enrollment objects now carry their 5 ring views (CHAIN_SEGMENT), so
every CONFIRM object is fitted on **n_pos=10 / n_neg=50** real scored
pairs (same-category hard negatives) instead of Build J's n_eff=3 cap;
counts are audited per object via the new `counts_out` (`k-results.json
→ l3.per_object_counts`). `mean_normalize=True` rescales each object's
4 weights to mean 1.0 (bounds [0.25, 2.5] kept); an all-equal saturated
vector returns the exact uniform model instead of a shared fake
constant. Outcome: channel std across the 24 models B 0.069 / C 0.101 /
S 0.046 / ST 0.095 (priors differentiate); the two Build J saturation
objects behave honestly — `eth_1_4`, `eth_1_6` (and `eth_3_5`) hit the
all-equal guard and enroll **uniform 1.0** rather than identical
1.4090909. K2 effect: oop **0.375** (best oop arm, above BAG 0.333),
warm −1 query (0.958 → 0.917). Net: K2 trades one warm query for the
only oop gain over BAG; K1 remains the no-regression headline.

## L4 fix — confidence modes (`query_weighting.py`, opt-in)

`condition_confidence(..., mode=...)`: `"cohort"` (Build J legacy,
default), `"reliability_only"` (K3a: no cohort, no knob),
`"smoothed_agreement"` (K3b: `floor + (1−floor)·sigmoid(maxLLR/0.5)`,
floor 0.15 — a boundary straddler downweights toward the floor, never
to zero). Strict non-stacking invariant intact (unit-tested for both
new modes: legacy vsim/query-self sabotage cannot move the score).
Warm diagnostics (mean conf): reliability-only B 0.436 / C 0.316 /
S 0.377 / ST 0.296; smoothed-agreement B 0.257 / C 0.187 / S 0.223 /
ST **0.161** (legacy cohort crushed STRUCTURE to 0.003, BOUNDARY 0.089,
SURFACE 0.047 — the crush is gone). `colour_suppressed_queries` is
still 0 under both the legacy and K3b definitions — the synthetic
sRGB-clipping caveat on the COLOUR-[7] reliability path persists and
is recorded, not hidden. Headline effect is neutral (warm = K2,
oop −1 query vs K2 in both modes): mechanisms fixed, no CONFIRM gain
claimed; L4 stays opt-in.

## Multi-view benchmark — fair, full n=24, same pools

Three separate conditions over all 24 CONFIRM objects; `verify3d`
(J1 v2 vsim wired into its matching) and multi-view BAG (max over the
enrolled pool) see the **exact same pool** and the same top-8 BAG
shortlist (full-gallery BAG also reported). Pool-parity assertions:
**0 violations**; `pairs ⊆ cloud` asserted in the verifier path.

| condition | query | pool | verify rank-1 | verify acc. | BAG short | BAG full | resid med (px) |
|---|---|---|---|---|---|---|---|
| interpolation | 045-000 | {000,022,068,090} | 0.500 | 0.250 | 0.833 | 0.833 | 3.25 |
| extrapolation 4-view | 090-000 | {000,022,045,068} | 0.292 | 0.083 | 0.667 | 0.667 | 5.42 |
| true wide Δ90° | 090-000 | {000} only | 0.208 | 0.042 | 0.292 | 0.292 | 6.04 |

Honest read: with honest pools, **multi-view BAG beats verify3d rank-1
in all three conditions** — Build J's wide-baseline "win" (0.667 vs
0.556, n=9) was the Δ22°-vs-Δ90° pool asymmetry the benchmark was
built to remove (J's wide pool included 068-000; recorded BAG saw only
000-000). verify3d's acceptance gate is strict (true-object median
residual must be ≤3px; interp resid_med 3.25px). `depth_order` is a
**pose handedness consistency check** — sign agreement of the same
cloud under the enrolled view's fitted pose vs its flipped twin, not
independent monocular depth: interp 2096/2132 (98.3%) vs flipped
36/2132 (1.7%), edges mean 88.8; extrapolation 3160/3252 (97.2%) vs
92 (2.8%), edges 135.5. Wide Δ90° enrolls a single fronto-parallel
view (explicit z=0 flat cloud, no fabricated depths): edges are
**0 by construction** and reported as such. Shortlist recall: interp
and extrapolation 1.000, wide 0.833 (BAG top-8 misses 4/24 true
objects from the single 000 view).

## CO3D readiness (doc-only — interface assumptions to break next)

Current ETH-80 couplings in `bundle3d.py` / `verify3d.py` and the
eval-side chaining:

- `bundle3d._degrees(view)` parses every view id as an
  `"elev-azim"` string (`NNN-NNN` regex; raises otherwise) and
  `bundle3d._camera(view)` builds the turntable rotation
  `Rx(elev) @ Ry(azim)` — camera on a unit sphere looking at the
  centroid, no translation/intrinsics/scale. `epipolar_search_band`,
  `filter_candidates`, and `depth.orbit_depth` all consume view
  *tags* through this mapping; Build I chaining passes
  `pose_known_views=(va, vb)` tags into `match_pair`'s epipolar gate.
- `verify3d.py` itself is tag-free where it matters:
  `estimate_orthographic_pose` / `verify_cloud` fit poses from
  correspondences, and `cloud_depth_order_edges` takes an explicit
  pose — only its module docstring records the shared
  `C(elev, azim) = Rx @ Ry` convention. No change needed there.
- Eval-side tag coupling (not library): `_ring_path` globbing ETH-80
  filenames, the azimuth-0 meridian `CHAIN_SEGMENT` (adjacent
  ~22° elevation steps give parallax; elev-90 azimuth steps are
  roll-only under `_camera`), and `_load_ring` filename parsing.

Minimal adapter for CO3D/COLMAP ingest (next milestone):
1. Replace tag→rotation with an explicit camera table
   `view_id → (R_world_to_cam, centre)` from COLMAP sparse output
   (`cameras.txt`/`images.txt`) or CO3D category annotations
   (`camera_R`, `camera_t`); view ids become opaque strings (drop
   `_degrees` parsing on this path). `epipolar_search_band` /
   `filter_candidates` / `orbit_depth` take rotation matrices (or a
   small `CameraPose` dataclass) instead of tags.
2. Normalise reconstruction scale per sequence (COLMAP is
   up-to-scale): divide translations/depths by a robust per-sequence
   scale (e.g. median camera-centre distance or median pin depth) —
   the places/extent normalisation downstream already assumes a
   consistent scale.
3. Replace `CHAIN_SEGMENT` with a frame graph: edges between frames
   whose relative rotation angle falls in a parallax band
   (sin θ ≈ 0.2–0.6, the regime the meridian steps occupy), chosen
   from the camera table — no elev/azim semantics required.
`verify3d` needs no adapter; `bundle3d` needs items 1–2 only.

## Tests

`tests/test_build_k.py` (7 tests): smoothed-L2 monotonicity/bounds/
ramp/zero-signal neutrality + legacy-default intactness; L3 mean-1.0
normalization, cross-object differentiation, saturation guard,
pair-count audit; L4 both new modes (no-crush suppression) + the
non-stacking invariant under legacy sabotage; multi-view pool-parity
constants (query tag never in pool; wide pool == {000-000}). Full
suite green: 535 passed (528 prior + 7 new), 1 skipped, 4 xfailed,
1 pre-existing environmental deselect (Build G binder `find_spec` —
the `orchestration/` package is deleted by design since Build G);
`test_build_c1_real_stability.py` identical to F3b–J.
