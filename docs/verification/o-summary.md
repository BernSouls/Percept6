# Build O summary — verified-bug fixes + clean Herz-Jesu-P8 re-measurement

Base: N-fix `2313f94`. Machine-readable record: `o-results.json`
(embedded adapter outputs verbatim; nothing under `/tmp` committed).
Historical JSONs `g-results.json` … `n-results.json` untouched
(verified via `git diff`).

## A. Verified bugs fixed

**A1 `matching/m70/continuity.py`** — (i) SURFACE emit no longer
propagates the shared `abstain` array: pre-fix, SURFACE agreement
edges touching an abstained (e.g. clipped-half) place collapsed to
weight exactly 0.0 via `_agr(abstain=...)` (`continuity.py:191`);
post-fix SURFACE edges carry genuine graded weights (test: clipped
255/30 image → 0 zero-weight SURFACE edges, max w 0.33 v1 / 0.51 v2).
(ii) v2 Di Zenzo gate is any-channel (luminance + opponent tensor
components, `continuity.py:341`): chromatic-only edges are no longer
skipped at lum-mag ≈ 0 (isoluminant-edge probe: opponent gradient
max 1.39 vs luminance 0.057 in the edge band). (iii) v2
`near_th`/`near_coh` are a matched luminance pair: direction from
the log-luminance gradient, coherence windowed over the place
support via `placemap._polarity_and_coherence` (the single-pixel
Di Zenzo coherence is rank-1-degenerate ≡ 1 and must not feed
`near_coh`; multi-channel coherence stays in `coh_place` for
BOUNDARY). (iv) v2 surface step floors measured on the 24 cached
Build J v2 maps (rough |Δ| p75 0.099; activity |Δ| median 0.175,
82% > old-v1 0.05 floor): `SURFACE_ROUGH_STEP_MIN_V2 = 0.10`,
`SURFACE_ACT_STEP_MIN_V2 = 0.15` (`continuity.py:56-57`); v1 floors
unchanged (0.10 / 0.05).

**A2 `matching/m70/placemap.py`** — the main v2 build path now uses
the masked (normalized-convolution over `valid`) precompute
` surface_maps` (`_v2_precompute`, `placemap.py:1385,1441`);
previously an unmasked per-place computation was built locally and
passed in, silently overriding the masked maps. The unmasked
computation survives only as the no-precompute fallback in
`_readouts_v2_for` (`placemap.py:1642`). Test spies prove every
main-path call receives `v2_precomputed` and *no* unmasked
override; masked surface maps are exactly 0 at clipped pixels.

**A3 `matching/m70/correspondence.py`** — (i) `vsim=None` defaults
to `VS.default_params(descriptor_version)` taken from the inputs
(both `fixed` and `None` branches; v1-dim params on v2 readouts
silently mis-scored). (ii) `mutual_feat` seeds — meant to admit
local warp pairs outside the global affine gate — are capped at
0.4 × max(map extents) anchor displacement (`_mut_cap`); unbounded,
a repetitive facade admits cross-image mutual-best aliases. Test:
readout-identical pair displaced 141px at extent 20 (cap 8px) is
rejected while near identical pairs match. (iii) `region`
(fovea disk `(cx, cy, extent)`) now restricts matching itself via
`keep_a`/`keep_b` index masks (`_in_region`, `placemap.py:378`)
composed into `_refine`'s allowed gate (`correspondence.py:1282`);
places/geoms are never sliced so ids stay aligned, and `ca`/`cb`
are medians over kept places. Previously `region` only moved
`_global_scale` percentiles — a silent no-op. **Degenerate-region
fallback** (added after two suite regressions, see Disagreements):
a side keeping < 4 places (the codebase's pose/correspondence
floor) is treated as non-restrictive on that side.

**A4 `matching/m70/pipeline.py` + `query_weighting.py`** —
enrollment weights use an asymmetric tanh
(`fit_channel_weights_from_scores(..., enroll_mode="tanh")`,
`pipeline.py:138`): `1+(MAX−1)·tanh(d/2)` for d ≥ 0,
`1+(1−MIN)·tanh(d/2)` for d < 0, saturating at ±9; bounds
`ENROLL_WEIGHT_MIN = 0.25` / `ENROLL_WEIGHT_MAX = 2.5`
(`pipeline.py:38`); legacy `"clip"` kept as an explicit opt-in.
`_normalize_mean_one` delegates to `query_weighting._cap`
(`query_weighting.py:72`) — exact bounded projection to mean 1.0
instead of rescale-then-hope. VS fallback in `run_query` is
version-threaded via `query.places.readouts` (fake queries expose
only `.places`). `_already = {"STRUCTURE"}` retained with audit
comment: `structure_modulated` tolerance scaling is
geometry-driven, so counting STRUCTURE again in enrollment would
double-count. Cohort scoring is NaN-preserving
(`_cohort_colmax` `query_weighting.py:478`, `_cohort_matrix`
`query_weighting.py:495`): absent/`None` channels propagate per
candidate (no whole-row drop, no fabricated 0.0); `fill=0.0` only
for an all-NaN column in cohort mode (`pos/pos.max()` at
`query_weighting.py:590` now via the NaN-ignoring column max).

**B5 `matching/m70/verify3d.py`** — affine tilt candidates no
longer distort `r` with `max(sv2[0], 1.0)`
(`_affine_pose_candidates:190`): isotropic 0.9·I → 0.0°;
diag(0.9, 0.45) → 62.5°. Depth-order rejection is coherent:
reject only when `total ≥ DEPTH_ORDER_MIN_TOTAL (8)` **and**
`agree < agree_flip` (`verify3d.py:568,659`), reason
`depth_order_inverted`. Uninformative order (few edges, ties)
never rejects; the `()` empty-edges path is unchanged ((0,0)
agreement, accepted on residuals alone).

**B6 `matching/m70/camera_adapter.py`** — `from_colmap_txt`
(`:185`) rewritten as an explicit 2-line state machine: `#`
comments skipped, blanks before headers skipped, exactly one
points line consumed per header, dangling header at EOF raises
(`:260`), <10-token or non-numeric headers raise. (The old
`int(tok[0])` heuristic misread long numeric points lines as
headers and dropped images after a blank points line.)

**B7 `scripts/co3d_eval_adapter.py` (+ `pc_eval_build_i.py:321`
sibling, audited clean in Build N, now also information-form)** —
geoms wired **unconditionally** via `load_or_build_view`
(`co3d_eval_adapter.py:86`; was `ViewGraph(pm, None)` on every real
match); match kwargs mirror `pc_eval_build_h._match_v2_pair`
(per-channel votes, `c_out=0.0` iff an LLR profile is active);
pose band 0.05 → `--pose-band-width` default **0.2** (Build H/I
`POSE_WIDTH_EXTENT_FRAC` parity); `vsim`/`llr_profile` only via
`--vsim-json` / `--llr-profile-json` flags (never hardcoded cache
paths); `sigma_px`/`pose_huber_px` scale with `--size/128`;
depth-order edges computed under **each evaluated view's own
fitted pose** (`_fit_view_pose`, `:189`) — never solely under
`pose_root` (0007 sits 42.4° from the root, so root-frame ordering
legitimately inverts there); pins fused **information-form** over
the full 3×3 `cov_ref` (`bundle3d.fuse_chained_points:424`,
`cov_ref⁻¹` weighting with clean scalar-σz then mean fallbacks)
instead of the unweighted `np.mean`. `_lift_edge_obs` (`:132`)
now returns full `ChainedObservation`s (root-centroid translation
applied to `point_ref`, covariance intact).

## B. Herz-Jesu-P8 re-measurement (N-fix vs O, exact)

Commands in `o-results.json`; fresh caches (A2 changed readouts).
All runs `--scale-mode unit`, 8 views, pose-known 7 / fallback 0.

| config | pins | accepted | median residuals (px) |
|---|---|---|---|
| N-fix 384 (band 0.05, unwired) | 103 | 0/7 | 13.57–25.70 |
| O 384 band 0.05 (wired, ablation) | 97 | 0/7 | 11.33–29.08 |
| O 384 band 0.2 (wired, primary) | 73 | 0/7 | 13.28–22.17 |
| N-fix 128 (band 0.05, unwired) | 101 | 0/7 | 4.47–9.34 |
| O 128 band 0.2 (wired) | 81 | **2/7** | 1.48–5.24 |

Per-view medians and n_corr/depth/score rows are in
`o-results.json` (`comparison_median_residual_px`). Reading,
honestly: wiring changes match sets substantially (fewer pins and
correspondences at band 0.2; wider band trades pin count for
tighter worst-case medians — max 22.17 vs 29.08 — at similar
median-of-medians, 19.06 vs 17.81). At 384 nothing accepts under
any config; at 128 the wired run accepts 2/7 (0004: 1.48px,
0002: 2.50px vs the 3.0px gate) where N-fix accepted 0/7. Depth
order agrees fully in all O runs (per-view edges, e.g. (117,117) —
fewer edges because fewer pins).

**Perspective floor rerun** (same perfect-anchor protocol):
FIXED O medians 2.35–5.44px, all accepted — 0007: 5.44px,
depth (32, 34), accepted (near root order under its *own* fitted
pose, vs N-fix floor (10, 36) under root-frame edges). The BUGGY
replica's 0007 is now **rejected** (depth (5, 36) — coherent
inversion rule firing). Real-run medians remain 3–6× the floor at
384: the dominant residual term is still place-anchor
correspondence error on repetitive facade imagery — measured in
Build N-fix, unchanged in kind by Build O. Scores remain
uncalibrated raw pixel penalties (`llr_profile` not supplied;
`--llr-profile-json` now available).

## C. Live disagreements found during Build O (file:line)

1. **Pipeline pass-1 loop is unguarded** (`pipeline.py:447`):
   `match_pair` raising `NoCorrespondence` propagates out of
   `run_query` (the `except (NoCorrespondence, ValueError)` at
   `pipeline.py:222` covers a different helper). Pre-A3 this was
   unreachable via `region`; with hard region semantics a
   degenerate region would crash the query. Mitigated inside A3
   by the <4 degenerate fallback; the unguarded loop itself is
   pre-existing exposure, left for a separately-scoped fix.
2. **One region, two frames** (`pipeline.py:451,507`): the
   pipeline passes a single query-frame salience region for both
   maps. `_warp` (`correspondence.py:154`) returns centered
   coordinates, so in the wiring-smoke fixture the candidate side
   keeps 0/12 places in the query-frame disk. Production
   same-size views share a pixel frame approximately; the
   fallback covers the degenerate cases. The frame-sharing
   assumption itself is undocumented upstream.
3. **Planar-twin adoption** (`verify3d.py` pose fitter): on planar
   clouds the ±tilt twins tie on residuals, so depth edges
   *select* the twin — inverted edges are adopted, not rejected
   (observed: slope-cloud test initially accepted with (9,9)).
   The B5 rejection therefore fires only when residuals pin the
   pose (non-planar clouds) — by design; C9 pins both behaviors.
4. **Tanh saturation equalisation**: with tiny score noise the
   evidence gap saturates both positive channels to identical
   weights under the exact projection (observed 1.5613 = 1.5613).
   Ordering assertions must be non-strict between saturated
   channels; the floor/ordering guarantees that matter (bounds,
   mean-1, negative-gap channel lowest) all hold.

## D. Doc corrections (C8)

- `l-summary.md` correction (1) rewritten: two normalizations
  coexist — cohort `pos/pos.max()` (`query_weighting.py:590`,
  the Build J description was correct *for that path*) vs
  enrollment mean-1.0 (`pipeline._normalize_mean_one`, no
  max-norm). The earlier "there is no max-normalization" wording
  was wrong for the cohort path.
- `n-summary.md` addendum appended (history unchanged): (a) floor
  0007 was [10, 36] **accepted: true**; (b) both N-fix real runs
  called `match_pair` without geoms/vsim/llr_profile at band 0.05.

## E. Constraints held

- `orchestration/` absent (binder stays deleted);
  `READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346` (measured;
  `contracts.py` untouched — `READOUT_SCALES_V2` /
  `READOUT_TEMPERATURE_V2` edits were forbidden and not made).
- Build I pose-known hard gate (`pairs ⊆ allowed`) intact;
  `verify3d.py` tag-free; `grey_world` clip pinned,
  `border_illuminant` unclipped; v1 behaviour bit-identical except
  where A1 explicitly gates (SURFACE abstain removal applies to
  both versions — the zero-weight collapse was version-independent
  shared-code behaviour, called out here as the one deliberate
  cross-version change).
- No datasets/caches committed; historical JSONs untouched.

## Tests

`tests/test_build_o.py` (22 tests): SURFACE no-abstain v1+v2,
v2 floors pinned, windowed luminance coherence, chromatic
opponent signal, masked-precompute wiring (spy) + masked-zero at
clipped pixels, mutual-feat cap, region disk + degenerate
fallback, tanh bounds/ordering/floor/mean-1 + legacy clip, cohort
None→NaN, verify3d tilt (0° / ~62°) + gross inversion + correct/
empty controls, COLMAP parser (comments/blanks/non-monotonic +
malformed raises), information-form fusion + fallbacks, adapter
geoms wiring + per-view pose fit (42° recovery).

Full suite: **623 passed, 1 skipped, 1 deselected (pre-existing
Build G binder test), 4 xfailed** in 431s — the 601-test N-fix
baseline plus 22 Build O tests.
