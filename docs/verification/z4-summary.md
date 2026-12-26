# Build Z4 — autonomous visual-debugging loop (X-Ray root-cause fixes)

Base: `d3fbf6e` (Build Z3 + X-Ray) on `arena/ef3fc38b-percept6`.
All production changes are **opt-in flags, default OFF**; legacy behaviour is
bit-identical (verified below). Renders: `docs/verification/xray_z4/`
(the committed `docs/verification/xray/` is untouched). Inspector gains only
honest metrics + `--enable-z4`; it never hides anything.

## Verdict (honest)

With `--enable-z4`, Pure Memory **no longer shows a uniform lattice**: places
concentrate on the moving cat (head/body region) in the inspected keyframes
(cat1 t=15/26, cat5 t=51/63/239), the belief bbox is tight on the cat
(median area 0.036/0.013 of frame vs 0.178/0.203 baseline, windowed), common-fate
components are real connected regions (median size 4–7 vs 1), and ordinal arrows
are short/local (median length 0.056/0.064 vs 0.124/0.137; max 0.061/0.107 vs
0.234/0.326).

Qualifications, stated plainly:

- Coverage follows the **moving sub-region** (belief points are fast tracks),
  so the still body/tail often has no places. It reads as "attention on the
  moving cat", not a whole-cat silhouette.
- During camera pans the belief itself intermittently captures frame-edge
  blanket tracks (this happens in the ungated lane too — probed directly).
  The gating trust rules (below) reject disjoint jumps and relax the aperture
  back to legacy while the belief is dead, so the failure mode degrades to the
  old lattice for those frames instead of a wrong zoom. Median metrics still
  improve strongly; maxima retain sprawl episodes (cat5 full-run bbox max 0.78).
- `figure_weight` still abstains on real rooms (fw = 1.0 everywhere), so
  concentration comes from motion attention, not the figure map.
- `place_fg_frac` and `place_in_bbox_frac` *decrease* under Z4 — both are
  artefacts of their definitions (see metric notes), contradicted by the
  visuals and by `anchor_spread_frac` (0.44→0.27 cat1, 0.39→0.24 cat5).
- One dorsal hull artefact remains at cat1 t=26 (component hull stretched to
  4 stray corner tracks); places themselves are on-cat.

## Root causes → fixes

1. **Uniform lattice dilution.** Tracked rebuilds passed `region=None`, so
   `build_place_map` computed its object frame over the full graph cloud and
   selected 150 sites over the whole frame.
   → `enable_motion_gated_places`: reuse the existing fovea machinery —
   `region=(cx,cy,extent)` from the robust belief cluster (median/p90, the
   same statistics as `object_frame`) threaded through `build_tracked_map`
   into `build_place_map`, restricting anchors *and* frame statistics at build
   time. Belief bbox (+pad) via the existing `top_down_attention_mask`
   restricts STRUCTURE annulus voting. `PLACE_MIN` is never lowered; gated
   abstentions retry the legacy rebuild (the builder's documented fallback).
2. **Over-spread TopDownBelief bbox.** `_update_top_down_belief` took min/max
   over all `w≥0.5` tracks incl. strays.
   → `enable_robust_belief_bbox`: dominant connected fg cluster
   (`_robust_fg_keep`, link radius `max(6px, 0.75·support)` — stray singletons
   drop out) + 5–95 percentile bbox.
3. **Fragmented common-fate.** Dorsal grouping tolerance (0.4–0.75 px) is below
   LK velocity noise → 2–3-place fragments.
   → `enable_cf_smoothing`: spatial median smoothing of residual velocities
   over nearest observable neighbours in `dorsal.analyze` and in
   `common_fate_fg_weights` (before the speed ramp).
4. **Long-range ordinal arrows.** `occlusion_order_cue` edges were unbounded.
   → `enable_local_ordinal`: `max_edge_px = 2·support_radius` locality gate.
5. **`_ref2d` thrash** (189 refreshes/336f cat1 in X-Ray baseline): the
   fixed reference set's overlap collapses under fg-label churn.
   → `enable_ref2d_population`: maintained reference population — admit new fg
   tracks at first sight, retire tracks unseen >30 hook frames, re-anchor
   tracks older than 90 frames. Full-run refreshes: **5** (cat1), **4** (cat5).

Gate trust rules (learned the hard way, see iteration log): centre moves
require ≥8 kept points; a candidate disk disjoint from the recent region is
rejected (edge-capture protection); while the belief is inactive the last
region coasts but *relaxes* toward the full frame (~×1.15/frame); aperture
floored at 0.55× the largest legacy extent (belief points cover only the
moving part, so a pure-evidence disk degenerates to a few-px blob).

## Iteration log (windows t≤64, stride 2, width 128)

- **baseline** (pre-Z4 production, final inspector): lattice; bbox med/max
  cat1 0.178/0.927, cat5 0.203/0.860; cf median size 1.0 both.
- **iterA** (smoothing + robust bbox + local ordinal + ref2d population):
  bbox max cat1 0.927→0.617, cat5 0.860→0.346; cf size 4.0/5.75. Visuals still
  lattice — places untouched by these fixes (expected).
- **iterB** (first motion gating: fat dilated mask + candidate gate): engages
  but mask covers 62% of frame → still lattice; extent oscillates, abstentions
  cascade into belief death.
- **region v2** (fovea `region=` + bbox mask, extent floor): no cascades
  (legacy-retry fallback), but extent converges to a head-scale blob
  (support ~1–3 px) — degenerate descriptors.
- **iterC** (aperture floor 0.35× + sticky coast): cat1 t=26 concentrated ✓,
  but t=49 locks onto a 4-track blanket-corner cluster; probes show the
  *ungated* belief captures the same corner (t=45–50) — belief error, not
  feedback. Centre-freeze alone trades it for a top-edge lock during an
  8-frame belief death.
- **iterD** (aperture 0.55× + disjoint-jump rejection + coast relaxation +
  ≥8-point centre rule): no wrong zooms in probe t=36–53; keyframes
  concentrated (above). Frozen.

## Metrics (windowed t≤64; baseline = final code, flags OFF)

| metric | cat1 base → Z4 | cat5 base → Z4 |
|---|---|---|
| anchor_spread_frac_med | 0.437 → **0.271** | 0.390 → **0.239** |
| belief_bbox_area_frac med (active) | 0.178 → **0.036** | 0.203 → **0.013** |
| belief_bbox_area_frac max (active) | 0.927 → **0.486** | 0.860 → **0.212** |
| cf_component_median_size | 1.0 → **4.0** | 1.0 → **7.0** |
| cf_component_max_span_frac med | 0.099 → 0.137* | 0.084 → 0.255* |
| cf_small_components med | 1.0 → **0.0** | 0.0 → 0.0 |
| ordinal_median_len_frac | 0.124 → **0.056** | 0.137 → **0.064** |
| ordinal_median_len_frac max | 0.234 → **0.061** | 0.326 → **0.107** |
| place_fg_frac_med | 0.100 → 0.073† | 0.047 → 0.027† |
| place_in_bbox_frac_med | 0.097 → 0.063† | 0.133 → 0.033† |
| fw_mean_in/out med | 1.0 / 1.0 → 1.0 / 1.0 | 1.0 / 1.0 → 1.0 / 1.0 |
| ref2d_refreshes (window) | 14 → **2** | 19 → **3** |

\* Baseline "components" are 1–2-place fragments, so their span is trivially
small; read span jointly with median size (real connected regions now span
cat-sized extents, as they should).
† `place_fg_frac` = share of places carrying cf weight ≥0.5 (fast-track
prevalence, diluted to 0.0 on cf-unobservable frames — full-run median 0.0);
 concentrated places on a slow-moving head score low. `place_in_bbox_frac`
uses the percentile-trimmed bbox of a handful of points (often <1% of frame),
so a correctly-sized attention disk scores low. Both reported honestly;
concentration is evidenced by `anchor_spread_frac`, bbox tightness, and the
PNGs.

Full runs (`xray_z4/`): cat1 336f / cat5 327f, **0 crashes** both.
cat1: bbox med 0.033/max 0.486, cf size 4.0, ordinal med/max 0.106/0.222,
anchor_spread 0.384, ref2d refreshes 5 (X-Ray baseline: 189), split frames 5,
ego distribution identical to baseline (PLANAR_2D 282). cat5: bbox med
0.027/max 0.778, cf size 5.75, ordinal 0.066/0.120, anchor_spread 0.230,
refreshes 4. Windows are the cleaner before/after (late-video frames include
long belief-dead stretches that relax to legacy by design).

## Verified side-questions

- **ImageGraph 0 edges at enrollment** — unchanged by Z4. Enrollment subgraphs
  carry induced ConceptGraph pattern edges (`graph/observation.py
  observed_subgraph`); at cold start there are none between freshly detected
  patterns. Relational geometry downstream comes from `ChannelGeometry` built
  from the PlaceMap, not from these edges. Honest cold-start state, not a bug.
- **Zero-Gabor tracked rebuilds** — unchanged by design: tracked frames reuse
  the previous graph with moved anchors and an empty `DenseField`; readouts
  are re-pooled from the current image. All four readout channels remain
  populated in the renders; the concentration fix works within this rebuild
  (anchors are the candidate population the region filters).

## Regression

`pytest tests/test_new_cues.py tests/test_closed_loop_z3.py
tests/test_build_y.py tests/test_build_x.py tests/test_p6ext.py
tests/test_m70_placemap.py tests/test_m70_hygiene.py
tests/test_m70_contracts.py -q` → **73 passed** (141.5 s), 0 failures.
Legacy bit-identical: baseline window re-run with final code reproduced the
pre-Z4 aggregates exactly (see `z4-results.json`).

## Invariants

`orchestration/binder.py` absent; `READOUT_TEMPERATURE_V2["STRUCTURE"] ==
0.0241346`; `matching/m70/verify3d.py`, `p6ext/projectors.py:77`,
`p6ext/views.py:50` untouched; zero `cv2` imports in `p6ext/` +
`matching/m70/`; `PLACE_MIN` unchanged; `docs/verification/xray/` untouched;
no hardcoded cat coordinates anywhere (all regions derive from live belief
state); strict 2D contract on cats preserved (`depths=None` etc.).
