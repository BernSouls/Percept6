# 06_motion_ego_rigidity — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.
> **This folder received the mandatory line-by-line deep audit** (dorsal `analyze`/`_rigidity_split`/`_velocity_halves`/`_spatial_clusters`/`common_fate_fg_weights`/`occlusion_order_cue`, `fg_split.py`, `rigidity.py`, `ego.py`, `deform.py`).

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/motion_ego_rigidity/dorsal.py` | 1430 | `analyze(pm, field)` :885, `common_fate_fg_weights` :1333, `occlusion_order_cue` :1245, `motion_parallax_order` :1083, `looming_scale_cue` :1200, `_rigidity_split` :749 |
| `mechanisms/motion_ego_rigidity/ego.py` | 299 | `estimate_ego` :11 (L0 background motion), `classify_ego_regime` :153, `EgoRegime` :56 |
| `mechanisms/motion_ego_rigidity/deform.py` | 397 | `fit_similarity_2d` :82 (THE similarity fitter, used everywhere), `DeformGraph` :108 |
| `mechanisms/motion_ego_rigidity/fg_split.py` | 183 | `split_bg_fg` :100 — **canonical** bg/fg track splitter |
| `mechanisms/motion_ego_rigidity/rigidity.py` | 337 | `rigidity_2d_test` :248, `rigidity_test` :61, `seam_test` :102, `reference_cov` :11 |
| `mechanisms/motion_ego_rigidity/accumulate.py` | 57 | `Evidence` :4 (epoch evidence accumulation) |
| `mechanisms/motion_ego_rigidity/keyframe.py` | 269 | `KeyframeController` :175, `Lifecycle` :22, `TopDownBelief` :146 |
| `mechanisms/motion_ego_rigidity/projectors.py` | 112 | `Pinhole` :6, `Ortho` :23, `fit_pose` :57 (x-ref from 10_geometry_3d) |
| `mechanisms/motion_ego_rigidity/stage0b.py` | 54 | `two_predictions` :5, `projection_test` :15 |
| `mechanisms/motion_ego_rigidity/views.py` | 107 | `ViewBins` :12, `PatchMap` :60, `NoveltyLedger` :82 |
| `mechanisms/motion_ego_rigidity/tracking_view.py` (Step 2) | 428 | `tracked_view_input` :59-428 + `_restrict_mechanisms.fixed_features_nodes` :21 — B1 capped borrowing/ego/stale-sidecar propagation, B2 colour-continuity proposals (`mechanisms.fixed_features.b2_proposers`) |
| `mechanisms/motion_ego_rigidity/ego_cohort.py` (Step 2) | 83 | `_ego_similarity_2d` :13-27 (≥3 finite pairs else None), `_epoch_order` :30, `_founding_cohort` :41-83 |
| (runner re-exports `_ego_similarity_2d`/`_founding_cohort`/`tracked_view_input` — import paths unchanged) | | |

## Purpose & 3-State Semantics

**Motion, ego, rigidity, and the part-split machinery.** Every function here is a *proposal* machine: it may label, weight, or split — under the STOP override it may never silently veto another folder's evidence.

- **YES**: measured motion / foreground weight / rigid / non-rigid verdict.
- **NO**: measured absence — e.g. `split_bg_fg` H0 wins (camera still, zero-motion witnesses).
- **CAN'T-TELL (explicit, three flavours)**:
  1. `fg_split.split_bg_fg` returns **EMPTY bg mask** + mode `abstain_ambiguous`/`abstain_unobservable` when neither hypothesis explains a majority (fg_split.py:100-183) — callers MUST set `fg=[]`, **never** `fg=~bg` on abstain.
  2. `ego.estimate_ego` returns `("unobservable", None)` when <12 witnesses / spread<4 cells / no RANSAC consensus (ego.py:11-46; docstring: "Never fits a transform to noise").
  3. `common_fate_fg_weights` abstains with reason `insufficient_tracked_places` (<4 tracked) / `static_object_hold` / `no_independent_motion` (dorsal.py:1333+), carrying held weights forward.
- ⚠ **Abstain collapses**: `rigidity_2d_test` collapses "unknown" into `Rigidity2DResult(..., False, ...)` with reason (rigidity.py:248 `no()` helper) — `is_rigid=False` reads as *non-rigid* to a careless consumer. `CueResult` abstains carry confidence 0.0 — same shape as measured-zero confidence. `_ego_similarity_2d` returns None on ANY exception (ego_cohort.py:13) — a fit failure and "no ego" are indistinguishable.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| tracked places + per-place flow samples | 07 placemap + tracks (runner) | `Flow` observable flag + (vx,vy) px/frame | image px; time in frames | `observable=False` / reason strings |
| prev/cur track xy + ages | tracker (runner) | (N,2) floats + ages | image px | non-finite rows excluded |
| bg mask / border_textured | `fg_split` itself / runner | bool (N,) | image px | empty mask = abstain (⚠) |
| reference snapshot (xy_ref, epochs) | `_founding_cohort` (ego_cohort.py:41) | (N,2) + epoch labels | image px | other-epoch tracks excluded from fit AND labels |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `Scene` (components, geometry edges, MotionField) | 08 salience (CommonFateSocket), 12 runner | dataclasses | components formed on median-smoothed residuals; **split measures RAW residuals** (dorsal.py analyze :885+) |
| `CueResult` (common_fate weights) | 08/09 weights, 12 `_cf_weights` persist-by-tid | place→weight [0,1] | held weights decay ×0.9/frame (dorsal:1333) |
| `OrdinalEdge` depth-order edges | 10 geometry_3d, 12 | (near, far, cue, conf) | see occlusion seams below |
| split verdicts (`rigidity_2d_test` + `seam_test` → `_stage2_split` runner:5761) | 12 part lifecycle | part_id + reason | Persist(n=3) confirmation required (runner:5464) |

## Formulas, Thresholds & Constants

- `analyze` defaults: `tolerance=.4` px/frame, `TOP_K=8` (dorsal.py:9); link radius = `pm.extent×0.45`; quotas common_fate 2 / opposition 2 / looming 1 / depth 1 / spatial 2.
- Common-fate link: dist≤radius AND shear≤tolerance AND both moving (speed>tolerance) → weight `conf/(1+shear/tol)`.
- Residuals median-smoothed over **6 nearest observable neighbours** (self included) for component formation; split uses raw.
- `_rigidity_split` (dorsal.py:749-882): recursive 1-D 2-means on principal residual-velocity axis; accept only if both halves ≥2 places AND each half's max deviation strictly shrinks vs parent; floor = caller rigidity floor (default = tolerance). Spatial backstop: MST-gap clusters cut at `_COHERENCE_GAP_FACTOR=2.5` × median edge (:746). `_velocity_halves` needs ≥4 idx; `_spatial_clusters` ≥6.
- `common_fate_fg_weights`: weight = clip(speed/min_fg_speed − 0.5, 0, 1) with `min_fg_speed_px=0.75`, `tolerance_px=0.75`; ≥2 places above min speed required; held weights ×0.9 decay.
- `fg_split`: H0 disp ≤0.35px (border info) else ≤1.0px legacy; RANSAC inlier resid ≤2.0px; majority = >n/2 explaining AND >1.5× loser; needs ≥12 tracks + ≥4 spread cells (3×3 grid); border_textured=False refuses H1 outright (turntable guard).
- `estimate_ego`: min_n=12, min_frac=0.3, noise=0.35, inlier ≤3×noise; scale guard 0.5<s<2.
- `rigidity_2d_test`: sigma_px=2.0, alpha=0.01, min_motion_px=2.0; epoch restriction to largest common cohort (ties → smallest epoch label, numeric ordering [Phase A3b]).

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| LATERAL (in) | 07 placemap | places/flows | READ-ONLY | place_id | n/a | none |
| LATERAL (in) | 02 BOUNDARY geom | `boundary_geom.edges` (amodal_link, border_ownership flags) | READ-ONLY in `occlusion_order_cue` | edge kind | n/a | **see seam table below** |
| TOP-DOWN | 02/07 (B2 proposals, tracking_view.py:59-428) | colour-continuity proposals into tracked_view_input | PROPOSE | proposal origin | yes | bounded |
| TOP-DOWN | 09 memory | `enable_top_down_feedback` grouping seeds → prev_fg_weights 0.9 (runner:2438-2452) | WRITE-BACK (into common-fate seed weights) | ablatable via `ablate_top_down` | yes (next frame) | **flagged: belief can seed the very weights that sustain it — gated by `enable_top_down_feedback` + ablation** |
| BOTTOM-UP | 09/12 | believed fg tids → ego suppression (`suppress_from_ego`) | WRITE-BACK (excludes believed-fg from ego witnesses) | TopDownBelief tuple | yes | **flagged: self-confirming risk documented at runner:2046 "motion proposes, memory vetoes"** |
| BOTTOM-UP | 12 | split verdicts | WRITE | Persist log | yes | confirmation-gated |

## Known Bugs, Legacy & Compromises

- **Strict single-frame-velocity common-fate binding (deep-audit finding 1)**: binding uses ONLY the current inter-frame residual velocity (median-smoothed over 6 neighbours). There is no temporal accumulation inside `analyze` — a place whose track is young/noisy this frame gets neighbour-median velocity. Temporal persistence exists only OUTSIDE (held weights ×0.9, TopDownBelief). Consequence: common-fate components are per-frame; nothing in dorsal enforces cross-frame identity of a component.
- **Co-moving distinct-object merges (finding 2)**: two physically distinct objects with identical residual velocity within `link_radius` (extent×0.45 — large!) and shear≤tol **merge into one component by construction**. The only separators are (a) the rigidity split (velocity deviation > floor — identical velocities never split) and (b) the spatial MST backstop (gap >2.5×median). Co-moving adjacent objects are indistinguishable here — that is a *known accepted* limitation, not a bug to "fix" inside dorsal.
- **Articulated-object split/drop (finding 3)**: `_velocity_halves` recursively splits gradual velocity gradients (hinge drift) — chains of hinge motion ARE caught (Z6 recursion; previously Build-I one-shot chained head-motion to frame-edge clutter, cat1 t26 hull cone). But the acceptance rule (both halves ≥2 places, max-dev strictly shrinks) **drops singletons/small fragments**: a limb segment with 1 place can never form its own component → dropped from foreground reasoning. Hinge linking across time does NOT exist: split parts are independent components; re-linking relies on the runner's part lifecycle (Persist) and `seam_test`, not on dorsal. Temporally, a part that splits at t and merges at t+1 restarts its Persist count.
- **Legacy splitter** (`ego.split_tracks_bg_fg`, ego.py:276): test-only heredity, "different contract, no hypothesis compare, no border guard — do not wire new code to it" (fg_split.py docstring). `ego.filter_tracks_by_mask` :252 is a mask filter, not a splitter.
- **F15 epoch mixing** (fixed): single affine fit across mixed anchor epochs was meaningless; now restricted to largest common-epoch cohort. Legacy callers passing None keep single-snapshot semantics.
- **Turntable guard**: featureless border refuses H1 promotion — correct for turntables, but a genuinely moving camera over a dark-surround scene will abstain/`static_strict_featureless`. Expected, not a bug.
- `drift_valid` decoupling (runner:2418): under TRANSLATION_PARALLAX common_fate runs on the 2D fallback while drift residual stays abstained — parallax reads as residual motion = foreground signal. Deliberate.

## Cross-Cue Seams (deep-audit finding 4 — where other folders do / don't propose splits & bridges)

| Cue (owner) | Seam into 06 | Effect | Mode |
|---|---|---|---|
| BOUNDARY t_junction/termination flags (02/07) | `occlusion_order_cue` junction() max(t_junction, termination) ≥ `t_thresh=0.20` gating amodal_link edges (dorsal:1245) | places crossing a completed contour near a junction claim occluder side (u∈(0.15,0.85), off ≤0.2√L²) | PROPOSE (OrdinalEdge only) |
| BOUNDARY border_ownership (02/07) | `occlusion_order_cue` border_ownership branch — **only if `bo_sign is not None`**; default None = ownership edges OFF (dorsal:1245+, reason `border_own_convention_unspecified`) | near/far from signed ownership ≥`bo_thresh=0.25` | OFF by default — **no live seam** unless caller sets sign convention |
| COLOUR similarity (runner B2 slice) | `tracked_view_input` colour-continuity proposals (tracking_view.py:59-428) | proposes tracked anchor updates for sidecar nodes lacking tracks | PROPOSE |
| SURFACE/enclosure (04/05) | **NO seam into dorsal split/bridge logic.** Enclosure enters figure (05) and BOUNDARY[24-31] counts; it does not split or bridge motion components | — | **DON'T** |
| Memory belief (09) | grouping seeds (0.9) into prev_fg_weights; veto of motion proposals at runner:2046 | seeds/sustains weights; vetoes egregious mismatches | WRITE-BACK / VETO (flagged rows above) |
| Motion opposition + track age (06 internal) | accretion arm of `occlusion_order_cue`: young age≤2 (`young_age=2`) vs old across a motion-opposition edge → newly-revealed = far side | OrdinalEdge | PROPOSE |
| Looming (06 internal) | `looming_pair` bins in analyze (rate>0.001, rate·dist>tol) | TTC extra on GeometryEdge | PROPOSE |

**Verdict**: BOUNDARY *proposes* depth order (junction arm live; ownership arm dark by default). COLOUR proposes track propagation. **SURFACE/enclosure never reach the splitter** — splits are velocity-only. MEMORY is the only folder with a live VETO/write-back seam, and it is gated + ablatable.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_phaseB_tracked_view.py tests/test_z7e_runner_persistence.py -q
```

Check:
1. Caller honours `mode.startswith("abstain")` → fg=[] (not ~bg)?
2. Rigid verdict read via `.reason`, not just boolean?
3. Common-fate merge of co-moving objects expected?
4. Singleton limb fragments dropped by ≥2-place rule?
5. `bo_sign` convention specified before trusting occlusion edges?
6. Top-down feedback enabled? Ablation tested?
7. Epoch cohort restriction active for multi-epoch references?
8. `split_tracks_bg_fg` (legacy) imported anywhere new?
