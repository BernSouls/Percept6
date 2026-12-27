# Build Z8a (Phase 1 only) — Unwired Independent Specialists

Base `40a0fb8` (Z7h). Scope: pre-step + L1, L2a, L3, L12, L14 only.
No Phase 2A/2B/3/4 links (`L2b`, `L4–L11`, `L13`, `L15`) implemented.
Datasets unchanged: cat1/cat3/cat5/white (cat3 + white strictly
report-only, never tuned on).

## Pre-step — `_sp_assemble` Dirichlet double-count (`p6ext/figure.py`)

Bug confirmed: off-diagonal `-wgt` was added into border columns
*and* folded into rhs, so border-adjacent interior pixels reached
`v=1.291`. Fix exactly as specified: diag accumulation and
`diag[border]=1.0` intact, off-diagonals restricted to
interior–interior (`m = ~bf[a] & ~bf[b]`, `m2 = ~bf[b] & ~bf[a]`),
rhs folds kept (`sel = ~bf[a] & bf[b]`, `sel2 = ~bf[b] & bf[a]`).

Measured (7×7, κ-free unit conductivity, λ=36/49): `min 0.0089`,
`max == 1.000`, centre `0.1312`. **Honest discrepancy:** the spec's
"centre ~0.262" was a halving estimate of the buggy value (buggy
centre measured 0.5248); the exact Dirichlet-elimination solve is
0.1312 (factor 4 = two link directions × double-count). The
acceptance properties (0≤v≤1, max==1.0) hold exactly.

**Second honest discrepancy:** `enc` does *not* match the Z7h probe
table "within float tolerance" — the buggy operator suppressed the
ring's outer shadow and the pocket above a bar. Fixed-operator
probe (see `synthetic_enclosure_strip.png` + `stats.json`):
empty max 0.0; behind-bar wakes exactly 0.0 (p95 and max, both
bars — *better* than Z7h); whole-frame bar_h p95 0.302 (the pocket
above the bar reads model-true partial enclosure); ring interiors
0.686/0.822/0.857 (spreads ≤0.061), near-outside shadow means
0.057/0.097/0.149 and far-field means 0.012/0.032/0.065 for
r6/r15/r28; off-centre out-mean 0.043, far-field (ro≥40) p95 0.0;
open-C 0.480 vs closed 0.822; soft contrasts +0.628/+0.444; gap3
0.812; border-touch 0.810; clutter mean 0.043/p95 0.110/max 0.232.
Tests recalibrated test-only to these measured values (documented
in situ). No thresholds tuned on cat3/white.

## L1 — static `bg_eff` tracks + guarded lateral-pan unlock

- **Runner** (`_update_ordinal_cues`): bg rows have no `tracked_ids`;
  `(prev_xy, cur_xy, bg_eff)` is stashed per frame and mapped to the
  nearest *unclaimed* place at `prev_xy[bi]` within `_max_px`
  (claimed = linked fg places), one place per row. Bg witnesses feed
  only the parallax static set with `fg_weight == 0.0` (fg places:
  common-fate weight, else 1.0). Bg tracks never enter
  `_positions2d`, `Tracks`, `rigidity_2d_test` or fg seeds (unit
  test asserts `_positions2d` bit-unchanged and parallax edges
  exclusively among bg places).
- **Ego** (`classify_ego_regime`): similarity success short-circuits
  STATIC/PLANAR_2D only when `frac ≥ 0.9` **and** median residual
  `< 2·noise_px`; otherwise H/F runs and upgrades to
  `TRANSLATION_PARALLAX` only on the existing structured-parallax
  proof (`h_in<0.9`, `F`, `f_in≥0.7`, `off≥max(8, 15%)`). If F fails
  (tilted planar wall) the STATIC/PLANAR_2D fallback `EgoObs` is
  preserved — no abstention where Z7h abstained
  (`planar_or_rotation_degenerate`/`no_structured_parallax` only
  when no fallback exists).
- **Dorsal** (`motion_parallax_order`): bare `TRANSLATION_PARALLAX`
  (`gyro_omega=None`, no verified witness) still abstains
  `yaw_translation_ambiguity` on parallel flow. The parallel-flow
  projection unlocks only for a verified `EgoObs`
  (`parallax_observable=True`) with `‖R−I‖_F < 0.02`, or an explicit
  gyro flag.

Synthetic positives (unit + strip): two-plane pan (Z=2 flow 12px vs
Z=6 flow 4px) → `TRANSLATION_PARALLAX`, observable, 118–120 edges,
sign accuracy 100% (≥90% required); sweep 12/12 observable (≥35%
required). Pure yaw → ego `PLANAR_2D`, dorsal abstains, 0 edges;
bare label on parallel flow → `yaw_translation_ambiguity`. Tilted
plane (persp 3e-05) → `PLANAR_2D` drift-valid preserved.
**Live (honest):** motion_parallax emitted **0 edges on all 526
live frames** — the F-vs-H proof never clears on these handheld
clips. `ego.py` was not loosened. The unlock is proven synthetically
only; live parallax remains correctly abstaining.

## L2a — multi-cue resolved DAG → `_fuse_gain` only

`rasterize_depth_order` is now fed from `(_ordinal_pairs,
last_ordinal_conf)` (margin = fused confidence), not from the
`motion_parallax` cue alone. Each cue keeps its own
observability/abstention; `dord` enters only `_fuse_gain`
(existing `growth > 0.05` gate, `near != figure` preserved) —
never the binary mask, never `par_hard`. Per-cue edge counts are
recorded in `frame_log["cue_edges"]`, `region.seed_info["cue_edges"]`
and the stats census below. All cues abstaining → `dord=None`.

Live effect: resolved-DAG depth order reached the figure gain on
cat3 (11 figs), cat5 (16), white (8), cat1 (0 — its 16 occlusion
edges never survived fusion confidence ≥0.25). Unit tests prove:
occlusion-only DAG (parallax abstaining) rasterizes with monotonic
sign along the order; `_fuse_gain` identical where `growth ≤ 0.05`;
`build_figure` mask **bit-identical** with/without `dord`.

## L3 — `valid_lum` decoupled from `valid_col` (`placemap.py`)

`valid = (g > V2_SHADOW_MIN) & (g <= 1.0)` unconditionally (was
gated on `bright_uniform_border`); `valid_col`/`valid_col_grad`
stay strict per-channel clip gates. Clipped white paw
(RGB 255,255,255 on mid-grey clutter, `bright_uniform_border=False`):
centre `valid=True`, `valid_col=False`, `COLOUR[7]==1.0`; rim
places `BOUNDARY[16]` max **0.136** (>0.05), STRUCTURE norm max
**0.329** — silhouette survives in luminance channels while COLOUR
stays honestly blind (`synthetic_l3_strip.png`). No existing v2
test mandated `valid==False` at `g==1.0` (build_o/f2/f-channel
suites pass unchanged). White validation reported, never tuned on.

## L12 — verify visibility → `condition_confidence`

Order witnessed locally: controller runs anchor (verify) **before**
accumulate (`_score`) per frame (`keyframe.py:236/244`), so a
same-frame cache is sound. `_verify_staged` clears
`_last_verify_result` on entry and caches the **post-twin** result
as `(view.places.object_id, r)` only when `len(corr) ≥ 4`,
`r.n_visible > 0` and `r.median_residual_px ≤ accept gate`
(identity staged in `_build_inputs` alongside `_staged_scale`).
Cleared before every `_anchor_port` verify, on `_reinit`, and on
`_pm` change. `_score` computes the base confidence once and
recomputes with `visibility_fraction` **only** for the verified
`object_id` — impostors keep the full base confidence (STRUCTURE
is scaled nowhere else; zero double attenuation, QW already owns
the single multiplication at `query_weighting.py:608–615`).

Tests: enrolled cloud with half its correspondences (the occluded
signature; measured `n_visible=20, matched=10`, frac 0.5) → cached,
STRUCTURE conf ×0.5 for the verified object only, COLOUR untouched;
scrambled impostor pose (median 30px) → cache `None`; stale cache
cleared on failed verify and on `_reinit`. (Note: a synthetic 90°
rotation did not cull `n_visible` in `verify_cloud` for this cloud
shape, so the ~50% witness is driven by the matched fraction —
recorded honestly.)

## L14 — `looming_scale_cue` → `_z4_motion_gate` aperture cap

Computed in `_update_ordinal_cues` (now also run under
`enable_motion_gated_places` alone) over **foreground places only**:
from `cf_scene` (ego already subtracted inside
`common_fate_fg_weights`) with `ego_regime=None`; from the raw
fg-only field with `ego_obs` (PLANAR_2D scale subtracted once
inside the cue). Identical extent definition both frames
(`pm.extent`; previous stored in `_prev_looming_extent`, witness in
`_last_looming`, both reset on `_reinit`). The gate reads the t−1
witness (causal order: gate runs before the ordinal scope):
observable rate `r` → cap `1.20·exp(clip(r,0,0.5))`; computed-but-
abstaining → `1.20`; never computed → legacy `1.35`. Never written
to `_staged_scale` (sentinel-tested).

Tests: constant-depth pan caps at exactly 1.20×; genuine 1.4×
approach (r=0.4) earns cap 1.79× and tracks; fg-only looming stays
observable (rate >0.15) with 30 translating bg places vs 10 fg
places (no bg drowning); ego subtracted exactly once at dorsal
level (rate 0.30 raw vs 0.20 with s=1.10 PLANAR ego).

## Live traces (same 4 videos / flags / windows as Z7h)

0 crashes on all four (526 frames total).

| video | freeze | info | figs | occlusion edges | texture | parallax | dord figs | clip pops |
|---|---|---|---|---|---|---|---|---|
| cat1 | t43 | 2.403 | 59 | 16 | 2 | 0 | 0 | 15/47 |
| cat3 | t20 | 1.823 | 101 | 176 | 15 | 0 | 11 | 0/11 |
| cat5 | t63 | 2.295 | 245 | 1097 | 18 | 0 | 16 | 13/13 |
| white | t10 | 2.079 | 121 | 303 | 3 | 0 | 8 | 111/121 |

Freeze frames and freeze-log info are identical to Z7h on all four
(z7h: 43/20/63/10 at 2.403/1.823/2.295/2.079). Clip pop counts
identical to Z7h (15/13/0/111). All 15 sheets inspected, plus all
three strips and sampled clip frames:

| sheet | frac/cap | encΔ (μin−μout) | Z7h frac |
|---|---|---|---|
| cat1 t53 | .378/.460 | −0.145 | .368 |
| cat1 t54 | .324/.427 | −0.116 | .343 |
| cat5 t236 | .534/.533 | +0.230 | .511 |
| cat5 t239 | .577/.567 | +0.206 | .586 |
| cat3 t100 | abstain (fg_empty) | n/a | abstain |
| white t60 | .231/.567 | +0.633 | .230 |
| white t115 | .073/.160 | +0.387 | .134 |

Panel-4 remains smooth/amorphous (no box shadows) under the fixed
operator; the blanket-mask residue on cat1/cat5 persists (unchanged
in kind, similar magnitude); white t115 mask is smaller (.073 vs
.134, partial body) — the known multi-albedo limit, reported not
tuned. White t115 is the one sheet showing `parallax=observable`
(the resolved DAG, gain-only).

## Test accounting

- New: `tests/test_z8a_phase1.py` — 16 passed (pre-step bounds +
  measured centre, L1 pos/neg/tilt/sweep/runner-bg, L2a DAG +
  fuse-gate + mask identity, L3 paw, L12 cache/score/reinit,
  L14 caps/subtraction/fg-only).
- Fast suites: z8a + z7h + z7g + z7f + z7e + z7d + z7c + z7b +
  z7a + z5 + z6 + z4_flags + new_cues + m38_b_fixes = 112 passed;
  build_o + f2 + f-channel + m70_placemap = 54; build_j + build_l
  = 34; z7a/c/d + f3 + m70 contracts/continuity/correspondence =
  94; m70 audit/calibration/frontend/hygiene/pack1/pack1_upgrades/
  retrieval/v23/e2e/stress = 117. `pytest --collect-only` clean:
  909 collected (893 + 16 new).
- The two pre-existing enclosure probe tests were recalibrated
  test-only to measured fixed-operator values (see Pre-step).
- **Skipped slow suites (explicit):** `test_build_r.py` and the
  multi-minute closed-loop/end-to-end files not in the lists above
  (per Phase-1 fast-verification scope). Nothing else skipped.

## Guardrails

`projectors.py:77`, `views.py:50`, `contracts.py:182` verbatim;
`perception/interior_field.py`, `parameters/_text.py` and the
150-place coverage sample untouched (git-clean). All Z7g/Z7h fixes
intact (screened-Poisson constants, single diffuse pass, zeroed
abstain prob/ownership, `_COL_DENOM_FLOOR`, probe floors, `is_cold`,
bilateral 9×9, weighted richness, prototype ≥2, ≥3 cold
corroboration). Pre-existing CRLF churn excluded from the commit.

## Residues (explicitly not tuned)

1. Live motion parallax still 0/526 — F-vs-H proof doesn't clear on
   these clips; ego not loosened. Synthetic unlock proven.
2. Fixed-operator enclosure shows model-true outer shadow/pockets
   the buggy operator masked (probe table above); live masks shift
   modestly (sheet table) with identical freeze/clip outcomes.
3. cat1 blanket pops and cat5 body/perch fusion persist as in Z7h.
4. White multi-albedo partial masks persist (t115 smaller).
