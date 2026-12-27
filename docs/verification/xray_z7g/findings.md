# Build Z7g findings — enclosure medial-axis cliff, BOUNDARY noise
# richness, chroma drift bound, 9x9 bilateral texture, neutral
# chroma floor, cold re-acquisition, and the 5 Z7f audit bugs

Base: `arena/ef3fc38b-percept6` HEAD `3aa24d8` (Z7f code `be980db`).
Videos: `cat1.mov`, `cat5.mov` (calibration), `cat3.mov` and the
white-background cat strictly report-only validation (no threshold
was tuned on them). Zero hardcoded cat coordinates/colors/filenames
in production code. `docs/verification/xray_z7f/` untouched.

## 1. `p6ext/figure.py`

1. **Cumulative chroma bound + mean 3x3 neighbour.** `_drift_ok` now
   requires BOTH `|L* - L*_seed| <= shade_l_gate` AND
   `hypot(a*-a*_seed, b*-b*_seed) <= _step_c` (the `colour_gate`,
   22): a shading walk may traverse L* but never drifts hue.
   `_near_ok` compares against the MEAN of admitted 3x3 neighbours
   (same `|dL*| <= step_l_gate`, `hypot(da*,db*) <= colour_gate`)
   instead of `&=` over every neighbour, so one admitted speckle
   pixel dilutes instead of vetoing. Tests: same-chroma ramp
   (dL*=32) united >0.90 of the far disk; gradual brown->blue-grey
   ramp (cumulative chroma ~47, per-step tiny) seals (far band
   coverage 0.000, mid band <0.10); single wild speckle pixel
   leaves coverage identical to control (0.804 vs 0.804).
2. **9x9 bilateral lstd, no edge band.** The dilated typed-edge
   abstention band is deleted; `lstd9 = _bilateral_lstd(..., size=9,
   sigma=20)` once per frame, active everywhere. Own-side check:
   bilateral9 within 4px of the iso|stripe seam reads 6.88 vs 6.70
   interior (no straddle spike, no hole); the seam seals (right
   leak <0.10) while the iso side is recalled to the seam
   (`mask[:,58:64]` >0.60).
3. **4-wall enclosure (`_chamfer_wall_excess`).** Geodesic cost is
   propagated from each frame border separately (same corner-cut
   chamfer, `_chamfer_from`), each wall's exact free-space distance
   in the same metric is subtracted (axial distance; unit-tested
   exact against `_chamfer_from(ones)`), scaled, clipped, and
   minimised across the 4 walls — no nearest-wall switch, hence no
   `x=W/2`/45-degree medial-axis cliff. Synthetic asymmetric ring
   (strong left wall 1.0 / weak right wall 0.25): centre-row
   gradient across x=W/2 is 0.000 (flat 0.39) where the old form
   dips 0.61->0.39->0.43. Closed uniform ring: in 1.000 / out 0.000.
   Single open ridge: max 0.260, frac@1 = 0. Live clip1 roughly
   halves vs Z7f again (cat1 t26 0.174->0.082, t53 0.116->0.049;
   cat3 t100 0.310->0.140) because the min-wall excess rarely
   saturates — Panel 4 on the sheets shows the cat-sized bright
   region without the old plateau.
4. **Cold re-acquisition.** `filter_seed_points(..., is_cold=None)`
   (backward compatible): temporal clusters must still meet the
   belief-core fraction strictly; a detached cluster that is
   >=80% cold, >= `min_cluster_points`, median `pair_cos >= 0.65`
   (`cold_reacq_cos`) and median enclosure >= `enc_min` survives
   with zero belief overlap. Test: verified cold cluster outside
   the belief is kept (`n_cold_reacquired_clusters=1`), stray
   temporal / low-cosine (0.5) / 2-point cold clusters rejected,
   and without `is_cold` the detached cluster drops as before.
5. **Perf + scaled probes.** Outward probes are
   `max(6, 0.04*min(shape))` / `max(16, 0.08*min(shape))`: the Z7f
   literals are the floors (measured: below 6px the near probe
   lands in the 9x9 straddle band, coh 0.5-0.7 vs 1.0 at +6px;
   below 16px the far probe stays on a shading slope and blocks
   ramps) and grow only on larger frames. `_yy_g/_xx_g` hoisted
   out of the ring loop; per-ring `uniform_filter`s run on the
   active bbox crop padded by `win+4` (values at frontier pixels
   identical: the pad exceeds every window radius); iteration cap
   raised to H*W with the existing empty-frontier/no-admission
   breaks. Native 2x test (192x256, period-16 stripes): leak 0.000,
   own side 0.942; 12px thin limb at 2x recalled 0.981 at its tip.

## 2. `p6ext/memory_attention.py` (bugs #1, #5, BOUNDARY richness)

- `_colour_pair_valid`: chroma existence is now
  `max(hypot(in), hypot(out)) >= 3.0` on both sides (outer ring
  slots 2:4). Neutral-inner + vivid-outer pairs are valid;
  black-vs-white neutral pairs still abstain.
- `_colour_prototype`: v2 mats filter `(slot7 < 0.5) & (slot6 >= 0.2)`
  rows before the median; an all-abstained build returns `None`.
- `note_ungated_frame()` resets `freeze_streak`/`_streak_proto`
  while the bank is unconfirmed; the runner calls it on ungated
  pre-freeze frames (ordinal-cue bank maintenance AND the figure
  cold-pool path).
- `snapshot_richness`: when BOUNDARY is exactly 17-dim, slots 0:16
  (unit-sum orientation histograms) are weighted by the magnitude
  slot 16 before kNN local-variation diffing. Archetypes
  (weighted): uniform 0.051 / textured 0.937 / structured 5.494
  (old ordering preserved; test snaps: flat-noise blanket 0.018,
  structured-edge build 4.262). Live gated richness at freeze
  (new metric): cat1 t43 **2.403** (Z7f old-metric 3.075), cat5
  t63 **2.295** (3.178) — both still clear the unchanged 1.8 floor,
  so no recalibration was needed. Report-only check: cat3 gated
  t5 drops 2.277 (old simulation) -> **1.741** (new), below the
  floor, so cat3 freeze moves t5 -> t20 (deferred_low_info=3);
  white t5 1.852, freeze t10. Not tuned on either.

## 3. `p6ext/consensus.py` — neutral chroma floor 0.02

`_COL_DENOM_FLOOR = 0.02` opponent units inside
`_activity_col_both` (lum untouched). Measured candidates
(synthetics + cat1/cat5 only): independent-channel +-1 wall
ripple colour_hi 1.000 (floor 0) -> 0.740 (0.01) -> 0.112 (0.015)
-> **0.005 (0.02)**; faint isoluminant seam stays fully typed at
every candidate; cat5 frames unchanged at all candidates; cat1
t26 colour_hi 0.471 -> 0.383 at 0.02 (honest cost, strong edges
unaffected). White ablation (zero-flow, same frames):
t60 whole-frame ncol 0.337->0.090, multi 0.493->0.362; wall-mask
ncol 0.429->0.068, multi 0.406->0.232. Shipped sheet stats
(real flow): white wall ncol 0.065-0.080, multi 0.238-0.361 —
the multi residue is luminance/texture-driven, not chroma ripple.

## 4. `p6ext/runner.py` (+ eval harness)

- Temporal-only pops publish the Lab-validated `_vmask` (mask,
  contour, mask_pixels and recomputed prob) on
  `last_figure_region`, not only into `persist.store`; an empty
  validation publishes an empty mask with
  `abstain_reason="temporal_validation_empty"`.
- Cold corroboration requires `len(cold_kept_pts) >= 3` (runner
  and harness parity): 1 cold point riding a temporal cluster
  ages TTL (test: age 2->3), 3 cold points reset it (age->0).
- `_last_place_to_tid` cleared unconditionally on stale
  `pm.view_id` — in the figure-gain path and in `step_frame`'s
  ordinal hook even when `allow_ordinal_depth_edges=False`
  (bug #4: the clear previously lived only in the opt-in ordinal
  update).
- `is_cold` (cold==fg-verified pool origin) passed into
  `filter_seed_points`; `note_ungated_frame()` called pre-freeze.
- `scripts/eval_figure_iou.py`: `make_seed_trace_mode` passes the
  eroded (2 iterations) warped core as `belief_mask` (raw-warped
  fallback when erosion empties), `is_cold` forwarded, >=3
  corroboration. Synthetic CLI unchanged vs Z7f (pop 0.29 @
  enc_min 0.15/0.25 — production TTL semantics diagnosed in Z7f).

## 5. Inspector clarity (sheets)

- Panel 2 legend (bottom of every sheet):
  `amber=luminance_only cyan=colour_only lime=texture_only
  magenta=motion_only white=multi_cue violet=shadow(>0.5)` —
  cause colours now match `scripts/inspect_channels.py` exactly;
  shadow overlay changed from whitening to violet so it cannot be
  confused with white=multi_cue.
- `pre-pool share` bug fixed: caption/stats now report
  `share@tau` = fraction of pooled-support pixels (`colour>=tau`,
  tau=0.25) whose `colour_pre` also reaches tau (was `>0`, reading
  ~1.00). Live values 0.33-0.53.
- Per-gate survival chain on every sheet title + stats:
  `matched -> fg(+tmp) -> app -> enc -> lab -> clus -> kept` plus
  `empty_stage` (`pre_bank` / `fg_empty` / `no_match` / None).
  Examples: cat1 t52 `fg_empty` (matched=120, fg=0 — the old
  opaque `empty_candidates`); cat1 pre-freeze sheets `pre_bank`;
  cat3 t100 `fg_empty` (matched=52, fg=0).
- White's black tail tip and white paws remain excluded in the
  masks (t60/t115): a high-contrast multi-albedo limit, reported
  honestly. `shade_l_gate`/`step_l_gate` were NOT loosened.
- Synthetic sideways-translation strip
  (`synthetic_parallax_strip.png`): lateral flow + zero gyro ->
  `motion_parallax_order` **observable** (59 ordinal edges,
  near=high-flow layer), signed raster near>far, F mask
  bit-identical with/without depth order (near != figure).
  Live cat frames remain 0/526 observable (ego abstains; not
  loosened).

## 6. Live results — Z7f vs Z7g (all sheets/clips inspected)

Freeze frames: cat1 t43 -> **t43** (bank 2, info 2.403);
cat5 t40 -> **t63** (bank 1, info 2.295; delayed by ungated
streak resets — visible as pre_bank abstentions at t51);
cat3 t5 -> **t20** report-only (bank 2); white t5 -> **t10**
report-only (bank 1, deferred_low_info=1). Crashes 0 on all
526 traced frames. Verdict census (0 `regime_mismatch`):
cat1 hold15/abstain3; cat5 hold75/relax32/abstain133
(guarded 7); cat3 hold39/abstain59; white hold109/abstain9.

| frame | Z7f frac/cap/encD | Z7g frac/cap/encD | verdict |
|---|---|---|---|
| cat1 t53 (cold) | .626/.647/+.020 | .556/.600/-.115 | blanket mask persists (smaller); body excluded |
| cat1 t54 (both) | .819/.833/-.185 | .619/.640/-.133 | blanket mask persists (smaller); body excluded |
| cat5 t236 (temporal) | .587/.567/+.023 | .498/.480/-.081 | perch/floor fusion persists (smaller) |
| cat5 t239 (both) | .606/.560/+.048 | .563/.547/-.068 | fusion persists (smaller) |
| cat5 t51 | abstain | abstain (pre_bank) | unchanged outcome, now labelled |
| cat3 t100 | abstain | abstain (fg_empty) | unchanged clean abstention |
| white t5 | cold .244/.960/+.823 pop | abstain (pre_bank) | **timing regression**: freeze t10 vs t5 |
| white t60 (both) | .239/.547/+.782 | .224/.540/+.812 | tight cat mask; white paws excluded (multi-albedo) |
| white t115 | temporal .136/.273/+.475 | both .137/.307/+.511 | partial: neck/head patch re-acquired, head mostly missed |

Clips: cat1 t12-58 popped 13/47 (Z7f 15/47; median frac .365 vs
.506 — smaller masks, still blanket-led at t43/t53/t54);
cat5 t232-244 popped 11/13 (Z7f 13/13; two `no_dominant_cluster`
abstentions at clip head, median frac .532 vs .607);
cat3 t90-100 popped 0/11 (unchanged clean abstention);
white t0-120 popped 111/121 (Z7f 116/121; median frac .192 vs .211).

**Honest remaining failures.** (1) cat1 blanket walk is reduced
but NOT fixed qualitatively: the t53/t54 masks still grow the
blanket/front cluster with the dark body excluded — the kept
cold seeds themselves sit on the front cluster (enc gate passes
20/75 at t53), so seed-prototype-relative bounds cannot rescue a
poisoned seed set; Z7e's body-scale pops remain the better cat1
outcome. (2) cat5 sway fusion persists at t236/t239/t243
(perch+floor included; masks ~10-15% smaller). (3) White early
pop is lost (pre-bank until t10) and t115 head re-acquisition is
only partial (small neck patch; cap .273->.307). (4) White
multi-albedo parts (black tail tip, white paws) stay excluded —
accepted limit, gates not loosened. (5) Live parallax remains
0/526 observable — the mechanism is proven observable only on
the synthetic sideways-translation strip. No threshold was tuned
on cat3/white; cat1/cat5 outcomes above are the direct result of
the prescribed fixes, reported as-is.

## 7. Tests

`tests/test_z7g_fixes.py` (12 tests): cumulative chroma + mean
neighbour (ramp united / hue ramp seals / speckle), bilateral9
no-hole + seam recall, 4-wall cliff/ring/ridge/free-distance,
cold re-acquisition, 2x probes + thin limb, BOUNDARY-weighted
richness, outer-ring pair validity, prototype abstention +
ungated streak reset, neutral chroma floor, runner >=3
corroboration + published trim + stale clear, runner ungated
reset, sideways-translation parallax (observable, near>far,
near != figure).
Targeted verification (per operator instruction, long full-suite
runs were skipped and replaced by the suites + live traces
below): `test_z5+z6+z7a-z7g` = **111 passed**;
`test_z4_flags + test_new_cues + test_m38_b_fixes` = **27 passed**;
pytest `--collect-only` clean over **888 tests** (876 + 12 new);
live runner traces on all four videos (526 frames, 0 crashes);
synthetic eval harness CLI runs (exit 0, Z7f-identical numbers).
Full pytest was **not** run in Z7g by instruction; the split-run
numbers above are exact for the suites actually executed.

## 8. Guardrails (git-clean, exact lines)

- `p6ext/projectors.py:77`:
  `dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x`
- `p6ext/views.py:50`:
  `s["n"] += 1                  # frames outside the key, not frames in one new bin`
- `matching/m70/contracts.py:182`: `"STRUCTURE": 0.0241346,`

Artifacts: `docs/verification/xray_z7g/` — 15 sheets, 4 clips,
`synthetic_parallax_strip.png`, `stats.json`, `findings.md`
(~4.4 MB). Every sheet and extracted clip frame was inspected
directly; the clipped-suptitle defect found on first render was
fixed (two-line titles) and re-rendered before shipping.
`xray_z7f/` untouched; unrelated CRLF-only working-copy churn in
`dynamics/lenses/perception-contour` files predates this build
and is excluded from the commit.
