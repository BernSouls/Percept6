# Build P + Stage 0b summary — pre-Stage-1 fixes & decisive projection test

Base: Build O `d0379a0`. Machine-readable record: `p-results.json`.
Historical JSONs `g-results.json` … `o-results.json` untouched.

## Part A — fixes

**P1 `_mut_cap` affine-residual form** (`correspondence.py`, `_refine`
mutual-seed block). The Build O cap compared raw anchor distance
`||pa − pb||` — frame-dependent: under a pan/translation > cap every
true mutual pair died while frame-aligned aliases lived. Now the cap
(unchanged 0.4·max(extent) px, disabled at extent ≈ 0) applies to the
predicted-affine residual `||A@(pa−ca)+t − pb||` — the exact `_warp`
convention (`pred = _warp(pa_xy, A, t, ca)`, computed once as
`_pred_g`). Unit-pinned in `tests/test_build_p.py`
(`test_mutcap_refine_unit_affine_residual`): with the exact pan
affine seeded, jittered mutual-best pairs at 25px residual
(outside the 15px global gate) are admitted — they would die under
raw distance (~85px) — while a mutual-best decoy at 70px residual
is rejected (and would be admitted under no cap). System-level pan
test through `match_pair` also passes. Note: one jittered pair is
dropped by round-2 warp/refit dynamics at the production
`REFINE_ROUNDS=2` (verified by sweeping rounds; cap admits it every
round) — pre-existing `_refine` behaviour, documented in the test.

**P2 region scoping + abstention** (`correspondence.py`,
`pipeline.py`, `attention_wiring.py`). `match_pair` gains
`region_a`/`region_b`; a side's effective region is its `region_*`
if given else the legacy both-sides `region` (existing callers
bit-identical). `pipeline.run_query` now passes
`region_a=region, region_b=None` at both match loops (the salience
region lives in query-frame pixels; candidate maps may be in
centered frames — the wiring-smoke `_warp` fixture kept 0/12 B-side
places under the old both-sides gate) and catches
`NoCorrespondence` → abstained candidate (combined 0.0,
`no_correspondence: True`, all-NaN cohort row) instead of crashing
(the pass-1 loop was unguarded; Build O disagreement #1).
`attention_wiring.match_with_residual` scopes its circle region to
side A. The <4 degenerate-side fallback is retained: it still
triggers on the B3 fixture (2/6 kept — its 32×32 salience image is
scale-mismatched to the synthetic placemap) and no longer triggers
on the wiring-smoke fixture.

**P3 `load_view` resize contract** (`frontend.py`,
`pc_eval_build_h.py`, adapter). `load_view(path, size=None)` /
`load_fields(path, size=None)` resize decoded pixels to the working
width (aspect preserved, BICUBIC) *before* the dense field and graph
are built, so all downstream coordinates share the resized frame.
`size=None` or already-matching width is bit-identical (tested:
256px image at size=256 array-equal to native; size=128 → 128×96).
Threading is opt-in via `load_or_build_places/view(load_size=...)`
(cache keys distinguish resized evidence only when set); the CO3D
adapter passes `load_size=size` (identity on the pre-resized
Herz-Jesu working images, protective on native-res inputs);
ETH-80 callers default `None` and are untouched.

**P4 `_fit_view_pose` hint** (`co3d_eval_adapter.py:189` caller
hint). Twin disambiguation now orders edges under the calibrated
relative rotation `R_v @ R_root.T` (OrthographicPose hint from the
camera table — non-circular) when the table has both views;
`pose=None` canonical-z remains the no-table fallback. Boundary
measured: at 42° from canonical with relief 0.1x, the unhinted fit
drifts (R[2][2] 0.861 vs true cos42° = 0.743) while the hinted fit
is exact with perfect edge agreement
(`test_fit_view_pose_hint_beyond_30deg`).

## Part A.5 — pin-drop diagnosis (103 → 73 @384)

Ablation @384, `--scale-mode unit`, fresh-vs-warm caches noted in
`p-results.json`:

| config | pins | accepted | medians px (range) | med-of-med |
|---|---|---|---|---|
| N-fix ref (0.05, no geoms, raw cap) | 103 | 0/7 | 13.57–25.70 | 21.83 |
| O (0.05, geoms, raw cap) | 97 | 0/7 | 11.33–29.08 | 17.81 |
| O (0.2, geoms, raw cap) | 73 | 0/7 | 13.28–22.17 | 19.06 |
| P (0.05, geoms, affine cap) | 97 | 0/7 | 11.33–29.08 | 17.81 |
| P (0.2, geoms, affine cap) | 73 | 0/7 | 13.17–22.92 | 18.92 |
| P (0.05, no geoms, affine cap) | 102 | 1/7 | 7.98–26.76 | 22.75 |
| P (0.2, no geoms, affine cap) | 87 | 0/7 | 14.37–26.35 | 21.52 |

Factor isolation: **band 0.05→0.2 dominates** (−24 pins geoms-on,
−15 geoms-off); **geoms wiring** secondary (−5 @0.05, −14 @0.2);
**`_mut_cap` raw→affine neutral here** (Δpins = 0 at both bands —
chained neighbours pan little; the fix targets pan-heavy/cross-frame
inputs, unit-tested). The dropped pins were **mostly bad**: at both
bands the geoms-on runs have *better* median-of-medians with fewer
pins (17.81 vs 22.75; 18.92 vs 21.52) — geometry voting suppresses
high-residual aliases. (The single geoms-off acceptance, 0004 at
7.98px vs the 9.0px gate, sits amid worse overall medians.)

## Part B — Stage 0b decisive projection test

Protocol (`p-results.json` has full blocks): per matched pair,
`r_vec = pb − A@(pa−ca)−t`; predictor `p = (pb − centroid_B)·z_rel`
with `z_rel` from `orbit_depth` median-centered per (object, view);
through-origin OLS slope estimates −1/Z_eff. ETH-80 @128 cached maps
(4 objects × views 045/090 vs root 000, pose-known band 0.2);
Herz-Jesu-P8 @384 chained BFS edges (adapter-identical path,
n = 126 pooled; edge 0000→0004 unobservable, n = 0).

**ETH-80 pooled per object** (slope, 95% CI, R², resid_std px@128):

| object | n | slope | R² | resid |
|---|---|---|---|---|
| eth_1_4 | 93 | −0.00078 [−0.00162, +0.00007] | 0.017 | 1.77 |
| eth_2_5 | 88 | +0.00053 [−0.00230, +0.00337] | 0.001 | 2.93 |
| eth_3_6 | 49 | +0.00271 [−0.00054, +0.00595] | 0.027 | 3.77 |
| eth_4_5 | 63 | +0.00168 [+0.00063, +0.00273] | 0.072 | 3.15 |
| **ETH pooled** | **293** | **+0.00101** | **0.013** | **2.86** |

**Herz-Jesu-P8 pooled: slope +1.6e-06, R² = 1.6e-06, cosine +0.001**
(resid_std 10.98px@384; per-edge slopes mixed-sign, n = 13–36).

Controls: synthetic projective target (Z = 400) through the same
helper recovers slope −0.00249 (expected −0.0025) at R² = 0.999 —
the test *can* detect perspective when present. Shuffled-relief
controls on real data collapse to the same null (ETH shuffle
R² = 0.0019; Herz shuffle slope 2.7e-05, R² = 0.0005). EIV:
λ = Var(z_rel)/(Var(z_rel)+σ̄z²) = 0.96–0.99 from `orbit_depth`
σz — attenuation ≤ 4%, cannot hide a material slope. Signal scale:
pred_std 0.31px@128 (ETH) / 0.014px@384 (Herz) vs resid_std
2.86px / 10.98px → SNR 0.11 / 0.001.

Caveats, stated plainly: (i) three of four ETH slopes are positive
— wrong-signed for perspective; the only CI excluding zero
(eth_4_5) is positive. A small positive bias of unknown origin
(≤0.0027, R² ≤ 0.07) exists but argues *against* the perspective
hypothesis, not for it. (ii) Herz per-edge n is small and one edge
shows R² = 0.24 at positive slope (n = 22) — not replicated across
edges/objects; pooled Herz is exactly null. (iii) Herz facade is
near-planar, where an affine absorbs most homography signal — ETH
convex objects are the cleaner test and they show ~1%. (iv)
`z_est` comes from the orthographic model itself; λ bounds the
resulting attenuation using reported σz.

### Verdict: NO-GO for pinhole-first

**Orthographic perspective error does not explain a material share
of the measured residuals.** The current residual is dominated by
matcher/correspondence error (ETH 2.9px@128 on real turntable
pairs; Herz 11.0px@384 against a perfect-anchor floor of
2.4–5.4px@384). **Recommendation: build the Stage 1
tracker/matching first** — correspondence quality is the binding
error term. Revisit a pinhole `K↔PnP` upgrade only after matcher
noise approaches the ~0.3px@128 perspective-signal scale; fitting
perspective now would fit noise.

## Tests

`tests/test_build_p.py` (8 tests): `_mut_cap` affine unit (cap
admit/reject discriminative) + system pan survival, pipeline
NoCorrespondence abstention + per-side region spy, `match_pair`
region scoping (legacy both-sides vs region_a), `load_view` resize
contract (resize + bit-identical native), `_fit_view_pose` hint
beyond 30°, Stage 0b math sanity (slope recovery at R² > 0.98;
null on noise/shuffle).

Full suite: **631 passed, 1 skipped, 1 deselected (pre-existing
Build G binder test), 4 xfailed** in 432s — the 623-test Build O
baseline plus 8 Build P tests.

## Constraints held

Binder stays deleted; `READOUT_TEMPERATURE_V2["STRUCTURE"] ==
0.0241346` (contracts.py untouched); pose-known hard gate intact;
`verify3d.py` tag-free; `grey_world` clip / `border_illuminant`
untouched; ETH-80/v1 bit-identical (resize opt-in default-off,
legacy `region=` semantics preserved); `StoredObject` weight
bounds enforced by the `_cap` projection; no fabricated depths; no
fusion weights tuned on CONFIRM; historical JSONs untouched; no
datasets committed.
