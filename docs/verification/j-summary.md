# Build J — Variable similarity, in four layers (no stacked weights)

Base: Build I `894a943`. Branch `arena/ef3fc38b-percept6`.
Results: `docs/verification/j-results.json` (eval: `scripts/pc_eval_build_j.py`).
This build runs in two sequential parts. **Part 2 fitting did not start
until Part 1 was complete and verified.**

Splits unchanged: FIT objects 1–3 (all L1/L2 fits), CONFIRM objects 4–6
per category (24 labels, cats 1–8) for headline arms; `maps/` excluded.
Constraints honoured: `READOUT_TEMPERATURE_V2["STRUCTURE"]` untouched;
Build I Step 0 `pairs ⊆ allowed` hard gate retained; no test-time
elev–azim angles or true labels in camera-free headline metrics; no
ETH-80 images or caches committed.

## Part 1A — the +0.292 warm gap (Build I Step 6): DIAGNOSED

Trace reproduced Build I Step 6 exactly (BAG 0.917, COMBINED 0.667,
equal-weight `by_channel` 0.958; 576 pairs, all 24×24). **The transform
between `by_channel` and `final` is exactly one term** — verified
numerically to 0.0 max error over all 576 pairs:

```
combined = sigmoid( logit(coverage_base) + LLR_cov(coverage) ),
coverage_base = mean(by_channel)              (this arm: no vsim/qw)
```

Everything else is inert in this arm: `r_geom` (pos 0.736 / neg 0.725),
`conf` (0.500 const), `relational` (0.852 / 0.851), topology (0.0 —
λ=0 without pose-known indices), struct floor off, motif 0.

**All 7 flips share one signature.** In each, the true candidate wins
`coverage_base` by +0.08…+0.16 but loses `coverage` by −0.10…−0.36,
hence `LLR_cov` by −0.49…−1.02. Every flip's combined-winner is the
same false candidate, `eth_6_5`: warm corruption pushes true pairs
below the dustbin threshold (59–68 pairs survive of ~100), while
`eth_6_5`'s dense map retains 86–94 pairs against almost every query,
reaching coverage 0.86–0.94. The FIT-clean coverage curve pays +1.06
logit only above coverage ≈0.86 (plateau +0.047 below), so the false
candidate collects a full logit that the true one cannot.

Per-term means (pos n=24, neg n=552): coverage 0.747/0.613,
LLR_cov +0.311/+0.043, matched pairs 75.0/61.6, `coverage_base`
0.686/0.403, combined 0.734/0.415; coverage-alone top-1 = 0.333,
LLR_cov-alone = 0.250 (coverage is a weak ranking signal under warm
corruption although its mean still separates).

**Verdict: intended penalty, miscalibrated under corruption — not a
code bug.** The transform is implemented exactly as calibrated; the
defect is domain shift: the curve was fit on clean FIT pairs where
coverage discriminates, applied here to corrupted pairs where pair
survival (hence coverage) is driven by candidate density as much as by
identity. Counterfactual: with the coverage term removed
(`coverage_base`), warm top-1 = **0.958** (23/24) vs 0.667 as-is.

Disposition (no refit of the recorded H calibration — comparability):
new opt-in `coverage_llr_weight` (default 1.0, legacy bit-identical;
0 = ablation) on `_score`/`match_pair`, unit-tested incl. the
synthetic cliff flip; J0 reports both variants; **Part 2 fits only on
`by_channel`/channel LLRs, never on the coverage-bearing `final`**,
and unified fusion excludes the coverage term unless explicitly
ablated (`unified_coverage=False` default). Warm J0 transition:
0.667 → **0.958** without the term (exact, from stored terms).

## Part 1B — verify3d hardening + multi-view verification

- Robust pose: deterministic RANSAC initializer (4-point subsets,
exhaustive ≤512 else fixed-seed) scored by Huber cost, iterated MAD
re-gating, inlier refit; ≥4 non-collinear floor and det(R)=+1 unchanged.
- LM refinement with step rejection: a step is accepted only if the
Huber reprojection cost strictly decreases (damping grows otherwise);
the returned pose never costs more than its initializer.
- Unit targets: recovery with 35% gross outliers (exact), recovery at
the matcher noise floor (radial p90 = 8.51px), LM monotonicity.
- Multi-view correspondence (eval Step 3): the query is matched against
the enrolled cloud's views and the best enrolled view by appearance
(BAG) supplies pin correspondences, mapped to canonical pin IDs via
chaining membership. The held-out 045-000 view stays excluded from the
interpolation cloud; the wide-baseline query view (090-000) is likewise
left out of its own enrolled candidates.
- Live `depth_order` edges: kNN pin adjacencies in the chosen enrolled
view, near/far from triangulated cloud depth differences transported
by that view's fitted pose (`verify3d.cloud_depth_order_edges`). The
Build I dorsal-`analyze` source was vacuous ([0,0]) because
`lift_places_3d` without camera motion yields no observable depths.

Before (Build I, recorded) vs after (this build; the single-ref control
is recomputed in the same run and reproduces Build I exactly):

| arm | Build I (recorded) | J ref-control (rerun) | J multi-view |
|---|---|---|---|
| interpolation 045-000 rank-1 | 3/9 = 0.333 | 0.333 | **0.556** |
| interpolation accepted | 2/9 = 0.222 | 0.222 | **0.333** |
| wide 090-000 VERIFY rank-1 | 3/9 = 0.333 | 0.333 | **0.667** |
| wide 090-000 accepted | 0/9 | 0.000 | 0.111 |
| wide BAG (recorded) | 5/9 = 0.556 | — | — |

Multi-view verification beats BAG on wide-baseline rank-1 (6/9 vs 5/9)
and lifts interpolation rank-1 from 0.333 to 0.556. Live depth-order
edges: mean 98.2 (interp) / 169.9 (wide) edges per true-object verify;
agreement 862/884 (97.5%) and 1510/1529 (98.8%) under the fitted pose
vs 22/884 and 19/1529 under the flipped twin — the sign evidence is
decisive, where Build I reported vacuous [0,0]. Chosen enrolled views
are the bracketing neighbours (022-000 / 068-000) as intended; the
held-out 045-000 and the wide query's own 090-000 are excluded from
their enrolled candidate sets. `pairs ⊆ allowed` assertions: 0
violations (correspondence count asserted inside the verifier path;
Step 0 hard gate unchanged).

## Part 2 — four layers, single multiplication, no stacking

Design rule (all layers): at most ONE learned weighting per evidence
path. When unified fusion is active the score is exactly

```
S = sum_ch model_prior[ch] * condition_confidence[ch] * combo_weight[ch] * LLR_ch(by_channel[ch])
score = sigmoid(S)   (+ optional coverage-LLR ablation term)
```

and the legacy `vsim.channel_weights x query_self.channel_weights x
knob` product is bypassed (unit-tested invariant). All flags default
off; legacy behaviour is bit-identical when off.

- **L1 `variable_similarity.py` (v2 port):** version-aware validation
(v1 39/57/33/7, v2 17/8/10/24; mixed/bad dims raise). Per-dim weights/
tolerances fit by smoothed Cohen's d shrunk toward uniform on FIT
same-instance vs same-category-different-object (+cross-cat) pairs.
v1 profiles bit-identical (failure tests in `test_build_b1_*` pass).
- **L2 `calibration.py`:** per-channel PAVA LLR curves (chance ≡ 0.0,
dead channel → flat 0) on `CalibratedLLRProfile` (backward-compatible
load), plus ridge-logistic combo weights shrunk toward uniform.
BOUNDARY↔SURFACE correlation on FIT hard negatives: **0.557**
(n=72 same-category-different-object pairs) — substantial duplicate
evidence, and the ridge combo responds as designed (BOUNDARY 0.06,
SURFACE 0.45, COLOUR 1.10, STRUCTURE 0.80). L1 weight ranges learned
on FIT: B [0.71, 1.20], C [0.70, 1.16], S [0.68, 1.10], ST [0.78, 1.46]
(shrinkage keeps them near uniform, as intended).
- **L3 `pipeline.py`:** `StoredObject.channel_weights` learned at
enrollment from the object's own enrolled multi-view consistency vs
enrolled hard negatives, shrunk toward uniform (or a category prior —
enrollment metadata only). Test-time scoring uses the candidate's own
weights; the fitter's signature cannot see a query.
- **L4 (`bounded_knobs.py`, `query_weighting.py`, `correspondence.py`,
`pipeline.py`):** condition confidence per channel from SNR/
reliability × bounded per-channel knob scales × signed-LLR
`agreement_scaled` (cohort), STRUCTURE additionally scaled by 3D
visibility fraction when supplied. Unified mode in `_score` /
`match_pair` / `run_query`; knob mutation bypassed in unified mode.

## Results (J0 → J4 chain, always vs BAG)

CONFIRM n=24 per condition (rot90 / warm / oop 000→090-022). BAG and J0
reproduce Builds H/I exactly (warm BAG 0.917, COMBINED 0.667; oop
BAG 0.333, COMBINED 0.250; rot90 1.000 everywhere).

| arm | rot90 | warm | oop |
|---|---|---|---|
| BAG | 1.000 | 0.917 | 0.333 |
| J0 combined (legacy) | 1.000 | 0.667 | 0.250 |
| J0 no-coverage-LLR (Part 1A fix) | 1.000 | **0.958** | 0.250 |
| J0 eq `by_channel` | 1.000 | 0.958 | 0.250 |
| J1 (L1 v2 vsim) combined | 1.000 | 0.667 | 0.250 |
| J1 no-coverage | 1.000 | 0.958 | 0.292 |
| J2 (L1+L2, no priors/conf) | 1.000 | 0.708 | 0.125 |
| J3 (J2 + L3 priors) | 1.000 | 0.708 | 0.125 |
| J4 (J3 + L4) | 1.000 | 0.458 | 0.083 |

**L1 is clean:** identical or better everywhere (oop no-coverage
0.250→0.292). **L3 is neutral** (priors nearly uniform: ranges
1.09–1.41, means ≈1.22). **L2 hurts oop, L4 hurts warm** — both
mechanisms traced post-hoc from checkpointed records:

- *L2:* the FIT PAVA curves are pure tail detectors. Clean FIT
  positives saturate the top bin (by_channel ≥ 0.96), so each curve is
  flat ≈ −0.2…−0.6 across the entire plausible range with a +3.0 jump
  at the top knot (max_abs 2.999 on all four channels — the
  prior-corrected cap; smoothing toward the PAVA mean is too weak at
  n_pos=24). Under oop all four channels' LLR separations collapse to
  ≈0 (pos−neg: B +0.04, C +0.39, S +0.05, ST +0.07), so the SUM is
  dominated by whichever channel's tail boundary a query straddles —
  0.125 vs legacy 0.250. Warm positives still reach the top bin on
  COLOUR (pos LLR mean +0.28) but STRUCTURE positives sit at −0.18:
  J2 keeps the Part 1A coverage cliff's damage (0.708) without the
  rescue the no-coverage `by_channel` mean gets (0.958).
- *L4:* cohort agreement as specified (`max(0, cohort_max)/max_abs`)
  zeroes any channel whose cohort contains no strongly positive LLR —
  on warm that is STRUCTURE (cohort max median −0.19 → conf 0.003)
  and mostly BOUNDARY/SURFACE (0.089/0.047); COLOUR gets 0.230.
  Ablations from stored terms: J4 with conf=none scores 0.708
  (= J3), reliability-only **0.750** (best warm arm of the unified
  chain), cohort-only 0.417. Verdict: the max-normalized agreement
  gate is the defect — it abstains on exactly the channels that are
  uniformly weak-but-separating under corruption (STRUCTURE warm
  pos−neg LLR = +0.24, the second-best channel). Reliability-weighted
  confidence alone helps; cohort agreement must be re-based (e.g.
  relative to the channel's own cohort distribution, never to the
  fitted-curve max) before it can be trusted.

**Headline:** J0-no-coverage 0.958 warm / 0.250 oop / 1.000 rot90 is
the best verified configuration; J1-no-coverage matches or beats it
(0.958 / 0.292 / 1.000). L2/L4 remain implemented and unit-tested but
are **not enabled in any headline arm** — they need the curve-smoothing
and agreement re-basing above, which is follow-up work, not silent
tuning on CONFIRM.

Diagnostics: warm condition confidence DOES suppress under cohort
agreement (B 0.089 / C 0.230 / S 0.047 / ST 0.003 vs reliability-only
0.436/0.316/0.377/0.296) — but the suppression is misdirected (see
above), and 0/24 warm queries have COLOUR suppressed below finite
ε (the synthetic clipping caveat persists for the COLOUR-[7]
reliability path). Depth-order edges and pose-vs-flipped totals are
in the Part 1B table; `pairs ⊆ allowed` violations 0 throughout.

## Tests

`tests/test_build_j.py` (18 tests): Part 1A regression (cliff flip +
`coverage_llr_weight` ablation); RANSAC recovery at the matcher floor +
outlier injection; LM monotonicity; live depth-order edges; v2
fit/eval + loud bad-dim failures; LLR round-trip/back-compat/
dead-channel; combo-weight non-double-count; enrollment-only
StoredObject weights; non-stacking invariant (score identical under
legacy weight sabotage); signed-LLR suppression. Full suite rerun
green and identical to F3b/G/H/I baselines (18 build-J + 31 b1/b2/b3/i/h
+ 60 synthetic/pack1/f3/c1 + 64 a3/audit/pack1/v23); eval reproduces
Builds H/I CONFIRM numbers exactly before any Build J arm is applied.
