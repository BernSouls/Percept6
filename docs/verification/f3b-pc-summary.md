# Build F3b — live ETH-80 PC run summary (2026-12-23)

Command (repo root, fresh cache outside the repo):

```
python scripts/pc_eval_build_f.py --eth-path /tmp/ETH-80-master \
  --cache-dir /tmp/pc_eval_f3b_cache --size 128 --per-category 3
```

ETH-80: depth-1 clone of `github.com/chenchkx/ETH-80` in `/tmp` (not
committed). The entrypoint completed end-to-end (`results.json` written in
the cache dir). Compact machine-readable numbers:
[`f3b-pc-results.json`](f3b-pc-results.json). Place-map builds are the slow
step (legacy frontend graph build, ~1 min/view at 128² on 2 cores); they
were pre-warmed into the same cache the script reads, so the script itself
ran unchanged.

## 1. FIT-only v2 calibration (`fit_v2.json`)

- Temps: BOUNDARY 0.2401, COLOUR 0.2676, SURFACE 0.3228, STRUCTURE 0.0217.
- Scales: per-dim std over FIT Places (floored). COLOUR a*/b* scales
  ≈ 9.6 / 29.7 (inner), 8.8 / 27.2 (outer), spread 5.1 / 10.5, conf 0.063,
  abstain-dim floor 0.05. Full table in the JSON.
- Coverage LLR (10 knots): monotone −0.87 (coverage ≤0.19) → +0.66
  (coverage ≥0.64). Same-object pairs concentrate at high coverage
  (9/24 same in top bin vs 20/252 cross).
- Dustbin LLR (10 knots, fitted on **all 374,677 feasible candidate
  pairs** — F3 #9): −0.40 (quality ≤0.20) → +0.41 (quality ≥0.58).
  Separation is real but modest: LLR(quality) crosses 0 near quality ≈ 0.39.
- Calibration pairs: 24 same-object (base↔rot90/warm/rot90↔warm) vs 252
  cross-object (all 9 view combos), 276 coverage values.
- **Provisional caveat (unchanged):** FIT has one object per category, so
  "same-category" = same FIT object across views. Refit on multi-object
  same-category pairs (apple1 vs apple2) before trusting absolute LLRs.

## 2. Diagnostic #1 — motif |LLR|

- 707 MotifModel-carried keys; 24 same vs 252 cross pairs (symmetric
  view-combo pairing, F3 #9).
- Mean Jaccard: same 0.349 vs cross 0.286. Per viewpair, same-object
  base:warm 0.381 / rot90:warm 0.353 / base:rot90 0.314 vs cross
  0.269–0.321 (base:base cross is the highest cross cell, 0.321).
- |LLR| distribution (10 knots): median 0.246, p90 0.421, p95 0.676,
  max 0.931. **`recommend_park_motif = False`** — motif evidence is
  non-trivial on real ETH-80; keep the wiring.

## 3. Diagnostic #2 — post-affine residuals (confirm base→rot90, 24 pairs)

- Classes: plane 0 (0%), **smooth_depth 19 (79.2%)**,
  **occlusion_discontinuity 5 (20.8%)**, unobservable 0.
- Residual norms (1851 pairs): median 0.040, p90 0.090, max 0.282.
- Recommendation (script): wire bounded local warp / smooth-depth
  residual AND `dorsal.orbit_depth` for the discontinuity class. A global
  affine alone is not adequate on real turns — 4/5 of pairs are
  non-planar.

## 4. Smoke check (same-category confirm, 64/64 pairs matched)

Correlation matrix (rows/cols BOUNDARY, COLOUR, SURFACE, STRUCTURE, COMBINED):

|        | BNDY | COLOUR | SURFACE | STRUCT | COMB |
|--------|------|--------|---------|--------|------|
| BOUNDARY | 1.000 | 0.516 | 0.833 | 0.687 | 0.636 |
| COLOUR   | 0.516 | 1.000 | **0.662** | 0.610 | 0.781 |
| SURFACE  | 0.833 | 0.662 | 1.000 | 0.656 | 0.719 |
| STRUCTURE| 0.687 | 0.610 | 0.656 | 1.000 | 0.839 |
| COMBINED | 0.636 | 0.781 | 0.719 | 0.839 | 1.000 |

- **|corr(COLOUR, SURFACE)| = 0.662 — decorrelation gate FAILS (< 0.5
  required).** COLOUR and SURFACE remain coupled on real data despite the
  F3 decoupling (DenseNode chroma isolation + log-luminance surface).
- **|corr(BOUNDARY, STRUCTURE)| = 0.687 — gate FAILS too.** (BOUNDARY↔
  SURFACE at 0.833 is the largest off-diagonal.)
- `vote_conflict_rate` = **0.453** (raw mean of per-pair fractions;
  median 0.5, sum 29.0 over 64 pairs, 35 pairs with any conflict).
  Per-channel pose votes disagree on ~45% of channels on average —
  consistent with the correlation picture: channels are far from
  independent evidence on real ETH-80 at 128².
- COLOUR abstention in this run (from the 72 cached maps): 64/7220
  Places abstain (0.89%), **no fully-abstained view**, worst single view
  eth_4_1:warm 21/100. So the F3b fusion-exclusion path
  (`colour_pairs_n == 0`) was essentially never triggered live; it is
  covered by unit tests. `c_out = 0.0` with the fitted LLR profile
  applied (`llr_profile_applied = true`).

## Verdict

The pipeline is a true GO as a *measurement harness*: FIT calibration,
both diagnostics, and the smoke check all run end-to-end on real ETH-80
with the F3/F3b fixes live. The *science* gates are not met: COLOUR↔
SURFACE (0.662) and BOUNDARY↔STRUCTURE (0.687) correlations exceed the
0.5 decorrelation targets, vote conflict is high (0.453), and residuals
demand local-warp/orbit-depth follow-up. Next steps, in order:
(1) investigate residual COLOUR→SURFACE coupling (shared support/anchor
selection is the prime suspect — channels share Places even when their
readouts are independent); (2) multi-object FIT recalibration;
(3) bounded local warp + `dorsal.orbit_depth`.
