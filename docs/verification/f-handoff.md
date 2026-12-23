# Build F2 PC handoff

## Single command

From the repository root (`percept7/`):

```bash
python scripts/pc_eval_build_f.py \
    --cache-dir pc_eval_build_f_cache \
    --size 128 --per-category 3
```

Optional flags: `--eth-path PATH`, `--out PATH`, `--max-pairs 64`,
`--refit-v2` (otherwise `fit_v2.json` is reused if complete and valid).

## What the script does (one atomic FIT calibration + 2 diagnostics + smoke)

1. **FIT-only atomic v2 calibration** (`[fit]`):
   - FIT objects are strictly `eth_1_1..eth_8_1` (folder 1 of each
     category; disjoint from CONFIRM folders 2..10).
   - Fits `READOUT_SCALES_V2` and `READOUT_TEMPERATURE_V2` for
     BOUNDARY 17 / COLOUR 8 / SURFACE 10 / STRUCTURE 24.
   - Builds FIT views (base/rot90/warm) with fitted scales/temps and fits
     both weighted-PAVA curves strictly from FIT pairs:
     `LLR(coverage)` and `LLR(dustbin)` at `c_out = 0` using same-object
     same-category FIT view pairs (base<->rot90, base<->warm) and
     cross-category FIT object pairs (base_i<->base_j). No CONFIRM/EVAL
     outcome is read.
   - Writes `<cache-dir>/fit_v2.json` with `scales`, `temps`,
     `coverage_llr`, `dustbin_llr` and pair counts.
2. **Phase 3 Diagnostic #1 -- Motif `|LLR|` distribution on FIT** (`[diag1]`):
   fits `MotifModel` on FIT base+rot90 views, reports the `|LLR|` quantiles
   from recurrence weights and `recommend_park_motif` when `|LLR| ~ 0`.
3. **Phase 3 Diagnostic #2 -- post-affine residual distribution** (`[diag2]`):
   measures confirm same-object `000-000 -> 090-022` turns with
   `diagnostics.post_affine_residual_report`, quantifies plane vs smooth
   depth vs occlusion discontinuity classes, and recommends whether to wire
   `dorsal.orbit_depth` / bounded local warp next.
4. **Compact same-category smoke check** (`--per-category 3`, `[smoke]`):
   matches same-category confirm view pairs with the calibrated v2 profile
   (`c_out=0`, `vote_mode="per_channel"`), reports the per-channel +
   combined correlation matrix, decorrelation checks
   (COLOUR<->SURFACE and BOUNDARY<->STRUCTURE), and `vote_conflict` rate.

Results are written to `<cache-dir>/results.json` (or `--out`).

## Disk cache

- Variant PNGs: `<cache-dir>/images/`
- `PlaceMap` JSON: `<cache-dir>/maps/`
- Channel geometry JSON: `<cache-dir>/geoms/` (key includes descriptor
  version, scales and temperatures)
- FIT-only v2 calibration: `<cache-dir>/fit_v2.json`
- Results: `<cache-dir>/results.json`

## Inspecting results

- `results["fit_calibration"]`: scales/temps + `coverage_llr`/`dustbin_llr`
  PAVA knots, same/cross FIT pair counts, `c_out=0`.
- `results["diagnostic_1_motif_llr"]`: real same-vs-different FIT
  `abs_llr_distribution` from `calibration.fit_evidence`, `llr_curve`,
  `mean_motif_jaccard_same/cross`, and `recommend_park_motif`.
- `fit_v2.json` is provisional on multi-object same-category lookalikes:
  FIT has one object per category, so same-category pairs are same-object
  view pairs. Recalibrate on multi-object same-category pairs when available.
- `results["diagnostic_2_post_affine_residual"]`: `class_fractions`,
  `residual_norm_distribution`, `per_pair`, `recommendation`.
- `results["smoke_same_category"]`: `correlation_matrix` (labels in
  `correlation_labels`), `decorrelation_checks`, `vote_conflict_rate`.
- If v2 is accepted after review, copy fitted `scales`/`temps` from
  `fit_v2.json` into `contracts.py` in a separate commit.

## Guardrails

- `git diff 163589f -- orchestration/binder.py` is empty.
- `git diff 3c8235a -- orchestration/binder.py` is empty.
- Fast local tests do not run ETH-80 sweeps; full details are in
  `docs/verification/f-audit.md`.
