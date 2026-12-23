# Build F PC handoff

Build F is committed on `arena/build-f-independent-channels` (base `3c8235a`).
This handoff runs the heavy real-image checks that were intentionally kept
out of the time-limited build.

## One command (from repository root)

```bash
python scripts/pc_eval_build_f.py --cache-dir pc_eval_build_f_cache --size 128 --per-category 3
```

Windows PowerShell equivalent:

```powershell
python scripts/pc_eval_build_f.py --cache-dir pc_eval_build_f_cache --size 128 --per-category 3
```

Optional: pass `--eth-path PATH` if ETH-80 is not auto-found via `ETH80_PATH`
or the repository candidates (`ETH-80-master/`, `../ETH-80-master`, etc.).
Use `--refit-v2` only when you want to overwrite the FIT-only v2 calibration.

## What the runner does

1. **FIT-only v2 calibration** (`[fit]`):
   - Builds raw v2 readouts only on `eth_1_1..eth_8_1` (base + rot90).
   - Fits per-dimension `READOUT_SCALES_V2` (std with physical floors) and
     `READOUT_TEMPERATURE_V2` (bisection so cross-object per-dim agreement
     equals `e^-1`), then caches to `<cache-dir>/fit_v2.json`.
   - No CONFIRM/EVAL object is touched during fit. The script applies the
     fitted values at runtime; repository defaults stay placeholders until
     you choose to commit the fitted vectors.
2. **v1 vs v2 same-category discrimination** (`[v1/v2]`):
   - Uses `--per-category` objects per category (default 3; must be >= 2 so
     same-category pairs are real, e.g. apple object 2 vs 3, car object 2 vs 3).
   - Query `base` vs candidate `rot90`; reports combined, per-channel on the
     joint alignment, single-channel arms, and bag reference placeholder.
   - v1 dims `39/57/33/7` vs v2 dims `17/6/10/24`; use this block to check
     whether dropping corner/junction node flags, curvature/shading/fold and
     spatial `(a*,b*)` detail hurts within-category matching.
3. **Clutter-gated colour constancy** (`[constancy]`):
   - `none` vs `grey_world` vs `retinex` on `base`, `warm`, `clutter` frames
     (v2 views; `--constancy-per-category` default 2).
   - Records effective `PlaceMap.colour_constancy` counts per variant to prove
     the gate abstains on cluttered borders.
4. **Coverage / proposal / vote** (`[coverage/proposal]`):
   - `coverage_mode="multiply"` vs `"separate"`, including low-coverage
     same-category vs cross-category means/counts for false-positive review.
   - `proposal_pool` `"trimmed"` vs `"joint"` crossed with `vote_mode`
     `"joint"` vs `"per_channel"`.
5. **Motif on v2** (`[motif_v2]`):
   - Fits `MotifModel` on the 8 FIT objects' v2 views only, then compares
     motif off vs on on CONFIRM same/cross pairs; reports `margin_delta`.
6. **Follow-up hook**:
   - JSON includes a note to test global 2D affine (`assign_mode="hungarian"`)
     vs soft/local non-rigid (`sinkhorn` / local warp) on 3D out-of-plane turns
     (`000-000 -> 090-022`) once v2 settles.

Results go to `<cache-dir>/results.json` (override with `--out`).

## Caching

- Resized variant PNGs: `<cache-dir>/images/`
- `PlaceMap` JSON caches: `<cache-dir>/maps/`
- Channel geometry JSON caches: `<cache-dir>/geoms/` (key includes descriptor
  version, scales and temperatures)
- FIT-only v2 calibration: `<cache-dir>/fit_v2.json`
- Results: `<cache-dir>/results.json`

Runs reuse cached images/maps/geometries; the first run is the expensive one.
If disk space is tight, delete `<cache-dir>/geoms/` to rebuild only geometry.

## Interpreting results

- Primary comparison: `results["v1_v2"]["comparison"]` and each version's
  `combined.margin` / `roc_auc`, plus `single_channel` and
  `by_channel_joint` to see which channel pays for compacting.
- Constancy: compare each mode's `base`, `warm`, `clutter` margins; high
  `clutter` margin with `effective_constancy_counts["clutter"]["none"]`
  confirms the gate does its job.
- Coverage: separate vs multiply margins and low-coverage false-positive
  means on same-category pairs.
- Proposal/motif: trimmed vs joint, vote modes, and `motif_v2.margin_delta`.
- If v2 wins or ties, copy fitted values from `fit_v2.json` into
  `matching/m70/contracts.py` as a separate commit after review.

## Guardrails already checked in Build F

- `git diff 3c8235a -- orchestration/binder.py` is empty.
- Fast channel-independence and invariant checks (`tests/test_build_f_*.py`)
  run in seconds; full details are in `docs/verification/f-audit.md`.
