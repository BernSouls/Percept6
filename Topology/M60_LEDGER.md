# M60 LEDGER — SHA + what landed + what is next

Branch `arena/d3dc82c4-percept6`. Updated at every step; pushed with every commit.
Read this FIRST after any reset: it says exactly what exists and what does not.

## State at session start

- Base: `c436bab` (M58 complete: default objective `chance_corrected`, 0.625 vs 0.281 on the
  FRESH development read).
- **A reset happened** (third one). Local commits from the prior session were lost; origin held
  `c436bab`, which is the M58 tip. Nothing from M60 existed. Restored to origin per R0.
- Environment rebuilt: `.venv` (numpy 2.4.6, scipy, pillow, pytest) + corpus re-fetched via
  `Topology/fetch_corpus.py --fetch` (8 classes x 10 instances x 41 views verified).

## Log

| SHA | what landed |
|---|---|
| `d41d361` | `Topology/M60_LEDGER.md` opened |
| `e4d5f21` | PART 1a: bundle re-frozen (sigma `matched`, digest `6cba58e75f66`); 6 tests |
| `2901080` | PART 1b: M58 headline relabelled DEVELOPMENT; design + chance 1/8 stated; digest `7b7d2456` |
| (PART 2a) | `work/tools/m60_features.py` + `Topology/m60_features.json`: 18 node classes, 10 edge types |

## Next

PART 2b/2c: contours + boundaries (CONTOUR_CONTINUITY / ORIENTATION_JUNCTION / CURVE_CONTAINMENT)
and the two uncalibrated classes (Onset, Orientation); the per-class AUC arms.
