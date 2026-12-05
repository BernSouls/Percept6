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
| `1a3d42e` | PART 2a: `work/tools/m60_features.py` + `Topology/m60_features.json`: 18 node classes, 10 edge types |
| `cd47a47` | PART 2b DIAGNOSIS: root cause of the three dead contour edge kinds found and recorded (`Topology/m60_part2b_root_cause.json`); no behaviour change |
| `3d4ae09` | PART 2b RULE pre-registered BEFORE the read (`Topology/M60_PART2B_RULE.md`) |
| (PART 2b fix) | family fix + post-run gate; 6 tests, 3 of which fail on old code |

## PART 2b — the diagnosis, in full (this is the finding of the mission so far)

The three edge kinds `CONTOUR_CONTINUITY`, `ORIENTATION_JUNCTION`, `CURVE_CONTAINMENT` were never
emitted by any view. Cause is a **three-link chain**, each link measured:

1. **`_ORIENTATION_FAMILY_CLASSES` omitted `ORIENTATION_SEGMENT`** (`lenses/v2.py`). On 7 of 8 DEV
   class views every Orientation detection is a SEGMENT, so `orientation_representatives()` returned
   `{}`. FIXED (rule item 1). Verified: representatives go 0 -> 6 on cow.
2. **The Orientation lens is thinned ~300x between emission and the graph**: the gabor branch returns
   ~1300-1900 detections (classes `ORIENTATION_GABOR`, `ORIENTATION_RICH_12_5`), but `v1_kept`
   holds **6** Orientation detections on cow and **0** on the other 7 views. `surround_suppress()`
   (non-max within one kind, `THETA_SURROUND_SUPPRESS`) is the standing suspect and is NOT yet
   confirmed. NOT FIXED.
3. **Contour needs >=2 linked segments** (`len(chain) < 2` -> skip) and the lens can only join via
   the binder's `ORIENTATION_CONTINUITY`/`CURVATURE` edges over the survivors of (2). With 6
   survivors or 0, no component reaches 2. NOT FIXED.

So the family fix is **necessary and not sufficient**: Contour emitted 0 nodes after it, and the
pre-registered rule says that outcome is reported, not dressed up. Extra fact this mission: a view
whose Orientation count is 0 does NOT get Contour/Junction skipped, because the declared-input gate
only asks whether `by_k["Orientation"]` is non-empty *at any point in the run* — Orientation
detections DO reach it on the first step. After the fix the post-run gate reports
`Contour:RAN_EMPTY`/`Junction:RAN_EMPTY` instead of silence.

**Regression safety:** the graph is byte-identical before/after the fix on cow (813 nodes, 13233
edges, same per-kind histogram) because nothing new could reach a component of 2. So the fix cannot
move a recognition number until link (2)/(3) is opened, which is why it is pushed ON with movement
stated as ZERO (R1 satisfied: verified correct, movement stated).

`tests/test_m60_part2b_orientation_family.py`: 6 passed; 3 of them FAIL when the SEGMENT entry is
removed (verified by reverting the tuple in place). 4 failures elsewhere in the suite
(`test_m31_wire` x2, `test_m35_bag` x1, `test_section_b` x1, `node-null profile lacks ... X`) are
**pre-existing on clean HEAD `3d4ae09`**, verified by running them with my change stashed.

## Next

PART 2b remainder: decide link (2)/(3) — whether to open the orientation thinning (a representation
change needing its own pre-registered rule) or retire Contour/Junction/CurveComplex and their three
edge kinds with a stated reason. PART 2c: `Onset` (8 nodes) / `Orientation` (6 nodes) calibrate or
state exactly how scored. Then the per-class true-vs-impostor AUC arms.
