# M49 STATUS — the ledger

One line per item: status, evidence, SHA. Updated and pushed after every step.
**BUILT** = the five-part contract (reachable with the flag ON, integration test with a mutation
check, printed demo on a real pair, declared flag + cache key + bundle + registry + flip test,
committed and pushed).

## Part 0 — state and engineering debt

| item | status | evidence |
|---|---|---|
| 0a state restored, suite run alone | **DONE** | the worktree had arrived at the base commit `b541c99` carrying **25 modified files / 2218 lines that are not on this branch** (`FE_SUBPIXEL_PEAK_POS`, "[T4/PART1]" edits — a different lineage). They are preserved twice: `Topology/foreign_tree_edits_before_m49.patch` (3562 lines, untracked) and the git stash `foreign T4 edits found in the worktree at M49 start`. The tree was then reset to the branch tip `7bd255f`, the corpus re-fetched (`Topology/fetch_corpus.py`, 6560 images via the `data/ETH-80-master` symlink), numpy/scipy/PIL/pytest reinstalled. |
| 0a suite at M49 start | **DONE, 23 failures, all one cause** | `23 failed, 517 passed, 14 skipped, 4 subtests` in 671 s: every failure was `BundleRefusal` — `code_digest 1477923d2e96` vs `this tree 9c47d4cae764`, i.e. the M48 Step-2b edit to `placement_matcher.py` (in `CODE_MODULES`) was never re-frozen. Re-frozen to **`9c47d4cae7642067`**; the six affected files then read **62 passed, 6 skipped**. |
| 0a hygiene test on tracked files only | **CARRIED OVER from M48 A(a)** | `tests/test_m32_design.py::_py_files` enumerates `git ls-files -z`. |
| 0b registries unified | **PARTLY** | `core/registries.py`: `ClassSchema` (frozen dataclass) + `schema_of(class)` + `registered_classes()` + `registry_drift()` + `range_notes()`. Measured: **69 classes, 10 with a structural disagreement** (all legacy content classes whose cycle entries name axes that `POPULATION_AXES` does not define: CORNER_CONTENT, ILLUSORY_CONTOUR_CONTENT, MOTION_CONTENT, MOTION_POPULATION, ORIENTATION_CONTENT, ORIENTATION_GABOR, ORIENTATION_GABOR_CONTENT, ORIENTATION_RICH_12_5, ORIENTATION_SEGMENT, PEAK_CHAIN). `tests/test_m49_schema.py` 5/5, with the drift set as a snapshot so a NEW drift fails. **Not yet done:** replacing the four module-level dicts with views derived from the schema for the legacy classes (a rewrite of 40+ declarations, a behaviour change, not a refactor). |
| 0b range-vs-bins is NOT drift | **MEASURED** | 51 of 69 classes set a constitutional range that is neither the bin count nor half of it (COLOR_LEGACY `L`: range 12 over 8 bins; CONTOUR `curv0/curv1`: 8 over 9). A detector that called that drift would have failed 51 of 69 classes, so ranges are reported by `range_notes()` as information. |
| 0c duplicate `_relational_agreement` | **RESOLVED: both are live, in different algorithms; nothing deleted** | `matching/alignment.py:419` is the one the shipped pair score calls (`:1312`, `:1321`). `matching/structural_similarity.py:956` is called only from `organization_alignment` (`:1277`, `:1289`), which is called only from inside its own module (`:1593`) and whose entry point `structural_intersection` (`:1515`) is referenced **nowhere** in `matching/`. The structural path is off the shipped matcher, so the second copy is dead-with-its-owner, not dead code next to a live twin: deleting it means deleting that whole retrieval path, which is a scope decision, not a dedupe. Recorded, not removed. |
| 0d dead parameters / orphans census | **NOT YET** | next step; `Topology/m34_audit.py` is the census harness. |
| 0e illuminant ON | **DONE in M48** | `PLACEMENT_ILLUMINANT_LINEAR` defaults to `1`; pins restated in `Topology/M48_REPORT.md` (0.331838419 / 0.307705067 / 0.412821131 / 0.290705973 / 0.296342617); cache invalidated by key (291 graph + 295 side payloads rebuilt). |

## Part 1 — the four gaps, verified in code (read-only)

| gap | exists? | file:line | reaches matcher? | missing wiring |
|---|---|---|---|---|
| **G1** V2 regional texture energy | **REFUTED** | texture is per-node richness only: `perception/rich.py:1346 texture_rich_population`, `:1372 compute_texture_rich`, `:1490 texture_richness`; the one region quantity is an EXTENT of total energy (`perception/rich.py:1100 _region_energy_extent`), not a co-occurrence or a texture gradient | **as a label only**: `matching/category_bridge.py:73 "EDGE_TEXTURE_BOUNDARY": "MATERIAL"` | no pooled texture population on any place; the `TextureBoundary` lens (`lenses/derived_common.py:391`) produces a boundary detection, never a region statistic |
| **G2** V4 curvature-selective population | **REFUTED (stronger than the claim)** | `CURVE_COMPLEX` appears **nowhere** in `matching/` (grep) | **no** | curvature does not enter similarity at all — not as a tuned population, not even as a compared scalar — so the curve complex is computed and then dropped before the matcher |
| **G5** figure-ground into the matcher | **REFUTED** | field computed at `perception/interior_field.py:417 interior_field_for`, consumed at `lenses/v4.py:332 _enclosure_pooled_material` and `perception/fragment_ownership.py:595` | **no**: `interior` has **zero** occurrences in `matching/*.py` | dense nodes carry raw content; gating stops at the lens. (M48 added `perception/pooling.gate`/`cover` for the pooled reading, but the matcher's dense path never passes a field.) |
| **G6** disconnected chain | **CONFIRMED** | (a) dense content: `DENSE_FIELD` in `matching/joint_mcs.py`, `matching/placement_frontend.py`, `matching/placement_join.py` → reaches the matcher; (b) `SURFACE_PATCH`: **zero** references in `matching/`; (c) `CURVE_COMPLEX`: zero; (d) junction/contour relations: `JUNCTION` in `matching/alignment.py`, `matching/relation_frame.py` → reach the matcher | (a) yes, (b) no, (c) no, (d) yes as relations | the four pipelines never combine: a place's matched signature is the kernel's orientation/scale response plus (optionally) colour and dense content — surface material and the curve complex are computed and never read |

## What is next, in order

1. 0d census (`Topology/m34_audit.py`), delete or record each orphan, counts before/after.
2. Part 2: per-axis same-object vs different-object AUC on ≥16 queries / 8 classes with a 200-shuffle
   control, axis ranking, then axis weights fitted on 40 objects and evaluated held-out.
3. Part 3: loss localisation on pear/2, pear/3, dog/5, tomato/1, tomato/2, car/10 with the shipped bag
   door shortlist (S=8).
4. Parts 4–8: the combined place signature (W6) is the centre of gravity — it is the wiring G6 shows
   is missing, and it is what makes W1/W2/W5 reachable rather than parallel.
