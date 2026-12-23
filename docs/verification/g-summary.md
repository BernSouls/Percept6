# Build G — binder deletion, multi-object FIT, warp/orbit (2026-12-23)

Command (repo root, fresh cache outside the repo):

```
.venv/bin/python scripts/pc_eval_build_g.py --eth-path /tmp/ETH-80-master \
  --cache-dir /tmp/pc_eval_g_cache --size 128 --per-category 3 --workers 2
```

ETH-80 in `/tmp` (not committed). Place maps pre-warmed into the same
fresh cache (192 views, parallel ×2). Machine-readable numbers:
[`g-results.json`](g-results.json).

## 1. Binder deleted

- `orchestration/binder.py` deleted (`git rm`). `graph/build.py` rewritten
  binder-free, preserving the mint choreography m70 consumes:
  `subgraph.anchor_of_node`, sidecar `node_positions`, `g.sigs`
  (landmark/corner/junction/T/vertex/termination/border_ownership flags).
  `subgraph.edges` is now empty — matching never read it.
- The deleted binder's BEND/JUNCTION pattern edges are regenerated locally
  inside `lenses/v2.py:JunctionLens` (3τ-cell grid; identical candidate set).
- Zero non-doc imports of `orchestration.binder` remain (docstring mentions
  only). `graph/cache.py` source list is now `("concept_graph.py",)`.
- Fingerprint vs pre-deletion (recipe, `eth_1_1_base_128x128.png`):
  **identical** — 2162 nodes, 1546 anchors, 2076 node_positions, 2162 sigs,
  det 1449/1038, T-junctions 2, vertex junctions 15 (edges 24721 → 0).
- `load_view` timing (same view, ×2 runs): before **51.118s / 50.397s** →
  after **42.209s / 40.217s** (~19% faster).
- Legacy binder tests retired: `test_m58_f8_edges`,
  `test_m61_step4a_clique`, `test_m62_clique`, `test_m63_d20_surface_grouping`,
  `test_m60a3_topology` deleted; binder sections removed from
  `test_m57_endstop_strength`, `test_m64_phase2_3_edge_slots_curve`,
  `test_build_a1_contracts`. m60a3's folded-attribute position invariant is
  transplanted behaviorally into `tests/test_build_g_warp_orbit.py`
  (against `graph/build.py:_remember_position`).
- C1 real stability: **5 passed**, numbers identical to F3b (90° drift
  median/mean/p90/max 0.000, within-2px 1.0000; 0.7× within-2px 0.9467).

## 2. Multi-object FIT calibration (objects 1–3, CONFIRM 4–6 disjoint)

Split: FIT = objects 1,2,3 of all 8 categories (24 objects, `eth_{1..8}_{1,2,3}`);
CONFIRM = objects 4,5,6 of all 8 categories (24 objects). `maps/` dirs
excluded; objects 7–10 unused. Exactly these IDs are in `g-results.json`.

- Pairs: 144 same-instance (all variant pairs) + 96 same-category
  **different-object** hard negatives (apple1-vs-apple2 class the F3b
  single-object fit never saw) + 192 seeded cross-category = 432 coverage
  pairs; **567,066** candidate pairs for the dustbin curve.
- Temps: **BOUNDARY 0.2090, COLOUR 0.2551, SURFACE 0.2928, STRUCTURE 0.0241**
  (F3b single-object: 0.2401 / 0.2676 / 0.3228 / 0.0217 — the STRUCTURE
  temperature is stable across fits, not a single-object artifact).
- Coverage LLR (10 knots): **−0.964 → +0.992**. Dustbin LLR (10 knots,
  `c_out=0.0`, all feasible candidate pairs): **−0.334 → +0.565**.
- Fitted scales/temps written into `matching/m70/contracts.py`
  (`V2_FIT_STATUS = "fitted_build_g_multi_object_2026-12-23"`).

## 3. Top-1 retrieval on CONFIRM (query = base, 24 queries/condition)

v2 = calibrated coverage+dustbin LLR profile, `c_out=0.0`. Margin =
pos_mean − neg_mean. BAG = unstructured bag-of-places chamfer.

| turn | COMBINED | BOUNDARY | COLOUR | SURFACE | STRUCTURE | BAG |
|---|---|---|---|---|---|---|
| base→rot90 (inplane) | **1.000** (0.580) | 1.000 (0.578) | 1.000 (0.580) | 1.000 (0.598) | 1.000 (0.604) | 1.000 (0.463) |
| base→warm cast | 0.625 (0.269) | 0.750 (0.187) | 0.458 (0.159) | 0.875 (0.314) | 0.917 (0.229) | **0.917** (0.223) |
| base→090-022 (oop) | 0.250 (0.117) | 0.042 (0.034) | 0.250 (0.128) | 0.083 (0.105) | 0.167 (0.038) | **0.292** (0.077) |

Honest read: the structured v2 matcher ties BAG on rot90 (with a larger
margin) but does **not** beat BAG top-1 on the warm or out-of-plane turns.
The real 90° out-of-plane turn is hard for every method (best = BAG 0.292).

## 4. Bounded local warp + orbit_depth (single before/after, flag-gated)

`match_pair(local_warp=True, orbit_views=...)` — defaults off; legacy path
bit-identical. Warp arm on CONFIRM:

| turn | top1 base → warp | margin base → warp | median residual global → warped |
|---|---|---|---|
| rot90 | 1.000 → 1.000 | 0.580 → 0.573 | 1.59px → **0.83px** (norm 0.0162 → 0.0085) |
| 090-022 | 0.250 → 0.250 | 0.117 → 0.108 | 3.24px → **2.39px** (norm 0.0336 → 0.0248) |

Warp cuts residuals ~26–48% but does not change retrieval top-1 (COLOUR
alone improves 0.250 → 0.375 on oop; combined unchanged). `orbit_depth`
on v2 geometry: inplane positives observable_frac **0.000** (degenerate
same-view pair abstains correctly); oop positives 0.053 (mostly abstains —
never fabricates observable z=0.0). Verdict: keep behind the flag
(default off); residual machinery works, retrieval gain not demonstrated.

## 5. Label-conditioned channel correlations (the leakage test done right)

Channel-score |corr| by true pair label (pooled inplane/warm/oop turns):

| stratum | n | BND↔STR | BND↔SURF | COL↔SURF |
|---|---|---|---|---|
| cross-category | 1512 | 0.267 | 0.134 | 0.173 |
| all cross (incl. same-cat diff-obj) | 1656 | 0.302 | 0.257 | 0.297 |
| same-category different-object | 144 | 0.114 | **0.745** | **0.567** |
| same-instance | 72 | 0.965 | 0.970 | 0.841 |

Cross-category: all decorrelated — no leakage. Same-instance correlations
are dominated by turn difficulty (every channel drops together on oop),
not leakage. **BOUNDARY↔SURFACE within-class coupling persists** on
same-category pairs (0.745; both read log-luminance in the same disk, plus
a category-difficulty confound). COLOUR↔SURFACE 0.567 same-category only.

Base→warm readout shift (scale-normalized mean |Δ| of mean readouts):
**COLOUR 0.729 ≫ SURFACE 0.279 > BOUNDARY 0.181 > STRUCTURE 0.102** —
COLOUR absorbs the cast, STRUCTURE is most stable, as predicted.
Colour abstention (slot-7 > 0.5): warm mean 0.051 (max 0.29); other
variants 0.000. `vote_conflict` on positives: inplane 0.32, warm 0.35,
oop 0.69.

## 6. Rotated motifs: KEPT (verdict reversed vs F3b note)

FIT motif keys: 3363. |LLR| median 0.329, p95 1.572, max 2.027 (not ~0 —
park=False). Decisive strata:

- base→inplane same-instance mean Jaccard **0.846** (|LLR| median 1.02)
  vs cross-object base→base **0.185** → rotated motifs separate.
- base→oop same-instance 0.214 vs cross 0.191 (|LLR| median 0.021) →
  out-of-plane motif strata ~uninformative; the PAVA curve assigns ≈0
  there, so no explicit parking is needed for oop either.

The F3b single-object observation (base:rot90|same 0.314 < base:base|cross
0.321) does **not** reproduce at multi-object scale. **Verdict: keep
rotated motifs in default scoring; do not park.**

## 7. Post-affine residuals (CONFIRM base→090-022 positives)

plane 0%, **smooth_depth 95.8%**, occlusion_discontinuity 4.2%;
residual-norm median **0.0328**, p90 0.0645 (F3b: 79.2% / 20.8%, 0.040 /
0.090). Better calibration → tighter alignment.

## 8. Errata / notes

- **BAG warm recomputed.** `place_features` marks abstained COLOUR rows
  NaN by design (F3: `colour[7] > 0.5`); `evaluation.bag_score` did not
  exclude non-finite channel slices, so warm BAG scores NaN-poisoned on
  13/24 warm candidate maps (top1 artifact 0.000). Fixed in Build G
  (finite-slice averaging; identical numerics without abstentions;
  regression test in `test_build_g_warp_orbit.py`). The warm condition was
  recomputed with the fixed scorer — COMBINED warm reproduced **exactly**
  (top1 0.625, margin identical), confirming only BAG changed:
  BAG warm top1 = **0.917**.
- Tests this build: new `tests/test_build_g_warp_orbit.py` (11 tests);
  46-file battery 263 passed (1 B3 hygiene failure from the new orbit
  handler's broad `except` — narrowed, re-verified); post-contracts
  targeted suites 134 passed; C1 5 passed.
