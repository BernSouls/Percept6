# MISSION 37 — finish Mission 36

Branch `arena/c316ca3a-percept6`, from `5bdf652`. M36's `MISSION36_REPORT.md` stands as
written; this report extends it and does not rewrite its claims. Every line names the Build or
E/F item it answers. Flags are off by default; the door's arithmetic and the matcher's scoring
are untouched.

Everything below was measured in this working tree. Result files:
`Topology/results/placement/m37_{build,census,credited,e1,e2,f1}.json`; the joined record file
is `data/placement_records_m37.npz` (320 cells, 75.0 MB, 169,436 places + 359,379 dense nodes).

---

## D4 — the descriptor reads the joined population

- **D4 (done)** `matching/placement_bag.describe(rec, edges, population=)`: `"places"` (default,
  the shipped call) and `"joined"`. Same blocks, same committed bin edges (`placement_edges.
  EDGES_PATH`, unchanged file), **no new channel**: the joined path only concatenates the
  record's own `dense` rows into the eleven blocks that measure colour-at-a-node and
  node-layout (`ab1 ab2 L1 scale radial d2 orient` and the two marginal blocks). `key eig resp
  cfg` stay places-only, because a dense node carries no lens, no eigenvalue ratio, no detector
  response and no K=24 configuration row — stated, not hidden.
- **D4 (test, red on revert)** `tests/test_m37_mission.py::test_d4_corrupting_one_dense_node_
  changes_the_descriptor` corrupts 200 dense rows of one cell (content replaced, position
  shifted by 40 px) and requires **≥ 4 of the joined blocks to move**, while every places-only
  block stays bit-identical.
- **D4 (flag-off pin)** `test_d4_places_only_descriptor_is_bit_identical_to_the_committed_
  records`: for apple/1, cup/1, car/8 the places-only descriptor **sha256 equals the value
  measured at `5bdf652`** from the committed records (e.g. apple/1
  `13518c0b…a75289`), and `population="joined"` on a record with no dense rows **raises**
  `BagRefusal` naming `PLACEMENT_DENSE_FIELD`.
- **D4 (measured δ, apple1-035-045, joined − places-only, Hellinger)**: ab1 .1253, ab2 .0913,
  L1 .1490, scale .5020, radial .2087, d2 .1285, orient .1461; `key eig resp cfg` 0.0 exactly.

## D5 — the product carries the layer, or refuses loudly

- **D5 (done)** `placement_recognise.recognise()` and `placement_gallery.build_gallery()` carry
  the dense layer when `PLACEMENT_DENSE_FIELD` is on: the gallery records the layer's census
  (`n_dense`, `n_missing`) and the query side keeps it.
- **D5 (test, the one the mission asked for)**
  `test_d5_a_silently_dropped_layer_is_refused` builds a record file whose cells have the
  `dense` key **removed** with the flag ON, and requires `BundleRefusal` naming
   `PLACEMENT_DENSE_FIELD` and the count `1 of 1`. A shipped path that dropped the block in
  silence would pass this test — which is why the refusal is the acceptance criterion.
- **D5 (test)** `test_d5_gallery_and_query_carry_the_layer`: 2 cells, `cells_with_dense == 2`,
  gallery `n_missing == 0`, `n_dense > 0`.

## D6 — no shipped behaviour is reachable only from `Topology/`

- **D6 (done)** the two behaviours M36's harness owned now live in `matching/`:
  `placement_joined.build_cells(jobs, out_npz, …)` (a jobs list from the caller, resumable
  per-cell cache) and `placement_join.join/spaces_only/explain_zero_dense`. `Topology/m37_
  joined.py` is a thin driver: it builds no descriptor and defines no score.
- **D6 (test)** `test_d6_no_shipped_module_imports_the_harness` walks `matching/ core/
  perception/ lenses/` and fails on any `from|import Topology`; `test_d6_a_moved_function_goes_
  red` **plants** such an import in `matching/placement_bag.py`, shows the same check goes red,
  and restores the file — the mechanism the mission asked for, verified by making it fire.
- **D6 (test)** `test_d6_the_record_path_the_door_needs_lives_in_matching`.

## C2 — place→place relations are in the GRAPH

- **C2 (done)** `placement_join.join(..., place_payload=side.payload)` copies every payload
  `SOURCE_FRAME_PLACEMENT` relation into the graph **unchanged** — same endpoints, same type,
  same exact `PlacementVector` (stored in `subgraph.dense_vectors[e]`), i.e. in the **source
  place's own frame**. `placement_frontend.cell` passes the payload, so the joined graph a
  graph reader sees is the one the matcher scored.
- **C2 (measured, 4 frames at 035-045)** place→place `SOURCE_FRAME_PLACEMENT` edges in the
  graph: apple1 **4,551**, apple10 **1,691**, apple2 **4,981**, apple3 **2,697** — each equal
  to the payload size, and every one carries a source-frame vector with `source_scale > 0`.
- **C2 (measured, place degree split)** payload places only, `place_place | dense | all`
  (mean / zero count):
  apple1 19.002/0 | 2.929/151 | 21.931/0 · apple10 8.606/0 | 2.387/173 | 10.992/0 ·
  apple2 20.711/0 | 2.459/161 | 23.170/0 · apple3 10.235/0 | 1.970/206 | 12.205/0.
  **No payload place is isolated in either column.**

## D1/D2-style census — nodes by class, edges by type, before and after

**before → after** (035-045, layer off → on):

| frame | nodes | edges | zero-degree nodes |
|---|---|---|---|
| apple1 | 1506 → **2953** | 2686 → **13227** | 763 → **289** |
| apple10 | 1732 → **2882** | 3088 → **9396** | 949 → **566** |
| apple2 | 1702 → **2900** | 3128 → **12763** | 799 → **326** |
| apple3 | 1644 → **2724** | 2725 → **9440** | 905 → **387** |

- **nodes by class (apple1)**: 21 lens classes before; after, the only new class is
  `DENSE_FIELD` **1447** (apple10 1150, apple2 1198, apple3 1080) and **not one existing class
  changes its count** (Blob 261, BoundaryArc 222, TextureBoundary 86, … identical).
- **nodes by class (apple10)**: `DENSE_FIELD` 1150 added to 1732 existing nodes; again no
  existing class moves.
- **edges by type and endpoint-class pair**: only three types are added, all of them the
  layer's — `DENSE_IN_PLACE` 1378 (apple1), `DENSE_PROXIMITY` 4612, and the copied
  `SOURCE_FRAME_PLACEMENT` 4551. Every pre-existing type keeps its exact count
  (`TEXTURE_BOUNDARY_EDGE` 1133 before and after, `CO_LOCATED` 285, …). By endpoint-class
  pair the new edges are `DENSE_FIELD|Blob 574`, `|BoundaryArc 658`, `|CornerPoint 146`,
  `DENSE_FIELD|DENSE_FIELD 4612`, and the payload's `Blob|Blob 1279`, `BoundaryArc|Blob 979`,
  `Blob|BoundaryArc 993`, `BoundaryArc|BoundaryArc 1047`, `CornerPoint|*` 205.

## Build 5 — every zero-degree place has a named, counted reason

- **Build 5 (done)** `placement_join.ZERO_REASONS = (no_dense_in_region, dense_in_region_taken,
  frame_refused, other)` and `explain_zero_dense(...)`; `other` is **0 on all four frames** and
  the four reasons **sum exactly to the zero-dense degree count** (100 % accounted for, asserted
  in `test_c2_zero_dense_places_are_explained`).
- **Build 5 (measured, places with no dense neighbour)**:

| frame | payload places | no dense in region | dense in region taken | frame refused | other | total |
|---|---|---|---|---|---|---|
| apple1 | 479 | 73 | 71 | 7 | 0 | 151 |
| apple10 | 393 | 108 | 28 | 37 | 0 | 173 |
| apple2 | 481 | 74 | 76 | 11 | 0 | 161 |
| apple3 | 527 | 142 | 43 | 21 | 0 | 206 |

- **Build 5 (the frame repair)** where `frame_refused` was a reason, the places were given a
  frame by the **existing** fallback provider: the tree's own multiscale ladder
  (`placement_edges.node_frames_multiscale`, kept for M12 reproduction), tried after the
  keypoint estimator and the 7×7 field both refused. Recorded like the field provider (a
  negative window), counted as its own bucket: it supplied **8 / 1 / 2 / 2** frames on
  apple1 / apple10 / apple2 / apple3, and the residual frame-less places fell from 12/38/13/24
  to **4 / 37 / 11 / 22** (of 479 / 393 / 481 / 527 payload places). The refusals those places
  cause among dense nodes fell with it: apple1 69 → **44**, apple2 24 → **15**, apple3 44 → **42**,
  apple10 213 → **212**.
- **Build 5 (why 479 places against the mission's 518)** — the two numbers are different
  populations on the same frame. The **place-lens node count** is 518 (every graph node whose
  lens is Blob/BoundaryArc/CornerPoint); the **payload place count** is 479 (the places the
  shipped `placement_edges.build_edges` actually emitted a relation for). The difference is
  **39**, and **29 of those 39 have no frame from any provider** — a place with no frame emits
  no `SOURCE_FRAME_PLACEMENT` relation, so it is counted by the lens and absent from the
  payload. The other 10 are places whose frame exists but whose partners all fell outside the
  matcher's radius. On apple10 the same split is 658 lens nodes vs 393 payload places (265
  missing, 251 of them frame-less), which is the honest ceiling of the payload on that object.
  M36's 518 was the lens count; the 479 is the payload count; both are right.

## A2, A3, B2

- **A2 (done, behind a flag)** `parameters.BOUNDARY_COMPLEXITY_PARTICIPATION` (default **False**)
  makes `perception.observation_2d._polyline_shape_invariants` return the **participation ratio**
  of the 12-bin axial direction marginal instead of the clipped turn total. Measured on three
  shapes: circle turn 1.0000 → PR **0.8889**; straight line turn 1.0000 → PR **0.0833**;
  zigzag turn 11.2572 → PR **0.2455**. The turn total gives a circle and a straight line the
  same value (1.0000, its clip) — the M36 diagnosis, reproduced; the ratio separates them by
  10.7×. Test: `test_a2_participation_ratio_flag_switches_the_measure`.
- **A3 (state the sample)** the 640-cell anchor gate was **not** re-run this mission; it needs
  the anchor corpus and would burn the single evaluation's budget. The sample it stands on is
  the M36 run (640 cells = 80 objects × 8 views), and nothing in M37 touches the anchor
  estimator (`FE_SUBPIXEL_GABOR_ANCHOR`, the Gabor bank, the anchor subpixel rule are all
  untouched — the M37 diff touches only dense/join/bag/records code paths behind flags). This
  is stated as a **gap**, not as a pass.
- **B2 (measured)** pooled coarse activity (isf 0) under translation of the image: Spearman-free
  Pearson r of the shifted response against the response of the shifted image = **0.9989 (1 px),
  0.9961 (2 px), 0.9931 (3 px)**, n = 4 frames (`/tmp/m37_b7ac.json`). 4 frames is thin; the
  numbers are reported as a stability statement, not a rate.

## Build 7 — the dense field itself

- **7(a) object vs background rate**: 12 ETH-80 frames, **object 32.947 nodes / 1000 px vs
  background 6.754 / 1000 px → ratio 0.205**. The background rate is under a quarter of the
  object rate, so the mission's trigger for finding a noise mechanism does **not** fire; no
  noise mechanism was invented. Per-frame object rates 18.6–73.4 (cars highest — their edges are
  high-contrast), background 3.5–8.8.
- **7(b) isoluminant colour frames**: a red|green frame with **identical** luminance mints
  **133 nodes** (frame coverage 0.196) and a blue|yellow isoluminant frame **224** (0.352);
  a pure-luminance control mints 494. **Before the fix the red|green frame minted 16** — the
  numerator was the centre-surround of each opponent channel separately, whose sign cancels on
  an isoluminant edge. The fix (`perception/local_difference.act_col`) takes the centre-surround
  of the **signed** opponent plane for the numerator while the denominator stays the surround of
  `|plane|` (the local *amount* of colour). Measured on the old numerator: `frac > tau` was
  **0.0000** on all three synthetic frames, which is why colour edges minted zero. Real cells
  after the fix: apple1 1447 nodes (frame coverage 0.888, object coverage 0.987), cup1 1842
  (0.883 / 0.865). Test: `test_b7b_colour_activity_sees_an_isoluminant_edge`.
- **7(c) redundancy inside a place**: bin widths `w_ab = 0.0211`, `w_L = 0.1031`; of the 1247
  nodes that sit in a place holding ≥ 2 nodes, **877 (70.33 %) have a neighbour within one bin
  width of their own content** (200 such places on apple1-035-045). The dense layer is
  three-quarters redundant **inside the descriptor's own bins** — the number that explains the
  evaluation below.

## Build 8 — the door stays whole, and the extra edges cost what they cost

- **Build 8 (exactness)** with the layer ON, the door reads `placement_join.places_only(...)`,
  which returns the **pre-join graph** (`Subgraph.pre_join`), not a filtered copy — filtering
  the joined graph is *not* enough, because the join also puts the 4,551 payload place→place
  edges into the graph and the door credits them (measured once at 0.2261 against 0.3554).
  On the same three pairs the score is **identical to the flag-off score**:
  0.355384757062, 0.341092531714, 0.482507976071 — **max diff 0.0**, and the flag-on path is
  *faster* (24.9–33.2 s vs 34.9–57.9 s).
- **Build 8 (read-only share)** fed the JOINED graph instead, on the same three pairs:

| pair | score, joined graph | score, places-only | Δ | credited edges | touching dense | share |
|---|---|---|---|---|---|---|
| apple1-035-045 / apple1-022-000 | 0.204967 | 0.355385 | −0.150418 | 2647 | 523 | **19.8 %** |
| apple1-035-045 / apple2-035-045 | 0.199979 | 0.341093 | −0.141114 | 2627 | 528 | **20.1 %** |
| cup1-035-045 / cup2-035-045 | 0.269543 | 0.482508 | −0.212965 | 5473 | 1274 | **23.3 %** |

- **Build 8 (score with those edges excluded)** the joined graph minus the dense nodes' edges
  (payload place→place relations kept): **0.211888 / 0.207139 / 0.277187**. Removing every
  dense-touching credited edge recovers only **+0.0069 / +0.0072 / +0.0076** of the loss, so
  **the loss is the payload place→place edges, not the dense nodes** — the door treats 2,647
  credited relations as evidence that two views agree, and every place→place relation is
  another chance to disagree. This is a numbering of why the door must read the places-only
  view, and it is *not* a change to the door.

## E1 — the evaluation (run once, after the builds)

Setup: 80 objects, 4 views, reference `000-000`; cells `022-000`, `035-045`, `045-180`; the
committed bin edges; class-level AUC with the own object excluded; object-clustered CI, 10,000
resamples, seed 20261118; the statistic is M35's `_class_auc`, unchanged.

**F2 (stated beside every number below): these are M35's statistic applied to a different node
population — an M35 number plus a population-identity offset, not a new matcher.**

Sanity check: the places-alone arm reproduces the M35 baseline —
**0.8058 / 0.7910 / 0.7832** against M35's 0.806 / 0.791 / 0.783.

| view | population | ALL AUC | CI | COLOUR | LAYOUT | SHAPE |
|---|---|---|---|---|---|---|
| 022-000 | places | 0.8058 | [0.7713, 0.8371] | 0.7276 | 0.7764 | 0.7776 |
| 022-000 | **joined** | **0.8130** | [0.7781, 0.8444] | 0.7403 | 0.8372 | 0.7776 |
| 035-045 (hard) | places | 0.7910 | [0.7554, 0.8237] | 0.7375 | 0.7385 | 0.7132 |
| 035-045 (hard) | **joined** | **0.7918** | [0.7546, 0.8261] | 0.7448 | 0.7888 | 0.7132 |
| 045-180 (hard) | places | 0.7832 | [0.7486, 0.8143] | 0.7278 | 0.6546 | 0.7343 |
| 045-180 (hard) | **joined** | **0.7912** | [0.7559, 0.8237] | 0.7398 | 0.7098 | 0.7343 |

- **E1 verdict: the bar is NOT cleared at either hard view.** The bar was "joined CI lower bound
  above the places-alone point estimate at both hard views"; 035-045 gives 0.7546 < 0.7910 and
  045-180 gives 0.7559 < 0.7832. The gains are **+0.0008 (035-045)** and **+0.0080 (045-180)**,
  i.e. 2 % and 23 % of one CI half-width (0.034 / 0.036). At the easy view the gain is +0.0072
  with a CI that also contains the places-alone estimate.
- **E1 mechanism, named with numbers**: the change is real but it lands in ONE block group and
  is diluted by the descriptor's own averaging.
  (i) **LAYOUT is where the layer pays**: +0.0503 at 035-045 (0.7385 → 0.7888) and +0.0552 at
  045-180 (0.6546 → 0.7098), the largest movement of any group at both hard views.
  (ii) **COLOUR barely moves**: +0.0073 / +0.0120, because the added nodes are **70.33 %
  redundant inside the descriptor's own bins** (7c) — 1447 dense nodes against 518 places land
  in bins that are already occupied, and the block vectors are Hellinger-normalised, so the
  *shape* barely changes (measured mass ratio joined/places **0.991** on the thinnest decile).
  (iii) **SHAPE and CFG are unchanged by construction** (0.7776 → 0.7776, 0.7132 → 0.7132):
  the layer carries no lens, no eigenvalue ratio and no configuration row, so two of the
  descriptor's groups cannot respond at all. `ALL` averages 22 block similarities across 7
  groups, of which 2 are pinned and 2 more move by < 0.013 — so a +0.050 group improvement
  arrives at `ALL` as +0.001 to +0.008. That is the ceiling: **not** content instability across
  views, **not** a wrong place attachment (place degree `place_place` zero count = 0 on every
  frame) and **not** an unregistered edge frame (all 4,551 payload vectors carry a finite
  source-frame direction and a positive source scale).

## E2 — thin objects

- **E2 (result: the regime is EMPTY)**: with `< 40` places the subset has **0 of 80** objects;
  the thinnest object carries **368** places, the median **519**. There is no thin-object regime
  in this record set, so no AUC is reported for it (`m37_e2.json`, `note`).
- **E2 (stated substitute, n = 8 thinnest = lowest decile, 368–412 places)**: occupancy
  **before 368–412 nodes → after 1272–1732 nodes (×3.30 to ×4.20 nodes per place)**, yet the
  number of **non-zero descriptor blocks is 11 before and 11 after** and the total block mass
  ratio is **0.991**. The descriptor is **saturated**, not sparse, at 368 places: adding three
  to four nodes per place redistributes mass inside blocks that are already non-empty. That is
  the same mechanism as E1(i)/(ii) seen from the other end, and it is why "fill the empty
  histogram" was not available to the layer.

## F1 — quantile vs range bin edges

F1 replaces the quantile edges with **equal-width range edges over the quantile file's own
span** (ten bins per block, same blocks):

| view | places (range) | joined (range) | joined − places |
|---|---|---|---|
| 035-045 | 0.8072 | 0.8070 | −0.0002 |
| 045-180 | 0.8010 | 0.8117 | +0.0107 |

The joined population is **sensitive to the ruler**: under range edges its advantage at
045-180 survives (+0.0107, larger than under quantile edges) and at 035-045 it vanishes
(−0.0002, against +0.0008 under quantile edges). The places-alone arm also moves (0.7910 →
0.8072, 0.7832 → 0.8010), which is the ruler doing its work, not the layer. No bar was attached
to F1.

## F3 — the matcher's contribution stays unmeasured

- **F3**: nothing in M37 measured what the matcher contributes; the pair scores above are
  Build 8's exactness and loss accounting only. `Topology/results/placement/m35_pairs.jsonl` is
  **intact** (`git status` clean for that path).

## Gates

- `python -m pytest -q -p no:cacheprovider`, whole tree: **338 passed, 6 skipped, 3 failed,
  4 subtests passed in 289.8 s.** The three failures are all in `archive/Topology/
  test_placement_m3.py` and all of the same kind — `ModuleNotFoundError: No module named
  'Topology.placement_arms2'`, the same for `placement_cacheclosure_m5`. **Neither module
  exists at `5bdf652`** (`git ls-tree 5bdf652 -- Topology/placement_arms2.py` is empty), so
  those three are pre-existing reds that import code absent from the tree; no M37 change
  touches them.
- `tests/test_m36_dense.py` + `tests/test_m37_mission.py`: **28 passed in 67.5 s** — the 14
  M37 tests (D4 corruption, D4 pin, D5 layer-carried, D5 silent-drop refusal, D6 import
  isolation, D6 moved-function-goes-red, C2 graph edges, C2 degree split, C2/5 zero-dense
  reasons, A2 flag, B7b isoluminant colour) and M36's 14, unbroken.
- The bundle was **re-frozen after the last code edit**
  (`python -m matching.placement_bundle --refreeze`): `code_digest`
  `881a71321b0d83b24b90dcd748b432ac4ec66e4264e827319a696a16691590dc`, and a fresh
  `compute_code_digest()` reproduces it (`match True`).
- **Flags off, 0 diffs**: the places-only descriptor is **bit-identical** to the value measured
  at `5bdf652` from the committed records (D4 pin test, three objects, sha256 equal), the place
  rows rebuilt with both flags off are **array-equal** to the committed cells (apple/1 474
  places, cup/1 773, `xy` exact), and a flags-off record carries **no `dense` key**.
- `Topology/results/placement/m35_pairs.jsonl` was restored with `git checkout --` after the
  pytest runs and is **unmodified**.
- `data/placement_records_m37.npz` (75 MB) is **not** added to git: it is regenerable with
  `python Topology/m37_joined.py --build`, and `.cache/placement_m37/` holds the per-cell
  records it is assembled from.

---

## One paragraph: what connects now, what the dense field covers, whether E1 cleared

**Places connect to each other and to their content.** Before M37 a place had **degree 0** in
the graph (M36: 518 places, 0 of 2,686 edges); now every payload place has on average 8.6–20.7
place→place neighbours (zero isolated places on all four frames, 1,691–4,981 such edges in the
graph, each carrying its source-frame vector) plus 2.0–2.9 dense neighbours, and the dense
field itself is an arc-consistent lattice of 2,982–4,612 proximity edges per frame. **The dense
field covers the recognisable frame at 0.88–0.89 and the object at 0.87–0.99, at 32.9 nodes /
1000 px on objects against 6.8 on background (ratio 0.205)**, and it now sees colour on an
isoluminant edge (133 and 224 nodes against 16 before the fix). **E1 did not clear**: the
joined population improves `ALL` AUC by +0.0008 at 035-045 and +0.0080 at 045-180, with CI
lower bounds 0.035 below the places-alone point estimate at both hard views, and the reason is
numbered — the layer pays in LAYOUT (+0.050 / +0.055), is 70.33 % redundant inside the
descriptor's own bins so COLOUR moves only +0.007 / +0.012, and cannot touch SHAPE or CFG at
all; `ALL` averages 22 blocks and delivers 2–23 % of one CI half-width. **The single next
repair** is therefore not more nodes but a *different statistic over them*: give the descriptor
a group that measures the dense field's **structure** (the lattice's own local geometry — the
scale/radial/orientation marginals over dense nodes only, already computed and currently
diluted into 512 places) and let `ALL` weight LAYOUT and that group by their measured gain,
rather than averaging a layer that two of seven groups cannot see.
