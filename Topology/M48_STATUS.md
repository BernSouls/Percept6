# M48 STATUS — the ledger

One line per item: status, evidence, SHA. Updated and pushed after every step.
A STUB is anything the shipped path does not reach with its flag ON, or whose test only exercises its
own helper. **BUILT** below always means the five-part contract: (i) reachable with the flag ON,
(ii) integration test — ON moves a real pair score, OFF bit-identical, with a mutation check,
(iii) a printed demo on a real pair, (iv) declared flag + cache key + bundle + registry + flip test,
(v) committed and pushed.

| item | status | evidence |
|---|---|---|
| A(a) clean tree; hygiene test on tracked files | **BUILT** | `tests/test_m32_design.py` (`git ls-files`), `b91d396` |
| A(b) illuminant in linear light — **SHIPPED ON** | **BUILT** | `parameters/_text.py:3620` (default `"1"`), `perception/filters.py:82`; `tests/test_m48_illuminant.py` 4/4; five pins now `0.331838419 / 0.307705067 / 0.412821131 / 0.290705973 / 0.296342617` (ordering same-object > same-class > cross-class kept); 13 cells margin −0.0004 |
| B1 surround-Weber + separate absolute level channel | **BUILT** (primitive + registered class) | `perception/pooling.py`; `tests/test_m48_pooling.py` 10/10; reached by the shipped path through the seed (below) |
| B2 interior gate + coverage | **BUILT** | `perception/pooling.py` gate/cover/`GATE_FLOOR`; `tests/test_m48_pooling.py`; the seed uses `interior=None` (the interior field is not yet passed to the matcher) |
| B2 **stored at build time** (a stored view needs no live graph) | **BUILT for the side payload** | `Side.pool`/`Side.pool_cover` filled in `placement_matcher.build_side` (flag-gated), carried by `placement_side_cache`; `tests/test_m48_side_pool.py` 4/4: disk hit returns the same populations, stored == live, flag off pools nothing. **NOT BUILT** for the npz object record (`matching/placement_records.py`) |
| B3 soft population sums, chance-corrected, abstention | **BUILT** (+ `population_overlap_matrix`) | `core/population.py:population_overlap_matrix` matches the pairwise function to 0.0 on 54 pairs, 200×200 in 0.02 s |
| B3 per-axis discrimination on real views / learned axis weights | **NOT YET** | "unrelated ≈ 0" is refuted (0.62–0.79); real place pairs median 0.688 |
| B4 place scale from the place's own record | **PARTLY** | `pooled_signature` reads `place["scale"]`; the seed feeds it `spacing_by_node` because the record does not carry a `sigma` yet |
| **C `_SEED`: pooled similarity creates candidate pairs** | **BUILT** | `matching/placement_pool.py` wired at `matching/placement_matcher.py:869`; `Side.place_of_node` added (`:445`); flags `PLACEMENT_POOL_SEED/_FLOOR/_ALPHA/_TOP/_Q`; `tests/test_m48_seed_slice.py` 3/3 (OFF == pin, ON moves, constant-comparison mutation moves it back) |
| C L2/L3/L4 full signatures, entry points E1, E3, E4 | **NOT YET** | L2 exists in `perception/pooling.py` and is reachable through the seed; L3/L4 and the content/mask/dense entry points are not wired |
| D frame pooling | **NOT YET** | |
| E ablation ladder | **NOT YET** | |
| F matcher-vs-door loss localisation | **NOT YET** | |
| G S1/S3/S5/S6/S8 | **NOT YET** | |
| H the read (n ≥ 80) | **NOT YET** | |
| I ship (suite in two orders) | NOT YET | |

## The slice, measured (`Topology/results/m48_seed_demo_{on,off}.json`)

Five pinned pairs, shipped sparse path, illuminant ON:

| label | OFF (seed) | ON (seed) | movement | seed cells opened per direction |
|---|---|---|---|---|
| same-object | 0.331838419 | 0.330147493 | −0.001691 | 1337 |
| same-class apple | 0.307705067 | 0.308906070 | +0.001201 | 2653 |
| same-class cup | 0.412821131 | 0.414452603 | +0.001631 | 3837 |
| cross-class cup | 0.290705973 | 0.288778069 | −0.001928 | 4960 |
| cross-class car | 0.296342617 | 0.294210028 | −0.002133 | 5901 |

Ordering holds with the seed on. The mechanism flows end to end — cells the kernel had at zero are
opened and the score moves — but at pin level the seed is **not yet a gain**: it lowers the
same-object score slightly. It stays behind its flag; the read (Step 9) decides.

## Decision rules in force

* A verified bug fix ships ON with its movement stated. The illuminant fix is now ON.
* A new measured-positive mechanism turns ON only if k=1 AUC or MRR beats arm A with the paired CI
  excluding zero and the five pins keep same-object > same-class > cross-class.
* Ablation rungs: keep a rung if it adds ≥ +0.02 AUC with the paired CI excluding zero.
* Pins bit-identical with a flag OFF; every flag in the cache key and the bundle.
* The seed's floor is RELATIVE: a cell must beat `PLACEMENT_POOL_SEED_Q` (99th) percentile of that
  pair's own overlap, with `PLACEMENT_POOL_SEED_FLOOR` (0.60) as an absolute backstop. An absolute
  floor alone opened 70 % of a 2.7-million-cell rectangle (median overlap 0.688).

## Step 2b — the reading is stored, and the seed is cheap (`Topology/M48_STATUS.md`)

`Side.pool` / `Side.pool_cover` are built in `placement_matcher.build_side` when
`PLACEMENT_POOL_SEED` is on, carried by the disk payload, and reused by the seed. Measured on the
pinned same-object view: `build_side` with the pool **2.9 s** for 1606 places, a second call a disk
hit with an identical reading; the seed's per-pair repooling is gone. Flag off: nothing is pooled and
the side is what it always was (the three pin files pass: 20 passed).
