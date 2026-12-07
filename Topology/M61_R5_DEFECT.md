# M61 / R5 — THE 4a FIX WAS INERT TWICE OVER. Both causes found, fixed, and guarded.

Discovered while checking that the K=6 read would be meaningful at all — **before** any 4a-after
number was taken. Nothing measured under the inert build is analysed anywhere.

## Defect 1 — the neighbour list held EDGES, not PARTNER NODES

`Binder._material_clique` built

    near.setdefault(a, []).append(i)     # i is the EDGE INDEX
    near.setdefault(b, []).append(i)

and then took `idxs[:k]`. So a node kept the first **k edges touching it**, not its k **nearest
neighbours**. Because these emitters are all-pairs, any node with a handful of partners kept **all**
of them, and only the highest-degree nodes were pruned.

**Measured:** on `apple/1` at `000-000` the emitted census was **byte-identical at K=0 and K=6** —
38,571 edges both ways.

**Fixed:** the map is keyed by node and holds **distinct partner nodes**; the kept set is the
**unordered pair union** (an edge survives when *either* endpoint names the other among its own k
nearest), which is what A1 requires and what the docstring always claimed.

**After the fix, on the same image:**

| kind | K = 0 | K = 6 | removed |
|---|---|---|---|
| TEXTURE_BOUNDARY_EDGE | 9,247 | **912** | **90.1%** |
| BORDER_OWNERSHIP_EDGE | 6,523 | **1,106** | **83.0%** |
| *all edge kinds* | 38,571 | **24,819** | 35.7% |

That is the "56.1% of the edge term in two all-pairs kinds" target finally being touched.

## Defect 2 — the graph cache did not know the clique existed

`MATERIAL_CLIQUE_KNN_K` prunes edges **inside the binder**, so two different K produce two
different graphs. Neither it nor `MATERIAL_DIVERGENCE_FLOOR` was in `_FRONTEND_SWITCHES`, so the
cache key was identical for every K.

**Measured:** with a warm cache the instrumented `_material_clique` was **entered ZERO times** — the
binder never ran, and the cached graph was served instead. `switch_suffix()` was verified identical
for K=0 and K=6.

**Fixed:** both parameters are declared in `_FRONTEND_SWITCHES`. The key now moves with each, so a
graph built at one K can never be served at another.

## Why the original 7 guards passed

They asserted **symmetry**, **order-independence** and the **k≤0 identity** — never that k
**prunes**. A helper that removed nothing satisfied all seven. Three guards are added and each was
verified RED against the defect it exists for:

| guard | mutation | result |
|---|---|---|
| `test_k_actually_prunes_a_dense_graph` | restore the edge-index prune | **5 failed** |
| `test_a_star_is_the_case_the_union_rule_keeps_whole` | same | **failed** |
| `test_the_graph_cache_key_moves_with_the_clique_parameters` | drop the param from `_FRONTEND_SWITCHES` | **failed** |

The **star** case is asserted deliberately: in a star every leaf's only neighbour is the hub, so
every leaf names it and the union keeps all 20 spokes. That is the union rule working, **not** a
failure to prune — I briefly misread it as the same bug and it is now pinned as documented behaviour.

## What this costs and what it does not

* **No 4a-after number existed before this fix**, so **nothing is invalidated**: the reads that were
  taken (4a-BEFORE, 4c, 5b/5c, R1.e) all ran with the clique OFF, where the off path is bit-identical
  and unaffected by either defect.
* **The 4a-BEFORE read stands** as the pre-4a mass. `M61_STEP4C_MEASURE.md` is already labelled that
  way (R1.a).
* **R5 can now be run**, and its numbers will mean something for the first time.
