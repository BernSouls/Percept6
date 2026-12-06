# M61 / R5 — THE REAL 4a-AFTER. Pre-registered BEFORE any clique-ON read.

The 4a fix (`Binder._material_clique`, k-NN union plus a divergence floor) has been shipped inert
since STEP 4, and `M61_STEP4C_MEASURE.md` §5 states the reason it must be **measured, not assumed**:
the kinds the clique compresses are the two that carry **83.2% of the edge credit**, while the kinds
that clear chance are worth **0.91%**. Compressing the dominant kinds could raise or destroy the
score, and only a read can say which.

## What is swept

**K ∈ {4, 6, 8}**, `MATERIAL_DIVERGENCE_FLOOR` **off (0.0)** — the floor is a separate question with
its own parameter and it is not confounded with the neighbour count here.

**Start with K = 6.** K = 4 and K = 8 run **only if K = 6 is ambiguous** (see the ship rule). This is
one heavy job at a time (R4), and each read is a full re-alignment because the clique changes the
graph the aligner sees.

## Metrics, fixed now

1. **within-query AUC** (the primary), and its **object-clustered** bootstrap CI.
2. **top-1 on both denominators** (rankable and all), plus margin-robust at 0/0.005/0.01.
3. **per-channel AUC** — `node_query`, `node_stored`, `edge`, `place` (R1.e's four).
4. **per-kind NORMALISED AUC** — credit per mapped pair, not raw share (R1.f), so a kind that loses
   volume without losing efficiency is visible as such.
5. **rejection** — blank frame, absent truth, all-impostor.

## The ship rule

**K ships only if, against the pre-4a baseline:**

* the within-query AUC improves, **with an object-clustered CI excluding zero**; **AND**
* blank-frame and absent-truth rejection do **not** degrade.

Both are required, and a **tie is a retirement** (the STEP 6 rule's own words: a tie is a
retirement). "Ambiguous" means the K=6 CI straddles zero — in which case K=4 and K=8 are read, and
if **all three** are ambiguous the clique **retires with that reason and a test**, and the shipped
default stays `MATERIAL_CLIQUE_KNN_K = 0`.

**R3 binds it:** no kind is dropped or down-weighted by this. The clique limits *which* edges of a
kind are emitted; it never removes a kind, and the pre/post per-kind table proves it kind by kind.

## Mass version and comparison

Every number from this read is labelled **mass: post-4a (clique ON, K=n)**. It is compared with
R1's **re-labelled pre-4a** numbers **by object-clustered CI**, never by point estimate alone, and
never across the two mass versions without the label.

## Cost, stated before the run (R4)

Measured rate on this box: **~66 s/pair** for one alignment with kind-level charging (R1.e's
measurement), and the 4a *baseline* walk took 856 s for 32 objects.

| read | pairs | projected |
|---|---|---|
| **K = 6**, 32 queries × 8 | 256 | **≈4.7 h** |
| K = 4 (only if ambiguous) | 256 | ≈4.7 h |
| K = 8 (only if ambiguous) | 256 | ≈4.7 h |

**Every read is >4 h and under the 6 h stage limit**, so each runs whole. They run **one at a time**,
each staged, and the projection is printed again at launch against the free memory.

## Then 4c again, on the post-4a mass

After the chosen K, STEP 4c **repeats** on the post-4a mass, and this time it **includes the PLACE
term** — the gap R1 showed: `SOURCE_FRAME_PLACEMENT` is 15.06% of graph edges and is scored inside
`place`, so a per-kind role table that omits it is describing 81.2% of the graph, not all of it.
