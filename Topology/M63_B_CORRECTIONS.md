# M63-B — STAGE D CORRECTIONS (B2 root cause + 3 companion fixes)

Tip at writing: post-Stage-D-analysis. Four corrections applied; all re-run and committed.

## 1. Top-1 "all" denominator — FIXED

The Stage D analysis reported `top-1 all = 28/384 = 0.0729`. **384 is the PAIR count, not the
denominator.** The "all" denominator is the number of **query-bins**: each query-bin is ONE
top-1 decision, and absent_truth query-bins count as misses.

| Figure | Denominator | Value |
|---|---|---|
| top-1 rankable | query-bins with truth (45) | **28/45 = 0.6222** |
| top-1 all | all query-bins (48) | **28/48 = 0.5833** |

The 3 absent_truth query-bins are misses on the all denominator. Fixed in
`work/tools/m63_staged_analyze.py` (n_all now counts one per query-bin, not 8 per group).

## 2. ci_object clustering — FIXED (B2 root cause)

**Root cause of B2.** `ci_object` (and all inline object-clusterings) used
`q.split("/")[0]`, which on a query id like `"apple/1"` returns the **CLASS** (`"apple"`),
clustering over **8 classes**. The correct unit is the **full object id** (`"apple/1"`),
giving **16 DEV / 32 CONFIRM** objects.

**Fix applied** (cluster by full object id, `q` not `q.split("/")[0]`):
- `work/tools/m62_metrics.py` — `ci_object` (the shared function)
- `work/tools/m62_m4_analyze.py` — `paired_ci` (M4 RULE 1/2 CIs)
- `work/tools/m62_m5_analyze.py` — `object_clustered_ci` (M5 overall AUC CI)
- `work/tools/m62_m5_stageb_analyze.py` — `obj_ci` (M5 Stage B CIs)
- `work/tools/m63_staged_analyze.py` — `_paired_auc_by_obj`, speedup CI, overall AUC CI

**Re-run results (object-clustered):**

| Analysis | CI | Old (class-clustered, 8) | New (object-clustered) |
|---|---|---|---|
| M4 RULE 1 (place effect) | AUC delta | — | +0.0063, CI [−0.0159, +0.0317] |
| M4 RULE 2 (clique) | AUC delta | +0.0149, CI [−0.0208, +0.0685] | +0.0032, CI [−0.0254, +0.0381] |
| M5 overall AUC | CI | n_objects=8, CI [0.7946, 0.9152] | n_objects=**29**, CI [0.8128, 0.9179] |
| M5-stageb best-of-4 instance | CI | — | [0.8462, 0.9890] (obs 0.9231) |
| Stage D D1a (baseline vs old) | AUC delta | −0.0060, CI [−0.0208, +0.0060] | −0.0032, CI [−0.0159, +0.0095] |
| Stage D D1b accuracy (clique) | AUC delta | +0.0149, CI [−0.0119, +0.0446] | +0.0095, CI [−0.0095, +0.0317] |
| Stage D D1b speed | speedup | 3.69, CI [1.32, 8.15], n=8 | 3.69, CI [1.35, 8.18], **n=16** |
| Stage D baseline AUC | CI | n_objects=8, CI [0.7619, 0.9494] | n_objects=**15**, CI [0.8286, 0.9492] |

**Relabel:** every CI computed before this fix (in prior commits / the old
`m62_m5_analysis.json`) is **class-clustered** and is superseded by the object-clustered
values above. The M5 `object_clustered_ci` n_objects=8 → 29 is the B2 confirmation: the old
CI clustered over 8 classes, not the 32-object CONFIRM pool.

## 3. Speedup 1.2993x → 3.69x — CAUSE

**The discrepancy is a BASELINE slowdown, not a clique speedup.** Comparing old M4 rows
(old kernel) vs new Stage D rows (fixed kernel), per-pair mean times:

| | baseline (K=0) | clique (K=6) | ratio |
|---|---|---|---|
| OLD M4 (old kernel) | 56.1 s | 43.2 s | 1.2993x |
| NEW Stage D (fixed kernel) | 145.6 s | 41.4 s | 3.52x (3.69x object-clustered) |

- **Baseline time +159%** (56.1s → 145.6s): the D15/D17/D19 front-end fixes made the
  full-graph baseline build ~2.6× slower per pair. D15 (CurveComplex `edge_association_strength`
  vs `edge.weight`) forms real multi-node complexes (was degenerate singletons); D17/D19 add
  per-node work. The full graph (K=0) pays this cost on every node.
- **Clique time −4%** (43.2s → 41.4s): the K=6 distance-ranked prune caps the graph size,
  so the per-node cost increase has little effect on the pruned arm.
- **Ratio = baseline/clique** therefore rose from 1.30x to 3.69x.

**Per-object speedups (new, object-clustered mean over 3 bins):**
apple/1 0.69, apple/2 1.08, car/1 1.60, car/2 1.58, cow/1 1.60, cow/2 1.43, cup/1 1.49,
cup/2 1.33, dog/1 1.74, dog/2 1.40, horse/1 1.25, **horse/2 36.81**, pear/1 2.22, pear/2 2.13,
tomato/1 1.36, tomato/2 1.34.

**Fragility:** the object-clustered CI lower bound is **1.3469**, barely clearing the 1.3
gate. The mean is driven by the horse/2 outlier (36.8) and dragged by apple/1 (0.69, where
the clique prune does NOT help). The speedup is **not robust across objects**; the ship
decision on speed rests on a fragile lower bound. State this explicitly in the register.

## 4. D3 — graph-build-only measurement + reduction (stated, not silent)

**Measurement (3 queries, query-graph-only):** 3.2 s/query (optimistic, warm cache).
**Full 16-query BASELINE:** 343.5 s → **21.5 s/query** (reliable steady-state).

**Projection (full scope, nodecounts-only over 384 pairs):** 5 arms × 384 × 30 s ≈ **16 h**.

**Reduction applied:** node counts per class are a property of the **query graph alone**
(the query graph is built from the query image at view 066-063, identical across all 3 bins ×
8 candidates of an object). There are only **16 distinct DEV query graphs**, not 384 pairs.
Measured on 16 query graphs per arm (query-graph-only mode) instead of 384 pairs.

**Cost/reason:** 5 arms × 16 × 21.5 s ≈ **0.5 h** (vs 16 h) — saves ~11 h. The node-count
deliverable is fully captured (candidate-independent). **Not reduced:** the paired scoring
delta, measured separately on an 8-pair subset per arm.

**D3 node-counts result (16 query graphs, totals):**
- D14 / D18 / D23: node counts **identical** to BASELINE (42030) — value-only change; D14
  has no ABSENT-elongation case on DEV queries (confirms B3 bit-identity).
- D21: **structural change** — Contour 641→464, CurveComplex 22→47, Orientation 1584→1217,
  total 42030→41511 (−519). `GRAPH_STAGE6_RELATIONS` geometric grouping reorganizes the
  graph. **Null recalibration REQUIRED if D21 ships ON.**

**D3 paired scoring delta (8-pair subset, harness flags applied for commensurability):**
The first attempt used scores without the harness `MATCH_CORRESPONDENCE` flags, giving a
spurious identical −0.0119 for D14/D18/D23 (flag-mismatch artifact). After applying the
harness flags (matcher=on, charge=off), the deltas are real:

| Arm | mean score Δ (vs baseline OFF) | per-pair |
|---|---|---|
| D14 | −0.0064 | −0.051 on apple/1, 0.000 on 7/8 |
| D18 | −0.0064 | −0.051 on apple/1, 0.000 on 7/8 |
| D21 | −0.0013 | small consistent −0.002 on all 8 |
| D23 | −0.0064 | −0.051 on apple/1, 0.000 on 7/8 |

D14/D18/D23 are **bit-identical on 7/8 pairs** (value-only, query-specific on apple/1),
confirming the "arms default OFF and bit-identical" rule. D21's structural change gives a
small consistent score impact. (8-pair subset — the node-count deliverable is the full
16-graph measurement; the scoring delta is a representative subset.)
