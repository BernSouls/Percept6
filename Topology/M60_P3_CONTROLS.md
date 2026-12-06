# M60 / PART 3b — THE CONTROLS: edges vs nodes, which kinds carry identity, and colour alone

Two things here, and the first one matters more than the second.

## 1. A SELF-MATCH LEAK IN THE EVALUATION PROTOCOL

**The shortlist contains the query object itself.** At one stored view (`--views k1`,
`000-000`), the truth's image is then the query's OWN image, and every self-comparing
similarity returns its maximum.

Measured on the colour arm (the only arm that compares raw pixels, so the only one where the
leak is total):

| pair | histogram intersection |
|---|---|
| apple/1 x **apple/1** (the query itself) | **1.0000** |
| apple/1 x apple/5 (same class, another instance) | 0.5196 |
| apple/1 x cup/1 (different class) | 0.3041 |

Truth median 1.0000 against best-impostor median 0.7974, on 8 of 8 queries.

**This is not a colour finding. It is the protocol.** It also explains a number the mission
has carried since M58 without examination: `node_stored` = 0.871 and `edge` = 0.826 per-term
AUCs are computed on the same self-containing shortlists.

**What is done about it here:** the leak is KEPT (the arm must rank the same candidate set as
the full arm — removing it from colour alone would make colour harder and the graph easier,
which is the direction that manufactures a favourable comparison) and REPORTED, with the
self-free numbers beside it. Fixing the protocol means changing the candidate construction,
which changes every historical number, so it belongs to a pre-registered rule and is flagged
here rather than slipped in.

## 2. The re-scored control arms

`work/tools/m60_p3_controls.py` re-scores the read's own recorded terms. The integrity check
runs FIRST: the four recorded terms must reproduce the recorded score. Measured on the
available rows: `max |sum(terms)/4 - score| = 0.000000`. The ablation is therefore exact, not
approximate — no graph is rebuilt, no alignment re-run, and the queries/candidates are
identical by construction.

Arms: `full`, `nodes_only`, `edges_only`, `place_only`, `no_edge`, `nodes_edges`.

Status: **awaiting the reference read** (`Topology/m60_p3_ref_rows.jsonl`). The reference read
is 8 DEV queries (one per class) x 8 candidates x 1 view at the measured 136 s/pair — 1.69
wall-hours at 2 workers — and its per-query checkpoints are being pushed as they land, so the
control table can be filled from whatever has completed.

## Why the controls are cheap and PART 3a is not

PART 3b is almost entirely re-scoring, which is why the directive's "ablation-reuse lever"
holds: five arms for the price of one read plus a 3-second colour pass.

PART 3a (multi-view: store 4 views/object and take the best view per object) is a genuinely
NEW retrieval arm over 4x the view-pairs — the read runner's own estimate is 6.76 wall-hours
for one arm at `--views` = all four. It is staged, not launched alongside anything else,
because one heavy job at a time is the memory budget (3.9 GB, two cores).

---

# MEASURED — 8 DEV queries (one per class), 8 candidates, one stored view

Reference read: `Topology/m60_p3_ref_rows.jsonl` (8/8 queries, `chance_m57` /
`chance_corrected`, frozen copy, 2 workers, ~55 min). Reconstruction check
`max |sum(terms)/4 - score| = 0.000000`, so every arm below is an exact ablation of the
measured terms.

| arm | terms kept | top1 | mean rank | AUC |
|---|---|---|---|---|
| **full** (shipped) | the recorded score | 0.2500 | 3.625 | 0.6250 |
| **nodes_only** | node_query, node_stored | **0.3750** | **3.000** | **0.7143** |
| **no_edge** | node_query, node_stored, place | 0.3750 | 3.250 | 0.6786 |
| **nodes_edges** | node_query, node_stored, edge | 0.1250 | 3.500 | 0.6429 |
| **edges_only** | edge | 0.1250 | 4.625 | 0.4821 |
| **place_only** | place | 0.0000 | 4.375 | 0.5179 |

chance = 1/8 = 0.125. n = 8 queries, so every one of these is 8 numbers and no confidence
interval is claimed; the object count and gallery size are stated so nobody reads a 0.05 as a
difference.

## (a) How much do edges add over node content?

**On this read they SUBTRACT.** Nodes alone: top1 0.3750, AUC 0.7143. Edges alone: top1
0.1250 (= chance), AUC 0.4821. Nodes+edges: top1 0.1250, AUC 0.6429. The full arm sits at
0.2500 / 0.6250.

Ranked by AUC: nodes_only 0.7143 > no_edge 0.6786 > nodes_edges 0.6429 > **full 0.6250** >
place_only 0.5179 > edges_only 0.4821.

Every arm that ADDS edges to nodes lands below nodes alone. That is the opposite of the M58
carry-forward (edge term AUC 0.826 vs node 0.871), and it is the same order of magnitude of
disagreement, so it is not noise from the bigger arm — it is a different answer from a read
that did not have the restored front end.

**What this does and does not establish.** It establishes that at n=8, one view, with the
self-match leak in the candidate set, the edge term is not adding rank separation. It does NOT
establish that edges are useless: `EDGE_TEXTURE_BOUNDARY` and `EDGE_BORDER_OWNERSHIP` are 62k
and 38k of the ~88k edges in the population, so an edge term dominated by two dense pairing
kinds can measure "how many boundary pairs the two views have" rather than where anything
sits — which is exactly what PART 7's k-NN pruning was pre-registered to test. Spearman's
question is not answered here; it is narrowed.

## (b) Which feature kinds carry identity?

`place` alone is at top1 0.0000 / AUC 0.5179 — **above chance (0.5) but carrying no top-1 at
all**. That is the K2 finding (`place` 0.629 per-term) failing to reproduce on the restored
front end, and it is consistent with PART 7's premise: the dense-in-place axes are not yet
wired as scored, coherent slots.

Node content is where the separation is, and both node terms are needed
(`node_query` and `node_stored` separately beat any single one — the harmonic mean of the two
is what the shipped arm charges).

## (c) Does colour alone already match the full graph?

Colour-only reaches top1 1.0000 — **but only because of the self-match leak** (section 1):
the truth's own image is in the candidate set, and histogram intersection against itself is
1.0. The self-free comparison is what the graph should be compared against, and it is:

| | truth vs own image | truth vs best impostor |
|---|---|---|
| colour histogram | 1.0000 | **0.7974** median |

So colour alone separates a view from ITS OWN image perfectly and separates same-class
different-instance views by 0.80 median intersection. Against that, the full graph's AUC of
0.6250 (with the leak also in its favour) is the honest comparison, and the graph is NOT
already matched by colour — colour is simply being asked an easier question by the protocol.

## The honest summary line

At n=8, one view, this read says: **node content carries the separation; the edge term does
not add to it; place carries none of it.** That is a DEV diagnostic with the candidate-leak
caveat attached, and it is the baseline PART 4-8 must move. It is not a verdict on the
paradigm (R2: no reverts, and the edge term is not deleted or down-weighted — R5).
