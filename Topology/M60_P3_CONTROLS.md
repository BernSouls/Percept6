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
