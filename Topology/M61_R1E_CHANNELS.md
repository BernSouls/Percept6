# M61 / R1.e — THE SCORE DECOMPOSED INTO ITS CHANNELS

Source: `work/tools/m61_r1e_channels.py` → `Topology/m61_r1e_channels.json`.
**14,365 s = 3 h 59 min**, 32 DEV queries × 8 candidates = 256 pairs, one alignment each.
**Mass: PRE-4a, clique OFF.** Every number here is the SAME alignment the earlier reads used; this
read only records what the score was already made of.

## THE FINDING

| channel | within-query AUC | note |
|---|---|---|
| **score** | **0.7513** | the mean of the measured terms |
| **node_query** | **0.7090** | coverage of the query's nodes |
| **node_stored** | **0.7037** | coverage of the stored view's nodes |
| **edge** | **0.6190** | the whole edge term |
| `place` | **not measured, 256/256 pairs** | see below |
| `n_mapped` | 0.6852 | the baseline |

**The score does not contain the place term on the shipped configuration.** `place` is `None` on
**100% of the 256 pairs**, so `measured_mean` runs over **three** terms and the score is
`(node_query + node_stored + edge) / 3` — verified exactly: recomputing that expression reproduces
`score` on 256/256 pairs to 1e-6. Example pair (apple/1 vs apple/5): `0.5790 + 0.4050 + 0.0704 = /3`
→ **0.3515080323883517**, the shipped number to the last bit.

### Why this matters more than any AUC

1. **The node-coverage channels dominate.** `node_query` and `node_stored` alone carry AUC **0.7090**
   and **0.7037**, i.e. **two thirds of the score is literally "how many nodes got mapped"**, on each
   side. The `n_mapped` baseline (0.6852) is not a control that the score beats — it is nearly a
   *restatement* of the score's own content.
2. **The edge term — the thing this mission has spent STEP 4a and STEP 4c on — is 0.0704 of 0.3515,
   i.e. 20.0% of the score**, and alone it scores **0.6190**. Even at 69.05% of its own term, the two
   all-pairs kinds can move at most that fifth of the number.
3. **The place term is absent**, so `SOURCE_FRAME_PLACEMENT`'s 15.06% of graph edges and the entire
   per-slot place decomposition contribute **nothing** to the shipped score. R1.c's denominator
   correction and R5's plan to include `place` in the 4c role table are therefore about a channel
   that is **inert on this configuration** — which must be stated before any 4a-after read is
   interpreted, because compressing edge kinds cannot move a channel that is a fifth of the score
   while two-thirds of it is untouched coverage.

## What this does NOT say

* It does not say the edge term is worthless: **0.6190 is above chance** and the 4a/4c work stands.
* It does not say coverage is the right signal: **coverage is trivially matched by an object with
  many nodes**, and `n_mapped` at 0.6852 with a score at 0.7513 is the measured size of that worry.
* It does **not** establish that `place` is broken. It is **unmeasured in the M61 harness** — the
  M61 read tools called `joint_mcs` **without `dense_wiring`**, so `place` came back `None` on every
  pair. **This was a harness defect, not a configuration fact**: `PLACEMENT_DENSE_FIELD` and
  `PLACEMENT_DENSE_JOIN` are already **ON** by default (`parameters/_text.py:3854-3855`); the shipped
  scorer (`work/tools/m58_scorer.py:179`) passes `dense_wiring` and gets a real place term. The
  "dark by default" framing in this file is **removed** (M62 / F1). The place channel is re-measured
  under the fixed harness in M62.

## The one-line summary for the ledger

> **The shipped score is 2×(node coverage) + 1×(edge), divided by three. The place term is absent, the
> edge term is a fifth of the score, and the AUC the mission has been quoting (0.7513) is dominated by
> two channels that measure how much of the object got mapped.**
