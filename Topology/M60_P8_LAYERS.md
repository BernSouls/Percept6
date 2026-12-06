# M60 / PART 8 — MEASURE THE LAYERS, on the multi-view baseline

Rule first, then the read. The rule is PART 3a's (`9fc8e6d`, pushed before its read): an arm
ships only if separation improves without breaking rejection. That bar is applied here unchanged,
and the baseline is now the **multi-view arm**, because it is the arm that won.

Evidence: `Topology/m60_p8_layers.json`, tool `work/tools/m60_p8_layers.py`.

## The arms, on the SAME 8 multi-view rows (8 objects, 8 candidates, chance 0.125)

| arm | top-1 | mean rank | AUC |
|---|---|---|---|
| **shipped** (`chance_corrected`) | 0.7500 | 1.750 | 0.8929 |
| `nodes_only` | 0.7500 | **1.625** | **0.9107** |
| `no_edge` (nodes + place) | 0.7500 | 1.750 | 0.8929 |
| `edges_only` | 0.3750 | 2.875 | 0.7321 |
| `place_only` | 0.2500 | 4.625 | 0.4821 |

## What the layers do, and what that means

### The edge term still does not add — but on the multi-view arm it no longer SUBTRACTS

On the one-view reference (PART 3b) the ordering was `nodes_only > no_edge > nodes_edges > full`,
i.e. adding edges LOWERED the score. On the multi-view arm `shipped` and `no_edge` are **exactly
equal** in all three statistics, and `nodes_only` is very slightly ahead on AUC (0.9107 vs
0.8929) and mean rank (1.625 vs 1.750); top-1 is identical at 0.7500.

Read exactly: at top-1 — the number that decides retrieval — the edge term and place term move
**nothing**; they separate only among ranks 2-and-below, and they separate slightly WORSE than
nodes alone. `place_only` at AUC 0.4821 is at chance on this arm (it was 0.5179 on the one-view
arm), so the dense-in-place layer is carrying no identity here either.

### Why the layers cannot be pushed further in this harness, stated rather than skipped

The two layers the directive asks to measure — **correspondence (PART 5)** and a **soft floor on
the pair score** — both change the ALIGNMENT, not the recorded terms. A row produced by
alignment A cannot be re-scored into what alignment B would have produced. So:

* PART 5's layer was measured where it can be measured (**exactly**, `95d1010`): 68% of rows
  abstain, the seed matrix changes, and the score is unchanged because PART 4 measured
  `budget_exhausted = True` on 8/8 pairs — the refinement re-solves against the full matrix and
  the seed's abstention never survives.
* A **soft floor** has not been implemented. Implementing it here and reporting a re-scored
  number would be reporting a number from a scorer that does not exist yet.

**The honest conclusion for PART 8: no layer ships, because no layer improves top-1, and the
measured reason is upstream — the aligner's search is budget-bound, so a change to how the search
is seeded or floored cannot change the number it finds.**

## What would make PART 8 measurable (the blocking question, written down)

One bounded experiment settles it and it is NOT the unbounded one PART 4 rejected:

> raise `MATCH_ALIGN_MAX_PAIR_EVALS` from 200,000 to a **specific, finite** value (one that
> completes the scheduled 4 rounds on these graph sizes) and re-measure `budget_exhausted`. If
> the exhaustion disappears and the score moves, then PART 5's abstention has room to act and
> PART 8's layers become measurable. If the exhaustion persists, the aligner's cost is dominated
> by something other than the pair-eval count and the budget is not the lever.

That experiment is one number and a few pairs; it is scoped in the parked list rather than run
here, because everything after it depends on its answer and it should not be improvised at the
end of a session.

## No feature kind was dropped to reach any of these numbers

`nodes_only`, `no_edge`, `edges_only` and `place_only` are *reporting* arms. The shipped
configuration still charges every kind; nothing is deleted, down-weighted or zero-weighted (R5).
The edge term being inert is a measurement about the corpus and the aligner, not a licence to
remove it.
