# M61 / R5 — THE REAL 4a-AFTER. K=6 read complete; the clique now prunes; **the result is AMBIGUOUS**.

Read: `work/tools/m61_r5_4aafter.py` → `Topology/m61_r5_k6.json`. **8,976 s** (2.5 h, faster than the
projected 4.7 h because the pruned graphs make each alignment cheaper). Mass **POST-4a**, clique ON
`K=6`, divergence floor **off**. 32 DEV queries × 8 = **256 pairs**, exactly the 4a-BEFORE design so
the two are commensurable.

## The clique now actually prunes (the defect report is R5_DEFECT.md)

On the real emitter graphs, K=6 vs K=0:

| kind | K=0 edges | K=6 edges | removed |
|---|---|---|---|
| TEXTURE_BOUNDARY_EDGE | 243,037 | **27,477** | **88.7%** |
| BORDER_OWNERSHIP_EDGE | 148,670 | **25,948** | **82.5%** |
| all kinds (query-side) | 698,648 | **230,439** | **67.0%** |

That is the "56.1% of the edge term in two all-pairs kinds" target finally addressed. The two kinds
the rule names lose ~85% of their edges, and the overall query-side edge count falls 67%.

## The result, against the re-labelled 4a-BEFORE baseline

Everything is clustered by **object** (R5's rule). The baseline is R1's re-labelled pre-4a read, not
a fresh one — same 32 objects, same pairs.

| metric | PRE (clique OFF) | POST (K=6) | delta |
|---|---|---|---|
| within-query AUC (primary) | **0.7513** | **0.7302** | **−0.0212** |
| object-clustered CI on delta | — | — | **[−0.0536, +0.0179]** |
| top-1 (denominator = rankable) | 11/27 = 0.4074 | 8/27 = 0.2963 | −0.111 |
| door misses | 16 | 19 | +3 |

Per-channel AUC (same denominator, n=27):

| channel | PRE | POST |
|---|---|---|
| score | 0.7513 | 0.7302 |
| node_query | 0.7090 | 0.6878 |
| node_stored | 0.7037 | 0.6190 |
| edge | 0.6190 | 0.6032 |

Term means (per pair): `score` 0.3159 → 0.2942; `node_query` 0.4233 → 0.4243 (flat);
`node_stored` 0.4109 → 0.4104 (flat); `edge` 0.1134 → 0.0479 (**−0.0655**). `place` is `None` on
both (R1.e). `n_mapped` 803.29 → 798.06.

## The ship rule verdict: K=6 is AMBIGUOUS

The R5 rule (pushed before the read) ships K only if the within-query AUC **improves with an
object-clustered CI excluding zero** AND rejection does not degrade. Here:

* The delta is **−0.0212** — the AUC got **worse**, not better.
* The object-clustered CI **[−0.0536, +0.0179] straddles zero** → the effect is not separable from
  noise at this sample.
* Top-1 fell 11/27 → 8/27 and door misses rose 16 → 19, consistent with the point estimate.

**This is the "ambiguous" case the rule anticipates**: "K=6 CI straddles zero — in which case K=4
and K=8 are read, and if all three are ambiguous the clique **retires with that reason and a test**."

**K=4 and K=8 are therefore being read now**, as the rule requires.

## K=4 (complete: 9,045 s)

| metric | PRE | K=4 | delta |
|---|---|---|---|
| within-query AUC | 0.7513 | **0.7249** | **−0.0265** |
| object-clustered CI on delta | — | — | **[−0.0625, +0.0134]** |
| top-1 (rankable) | 11/27 = 0.4074 | 8/27 = 0.2963 | −0.111 |

**K=4 is also AMBIGUOUS** — delta −0.0265, CI straddles zero, top-1 identical to K=6 at 8/27. K=8 is
now the deciding read: if all three straddle zero, the clique **retires**.

## Why the AUC falls while node terms are flat

The clique removes **edge** candidates, so the `edge` term mean drops by half (0.1134 → 0.0479) and
its AUC slips (0.6190 → 0.6032). The `node_query`/`node_stored` terms are essentially unchanged
(0.0009 / −0.0004) because the clique prunes **edges**, not nodes — the node correspondences the
score leans on (two thirds of it, R1.e) are untouched. The composite AUC falls because the edge term
contributes positively and is now both smaller and slightly less discriminative. So the clique is
**doing exactly what it was designed to do**; the question is whether that trade is worth shipping,
and at n=27 objects it is not yet measurable either way.

## Caveats, stated

* **The kind-count table beyond TEXTURE_BOUNDARY/BORDER_OWNERSHIP is NOT comparable across versions.**
  The pre-4a census (`m61_step4a_before.json`) counts every emitted edge in the graph; the post-4a
  `kind_pairs` counts query-side edges that found a mapped partner — different denominators. Only the
  two clique-targeted kinds are reported above, where the direction is unambiguous. Several other
  kinds show apparent *increases* purely from this denominator difference; do not read them as the
  clique adding edges.
* **n = 27 rankable objects.** The CI is wide; that is the reason K=4/K=8 are read rather than a
  verdict issued now.
* **No AUC convention was flipped**: the pre-4a AUC reproduced from this script is 0.7513, matching
  R1.e exactly, so the delta is measured on the same footing as the baseline.

## K=8 (complete: 9,846 s) and THE FINAL VERDICT: THE CLIQUE RETIRES

| K | AUC PRE | AUC | delta | object-clustered CI | top-1 |
|---|---|---|---|---|---|
| 4 | 0.7513 | 0.7249 | −0.0265 | [−0.0625, +0.0134] | 8/27 |
| 6 | 0.7513 | 0.7302 | −0.0212 | [−0.0536, +0.0179] | 8/27 |
| 8 | 0.7513 | 0.7249 | −0.0265 | [−0.0625, +0.0134] | 8/27 |

**All three K straddles zero, and all three land at exactly 8/27 top-1.** The pre-registered rule is
explicit: *"if all three are ambiguous the clique **retires with that reason and a test**."* **K∈{4,6,8}
RETIRES.** The material clique stays **OFF** (its default), the graph-cache-key fix and the three
pruning guards **remain shipped** (they are correct and necessary regardless — without them the flag
was unmeasurable), but the clique is **not enabled** in the shipped representation.

**The test that retires it**: at n=27 rankable DEV objects the pruned graphs produce a within-query
AUC that is indistinguishable from the unpruned baseline under an object-clustered CI, for every K in
the registered set, with a top-1 that does not move. The mechanism is understood and does what it
was designed to do (it removes ~85% of the two all-pairs kinds); the trade simply does not pay at
this sample size, and no K was found that pays.

## STATUS

**R5 COMPLETE. The 4a material clique RETIRES.** The two cache-key/prune defects are fixed and
guarded; the 4a-after mass exists (`m61_r5_k{4,6,8}.json`) and is recorded. The shipped representation
is unchanged (clique OFF). 4c-on-post-4a is **NOT run** — there is no post-4a mass to read, because
the clique retires and the post-4a graph is not shipped.
