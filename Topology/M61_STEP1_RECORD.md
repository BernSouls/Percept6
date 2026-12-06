# M61 / STEP 1 — CORRECT THE RECORD

## What was wrong, and whose fault it was

My M60 finding was: *"the shortlists contain the query object itself, so the truth's image IS the
query's image and colour's 1.0000 is a self-match leak; node_stored 0.871 and edge 0.826 are
inflated by the same leak."*

**That is wrong on every count, and the error was in one file I wrote.**

`work/tools/m60_p3_colour.py` compared `LB.image_path(..., view="000-000")` on both sides. It
never asked the harness what a query is. The harness says:

* `work/tools/m58_labels.py:89` — `QUERY_VIEW = "090-022"`
* `work/tools/m58_read.py:148` — the query is `LB.query_path(corpus, q)`
* `work/tools/m58_read.py:217` — galleries are enumerated only over
  `000-000, 045-000, 066-117, 066-243`

**A query is never a stored image.** The 090-022 view is a *different photograph of the object*
from every stored view, and there is no identical image anywhere on either side of a scored pair.

## The fair colour number — corrected tool, same 8 queries, same rule as the arm

`work/tools/m60_p3_colour.py` now uses `LB.QUERY_VIEW` for the query and the candidate's **best
of the four stored views** — the identical aggregation rule the multi-view arm uses, so the two
numbers are comparable.

| query | truth rank | top candidate |
|---|---|---|
| apple/1 | 3/8 | apple/8 (0.6701 vs 0.6049) |
| car/1 | 2/8 | car/6 (0.6343 vs 0.6210) |
| cow/1 | **1/8** | cow/1 (0.6557) |
| cup/1 | **1/8** | cup/1 (0.7743) |
| dog/1 | 2/8 | dog/7 (0.6391 vs 0.5595) |
| horse/1 | 3/8 | dog/4 (0.6956 vs 0.5964) |
| pear/1 | 3/8 | pear/8 (0.5658 vs 0.5468) |
| tomato/1 | 5/8 | tomato/2 (0.6003 vs 0.5105) |

**colour-only: top-1 0.2500, AUC 0.7857** — chance 0.125, 8 objects, gallery 8.

## What that means, beside the graph

| arm | top-1 | AUC |
|---|---|---|
| colour histogram alone (fair) | 0.2500 | 0.7857 |
| graph, one stored view | 0.2500 | 0.6250 |
| **graph, four stored views** | **0.7500** | **0.8929** |

Three things follow, and they are uncomfortable for the graph rather than flattering:

1. **Colour alone matches the one-view graph at top-1 and beats it on AUC** (0.7857 vs 0.6250).
   At one stored view, the multi-kind graph was not extracting more identity than a colour
   histogram.
2. **Colour alone does not match the multi-view graph** — 0.2500 vs 0.7500 at top-1, 0.7857 vs
   0.8929 at AUC. The gain the view set produces is real and is not colour's.
3. The multi-view gain happens **across a 90-degree change (090-022 -> 045-000/066-0/066-243)**,
   with **no identical image anywhere**, so it cannot be explained by image identity.

## The claims WITHDRAWN

From `Topology/M60_P3_CONTROLS.md`:
* §1 "A SELF-MATCH LEAK IN THE EVALUATION PROTOCOL" — withdrawn in full. There is no leak in the
  protocol.
* "(c) Does colour alone already match the full graph? ... its 1.0000 is a self-match leak" —
  withdrawn; the answer is 0.2500 / 0.7857.
* the sentence "It also explains a number the mission has carried since M58 without examination:
  `node_stored` = 0.871 and `edge` = 0.826 per-term AUCs are computed on the same self-containing
  shortlists" — **withdrawn**. Those per-term AUCs are not inflated by image identity.

From `Topology/M60_P3A_RULE.md`:
* "The known confound, stated before the read: the shortlists contain the query object itself
  (the leak PART 3b measured)" — withdrawn.
* The table of "truth's best-stored view" remains **valid and is now the stronger statement**: the
  truth's best view is `045-000` (5), `066-243` (2), `066-117` (1) and **never** `000-000` (0). It
  was never evidence of a leak, because the query is at 090-022 and cannot equal any stored view.

From `Topology/M60_P10_STATUS.md`:
* the row "is the candidate protocol clean? | **No** — the shortlist contains the query object"
  becomes **"Yes — query 090-022 vs stored views only (M61 STEP 1 corrected this)"**;
* the row "does colour alone match the graph? | No — its 1.0000 is a self-match leak" becomes
  **"No — colour is 0.2500 / 0.7857 against the multi-view graph's 0.7500 / 0.8929"**.

## No test pins the old claim

`grep` over `tests/` for `self_match`, `self-match` and `leak`: **no matches**. The claim lived
only in reports and one tool, both corrected here.
