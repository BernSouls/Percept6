# M61 / STEP 5b — THE REGISTERED RULE, MEASURED ON THE DEV PAIRS

Rule: `M61_STEP5B_RULE.md` (committed and pushed **before** any code or number here).
Read: `Topology/m61_step5b_dev.json`, 64 pairs, one alignment each, all four charges read from
that one alignment.
Instrument: `work/tools/m61_step5b_dev.py`, analysed by `work/tools/m61_step5b_analyse.py`.
An earlier run of this read is **VOID** — see `M61_STEP5B_VOID.md`.

## The conditions (R5)

* 8 DEV queries, gallery 8, **chance 1/8 = 0.1250**.
* **7 of 8** queries have their truth object in the gallery.  `apple/2`'s shortlist does not
  contain `apple/2` at all, so it cannot be ranked and is excluded from the rank table — every
  figure below is over the **7** queries that can be ranked.
* Every pair is a genuine cross-view comparison: query `090-022`, candidate `000-000`,
  **0 identical image pairs** (verified before the run and asserted by the tool).
* 64 pairs × 4 charges, **one alignment each** — the arms are commensurable by construction.

## The result

| arm | top-1 (7 rankable) | AUC | r(score, mapped) | ρ(score, mapped) |
|---|---|---|---|---|
| `off` (= `keep_zero`) | **0.5714** | **0.8647** | +0.779 | +0.771 |
| `delete` (rejected) | 0.4286 | 0.8321 | +0.652 | +0.582 |
| **`exclude` (the rule)** | **0.2857** | **0.7519** | +0.623 | +0.548 |

`keep_zero` is identical to `off` to the last digit — the measured confirmation of the recorded
reason it was rejected: carrying an abstention at zero credit while the mass stays full changes
nothing at all.

Truth ranks, per query, in that order (`off` / `delete` / `exclude`):

    apple/1   7 / 4 / 2
    apple/3   1 / 1 / 1
    apple/4   1 / 1 / 7
    car/1     1 / 1 / 2
    car/2     3 / 3 / 2
    car/3     1 / 3 / 1
    car/4     1 / 2 / 1

## The owner's question: quantity effect, or a shift in scale?

**It changes the ranking. It is not only a scale shift.**

* Every arm reorders the gallery in **7 of 7** queries relative to `off` (order within the
  candidate list, not merely its magnitude).
* The truth rank MOVES: apple/1 7→2, apple/4 1→7, car/3 1→1 but car/4 1→1 only because the
  impostor moved further.
* `exclude` trades one for one: it recovers apple/1 (7→2) and car/2 (3→2) and loses apple/4
  (1→7) and car/1 (1→2). Net top-1 falls 0.571 → 0.286; AUC falls 0.865 → 0.752.

**And the score/mapped coupling the owner asked me to measure is the reason the rule is
uncomfortable.** Under the shipped path the pair score correlates with the number of mapped
pairs at r = **+0.779**. That is a real quantity effect inside the *shipped* scorer: much of what
`off` ranks by is how much of the two graphs it managed to correspond, not how well.

`exclude` lowers that coupling (+0.779 → +0.623) — the direction the rule intends — but it does
NOT remove it, and it costs 0.29 top-1 and 0.11 AUC to do so. 68% of the A-side rows abstain
under the layer (1427 of roughly 2100 per pair), and the measured share averages **0.449**
(range 0.336–0.560), so the rule is leaning on less than half of each pair.

## What this does and does not establish

* It establishes the MECHANISM works and is visible: `off` and `keep_zero` are bit-identical;
  `delete` and `exclude` both move the number the harnesses read; all four are read from one
  alignment.
* It does **not** show `exclude` is better. On these 7 queries it is worse on both top-1 and AUC.
  Saying otherwise would be reading a 7-query DEV sample as if it were a result.
* The reason it is worse is now measurable rather than argued: with 68% of rows abstaining, the
  rule spends the pair score on the 45% of the pair it actually judged, and the row-relative
  rule is abstaining far more often than a gate that "trusts a clear best" should — a subject for
  STEP 4/6, not for a threshold change here (**the floor and margin stay untouched**).

## Flag state

`MATCH_CORRESPONDENCE_CHARGE` defaults to `"off"`. With it off nothing is read, the layer's
abstentions are recorded and unused, and the shipped number is bit-identical — pinned by
`tests/test_m61_step5b_charge.py` (11 guards, including the two defects this step actually hit:
the charge applied to a formula the harnesses do not read, and a branch that reported another
arm's number).
