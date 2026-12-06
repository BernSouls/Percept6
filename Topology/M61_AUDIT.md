# M61 — READ-ONLY AUDIT OF STEPS 0–5, 5d AND THE NEW CODE

Performed at the tip that precedes it, with no measurement running, by re-reading the code and
re-running the guards. **Every claim below is a check that was performed, not a restatement of a
doc.**

## 1. Flags: every new one defaults OFF, and the shipped path is bit-identical

| flag | default | off-path evidence |
|---|---|---|
| `MATCH_CORRESPONDENCE` | `False` | layer block not entered; `abstained_nodes=()` |
| `MATCH_CORRESPONDENCE_CHARGE` | `"off"` | no charge block runs; verified bit-identical with the layer ON (0.403798784626 both ways, STEP 5b) |
| `MATCH_KEEP_DISTINCT` | `False` | keep-branch not entered; verified |
| `MATCH_DISTINCT_MARGIN_UNITS` | `1.0` | read only inside the keep-branch |
| `MATCH_DISTINCT_SPREAD_FLOOR` | `0.001` | read only inside the keep-branch |
| `MATERIAL_CLIQUE_KNN_K` | `0` | `_material_clique` returns the **input list object**; 38571-edge list reproduced |
| `MATERIAL_DIVERGENCE_FLOOR` | `0.0` | `if _div_floor > 0.0` — the comparison is skipped, not just passed |

**End-to-end check, run for this audit:** the shipped pair `apple/1` (query `090-022`) vs `apple/5`
(stored `000-000`) scores **0.3515080323883517 with 810 mapped pairs** on the shipped path, and
**0.3515080323883517 with 810 mapped pairs** with every new flag explicitly set to its off value.
Bit-identical.

## 2. Guards: present, and each one is RED on the defect it exists for

| guard file | tests | mutation that was run and observed to fail it |
|---|---|---|
| `tests/test_m61_harness_guards.py` | 14 | the real historical self-match (query view `000-000`) — **CAUGHT at guard 1** |
| `tests/test_m61_step4a_clique.py` | 7 | row-wise top-k instead of the union — fixture distinguishes defect from fix |
| `tests/test_m61_step5b_charge.py` | 11 | (a) charge applied to the pooled formula only → **FAILED**; (b) only the selected branch computed → **FAILED** |
| `tests/test_m61_step5d_distinct.py` | 9 | (a) `distinct_but_weak` forced False → **3 FAILED**; (b) at-chance drop restored → **FAILED** |
| `tests/test_m60_p5_correspondence.py` | 5 | the pre-existing M60 layer guards, still green |

## 3. Defects found BY this mission, and their status

| # | defect | how it was found | status |
|---|---|---|---|
| 1 | refinement and the fixed-point prune read the RAW matrix while only the seed read the masked grid | STEP 5 (A4), by measurement | **confirmed**; the seed-masking "fix" was then withdrawn as the wrong fix under the registered rule |
| 2 | the charge was applied to the legacy pooled formula while the shipped objective is `chance_corrected` | STEP 5b, by a number that did not move | **fixed**; guard RED on it |
| 3 | the objective computed only the SELECTED charge branch, so `delete` reported `off`'s number | STEP 5b, by three arms collapsing | **fixed**; guard RED on it |
| 4 | the DEV tool compared images with themselves (view `000-000` both sides) **and** a stale `.pyc` overrode `QUERY_VIEW` | STEP 5c, from a 0.875 top-1 that was too good | **fixed**; read VOIDED; two guards catch it |
| 5 | 5b's published top-1 divided by all queries and the pooled AUC was labelled as a per-query AUC | STEP 5c, by recomputation | **corrected** in `M61_STEP5B_MEASURE.md`, with the three causes recorded |
| 6 | `TEXTURE_BOUNDARY` + `BORDER_OWNERSHIP` = **56.1%** of the edge term, all-pairs | STEP 4a | fix implemented, defaults OFF, after-read pending |
| 7 | the coherence gate removes **60.2–89.8%** of frames; **every class median coherence is below the 0.50 floor** | STEP 4b | measured; gate deliberately NOT changed, with the source's own stratified residual study as the reason |

## 4. Things this audit found that are still OPEN (stated, not hidden)

1. **The per-kind AUC read (4a-after) is still running** and 4c has not been written. The role rule
   for 4c must be written from the measured AUC, so 4c cannot be closed before it lands.
2. **The 5d arm has not been measured.** It changes the alignment, so it needs re-alignment on a
   DEV subset; the rule is registered but no number exists.
3. **STEP 3a and 3b are deferred**, and this audit records that explicitly rather than letting them
   disappear (see §6).
4. **`apple/2`'s truth is absent from its own door shortlist** — a shipped-system miss recorded in
   the 5b file and excluded from the rankable denominator, not from the report.

## 5. Claims withdrawn during this mission (so they are not resurrected)

* **The M60 "self-match leak" in the colour tool** — withdrawn in STEP 1; it was my tool's bug.
* **STEP 5b's 0.5714 / 0.4286 / 0.2857 and AUC 0.8647 / 0.8321 / 0.7519** — withdrawn in STEP 5c;
  the correct figures are top-1 5/7, 3/7, 3/7 and within-query AUC 0.8367, 0.8367, 0.8163.
* **"the charge changes the ranking, not just the scale"** — half-withdrawn: the ORDER does change
  in 7 of 7 queries, but the effect on ranking QUALITY is UNDECIDED (off wins 2, exclude wins 0,
  sign test p = 0.5). Only the ordering claim survives; the improvement claim was never supported.
* **"STEP 5's mask fix"** — withdrawn as a fix: it was reverted in favour of the scoring-level
  charge, because masking the seed deletes nodes and the registered rule forbids deletion.

## 6. Deferred, with reasons

* **STEP 3a (signed and colour-opponent keypoints)** — DEFERRED. Reason: 3c measured that
  `EndStopped` and `ContourFragment` emit ZERO nodes on the 8-object sample, so an extension of the
  keypoint record cannot be validated on the sample the other steps used; and the budget is being
  spent on the mass defect (4a) that affects every other measurement. Not dropped: listed here and
  in the ledger.
* **STEP 3b (figure-ground gating)** — DEFERRED for the same budget reason. A6's requirement
  (blank-frame and all-impostor rejection before/after) is unmet and is recorded as unmet.

## 7. What the audit does NOT certify

It does not certify any number as a *result*. The DEV pool is 2 classes, 8 queries, 7 rankable;
nothing measured so far decides anything, and every file says so where the number appears.
