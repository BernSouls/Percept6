# M61 / STEP 6 — STAGE A DISPOSITION (R3 and R5 now complete)

Supersedes nothing in `M61_STEP6_RULE_V2.md`; it applies that rule to the two pre-registered
re-alignment arms **after** R3 and R5 have both finished, as the rule itself requires ("These two
arms run only after R3 and R5 are complete").

## The two re-alignment arms are WITHDRAWN, each because its mechanism was retired

| arm | what it was | why it does not run |
|---|---|---|
| **A-4a** | `MATERIAL_CLIQUE_KNN_K = K` chosen by R5 | **R5 RETIRED the clique.** All three K in {4,6,8} straddled zero under an object-clustered CI with identical top-1 8/27. There is no K to choose, and the clique is not shipped. The arm has no parameter to set. |
| **A-5d** | `MATCH_KEEP_DISTINCT = 1` at the R3-calibrated margin | **R3 RETIRED 5d.** Cross-class keep is 83.9% at the shipped margin and ≤5% needs `mu=1e9`; the separation from perturbed-self is indistinguishable. There is no calibrated margin that ships, and the flag is not enabled. The arm has no value to set. |

This is a **consequence of the two retirements**, not a budget decision and not a loosening of the
rule. Neither arm is re-scoped or replaced: the rule is applied as written.

## What Stage A therefore IS

**The baseline walk plus the free arms only.** The baseline (all flags off) and every 5b charge
variant (`off` / `delete` / `exclude`), all re-scored from the **identical** alignment — the charge
variants are free because they change only the scoring, not the alignment. `keep_zero` is recorded
as a rejected arm so the rejection stays measured. **No re-alignment arm runs.**

Total Stage A: the baseline walk of **96 queries × 8 = 768 pairs** in chunks of **≤6 h**, plus the
free re-scoring. **No ~17 h of re-alignment is spent**, because both mechanisms it would test have
been retired on measurement.

## Stage B

Stage B is entered **only if Stage A passes** the retirement rule. It is **not** pre-committed here.

## Split and views (unchanged from v2 / R2)

32 DEV objects × 3 bins (N/M/F) = 96 queries; the per-query view rule and the stored labels are
exactly those produced by R2 and recorded in `Topology/m61_r2_views.json` (96/96 filled, 0
unfillable). 16 null references excluded from queries and galleries. Shipped RECIPE. Retirement
rule unchanged: an arm ships only if within-query AUC improves with an **object-clustered CI
excluding zero** AND blank-frame and absent-truth rejection do not degrade; **a tie is a retirement**.
