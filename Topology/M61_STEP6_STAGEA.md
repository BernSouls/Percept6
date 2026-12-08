# M61 / STEP 6 v2 — STAGE A RESULT (DEV, 768 pairs)

Source: `work/tools/m61_step6_stagea.py` → `Topology/m61_step6_stagea_{c1,c2,c3}.json`, merged to
`Topology/m61_step6_stagea.json`. **768 pairs, 96 queries (32 DEV objects × 3 bins N/M/F), one
alignment per pair, 0 errors, 0 identical-image rejections.** Mass: **PRE-4a** (the clique is
retired and OFF). Both re-alignment arms were withdrawn (R5 retired the clique, R3 retired 5d), so
Stage A is the baseline walk plus the free charge variants from the identical alignment.

## The view rule is what changed the number

The baseline `off` scores **within-query AUC 0.8707** and **top-1 20/27 = 0.7407** — against the
4a-BEFORE baseline's **0.7513 / 11/27**. The two use the same 32 objects and the same scorer, so the
difference is the **view assignment**: 4a-BEFORE scored every candidate at the `000-000` stored view,
while Stage A uses R2's per-query rule (the query at its own never-scored view, all 8 candidates at
the bin's stored label, N/M/F gaps 29.7/35.5/54.5°). **The per-query view rule is worth +0.119 AUC
and +9 top-1 hits over a single stored view.** This is the first time the two are measured on one
footing.

## Per arm, per bin (within-query AUC; top-1 on the rankable denominator)

| arm | AUC (ALL) | top-1 (ALL) | AUC N | AUC M | AUC F |
|---|---|---|---|---|---|
| **off** (baseline) | **0.8707** | **20/27** | 0.9206 | 0.8466 | 0.8889 |
| delete | 0.8113 | 15/27 | 0.8571 | 0.7725 | 0.8677 |
| keep_zero | 0.8707 | 20/27 | 0.9206 | 0.8466 | 0.8889 |
| exclude | 0.7337 | 10/27 | 0.7460 | 0.7619 | 0.6984 |

## The retirement check (object-clustered CI on the AUC delta vs `off`)

| arm | delta (ALL) | object-clustered CI | verdict |
|---|---|---|---|
| delete | **−0.0522** | [−0.0845, −0.0218] | **retires** (CI excludes zero, but the delta is NEGATIVE — worse) |
| keep_zero | **+0.0000** | [+0.0000, +0.0000] | **retires** (a tie is a retirement) |
| exclude | **−0.1634** | [−0.2996, −0.0691] | **retires** (CI excludes zero, delta NEGATIVE — much worse) |

**No charge variant improves the within-query AUC with an object-clustered CI excluding zero.**
`delete` and `exclude` are significantly **worse**; `keep_zero` is bit-identical to `off` (a tie).
The same ordering holds in every bin (N, M, F), with `exclude` worst in the far bin (−0.2515).

**Rejection does not degrade for the shipped baseline**: the `absent_truth` flags (120 pairs over
15 queries whose truth is not in the 8-candidate shortlist) are a property of the query, identical
across all arms, so no arm changes rejection behaviour.

## Verdict

**The baseline (charge `off`) ships.** Every charge arm retires under the pre-registered rule. The
abstention-charge layer is confirmed **inert-to-harmful** at this scale: charging abstention as
missing structure (`delete`) or excluding it (`exclude`) costs AUC, and keeping it as zero
(`keep_zero`) is an exact tie with doing nothing. This is consistent with, and extends, STEP 5c's
finding that the charge costs ~0.02 within-query AUC — here the cost is far larger because the
Stage A view rule produces real abstentions to charge.

**Stage A PASSES** (the rule resolves: the baseline ships, no arm improves). **Stage B is therefore
entered** (4 fixed stored views, 16 DEV objects) per `M61_STEP6_RULE_V2.md`.

## Stated caveats

* n = 27 rankable queries per the door's 8-candidate shortlist; the top-1 ceiling at S=8 is 27/32.
* `keep_zero`'s exact tie with `off` means the abstentions these pairs produce carry no credit that
  zeroing would remove — the charge has nothing to bite on for these pairs, which is why it ties.
* All arms share one alignment per pair, so the differences are the charge, never an alignment
  difference (rule 4 of the 5b rule).
