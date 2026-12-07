# M61 — READ-ONLY AUDIT OF ROUNDS R1–R5

Performed at the tip, with **no measurement running**, by re-reading the code, re-running the guards,
and re-deriving every headline number from the JSON artifacts (not from the prose). **Every claim
below is a check that was performed.** This supplements `M61_AUDIT.md` (which covers Steps 0–5, 5d).

## 0. What is still running / what is NOT run

* **Nothing is running.** All R1–R5 reads are complete and on disk.
* **4c-on-post-4a is NOT run** — deliberately. R5 retired the clique, so there is no post-4a graph to
  read, and R1's 4c (on pre-4a mass) is recorded as INCONCLUSIVE. This is a consequence of the
  retirement, not an omission.
* **4b gate change, 3a, 3b** — see `M61_AUDIT.md` §6; unchanged by this round.

## 1. Flags: defaults OFF and the shipped path is bit-identical (re-verified)

| flag | default | re-checked this audit |
|---|---|---|
| `MATERIAL_CLIQUE_KNN_K` | `0` | off path returns the input list; effective value read as `0` |
| `MATERIAL_DIVERGENCE_FLOOR` | `0.0` | `if _div_floor > 0.0` skips the comparison |
| `MATCH_CORRESPONDENCE*`, `MATCH_KEEP_DISTINCT*` | off | unchanged from `M61_AUDIT.md` §1 |

**End-to-end, run for this audit:** the shipped pair `apple/1` (query `090-022`) vs `apple/5`
(stored `000-000`) scores **0.3515080323883517 with 810 mapped pairs** — bit-identical to the value
recorded in `M61_AUDIT.md` §1. `QUERY_VIEW` is `090-022` (the fixed R2 view, **not** `000-000`).

## 2. Guards: green, and the two NEW R5 guards are RED on their mutations (re-run)

`pytest tests/test_m61_harness_guards.py tests/test_m61_step4a_clique.py` → **24 passed**.

| guard | purpose | mutation observed RED |
|---|---|---|
| `test_k_actually_prunes_a_dense_graph` | k must remove edges from a dense graph | restore the edge-index prune → **FAILED** |
| `test_a_star_is_the_case_the_union_rule_keeps_whole` | pins the union's star behaviour as documented | same mutation → **FAILED** |
| `test_the_graph_cache_key_moves_with_the_clique_parameters` | both clique params must be in the cache key | drop `MATERIAL_CLIQUE_KNN_K` from `_FRONTEND_SWITCHES` → **FAILED** |

These three were the point of R5's defect: the **original** 7 guards asserted only symmetry /
order / `k<=0` identity and never that k **prunes**, so a helper that removed nothing passed them.

## 3. R1 — FIX THE RECORD (verified against `m61_r1e_channels.json`, `m61_step4a_before.json`)

| claim | re-derived | verdict |
|---|---|---|
| the place term is `None` on every pair | `place` values = `{None}`, 256/256 | **TRUE** |
| score = mean of THREE terms | `(node_query+node_stored+edge)/3 == score` on **256/256**, max abs err < 1e-6 | **TRUE** |
| TB+BO = 56.07% of 698,648 edges | TB 243,037 + BO 148,670 = 391,707 = 56.07% | **TRUE** |
| TB+BO = 69.05% of the 567,321-edge term | 391,707 / 567,321 = 69.05% | **TRUE** |
| 4a-BEFORE top-1 11/27, AUC 0.7513 | recomputed from `m61_r1e_channels.json`: 11/27 = 0.4074, AUC 0.7513 | **TRUE** |
| 4c INCONCLUSIVE (no AUC separation) | F1 object-clustered AUC(score)−AUC(n_mapped) = +0.0661 [−0.0330, +0.1690] | **TRUE** |
| F5 Contour explanation | `M61_STEP3C_RECORD.md`; C4 abstention, empty slots no longer inflate | **present** |

## 4. R1.g — per-slot saturation (reconciled against `m61_r1g_slots.json`)

**The doc's counts are CORRECT, but the JSON's "measured" flag is loose and had to be read carefully.**
The JSON marks unmeasured slots with a `-1e8`-scale sentinel; several slots additionally carry
large *negative non-sentinel* garbage values (e.g. Contour slot 1 null −6.94, slot 10 −5.47e7). A real
similarity lies in [0, 1], so counting only real values:

| class | slots | real measured | saturated | matches doc |
|---|---|---|---|---|
| Contour | 27 | **6** (slots 0–6, excl. garbage) | **2** (slots 2, 5) | **yes** |
| CurveComplex | 44 | **23** (slots 0–2, 4–23) | **15** (slots 0–2, 12–23) | **yes** |

**Audit note (not a retraction):** the tool's `measured` predicate is `null_mean > -1e8`, which is
**true for the negative garbage values**, so a reader who trusts the flag rather than the value
would over-count (22/27 and 31/44). The prose uses the correct [0,1] filter. **Recommendation:**
tighten the tool's `measured` predicate to `0.0 <= null_mean <= 1.0` so the flag cannot over-count
again. Recorded, not changed here (this is a read-only audit; the change is a tool-quality fix to
make when editing the tool next).

## 5. R2 — view bins (verified against `m61_r2_views.json`)

* 96 object-bins, **0 unfillable**; 3 bins (N/M/F). **TRUE.**
* Bin targets 15 / 37.5 / 55; N 29.7°, M 35.5°, F 54.5° — within the ≤30/≤45/≤65 constraints and
  closest to the targets. **TRUE.**
* The `000-000` collapse defect is fixed: `QUERY_VIEW` is `090-022`, not the pole. **TRUE** (re-checked
  in §1).

## 6. R3 — 5d RETIRED (verified against `m61_r3_calib.json`)

| claim | re-derived | verdict |
|---|---|---|
| cross-class keep 83.9% at the shipped margin | `mu1.0_abs0.0` cross = **0.8389** | **TRUE** |
| ≤5% needs `mu=1e9` | no row in the registered margin set reaches ≤0.05 | **TRUE** |
| perturbed-self vs cross-class separation indistinguishable | median best−runner-up 0.0618 vs 0.0672 | **TRUE** |
| 5d retired | rule's own retirement clause (keep <20% or correctness below usefulness) not met | **TRUE** |

## 7. R4 — 4b/3c (verified against `m61_r4_4b3c.json`)

| claim | re-derived | verdict |
|---|---|---|
| 4b(i) gate cost at emitted nodes 1.0–18.7% | apple 6.36%, car 7.51%, cow 7.45%, cup 1.01%, dog 15.38%, horse 16.43%, pear 18.68%, tomato 7.58% | **TRUE** |
| no large loss → gate NOT changed | median 7.6%, no class near 50% | **TRUE** |
| 4b(ii) `per_class` filled, Blob repeatable on 7/8 | Blob true medians 2.3–8.5° across 22° on 7 classes; tomato inverted | **TRUE** |
| 3c true matches more nodes than impostor 8/8 | `n_mapped_true > n_mapped_imp` on all 8 classes | **TRUE** |

## 8. R5 — THE REAL 4a-AFTER (verified against `m61_r5_k{4,6,8}.json`)

**The two defects are real and are fixed** (`orchestration/binder.py:5394` builds `nbrs` of distinct
partner nodes; `eth80_frontend.py:122-123` declares both params in `_FRONTEND_SWITCHES`). The
pre-4a AUC recomputed from `m61_r1e_channels.json` via the same script is **0.7513**, matching R1.e
exactly, so the pre/post delta is measured on one footing.

| K | AUC | delta vs pre | object-clustered CI | top-1 | straddles zero |
|---|---|---|---|---|---|
| 4 | 0.7249 | −0.0265 | [−0.0625, +0.0134] | 8/27 | yes |
| 6 | 0.7302 | −0.0212 | [−0.0536, +0.0179] | 8/27 | yes |
| 8 | 0.7249 | −0.0265 | [−0.0625, +0.0134] | 8/27 | yes |

**All three straddle zero with identical top-1** → the pre-registered all-three-ambiguous rule
**retires the clique**. The shipped representation is unchanged (clique OFF). **The retirement is
correct under the rule that was pushed before the read.**

## 9. What this audit found (honest, including one tool-quality issue)

1. **R1.g's `measured` predicate is loose** (§4): it over-counts slots that carry negative garbage.
   The prose is right; the flag is not. A tool-quality fix is recommended when the tool is next
   edited — not changed in a read-only audit.
2. **No R1–R5 number was retracted.** Every headline re-derived from the JSON and found to match.
3. **No representation change is shipped by R1–R5.** The only shipped code changes are the two R5
   defect fixes and the three guards; both defect fixes leave the **default** path bit-identical.

## 10. What this audit does NOT certify

It does not certify any number as a *result*. The DEV pool is 32 objects / 27 rankable; every file
carries its own caveat. R5's retirement is a statement about **this sample**, not a proof that the
clique can never help.
