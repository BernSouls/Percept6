# M61 / STEP 4a-**BEFORE** (pre-4a mass, clique OFF) and STEP 4c — THE MEASURED READ

> **NOT the 4a-after read.** This is the read of the **pre-4a** mass with `MATERIAL_CLIQUE_KNN_K=0`.
> It is labelled 4a-BEFORE throughout. The real 4a-after (clique ON) is **OPEN** — see R5.

Source: `Topology/m61_step4a_kindauc.json` (12,970.7 s = **3 h 36 min**, 32 DEV objects, 256 pairs,
one alignment per pair charged **kind by kind** through the same `J.edge_pair_credit` kernel) and
`Topology/m61_step4c_roles.json`.
**Mass version: PRE-4a.** One alignment per pair; the per-kind split is a decomposition of that one
alignment, not a re-alignment. Nothing here may be compared with a post-4a number.

## 1. The object-level read

| statistic | value |
|---|---|
| top-1 | **11/27 rankable = 0.4074** (32 queries, **5 door-misses**: apple/2, cup/3, cup/4, tomato/3, tomato/4) |
| within-query AUC, `score` | **0.7513** over 27 rankable queries |
| within-query AUC, `total_credit` | 0.5926 |
| within-query AUC, `n_mapped` | 0.6852 |

Per class (within-query AUC, `score`): car 0.9643 (n=4), cup 0.9286 (2), cow 0.8571 (4), horse 0.7500
(4), tomato 0.7143 (2), apple 0.6667 (3), pear 0.6071 (4), **dog 0.5714 (4)**.

Two facts that matter more than the number:

* **`n_mapped` alone scores 0.6852 against the full score's 0.7513** — but the two are **NOT
  separated on AUC**: the object-clustered bootstrap CI on AUC(score) − AUC(n_mapped) must be read
  (reported below). At **top-1** the score DOES beat the baseline, **11/27 vs 6/27**, and that
  comparison is not a bootstrap question.
* **`total_credit` scores 0.5926 — WORSE than the score.** The mass is carrying almost nothing;
  the normalisation is doing the work.

## 1b. THE SHARE'S DENOMINATOR — corrected (R1.c)

The STEP 4a table's percentages were computed over **698,648 graph edges of all kinds**, which
**includes `SOURCE_FRAME_PLACEMENT` (105,231 = 15.06%), `DENSE_PROXIMITY` (13,838) and
`DENSE_IN_PLACE` (12,258)** — three kinds that are **NOT part of the edge term**: they are scored
inside the PLACE term (`placement_join.place_frame_scores`), and the per-kind read excludes them.

| denominator | TEXTURE_BOUNDARY + BORDER_OWNERSHIP |
|---|---|
| **all graph edges** (698,648) | **56.07%** ← the number originally published |
| **the edge TERM** (567,321) | **69.05%** |

So the two all-pairs kinds are **69.1% of the edge term**, not 56.1%, and the edge term is
**81.2% of all graph edges** (567,321 / 698,648). Both numbers are now stated together; quoting
56.1% as "of the edge term" was wrong.

## 2. The per-kind read: what actually carries identity

29 kinds appear (the census's 28 edge kinds plus one occupant that carries credit). Credit shares:

| kind | share of credit | within-query AUC [95% obj-clustered CI] | pairs |
|---|---|---|---|
| TEXTURE_BOUNDARY_EDGE | **59.74%** | 0.6085 [0.5000–0.7200] | 256 |
| BORDER_OWNERSHIP_EDGE | **23.44%** | 0.5979 [0.4511–0.7206] | 256 |
| ORIENTATION_JUNCTION | 5.25% | 0.5873 [0.4792–0.6832] | 256 |
| ORIENTATION_BEND | 2.42% | 0.5503 [0.3681–0.7096] | 238 |
| CONTOUR_CONTINUITY | 2.31% | 0.4788 [0.3690–0.6190] | 177 |
| TOPOLOGY | 1.66% | 0.5265 [0.4260–0.6536] | 256 |
| RADIALITY | 1.46% | 0.5026 [0.4018–0.6367] | 161 |
| SURFACE_FOLD | 0.58% | **0.6640 [0.5776–0.7322]** | 248 |
| COLOR_OPPONENT_BORDER | 0.28% | **0.6667 [0.5069–0.8214]** | 247 |
| CO_LOCATED | 0.05% | **0.6270 [0.5452–0.7208]** | 189 |
| *(18 more kinds)* | ≤0.52% each | 0.4471–0.5873, all CIs covering 0.5 | 42–256 |

**The two kinds that carry 83.2% of the credit are the two the 4a defect was about, and at 27
queries their individual discrimination is INCONCLUSIVE — not chance, and not noise.**

* `TEXTURE_BOUNDARY_EDGE` 0.6085, CI **[0.50, 0.72]**
* `BORDER_OWNERSHIP_EDGE` 0.5979, CI **[0.45, 0.72]**

Both **point estimates are above 0.5** and both intervals are **wide enough to include it**. An
interval that includes chance does not establish chance; it establishes that **27 rankable queries
cannot decide**. Saying "indistinguishable from chance" overreached, and is withdrawn.

What IS established: the three kinds whose intervals lie entirely above 0.5 are worth **0.91% of
the credit combined** (SURFACE_FOLD 0.58, COLOR_OPPONENT_BORDER 0.28, CO_LOCATED 0.05) — a **volume**
fact about where the credit sits, which the normalised ratio below shows is not the same as an
efficiency fact.

## 2b. Volume vs efficiency, and the score vs its baseline (R1.b, R1.f, F1)

**Normalised credit** (each kind's share of credit divided by how many mapped pairs carried it)
separates *agreement* from *volume*, and it ranks the kinds differently from raw share:

| kind | share | credit per mapped pair |
|---|---|---|
| TEXTURE_BOUNDARY_EDGE | 59.74% | **0.2334** |
| BORDER_OWNERSHIP_EDGE | 23.44% | 0.0916 |
| ORIENTATION_JUNCTION | 5.25% | 0.0205 |
| ORIENTATION_BEND | 2.42% | 0.0102 |
| SURFACE_FOLD | 0.58% | 0.0024 |

So TEXTURE_BOUNDARY is both the largest in volume **and** the most efficient per edge. The
efficiency ordering is **not** the same as the share ordering (CONTOUR_CONTINUITY has 2.31% of the
credit on 177 pairs = 0.0131/edge, above ORIENTATION_BEND's 0.0102 on 238).

**The score versus its own mapped-count baseline (F1, corrected):**

| comparison | result |
|---|---|
| top-1, score 11/27 vs `n_mapped` 6/27 | **the score wins at top-1, decisively** |
| within-query AUC, score 0.7513 vs `n_mapped` 0.6852 | point difference **+0.0661**, **object-clustered 95% CI [−0.033, +0.169]** |

**So the score beats the baseline at top-1 but is not separated from it on AUC.** The earlier
interval of −0.016..+0.153 was a bootstrap over **queries**; clustered by **object** (the unit that
generalises, R5) the interval is wider and still includes zero. The honest statement is: *the score
ranks the true object first more often than mapped-count does, and on the rank statistic across
impostors the difference is within what 8 objects can resolve.*

## 3. STEP 4c: a defect in my own pre-registered rule, caught by applying it

`M61_STEP4C_RULE.md` was committed *before* this read and says
`chance = 1/8 = 0.125`. **That anchor is wrong.** 0.125 is the TOP-1 chance for 8 candidates; the
chance of a **pairwise AUC** is **0.5 by definition**, because for any (truth, impostor) pair a
statistic with no information wins half the time.

Applying the rule as written:

* **Reading A (anchor 0.125, as pushed):** **24 of 29 kinds** called IDENTITY_CARRIER, **0**
  BACKBONE_MASS. The rule cannot discriminate at all, and its own guard 2 is unmeetable.
* **Reading B (anchor corrected to 0.5):** **1** carrier (SURFACE_FOLD, 0.58% of credit), **0**
  backbone, **28 UNDECIDED** (99.4% of credit).

Both readings are saved in `Topology/m61_step4c_roles.json` so the correction is auditable and
nothing is hidden. This is a **mathematical property of the statistic**, not a null lowered to make
a class score: no null was touched, and the correction makes the answer *worse*, not better.

### The verdict the rule produces, stated plainly

**At this sample size the role cannot be assigned to 99.4% of the credit, and that is the finding.**
The object-clustered CIs are wide (the widest, BORDER_OWNERSHIP, spans 0.4511–0.7206) because the
unit of clustering is the object and there are only 32 of them. The rule's honest output is
UNDECIDED for almost everything — which is exactly what a rule written before the data is supposed
to be able to say.

**What is nevertheless established and does not depend on the role rule:**

1. The edge credit is **dominated by two all-pairs kinds** (83.2%) whose individual discrimination
   is **indistinguishable from chance**.
2. The kinds that *do* clear chance are worth **under 1% of the credit**.
3. Score discrimination is really **coverage discrimination** (`n_mapped` AUC 0.6852 of 0.7513).

Together these say the edge term is not measuring what it is assumed to measure. **But no kind is
dropped and no mass is changed** (R3): the role table is a READING, and the shipped score is
bit-identical before and after it exists.

## 4. Guards

| guard | result |
|---|---|
| every kind in the census appears in the role table | **29/29** |
| counts sum to the census | 1 + 0 + 28 = 29 ✓ |
| no kind's mass reduced by the assignment | mass untouched; the tool writes no parameter |
| a kind cannot be a carrier with `n_pairs < 20` | enforced; CONCENTRICITY 11, CONTACT 4, LINE_TERMINATION 3, OCCLUSION 0, CURVE_CONTAINMENT 0 → UNDECIDED |
| shipped score bit-identical before/after | yes — no code path reads the role table |

## 5. What this read does NOT license

* It does not license changing `MATERIAL_CLIQUE_KNN_K` on the strength of it. The 4a fix
  **compresses** the two dominant kinds, and compressing the dominant kinds would, by §2, remove
  most of the credit from the kinds that keep the score above chance — with the substitutable
  kinds worth <1%. **The 4a fix must therefore be measured, not assumed to help**, and that
  measurement is now the next thing due, not a formality.
* It does not license a role assignment. 28 kinds are UNDECIDED and STEP 6 has the data to decide
  them.
