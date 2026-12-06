# M61 / STEP 4c — PRE-REGISTERED ROLE RULE (written BEFORE the per-kind AUC is read)

**Status: written and committed before `Topology/m61_step4a_kindauc.json` has been read.**
The read is still running. Nothing below was chosen after looking at its numbers.

## What 4c must decide, and what it must NOT do

An edge kind's job is one of two, and the tree currently gives every kind the same job by
accident:

* **IDENTITY CARRIER** — the kind's agreement distinguishes the true object from impostors. Its
  per-kind within-query AUC is above chance by a margin the CI supports.
* **BACKBONE MASS** — the kind describes the image, not the object: it agrees about as often
  between an object and an impostor as between the object and itself. Its per-kind AUC sits at
  chance. It is not useless — it is *mass*, and it contributes to coverage — but it must not be
  read as evidence of identity.

**R3 binds this step absolutely: no kind is dropped and no kind is down-weighted.** A kind whose
AUC is at chance gets a **different job** — it is mass, and it is not counted as identity evidence —
it does not get deleted, and its weight is not lowered.

**The null is never lowered to make a class score.** If a kind's AUC is at chance against its null,
that IS the measurement. Lowering the null to turn it into a carrier is forbidden.

## The role rule, stated as a decision function

For each edge kind, from the 4a-after per-kind read (`n_pairs` ≥ 20 required, else UNDECIDED):

    role(kind) =
        IDENTITY_CARRIER   if  auc_lo(kind) > chance + 0.05
        BACKBONE_MASS      if  auc_hi(kind) < chance + 0.05
        UNDECIDED          otherwise

where `auc_lo`/`auc_hi` are the object-clustered bootstrap CI (2,000 resamples over DEV objects)
around the kind's within-query AUC, and `chance = 1/8 = 0.125`.

* **The 0.05 band is a REQUIREMENT, not a tuned constant.** A CI that straddles chance + 0.05 means
  the kind cannot be told apart from mass at this sample size, and calling it a carrier anyway
  would be the same defect the whole mission is about.
* `UNDECIDED` kinds keep their current job until STEP 6 has the data to decide them. They are not
  demoted on a point estimate.
* A kind with `n_pairs < 20` is `UNDECIDED` regardless of its AUC: an AUC over 7 queries and 12
  pairs is not a measurement of a kind's role.

## What the rule does when applied (and this is the reason it is written first)

`BACKBONE_MASS` kinds keep **every edge** and keep their **full mass in the denominator**. The only
change is on the **numerator side of the role reading**: a pair's identity evidence is reported as
the credit from `IDENTITY_CARRIER` kinds alone, and the mass-only credit is reported separately.
Both numbers are always reported; neither replaces the other; the shipped score is untouched until
a rule says otherwise, and no rule here changes the shipped score.

This is what makes 4c auditable: a carrier set that explains the score and a mass set that
explains the coverage, reported side by side, with the same alignment.

## Recalibration

If a kind's role changes, its **null must be recomputed over the population its credit is now read
on** — the carriers — and the affected nulls reported before/after. A null moved for any reason
other than a changed population is not allowed, and a null moved *downwards* to raise a credit is
the specific thing the standing rule forbids.

## Guards

1. Every kind present in the 4a census appears in the role table — **no kind silently omitted**.
2. The role table sums to the census: the counts of carrier/backbone/undecided kinds equal the
   number of kinds in the census.
3. **No kind's mass is reduced by the role assignment** — asserted by comparing the total edge
   mass before and after, which must be identical.
4. A kind cannot be `IDENTITY_CARRIER` if its `n_pairs < 20`.
5. The shipped score is bit-identical before and after the role table exists (it is a REPORT until
   a separate rule says otherwise).

## Not in scope here

The per-class NULL and the within-query identity AUC for the whole object (rather than per kind)
are reported in the same file from the same read; the role rule above is what turns them into a
decision.
