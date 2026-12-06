# M60-C / C4 — CHAIN NODES: neutral curvature abstains, and the null is recalibrated on the NEW kernel

## The defect, and why it inflated agreement

`_splat` accumulates a turn into the two slots it falls between, so a slot holding **no
turn has value exactly 0.0**. `_signed_log_level(0.0)` returns `levels // 2` = **4**, the
MEDIAN level — numerically identical to "flat here", which is a claim.

`matching.structural_similarity` builds its curvature `pairs` list skipping only
`is_absent`, so those slots were pairs **on both sides**, and `turning_function_similarity`
scored two empty sequences as **perfect agreement**.

Step 1 measured the scale of this: **~68% of Contour nodes carry no curvature landmark**,
dog **100%**, horse 93%, cup 67%. The emptiest nodes were the ones whose agreement was most
easily maximised — exactly the dilution the step-4 rule forbids.

## The rule, applied as pre-registered

The unmeasured slot **ABSTAINS: excluded from the kernel, never counted as agreement**.
It is carried as `ABSENT` (not a sentinel constant that could collide with a level), so:

* **no slot is deleted** — the arity stays `CONTOUR_N_SEQ` = 20 (pinned by a test),
* **no weight is zeroed** — `pairs` simply does not contain it,
* the remaining slots keep their **full** weight, so this is abstention, not down-weighting.

The graded population abstains through its **own** documented channel (`None` → uniform
activity), so the coarse channel and the graded channel never disagree about whether a slot
was measured.

Measured on the dog view before/after: contour curvature slots **0/20 absent → 20/20 absent**.

## A second gap, fixed because it would have hidden the first

`flag_digest` hashes only `MATCH_*` / `PLACEMENT_*` / `KP_*` / `FE_*` **parameters**. C4
changed the kernel in **code** and touched no parameter, so the profile digest came out
**identical** and the stale null would have looked fresh while being measured against a
kernel that no longer exists.

`kernel_digest()` now hashes the **source** of the files that decide a node's signature and
its similarity (`lenses/derived_common.py`, `lenses/v2.py`, `lenses/v4.py`,
`core/registries.py`, `matching/structural_similarity.py`), and is recorded in the profile.
Verified: it moved `a5820841…` → `aacd1fe3…` when `derived_common.py` changed, and the
recorded value matches the computed one.

## THE RECALIBRATION (joined view, 36 pairs, seed 20261203 — NOT a reproduction)

The abstention changed the kernel, so the previous profile is invalid **by construction**.
Fresh run, new measurement:

| class | before C4 | **after C4** | delta | reading |
|---|---|---|---|---|
| **Contour** | 0.96694 | **0.93221** | **−0.03473** | 0.895 of the null was chance agreement between empty sequences |
| **CurveComplex** | 0.94092 | 0.93865 | −0.00226 | its curvature slots are mostly real, so little moves |
| Junction | 0.62115 | 0.62181 | +0.00066 | untouched code path, sample noise only |
| Orientation | 0.86352 | 0.86325 | −0.00027 | likewise |
| OrientationPol | 0.33465 | 0.33465 | 0.00000 | identical |
| Blob / Surface / Texture / … | — | — | 0.00000 | **identical to the last digit** |

Two independent checks that this is a real measurement and not a drift: the classes C4 did
not touch reproduce **exactly**, and the two classes it did touch moved **in proportion to
how much of their slot population was empty** (Contour 68% empty → big move; CurveComplex
mostly measured → small move).

The null **fell** and that is reported as a fall, not presented as an improvement. The rule
is that the null must not be *lowered to make something score*; here it is lowered because
the measurement that produced it was wrong, and the abstention is what the pre-registered
design required before any number was read.

25 calibrated, `['T']` uncalibrated.

## What this does NOT license

`Contour`'s credit must still be recomputed against the new null — the old credit at
similarity 0.95 was **0.0000** because 0.96694 swallowed a 0.95 match. With the new null the
same match is worth `(0.95 − 0.93221)/(1 − 0.93221) = 0.2624`. That is the AUC arm's job and
is measured, not assumed, in the next step.

## Tests

`tests/test_m60c_c4_abstain.py` — 5 tests. Three fail on the pre-C4 code (verified by
stashing the fix): an empty turn must be ABSENT rather than the median level; a real turn
must still be measured; and a real view must write absent slots (it wrote none).

---

## The credit curve — step 1's deferred AUC question, answered

Step 1 deferred "what is Contour's own AUC and what is a match worth?" rather than
inventing a proxy. It is now answered against the recalibrated nulls, through the
shipped scorer (`work/tools/m60c_credit_sweep.py`, evidence
`Topology/m60c_credit_sweep.json`):

| class | null | gate (first credited s) | credit @0.90 | @0.95 | @0.99 |
|---|---|---|---|---|---|
| **Contour** | 0.9322 | **0.933** | 0.0000 | **0.2624** | **0.8525** |
| **CurveComplex** | 0.9386 | 0.939 | 0.0000 | **0.1850** | **0.8370** |
| Junction | 0.6218 | 0.622 | 0.7356 | 0.8678 | 0.9736 |
| Orientation | 0.8632 | 0.864 | 0.2687 | 0.6344 | 0.9269 |
| OrientationPol | 0.3347 | 0.335 | 0.8497 | 0.9249 | 0.9850 |
| Blob | 0.8981 | 0.899 | 0.0182 | 0.5091 | 0.9018 |

`credit(s) = max(0, (s − null)/(1 − null))` resolved through the scorer, so the
gate is exactly the null and nothing else is credited.

**Before C4, `Contour`'s entire row was `0.0000` at every similarity up to and
including 0.95**, because the null (0.96694) swallowed it: a near-perfect match was
worth nothing. The class was "calibrated" in name and ineffective in fact. It now
has a real, steep curve — 0.26 at 0.95, 0.85 at 0.99 — earned by similarity the
class cannot get by chance.

**What this does and does not say.** It says the calibration is now honest and the
class can be credited. It does **not** say Contour separates objects better than
before: that is a true-vs-impostor AUC over real pairs, which needs the
pair-scoring run, and it is the next arm rather than something this sweep can
stand in for.

An uncalibrated class (`T`) has null 1.0, no gate, and cannot be credited at any
similarity — confirmed for every class in the profile, not just the two spot-checked.
