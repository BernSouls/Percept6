# M61 / STEP 6 v2 — STAGE B RESULT (DEV, 512 alignments)

Source: `work/tools/m61_step6_stageb.py` → `Topology/m61_step6_stageb_{b1..b4}.json`, merged to
`Topology/m61_step6_stageb.json`. **512 alignments = 16 DEV objects (2/class) × 8 candidates × 4 fixed
stored views.** 0 errors, 0 identical-image rejections. Mass: **PRE-4a** (clique retired, OFF).

## The design (why the two arms share pairs)

4 **fixed** stored views: `000-000`, `045-000`, `066-117`, `066-243`. For each query object ONE query
view is chosen — the never-scored view whose gap to its NEAREST of the four stored views is closest
to the M target (37.5°); every object resolved to `090-090` (gap 35.5°). For each of the 8 shortlist
candidates the query is scored against **all four** stored views, so **best-of-4** (max over the 4)
and the **single-view** `000-000` arm are derived from the **same recorded pairs**. The `000-000`
score is a subset re-score and therefore free.

## The result

| arm | top-1 (rankable) | within-query AUC |
|---|---|---|
| **best-of-4** | **12/15 = 0.8000** | **0.9714** |
| single `000-000` | 5/15 = 0.3333 | 0.6571 |

**Delta (best-of-4 − single) = +0.3143, object-clustered CI [+0.1429, +0.5357] — EXCLUDES ZERO.**

Per-view single-view AUC (each stored view alone):

| stored view | top-1 | AUC |
|---|---|---|
| `000-000` | 5/15 = 0.3333 | 0.6571 |
| `045-000` | 6/15 = 0.4000 | 0.8000 |
| `066-117` | 12/15 = 0.8000 | 0.9524 |
| `066-243` | 8/15 = 0.5333 | 0.8190 |

## What this says

**Best-of-4 over four fixed stored views is dramatically better than a single stored view**, and the
improvement is significant under an object-clustered CI. The single `000-000` view — the view every
earlier read in this mission used as "the stored view" — is the **worst** of the four on its own
(AUC 0.6571). `066-117` alone (AUC 0.9524) nearly matches best-of-4, so the gain is concentrated:
one well-chosen view carries most of it, and best-of-4 captures the rest.

**This passes the retirement rule**: best-of-4 improves within-query AUC with an object-clustered CI
excluding zero, and it introduces no new rejection (the query view is never-scored; best-of-4 is a
max over already-recorded views, so blank-frame and absent-truth behaviour are unchanged).

## Caveats, stated

* **n = 15 rankable queries** (16 objects, one has no truth in its shortlist). The CI is wide but
  clearly excludes zero.
* The four stored views are **fixed and pre-registered**, not chosen to fit the result.
* This is a **scoring-level** result (score = max over the four stored views). It does not require a
  new node/edge kind (STEP 0 gate respected). Whether to ship best-of-4 as the representation is a
  STEP 8 (re-freeze) decision; here it is recorded as the measured Stage B outcome.
* Mass is **PRE-4a** (the clique retired), so this is the shipped-representation number.

## STATUS

**Stage B PASSES.** Best-of-4 over the 4 fixed stored views is the measured improvement. STEP 6 is
complete; the confirmation read (STEP 7) is the next step.
