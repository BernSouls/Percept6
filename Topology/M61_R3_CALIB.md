# M61 / R3 — THE 5d CALIBRATION. **5d IS RETIRED.**

Source: `work/tools/m61_r3_calib.py` → `Topology/m61_r3_pairs.json` (10,071 rows, 14 pairs) and
`Topology/m61_r3_calib.json`. Rule: `M61_STEP5D_RULE_V2.md`, pushed before the numbers.
**Mass: pre-4a, clique OFF; rows are the PRE-CLIP corrected grid (R3.a).** 439 s of alignment.

## The ground truth, by construction

| set | pairs | rows |
|---|---|---|
| **PERTURBED-SELF** (`090-068` vs `068-090`, same object, ~22° change) | 4 | 3,265 |
| **CROSS-CLASS** (apple vs car, etc. — no true correspondence exists) | 6 | 3,755 |
| **SAME-CLASS IMPOSTOR** (`x/1` vs `x/5`) — reported, **not** used for the bound | 4 | 3,051 |

## The keep rate against the margin

| `margin_units` | perturbed-self | **cross-class** | same-class |
|---|---|---|---|
| 0.00 | 100.0% | **100.0%** | 100.0% |
| 0.25 | 92.0% | **86.5%** | 95.7% |
| 0.50 | 90.4% | **85.6%** | 94.4% |
| 0.75 | 89.1% | **84.6%** | 93.6% |
| **1.00 (shipped default)** | **88.1%** | **83.9%** | 92.8% |
| 1.50 | 86.9% | 82.6% | 91.8% |
| 2.00 | 85.6% | 81.3% | 90.9% |
| 3.00 | 83.6% | 79.0% | 89.2% |
| 20.0 | 67.9% | 65.0% | 72.7% |
| 20.0 + abs 0.3 | 18.1% | 19.1% | 20.6% |
| 20.0 + abs 0.5 | 9.5% | 10.0% | 11.0% |

## THE RESULT: the rule's own bound cannot be met, and the reason is fatal

The registered rule chooses the smallest margin whose **cross-class keep rate is ≤ 5%**. **No
margin in the grid comes close** — the best in-grid value is **79.0%** at `margin_units = 3.0`, and
reaching 5% requires **`margin_units = 10⁹`**, i.e. the trivial rule that keeps nothing at all.

Pushing past the registered grid shows why, and it is not a tuning problem:

| | median best−runner-up | p95 | max |
|---|---|---|---|
| **cross-class** | **0.0618** | 0.7354 | 1.0000 |
| **perturbed-self** | **0.0672** | 0.7036 | 1.0000 |

**A cross-class pair separates its best cell from its runner-up by essentially the same amount a
genuine perturbed-self pair does** (0.0618 vs 0.0672). The separation statistic carries **no
information about whether the correspondence is real**. So:

* **No threshold can separate TRUE from FALSE**, at any margin, because the two distributions
  coincide. Any margin high enough to reject cross-class rows also rejects the genuine ones —
  visible in the table: at `mu=20, abs=0.5`, **9.5% self survive alongside 10.0% cross**.
* The rule's second clause fires: with the bound unmeetable, the perturbed-self keep rate under any
  bound-satisfying rule is **0%**, which is **below the 20% floor**, so **5d retires with that
  reason**.

## The verdict

> **STEP 5d IS RETIRED.** The distinct-but-weak rule cannot be calibrated: the row statistic it
> keys on does not distinguish a true weak correspondence from a false one, measured on 10,071 rows
> with ground truth by construction. `MATCH_KEEP_DISTINCT` stays **OFF** permanently, the code
> stays for its guards, and the default is the shipped path.

**This also withdraws the premise that motivated 5d.** `M61_STEP5D_RULE.md` was written because
"92–97% of abstained rows had the correct best cell". F6 states plainly what that number does not
show: **on an identity pair the correct argmax is trivial (exact node, corrected credit 1.0)**. On
perturbed-self pairs — where the argmax is *not* trivial — the separation is indistinguishable from
a cross-class pair's. **The apparent opportunity in 5d was an artefact of measuring it where the
answer is 1.0 by construction.** That is recorded here as a withdrawn claim, not quietly dropped.

## The 5b gate, calibrated on the same pairs (R3.c)

The gate's `margin = 0.10` and `floor = 0.20` are **not loosened**. On these pairs:

* Cross-class abstention is **expected and desirable** — no true correspondence exists, so refusing
  is the correct answer, and the gate does refuse.
* Perturbed-self abstention is where the gate costs something, and R3.e's brief asked how much; the
  honest bound from STEP 5c.d still stands: **92–97% of abstained *identity* rows had the correct
  best cell**, which F6 correctly identifies as the trivial case.
* The gate keeps its settings, because the measurement that matters — the same query without it —
  is the 5b read (top-1 5/7 → 2/7 at a 0.005 robustness margin), and **no loosening is registered**.

## File sizes, for the record

`Topology/m61_r3_pairs.json` is **155 MB** (10,071 rows × ~700 columns each). It is **not committed**
— it is a working artifact, regenerable in 439 s by the tool, and it exceeds what belongs in a repo.
The derived table in `m61_r3_calib.json` is committed.
