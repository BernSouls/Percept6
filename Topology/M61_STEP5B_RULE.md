# M61 / STEP 5b — PRE-REGISTERED RULE: THE UNMEASURED AXIS AT THE CORRESPONDENCE LEVEL

**Status: written and committed BEFORE any measurement.** Nothing below was chosen after looking
at a number. The DEV measurements that test it are in `M61_STEP5B_MEASURE.md` and are dated after
this file in the history; if they disagree with this text, this text wins and the measurement is
wrong.

## Why the previous answers were rejected

Two earlier candidates were rejected by the owner, and both were rejected for the same defect:

* **D — DELETE.** The abstained node leaves the mapping. Then it is charged as missing
  structure: the mass (`|A|+|B|`, the edge masses) is full while the numerator loses the entry.
  That is **deletion in other clothes**.
* **B — KEEP AT ZERO CREDIT.** The node stays, but earns nothing, and again the mass stays full.
  Identical defect, and it also contradicted itself ("placement still votes" while "edges at its
  endpoints earn no credit" cannot both be true if the mass is still charged).

`B` additionally fails empirically for a prior reason: the shipped score reads `node_coverage`
and `quality` nowhere outside `archive/`, so keeping entries at zero credit without touching
`n_match` reproduces the OFF score bit for bit. It is inert.

**The real defect, common to both:** an abstention is not evidence about the object. It is the
absence of a measurement. Charging it as a failure, or as a success, is wrong in both directions.

## The rule

The tree already has this rule for individual axes — an incomparable relation "leaves both the
numerator and the denominator" (`edge_params_incomparable`, `joint_mcs.py`). This applies the
same rule at the correspondence level.

1. **NEVER DELETED.** An abstained entry stays in `Alignment.mapping`. `unmatched_a`/`unmatched_b`
   are unchanged by abstention. The placement still participates in the fixed point.
2. **UNMEASURED — OUT OF NUMERATOR *AND* DENOMINATOR.** An abstained node leaves the NODE
   numerator (it earns no `node_sim` credit) and the NODE denominator (`|A|+|B|` counts only
   measured nodes). An edge with **either** endpoint abstained is likewise out of the EDGE
   numerator and the EDGE denominator, in every denominator mode. It is not charged as missing
   structure; it is not credited as preserved.
3. **MEASURED SHARE PREVENTS REWARDING ABSTENTION.** Abstaining shrinks the denominator, which
   alone would let a candidate lift its score by refusing to judge. The pair score is therefore
   multiplied by the measured share:

       share = measured_mass / full_mass
             = (measured_nodes + edge_w * measured_edge_mass)
               / (full_nodes    + edge_w * full_edge_mass)

   with `measured_*` the masses after rule 2 and `full_*` the same masses with nothing abstained.
   A candidate that abstains on everything has `share = 0` and thus score `0` — it cannot win by
   refusing to look.

   **Score, exactly:**

       base   = 2 * (measured_node_credit + w * measured_edge_credit)
                  / (measured_node_mass + measured_edge_mass)
       score  = base * share                       # w = MATCH_EDGE_WEIGHT

   This is the shipped formula over the measured part of the pair, damped by how much of the pair
   was actually judged.
4. **SCORING LEVEL ONLY.** Every variant is charged from the SAME `Alignment`, so
   `delete`, `keep_zero` and `exclude` are re-scored with no extra alignment runs. The alignment
   is computed once per pair; only the charge changes.
5. **FLAG OFF ⇒ BIT-IDENTICAL.** `MATCH_CORRESPONDENCE_ABSTENTION_CHARGE` defaults to `"off"`,
   which is the shipped path exactly: no abstentions exist, `share = 1.0`, and the score is
   reproduced to the last bit. Rule 1 is also enforced independently by
   `MATCH_CORRESPONDENCE` keeping entries in the mapping.

## The three arms, reported on the DEV pairs

| arm | mapping | node num/den | edge num/den | share |
|---|---|---|---|---|
| `off` (shipped) | as shipped | full | full | 1 (no layer) |
| `delete` | abstained REMOVED | full mass, credit lost | full mass, credit lost | 1 — deletion is charged as absence |
| `keep_zero` | abstained kept | full mass, zero credit | full mass, no credit | 1 — the rejected reading, measured for the record |
| `exclude` | **abstained kept** | measured only | measured only | measured/full |

`delete` and `keep_zero` are measured only to show what the rule is NOT. They are not candidates.

## Guard tests this rule must pass (written with the implementation)

1. Abstained entries are **not** removed from `Alignment.mapping` under `exclude`.
2. A candidate with MORE abstentions must not outscore the same candidate with FEWER, when
   everything else is held equal (this is what `share` exists for). The test constructs the two
   from one alignment by abstaining on an extra row.
3. `score(A,B)` does not depend on other gallery members (no per-reference rescaling).
4. Forward and reverse agree.

## Also measured (owner's second instruction)

Across the DEV candidates, the **correlation between pair score and mapped-pair count**, for
`off`, `delete` and `exclude`. The question it answers: is the observed `0.4009 -> 0.1731` move a
**quantity effect that changes the RANKING** of candidates, or only a **scale shift** that leaves
the ranking alone? A high `|r|` with `delete` means `delete` was mostly ranking by node count.
