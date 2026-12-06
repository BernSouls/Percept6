"""M60 / PART 5+6 — THE CORRESPONDENCE LAYER: row-relative decisions, and their abstention.

THE PROBLEM THIS SOLVES (K5).  The aligner assigns a correspondence row by row from a
similarity matrix, and it used to take the argmax unconditionally.  A row whose best cell is
0.31 and whose runner-up is 0.29 therefore produced a correspondence on a 0.02 margin, and
that correspondence then drove the alignment of every other row.  Two "kill points" inherited
from K5 are the same defect at different stages: unmatched candidates were identified by
`> 0.0`, so a node with no matchable partner was indistinguishable from a node whose best
partner scored exactly zero.

THE RULE (PART 5), stated as a decision function so it can be tested without a graph:

  * a row-relative score is trusted only when the best cell beats the runner-up by a MARGIN
    and CLEARS A FLOOR;
  * otherwise the row ABSTAINS: it contributes no correspondence.

THE SCALE RULE, which is what keeps this from being a per-view rescaling: the row decision
chooses the ALIGNMENT only.  The pair score stays absolute and calibrated -- one ruler across
objects and views.  A row that abstains leaves its nodes in the mapping at ZERO credit, so
their placement still votes; it does not delete them and it does not rescale anything.

Every constant here is a parameter, so PART 8 can measure the layer with and without it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np


def _param(name: str, default: float) -> float:
    try:
        import parameters as P
        return float(getattr(P, name, default))
    except Exception:                                        # pragma: no cover
        return float(default)


#: how far the best cell must beat the runner-up, in similarity units
MARGIN_DEFAULT = 0.10
#: the best cell must clear this, or the whole row is too weak to commit
FLOOR_DEFAULT = 0.20


@dataclass(frozen=True)
class RowDecision:
    """One row's verdict: a match, or an abstention with the reason."""
    match: Optional[Any]
    abstained: bool
    reason: str
    best: Optional[float] = None
    runner_up: Optional[float] = None


def decide_row(row: Mapping[Any, float], *,
               margin: Optional[float] = None,
               floor: Optional[float] = None) -> RowDecision:
    """Trust this row's argmax, or abstain.

    `row` maps candidate -> similarity.  Anything non-finite is dropped before the decision:
    a NaN is missing data, not a very small number.
    """
    m = _param("MATCH_ROW_MARGIN", MARGIN_DEFAULT) if margin is None else float(margin)
    f = _param("MATCH_ROW_FLOOR", FLOOR_DEFAULT) if floor is None else float(floor)

    vals = [(k, float(v)) for k, v in (row or {}).items()
            if v is not None and np.isfinite(float(v))]
    if not vals:
        return RowDecision(None, True, "empty")
    vals.sort(key=lambda kv: -kv[1])
    best_k, best_v = vals[0]
    if best_v < f:
        return RowDecision(None, True, "below_floor(%0.3f<%0.3f)" % (best_v, f),
                           best=best_v)
    if len(vals) == 1:
        return RowDecision(best_k, False, "single", best=best_v)
    run_v = vals[1][1]
    if (best_v - run_v) < m:
        return RowDecision(None, True,
                           "flat(%0.3f-%0.3f<%0.3f)" % (best_v, run_v, m),
                           best=best_v, runner_up=run_v)
    return RowDecision(best_k, False, "clear", best=best_v, runner_up=run_v)


# ---------------------------------------------------------------------------------------------
# [M61 / STEP 5d] THE DISTINCT-BUT-WEAK ROW.  Pre-registered in Topology/M61_STEP5D_RULE.md,
# committed and pushed BEFORE this code.  Default OFF (`MATCH_KEEP_DISTINCT`).
# ---------------------------------------------------------------------------------------------
def distinct_but_weak(row: Mapping[Any, float], *,
                      margin_units: Optional[float] = None,
                      spread_floor: Optional[float] = None) -> Optional[bool]:
    """Is this row DISTINCT but WEAK?  True / False / None (cannot tell).

    DISTINCT: the best cell clearly beats the runner-up **in units of the row's own null spread**.
    WEAK: the best does not clear the floor.  Both facts are read from the row AS GIVEN, i.e.
    BEFORE the at-chance clip, so cells at or below the class null are still visible -- that is
    the whole point: the current gate cannot see a distinct row whose best cell is below its floor,
    because by then the row looks empty.

    The spread is the row's own, so the decision is relative to how much this row varies and not
    to a global number, and it does NOT rescale anything: the return value is a decision, and
    `matrix` is never touched (Topology/M61_STEP5D_RULE.md).

    None means "too few cells to tell" and the caller must treat it as NOT distinct.
    """
    mu = float(_param("MATCH_DISTINCT_MARGIN_UNITS", 1.0)) if margin_units is None else float(margin_units)
    fl = float(_param("MATCH_DISTINCT_SPREAD_FLOOR", 1e-3)) if spread_floor is None else float(spread_floor)
    vals = sorted((float(v) for v in (row or {}).values()
                   if v is not None and np.isfinite(float(v))), reverse=True)
    if len(vals) < 2:
        return None
    best, runner = vals[0], vals[1]
    #: the row's own null spread, robust: the median absolute deviation of its values about the
    #: median, scaled to a standard-deviation equivalent.  A row of identical cells has spread 0
    #: and cannot be distinct, which is the right answer -- it carries no separation at all.
    med = float(np.median(vals))
    mad = float(np.median([abs(v - med) for v in vals])) * 1.4826
    spread = max(mad, fl)
    return bool((best - runner) >= mu * spread)


def classify_row(row: Mapping[Any, float], *, margin: Optional[float] = None,
                 floor: Optional[float] = None, keep_distinct: Optional[bool] = None,
                 margin_units: Optional[float] = None) -> Tuple[RowDecision, str]:
    """(decision, class) with class in {"clear", "distinct_weak", "ambiguous"}.

    This is the SINGLE classifier the aligner calls, so the three-way decision and the rules that
    depend on it cannot disagree.  `keep_distinct` off => the class is still reported (so the
    measurement can count what the flag WOULD have kept) but the decision is the shipped one.
    """
    keep = bool(_param("MATCH_KEEP_DISTINCT", False)) if keep_distinct is None else bool(keep_distinct)
    dec = decide_row(row, margin=margin, floor=floor)
    if not dec.abstained:
        return dec, "clear"
    reason = str(dec.reason or "").split("(")[0]
    #: only `flat` rows are candidates: an `empty` row has no cell to be distinct about, and a
    #: `below_floor` row is weak but may still be distinct -- both are tested, `empty` cannot be.
    distinct = False
    if reason in ("flat", "below_floor"):
        distinct = bool(distinct_but_weak(row, margin_units=margin_units))
    if not distinct:
        return dec, "ambiguous"
    if not keep:
        return dec, "distinct_weak"
    #: KEPT: the row becomes a correspondence.  It is NOT an abstention, so it does not enter the
    #: 5b charge -- the two decisions never stack (see the rule, "Axis independence").
    best_key = max((k for k, v in (row or {}).items()
                    if v is not None and np.isfinite(float(v))),
                   key=lambda k: (float(row[k]), -hash(k) % (1 << 32)))
    return RowDecision(best_key, False, "distinct_weak_kept(%s)" % reason,
                       best=float(row[best_key])), "distinct_weak"


def decide_rows(rows: Iterable[Mapping[Any, float]], **kw: Any) -> List[RowDecision]:
    return [decide_row(r, **kw) for r in rows]


def is_blank_frame(image_u8: Any, *, min_distinct_levels: int = 3,
                   min_structure: float = 1e-6) -> bool:
    """Is this frame too empty to be a view?

    Two independent signals, because a blank frame can be uniform OR nearly so:
      * the number of DISTINCT luminance levels (a flat or dithered field has almost none);
      * the mean absolute gradient (structure).
    """
    a = np.asarray(image_u8)
    if a.size == 0:
        return True
    if a.ndim == 3:
        lum = a.astype(np.float64).mean(axis=2)
    else:
        lum = a.astype(np.float64)
    # STRUCTURE IS THE DECIDING SIGNAL, and it is read FIRST.  A sparse high-contrast pattern
    # (a two-tone test frame, a line drawing) has very few distinct levels but real structure --
    # measured mean gradient 11.9 on a 2-level pattern -- so a level count alone would reject
    # legitimate material.  The level count is the SECOND signal, for the case structure cannot
    # see: a frame dithered over one or two codes with no gradient to speak of.
    gy, gx = np.gradient(lum)
    if float(np.abs(gx).mean() + np.abs(gy).mean()) > float(min_structure):
        return False
    return len(np.unique(lum.astype(np.int32))) < int(min_distinct_levels)


def gallery_verdict(truth: Any, candidates: Iterable[Any],
                    order: Optional[Iterable[Any]] = None) -> Dict[str, Any]:
    """Rank `truth` inside `candidates`; report ABSENCE rather than inventing a rank.

    `order`, when given, is the scorer's ranking (best first).  Without it the caller is
    saying only "these are the candidates", so truth-present is the whole answer.
    """
    cands = list(candidates)
    present = truth in cands
    if order is None:
        ranked = cands
    else:
        ranked = [c for c in order if c in set(cands)]
    rank = None
    if present and ranked:
        try:
            rank = ranked.index(truth) + 1
        except ValueError:                                   # pragma: no cover
            rank = None
    return {"truth": truth, "candidates": cands, "truth_present": present,
            "rank": rank, "n": len(cands), "top1": bool(rank == 1)}
