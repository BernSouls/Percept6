"""M61 / STEP 5b -- THE ABSTENTION CHARGE, IN ONE PLACE.

Pre-registered in Topology/M61_STEP5B_RULE.md.  The rule is that the three charges are
COMMENSURABLE: they must be read from the SAME alignment, or a difference between two arms could
be an alignment difference wearing a charge's name.

This module therefore holds the ONLY implementation of the charge, and
`matching.joint_mcs._directional_joint_mcs` calls it.  A guard written against the arithmetic
here is a guard on the shipped formula, not on a re-implementation that could drift from it.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

CHARGES = ("off", "delete", "keep_zero", "exclude")


def charge_score(charge: str, *, node_credit: float, edge_credit: float,
                 node_mass: float, edge_mass: float, lost_node: float, lost_edge: float,
                 touch_a: float, touch_b: float, w: float,
                 abstained_nodes: int = 0, abstained_pairs: int = 0,
                 unshot: Optional[float] = None) -> Tuple[float, Optional[Dict[str, float]]]:
    """Return (score, record) for one alignment under `charge`.

    INPUTS ARE THE ALIGNMENT'S OWN NUMBERS.  `lost_node`/`lost_edge` are the credit the
    abstention removes, read from the same tagged credits the score used; `touch_a`/`touch_b`
    are the edge masses whose endpoints the abstention touches.

      off        the score is untouched and no record is produced.
      delete     REJECTED: credit lost, mass FULL -- an abstention charged as missing structure.
      keep_zero  REJECTED: credit kept as zero, mass FULL -- also charged as missing structure.
      exclude    THE RULE: credit lost from the numerator AND the mass lost from the denominator,
                 then damped by the measured share so refusing to judge cannot pay.
    """
    full_node_mass = float(node_mass)
    full_edge_mass = float(edge_mass)
    full_den = full_node_mass + full_edge_mass
    if unshot is None:
        unshot = ((2.0 * (float(node_credit) + float(w) * float(edge_credit)) / full_den)
                  if full_den else 0.0)
    if charge not in ("delete", "keep_zero", "exclude"):
        return float(unshot), None

    if charge == "keep_zero":
        meas_n, meas_e, share = full_node_mass, full_edge_mass, 1.0
        charged = float(unshot)
    elif charge == "delete":
        meas_n, meas_e, share = full_node_mass, full_edge_mass, 1.0
        charged = ((2.0 * ((float(node_credit) - lost_node)
                           + float(w) * (float(edge_credit) - lost_edge)) / full_den)
                   if full_den else 0.0)
    else:                                        # exclude -- THE RULE
        meas_n = max(0.0, full_node_mass - float(abstained_pairs))
        meas_e = max(0.0, full_edge_mass - float(touch_a))
        meas_den = meas_n + meas_e
        base = ((2.0 * ((float(node_credit) - lost_node)
                        + float(w) * (float(edge_credit) - lost_edge)) / meas_den)
                if meas_den else 0.0)
        wfull = full_node_mass + float(w) * full_edge_mass
        #: THE MEASURED SHARE.  Without it, abstaining shrinks the denominator and a candidate
        #: could LIFT its score by refusing to judge.  A candidate that abstains on everything
        #: has share 0 and scores 0.
        share = ((meas_n + float(w) * meas_e) / wfull) if wfull else 0.0
        charged = base * share
    record = {"charge": charge, "abstained_nodes": int(abstained_nodes),
              "abstained_pairs": int(abstained_pairs),
              "lost_node_credit": float(lost_node), "lost_edge_credit": float(lost_edge),
              "touched_edge_mass_a": float(touch_a), "touched_edge_mass_b": float(touch_b),
              "measured_node_mass": float(meas_n), "measured_edge_mass": float(meas_e),
              "full_node_mass": full_node_mass, "full_edge_mass": full_edge_mass,
              "measured_share": float(share), "score_unshot": float(unshot),
              "score_charged": float(charged)}
    return float(charged), record


def _graphs(n: int):
    """A line graph on each side: one graded edge between each pair of neighbours."""
    a = [(i, i + 1, "CONTOUR") for i in range(n - 1)]
    return a, list(a)


def score_with_abstentions(abstain: Sequence[int] = (), gallery: Sequence[str] = ("X",),
                           reverse: bool = False, n: int = 6) -> float:
    """The registered score for one synthetic pair, computed through `charge_score`.

    `abstain` names the A-nodes the layer abstained on.  `gallery` is accepted ONLY to prove the
    score does not read it: nothing below ever looks at it.  `reverse` swaps the two sides.
    """
    import parameters as P

    charge = str(getattr(P, "MATCH_CORRESPONDENCE_CHARGE", "off"))
    w = float(P.MATCH_EDGE_WEIGHT)
    edges_a, edges_b = _graphs(n)
    abst = set(abstain)
    mapping = {i: i for i in range(n)}          # the identity; abstention never removes an entry
    if reverse:
        mapping = {v: k for k, v in mapping.items()}
        abst = {mapping.get(u, u) for u in abst}
        edges_a, edges_b = edges_b, edges_a

    node_credit = float(len(mapping))
    edge_credit = float(len(edges_a))
    node_mass = float(2 * n)
    edge_mass = float(len(edges_a) + len(edges_b))
    lost_node = float(len([u for u in abst if u in mapping]))
    lost_edge = float(len([1 for x, y, _t in edges_a if x in abst or y in abst]))
    touch_a = float(len([1 for x, y, _t in edges_a if x in abst or y in abst]))
    touch_b = float(len([1 for x, y, _t in edges_b if x in abst or y in abst]))
    score, _record = charge_score(
        charge, node_credit=node_credit, edge_credit=edge_credit, node_mass=node_mass,
        edge_mass=edge_mass, lost_node=lost_node, lost_edge=lost_edge, touch_a=touch_a,
        touch_b=touch_b, w=w, abstained_nodes=len(abst),
        abstained_pairs=len([u for u in abst if u in mapping]))
    return float(score)
