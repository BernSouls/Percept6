"""Grade optional node signatures without depending on a memory store."""
from __future__ import annotations

from typing import Any, Optional

from core.types import TypedSignature


def _sig_similarity(a: Optional[TypedSignature], b: Optional[TypedSignature]) -> float:
    """Delegate to TypedSignature.similarity (§2.21.5), matching the
    identical helper in derived_lenses.

    similarity() is total by the §2.6 signature contract: CANONICAL pairs use
    the graded feature distance, OPAQUE pairs are 1 iff their serializations
    match and 0 otherwise, and mismatched kinds/classes/relations/lengths are
    0. It never raises for well-formed signatures, so the previous
    `except Exception: return 0.0` only ever swallowed genuine data-integrity
    bugs — silently flattening an MCS score to 0 and corrupting core matching
    with no diagnostic trail. Only the legitimate None case (a node with no
    registered signature, semantically dissimilar) is short-circuited. A raise
    here is now allowed to surface, per the fail-loudly / no-swallowed-
    exception rule.

    [STEP F] The two tolerance flags are applied AFTER the tree's own value
    by _tolerant_node_similarity; with both off the result is bit-identical.
    """
    if a is None or b is None:
        return 0.0
    return _tolerant_node_similarity(float(a.similarity(b)), a, b)


def _tolerant_node_similarity(base: float, a: Any, b: Any) -> float:
    """[STEP F] opt-in tolerant readings; both flags off -> `base` unchanged.

    MATCH_NEIGHBOR_BIN_CREDIT floors a one-axis/one-bin quantized drift at 0.5
    (categorical axes exact).  MATCH_POPULATION_EMD floors the value at the
    earth-mover reading of the two population vectors when both are present
    (absence-neutral; linear per-vector axes).  Tolerance can only RAISE a
    similarity, never lower it.
    """
    import parameters as P

    if a is None or b is None:
        return base
    kind_a = getattr(a, "kind", "")
    kind_b = getattr(b, "kind", "")
    if kind_a != "CANONICAL" or kind_b != "CANONICAL":
        return base
    cls_a, cls_b = getattr(a, "class_", ""), getattr(b, "class_", "")
    rel_a, rel_b = getattr(a, "relation", ""), getattr(b, "relation", "")
    if cls_a != cls_b or rel_a != rel_b:
        return base                      # categorical axes stay exact
    qa, qb = getattr(a, "quantized", ()) or (), getattr(b, "quantized", ()) or ()
    if len(qa) != len(qb):
        return base
    if bool(getattr(P, "MATCH_NEIGHBOR_BIN_CREDIT", False)) and qa and qb:
        diffs = [i for i in range(len(qa)) if qa[i] != qb[i]]
        if len(diffs) == 1:
            try:
                if abs(float(qa[diffs[0]]) - float(qb[diffs[0]])) == 1.0:
                    base = max(base, 0.5)
            except (TypeError, ValueError):
                pass
    if bool(getattr(P, "MATCH_POPULATION_EMD", False)):
        pa = getattr(a, "population", ()) or ()
        pb = getattr(b, "population", ()) or ()
        if pa and pb and len(pa) == len(pb):
            from core.population_distance import (
                AxisUnit, population_similarity_masked)
            units = tuple(AxisUnit(name="axis%d" % i, n_bins=len(v))
                          for i, v in enumerate(pa))
            sim, _cov = population_similarity_masked(pa, pb, units)
            if sim is not None:
                base = max(base, float(sim))
    return base


def _sig_compatible(sig1: TypedSignature, sig2: TypedSignature) -> bool:
    """Structural compatibility (§A.4)."""
    if sig1.kind == "CANONICAL" and sig2.kind == "CANONICAL":
        return (
            sig1.class_ == sig2.class_
            and sig1.relation == sig2.relation
            and len(sig1.quantized) == len(sig2.quantized)
        )
    return False
