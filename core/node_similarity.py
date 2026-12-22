"""Grade optional node signatures without depending on a memory store."""
from __future__ import annotations

from typing import Optional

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

    """
    if a is None or b is None:
        return 0.0
    return float(a.similarity(b))




def _sig_compatible(sig1: TypedSignature, sig2: TypedSignature) -> bool:
    """Structural compatibility (§A.4)."""
    if sig1.kind == "CANONICAL" and sig2.kind == "CANONICAL":
        return (
            sig1.class_ == sig2.class_
            and sig1.relation == sig2.relation
            and len(sig1.quantized) == len(sig2.quantized)
        )
    return False
