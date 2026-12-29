"""Pure, stateless geometry helpers for matching/m70.

[Part 2C-GEO] unified dead-helper removal: this module previously also
carried ``axial_wrap``, ``axial_mean``, ``assoc_pair_geometry``,
``footprint`` and ``containment_values``.  A full-tree audit showed NO
production caller for any of them (they were exercised only by their
own hygiene tests; the live axial utilities are continuity's
``_wrap``/``_axial_diff``/``_wrap_signed_pi``).  They are removed
rather than kept as speculative API surface.  The sole survivor is
``size_ratio``, consumed by ``dorsal`` for looming growth.  Every
helper is pure (no Binder state) and returns ``None`` for a missing
measurement instead of a fabricated zero.
"""
from __future__ import annotations

import math
from typing import Optional

__all__ = [
    "size_ratio",
]


def size_ratio(parent_scale: float, child_scale: float,
               parent_extent: Optional[float] = None,
               child_extent: Optional[float] = None) -> Optional[float]:
    """log2(child / parent) from declared scales, else measured extents.

    Two positive declared scales win.  Otherwise two positive measured
    extents are used.  If neither pair is available the ratio is ``None``
    (missing measurement), never log2(1) = 0.
    """
    try:
        ps, cs = float(parent_scale), float(child_scale)
    except (TypeError, ValueError):
        ps = cs = 0.0
    if math.isfinite(ps) and math.isfinite(cs) and ps > 0.0 and cs > 0.0:
        return math.log2(cs / ps)
    if (parent_extent is not None and child_extent is not None
            and math.isfinite(float(parent_extent))
            and math.isfinite(float(child_extent))
            and float(parent_extent) > 0.0 and float(child_extent) > 0.0):
        return math.log2(float(child_extent) / float(parent_extent))
    return None
