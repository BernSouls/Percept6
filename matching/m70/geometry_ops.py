"""Pure, stateless geometry helpers salvaged from orchestration/binder.py.

Only helpers that are genuinely non-redundant with the rest of matching/m70
are kept here.  Every helper is pure (no Binder state, no homeostatic EMA, no
Detection/EDGE_UNIT_TABLE coupling) and returns ``None`` for a missing
measurement instead of a fabricated zero.  Inputs are ordinary numbers or
coordinate tuples, so callers can use any dimension where the operation is
dimension-agnostic.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "axial_wrap",
    "axial_mean",
    "assoc_pair_geometry",
    "footprint",
    "size_ratio",
    "containment_values",
]

_EPS = 1e-9
_TWO_PI = 2.0 * math.pi


def axial_wrap(x: float) -> float:
    """Wrap an axial (mod-pi) angle difference into [-pi/2, pi/2)."""
    return (float(x) + math.pi / 2.0) % math.pi - math.pi / 2.0


def axial_mean(a: float, b: float) -> float:
    """Mean of two axial (mod-pi) angles, canonical in [0, pi)."""
    return (float(a) + 0.5 * axial_wrap(float(b) - float(a))) % math.pi


def assoc_pair_geometry(theta_a: float, pos_a: Sequence[float],
                        theta_b: float, pos_b: Sequence[float],
                        sigma_theta: float, sigma_p: float, tau: float,
                        *, eps: float = _EPS
                        ) -> Optional[Tuple[float, float, float, int, int]]:
    """Order-symmetric association-field geometry for two oriented elements.

    Returns ``None`` when the two positions are coincident or when the
    orientations/positions are not finite.  Otherwise returns
    ``(signal, chord, mean_perp, port_a, port_b)`` where ``port_x`` is 0/1 for
    which end of element x faces the other element.  ``signal`` is the product
    of the angular, perpendicular-offset and along-axis Gaussian gates.
    """
    vals = (float(theta_a), float(theta_b), float(sigma_theta),
            float(sigma_p), float(tau))
    if len(pos_a) < 2 or len(pos_b) < 2:
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    pa = (float(pos_a[0]), float(pos_a[1]))
    pb = (float(pos_b[0]), float(pos_b[1]))
    if not all(math.isfinite(v) for v in pa + pb):
        return None
    dx = pb[0] - pa[0]
    dy = pb[1] - pa[1]
    chord = math.hypot(dx, dy)
    if chord < _EPS:
        return None
    phi = math.atan2(dy, dx)
    al_a = axial_wrap(float(theta_a) - phi)
    al_b = axial_wrap(float(theta_b) - phi)
    d_theta = abs(axial_wrap(float(theta_a) - float(theta_b)))
    perp_a = chord * abs(math.sin(al_a))
    perp_b = chord * abs(math.sin(al_b))
    along_a = chord * abs(math.cos(al_a))
    along_b = chord * abs(math.cos(al_b))
    signal = (
        math.exp(-((d_theta / float(sigma_theta)) ** 2))
        * math.exp(-0.5 * (perp_a ** 2 + perp_b ** 2)
                   / (float(sigma_p) ** 2 + float(eps)))
        * math.exp(-0.5 * (along_a + along_b) / (float(tau) + float(eps)))
    )
    port_a = 1 if (dx * math.cos(float(theta_a))
                   + dy * math.sin(float(theta_a))) >= 0.0 else 0
    port_b = 1 if (-dx * math.cos(float(theta_b))
                   - dy * math.sin(float(theta_b))) >= 0.0 else 0
    return signal, chord, 0.5 * (perp_a + perp_b), port_a, port_b


def footprint(points: Iterable[Optional[Sequence[float]]]
              ) -> Tuple[Optional[Tuple[float, ...]], Optional[float]]:
    """(centre, half-diameter extent) of a point set.

    Missing/None and non-finite points are skipped.  The centre is the mean of
    remaining points; extent is half the largest pairwise separation and is
    ``None`` when fewer than two distinct points exist (never a fake zero).
    Dimension-agnostic for any fixed coordinate length.  Exact diameter is
    O(m^2) in the member count m: suitable for the small member sets here; for
    very large point clouds use a spatial index / kNN diameter estimate first.
    """
    pts: List[Tuple[float, ...]] = []
    for p in points:
        if p is None:
            continue
        try:
            q = tuple(float(x) for x in p)
        except (TypeError, ValueError):
            continue
        if not q or not all(math.isfinite(x) for x in q):
            continue
        pts.append(q)
    if not pts:
        return None, None
    dims = len(pts[0])
    if any(len(p) != dims for p in pts):
        return None, None
    centre = tuple(sum(p[d] for p in pts) / len(pts) for d in range(dims))
    extent: Optional[float] = None
    if len(pts) >= 2:
        diameter = 0.0
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = math.sqrt(sum((pts[i][k] - pts[j][k]) ** 2
                                  for k in range(dims)))
                if d > diameter:
                    diameter = d
        if diameter > 0.0:
            extent = 0.5 * diameter
    return centre, extent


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


def containment_values(parent_centre: Optional[Sequence[float]],
                       child_centre: Optional[Sequence[float]],
                       r_scale: float, *,
                       parent_scale: float = 0.0,
                       child_scale: float = 0.0,
                       parent_extent: Optional[float] = None,
                       child_extent: Optional[float] = None,
                       parent_single_member: bool = False
                       ) -> Dict[str, Optional[float]]:
    """Continuous containment axes between a parent and child footprint.

    Returns ``rel_dist`` (in units of max(r_scale, 1e-6)), ``polar_angle``
    (radians in [0, 2pi), ``None`` when separation is zero) and
    ``scale_ratio`` (log2 child/parent, ``None`` when unmeasured).  When the
    parent and child are the same single member (``parent_single_member``),
    all axes are absent: a quantity compared with itself is not a measurement.
    """
    absent: Dict[str, Optional[float]] = {
        "rel_dist": None, "polar_angle": None, "scale_ratio": None}
    if parent_single_member:
        return absent
    if parent_centre is None or child_centre is None:
        return absent
    if len(parent_centre) < 2 or len(child_centre) < 2:
        return absent
    pa = (float(parent_centre[0]), float(parent_centre[1]))
    pb = (float(child_centre[0]), float(child_centre[1]))
    if not all(math.isfinite(x) for x in pa + pb):
        return absent
    dx, dy = pb[0] - pa[0], pb[1] - pa[1]
    dist = math.hypot(dx, dy)
    angle: Optional[float] = None
    if dist > _EPS:
        angle = math.atan2(dy, dx) % _TWO_PI
    return {
        "rel_dist": dist / max(float(r_scale), 1e-6),
        "polar_angle": angle,
        "scale_ratio": size_ratio(parent_scale, child_scale,
                                  parent_extent, child_extent),
    }
