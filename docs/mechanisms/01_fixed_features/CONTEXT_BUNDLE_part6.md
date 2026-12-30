### `lenses/v4.py:1-1768`

```python
"""lenses/v4.py -- extracted from derived.py
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import numpy as np
import math
import itertools
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
import parameters as P

import lenses._anchors as _anchors  # [M36/AUDIT-C2]
from lenses.v2 import edge_association_strength  # [D15]
_LENS_ANCHOR_RES = bool(getattr(__import__("parameters"), "LENS_ANCHOR_RESOLUTION", False))
from core.place_key import salted_sig_hash  # noqa: F401
from core.hashing import (  # noqa: F401
    _detection_sort_key,
    _node_signature_hash,
    clamp,
    hash_64,
    serialize_int,
    serialize_tuple,
    serialize_value,
)
from core.quantize import _aang, _opens_toward, carrier_to_tangent  # noqa: F401
from core.types import (  # noqa: F401
    Detection,
    EdgeType,
    TypedSignature,
)
from core.registries import (  # noqa: F401
    ABSENT,
    is_absent,
    POPULATION_SLOTS,
    get_population_axes,
    population_axis,
    population_for_bins,
    population_for_slot_value,
    population_from_named_vectors,
    population_from_values,
    population_slot_vector,
    quantise,
    slot_axes,
)
from core.population import soft_bump_from_value  # noqa: F401
from core.slots import slot_slice, slot_value  # noqa: F401
from perception.contour_field import field_from_luminance  # noqa: F401
from perception.chain_flanks import planes_from_rgb  # noqa: F401
from perception.interior_field import (  # noqa: F401
    interior_field_for,
    interior_weighted_sample,
)
from perception.rich import (  # noqa: F401
    texture_richness,
)
from perception.depth import (  # noqa: F401
    _extract_member_anchors,
    spatial_clustering,
)
from lenses.derived_common import (  # noqa: F401
    CURVATURE_TEMPLATES,
    _canonical_curvature_sequence,
    _chamfer,
    _resample_closed,
    polyline_shape_descriptor,
    contour_self_symmetry,
    match_templates,
    qi,
    qi_circ,
    sample_curvature_profile,
)
from lenses.derived_base import (  # noqa: F401
    HigherLens,
)

# [UNIT TABLE] The unit tables of the classes this module emits, looked up BY
# NAME, so the bins path and the graded population read the SAME declaration
# of every quantity (unit, span, level count, quantiser).
_SURFACE_SPEC = {s.name: s for s in POPULATION_SLOTS["SURFACE_PATCH"]}
# [O2] The CONTOUR curvature SEQUENCE, by name.  The 20 signed-curvature
# levels of a contour chain, in slot order.
_CONTOUR_CURV_SEQUENCE = tuple(f"curv{k}" for k in range(20))
_CURVE_COMPLEX_SPEC = {s.name: s for s in POPULATION_SLOTS["CURVE_COMPLEX"]}
_REGION_SHAPE_SPEC = {s.name: s for s in POPULATION_SLOTS["REGION_SHAPE"]}
_ILLUSORY_SPEC = {s.name: s for s in POPULATION_SLOTS["ILLUSORY_CONTOUR"]}


_AREA_FROM_SHAPE = bool(getattr(__import__("parameters"), "LENS_AREA_FROM_SHAPE", False))


def _image_area(observation) -> float:
    """[M36/AUDIT-B1] THE FRAME AREA, FROM THE ATTRIBUTE THE FRAME ACTUALLY HAS.

    `getattr(observation, "image_area", 0.0) or 1.0` never found `image_area`:
    `Observation2D` exposes `image_shape` (and no `image_area`), so the divisor was
    always the fallback 1.0, `log10(area / 1.0) >= 0` for every region, and the
    area slot saturated on its top bin on 98/98 measured observations.  ON, the area
    comes from the shape; an observation with neither attribute still falls back to
    1.0 rather than raising.
    """
    if not _AREA_FROM_SHAPE:
        return float(getattr(observation, "image_area", 0.0)) or 1.0
    area = getattr(observation, "image_area", None)
    if area:
        return float(area)
    shape = getattr(observation, "image_shape", None)
    try:
        h, w = int(shape[0]), int(shape[1])
        if h > 0 and w > 0:
            return float(h * w)
    except (TypeError, IndexError, ValueError):
        pass
    return 1.0

def _level_bin(spec, level: float) -> float:
    """A SOURCE detection's LEVEL, written back through the unit table.

    The material slots of a surface carry the level of the SOURCE detection
    (the colour detection's own bins, the ownership field's own bins): their
    bin IS that level's index and their graded axis is that level's axis.
    Expressing the level as the fraction of the axis keeps the two readings
    on the same level.
    """
    return float(quantise(spec, float(level) / float(spec.n_bins)))


def _flank_lum_contrast(flank: Optional[Dict[str, Any]]) -> float:
    """[P1-10] The flank fields' mean |left - right| LUMINANCE contrast.

    A MEASUREMENT (a difference of the two flanks' sampled luminances,
    averaged over the chain's members), not a bin: the flank fields carry
    it per member and the surface slot names it.
    """
    if not flank:
        return 0.0
    members = flank.get("members") or ()
    if not members:
        return 0.0
    total = 0.0
    for m in members:
        try:
            total += abs(float(m.get("lum_diff", 0.0)))
        except (TypeError, ValueError):
            continue
    return total / len(members)


def _surface_population(
    *,
    shape_c: float,
    color_pop: Tuple[Tuple[float, ...], ...],
    flank: Optional[Dict[str, Any]],
    has_color: bool,
    tex: float,
    grad_side_bin: float,
    best_bo: Any,
    pooled: Optional[Dict[str, Optional[float]]] = None,
) -> Tuple[Tuple[float, ...], ...]:
    """The SURFACE_PATCH graded population, axis by axis.

    The layout (core.registries.POPULATION_SLOTS["SURFACE_PATCH"]) is
    (shape, lum, hue, sat, tex, grad_mag, grad_side). Every axis is built
    from a MEASUREMENT:

      shape     the CONTINUOUS spread of the boundary curvature;
      lum/hue/sat  the colour detection's own graded vectors (its
                CONTINUOUS opponent levels), else the flank fields'
                continuous statistics -- the mean flank luminance, the
                mean opponent contrast and the mean flank luminance
                difference (the same quantity the hue slot carries);
      tex       the CONTINUOUS texture richness;
      grad_mag  the ownership field's CONTINUOUS strength (its z);
      grad_side the ownership field's SIGNED direction, taken from its own
                graded vector (the signed slot of BORDER_OWNERSHIP).

    A vector projected from a source detection is carried over APART FROM
    ITS FRAME: the ownership's signed direction and the colour's luminance
    are both read on axes with the same bin count but not the same span
    (colour lum -1..1, patch lum 0..1), so the patch's own lookup key and
    the copied vector can name different bins at mid-grey.  That frame
    mismatch is measured and tracked as debt row 4 in
    `diagnostics/_u22_debt_ledger.md`; re-basing it re-mints every surface
    hash and was deliberately not folded into this hygiene pass.

    Returns () when no continuous source is available for an axis, so the
    signature falls back to its bins (never a mis-shaped population).
    """
    pairs = slot_axes("SURFACE_PATCH")
    if not pairs:
        return ()

    def _absent_vec(slot_name: str) -> Tuple[float, ...]:
        """[M38 / F8] the UNIFORM activity vector: this axis was not measured.

        A population axis is a shape over bins; "no measurement" is the shape with no peak, i.e.
        `1/n` on every bin.  It is not a zero vector: zero says "certainly nothing is active",
        which is itself a measurement, and it is not the bin-0 vector either, which says
        "certainly the first bin" -- the fabricated zero this replaces.
        """
        ax = population_axis("SURFACE_PATCH", slot_name)
        if ax is None or int(ax.n_bins) <= 0:
            return ()
        return tuple([1.0 / float(ax.n_bins)] * int(ax.n_bins))

    def _vec(slot_name: str, value: float) -> Tuple[float, ...]:
        """ONE slot's activity vector, addressed BY NAME (U22).

        The slot's own unit-table entry supplies the span, the circular
        wrap and the bin count, so this reads the registry the same way the
        bins path quantises it.  Addressed by NAME, never by position: a
        reordered POPULATION_SLOTS cannot move a measurement onto another
        quantity (tests/perception/test_population_scramble_u22.py).
        """
        return population_for_slot_value("SURFACE_PATCH", slot_name, value)

    side_axis = population_axis("SURFACE_PATCH", "grad_side")
    if side_axis is None:
        return ()

    # --- the material: [M54 / FIX-2] figure-side enclosure-pooled material governs
    # --- whenever available; local un-gated colour detection is the fallback, then flank.
    c_vecs = tuple(color_pop) if len(color_pop) == 5 else ()
    lum_vec: Optional[Tuple[float, ...]] = None
    hue_vec: Optional[Tuple[float, ...]] = None
    sat_vec: Optional[Tuple[float, ...]] = None
    # [Audit-2] ONE per-axis contract, shared with the `quantized`
    # path in `_emit_one`: pooled axis > colour axis > flank axis >
    # abstain (flat vector).  An axis abstains ONLY when no source
    # measured it; a pooled-None axis with a colour measurement
    # reads the colour measurement here exactly as the bins do.
    # (Previously the pooled branch abstained on every None axis
    # while the bins fell back per axis, so the two readings of one
    # detection named different material sources.)
    _c_lum: Optional[Tuple[float, ...]] = None
    _c_sat: Optional[Tuple[float, ...]] = None
    _c_hue: Optional[Tuple[float, ...]] = None
    if has_color and c_vecs:
        # [U22] The source vectors are fetched from the COLOUR population by
        # their axis NAMES, not by their positions in that tuple.
        # [U23 Lead 6] COLOR lum is -1..1; patch lum is 0..1. Apply the
        # affine re-base instead of copying the vector verbatim (debt row 4).
        color_lum_vec = population_slot_vector(c_vecs, "COLOR", "lum") or None
        if color_lum_vec:
            from core.population import population_centre_bins
            _color_axis = population_axis("COLOR", "lum")
            if _color_axis is not None:
                _centre = population_centre_bins(color_lum_vec, _color_axis)
                _value = (_centre / float(_color_axis.n_bins)) * 2.0 - 1.0
                _transformed = (_value + 1.0) / 2.0
                _c_lum = _vec("lum", _transformed)
            else:
                _c_lum = color_lum_vec
        _c_sat = population_slot_vector(c_vecs, "COLOR", "sat") or None
        _c_hue = population_slot_vector(c_vecs, "COLOR", "hue") or None
    _f_lum: Optional[Tuple[float, ...]] = None
    _f_sat: Optional[Tuple[float, ...]] = None
    _f_hue: Optional[Tuple[float, ...]] = None
    if flank is not None:
        _f_lum = _vec("lum", float(flank.get("mean_lum_left", 0.0)))
        _f_sat = _vec("sat", float(flank.get("mean_sat_contrast", 0.0)))
        # [M57 / 3.8] THE HUE SLOT CARRIES THE HUE (the flank's circular
        # mean opponent angle, `mean_hue`); a None mean_hue is the
        # unmeasured hue and ABSTAINS, exactly as the bins path now
        # carries ABSENT there [Audit-2].
        _f_hue = (_vec("hue", float(flank.get("mean_hue")))
                  if flank.get("mean_hue") is not None
                  else _absent_vec("hue"))
    if pooled is not None and any(
            pooled.get(k) is not None for k in ("lum", "sat", "hue")):
        # [Audit-3] a colour detection that carries bins but NO graded
        # population (has_color, c_vecs == ()) cannot fill a pooled-None
        # axis here, and the flank must not silently substitute: the
        # bins path (`if not c_q:`) keeps c_q on those axes, so falling
        # through to _f_* would make the two readings disagree.  Bail
        # to () exactly like the non-pooled `elif has_color` branch --
        # the degraded population_for_bins fallback then rebuilds the
        # population FROM the bins (pooled lum, c_q sat/hue), which is
        # the same material the lookup key names.  When pooled supplies
        # all three axes no bail is needed and none happens.
        if has_color and not c_vecs and any(
                pooled.get(k) is None for k in ("lum", "sat", "hue")):
            return ()
        # [O4 / M54 FIX-2] The enclosure-weighted figure-side material governs
        # per axis whenever it measured that axis; [Audit-2] the other
        # sources fill the axes it did not, and only an axis no source
        # measured abstains [M53 / D3].
        lum_vec = ((_vec("lum", float(pooled["lum"])))
                   if pooled.get("lum") is not None
                   else (_c_lum or _f_lum or _absent_vec("lum")))
        sat_vec = ((_vec("sat", float(pooled["sat"])))
                   if pooled.get("sat") is not None
                   else (_c_sat or _f_sat or _absent_vec("sat")))
        hue_vec = ((_vec("hue", float(pooled["hue"])))
                   if pooled.get("hue") is not None
                   else (_c_hue or _f_hue or _absent_vec("hue")))
    elif has_color:
        if not c_vecs:
            # the colour detection carries no graded vector: its continuous
            # levels are unavailable, so NO population is claimed for the
            # patch (the bins path reads it instead).
            return ()
        lum_vec, sat_vec, hue_vec = _c_lum, _c_sat, _c_hue
    elif flank is not None:
        lum_vec, sat_vec, hue_vec = _f_lum, _f_sat, _f_hue
    else:
        # [M53 / D3] No measurement at all: ABSTAIN (flat vector), never bin 0 (RED).
        lum_vec = _absent_vec("lum")
        sat_vec = _absent_vec("sat")
        hue_vec = _absent_vec("hue")
    if not lum_vec or not sat_vec or not hue_vec:
        return ()

    # --- the texture: the CONTINUOUS richness (a fraction in [0, 1]) ---
    tex_vec = _vec("tex", float(tex))
    if not tex_vec:
        return ()

    # --- the gradient: the ownership field's strength and signed side ---
    grad_strength = 0.0
    grad_side_vec: Optional[Tuple[float, ...]] = None
    if best_bo is not None:
        # the ownership detection's z IS its continuous strength
        grad_strength = float(getattr(best_bo, "z", 0.0) or 0.0)
        bo_pop = tuple(getattr(best_bo.sigma, "population", ()) or ())
        # [U22] the ownership's sign is its NAMED axis, not its position.
        grad_side_vec = (population_slot_vector(bo_pop, "BORDER_OWNERSHIP",
                                                "signed_dir") or None)
    grad_mag_vec = _vec("grad_mag", grad_strength)
    if not grad_mag_vec:
        return ()
    if grad_side_vec is None or len(grad_side_vec) != side_axis.n_bins:
        # no graded ownership vector: fall back to the signed direction the
        # bin names (the ONLY reading available in that case)
        signed = (float(grad_side_bin) + 0.5) / 4.0 - 1.0
        grad_side_vec = _vec("grad_side", (signed + 1.0) / 2.0)
    if not grad_side_vec or len(grad_side_vec) != side_axis.n_bins:
        return ()

    # Assembled in the registry's CURRENT slot order, from vectors addressed
    # by NAME -- so the tuple a reader zips with `slot_axes` is always the
    # tuple the registry describes.
    return population_from_named_vectors("SURFACE_PATCH", {
        "shape": _vec("shape", shape_c),
        "lum": lum_vec,
        "hue": hue_vec,
        "sat": sat_vec,
        "tex": tex_vec,
        "grad_mag": grad_mag_vec,
        "grad_side": grad_side_vec,
    })


def _enclosure_pooled_material(
    interior: Any,
    planes: Optional[Dict[str, Any]],
    x: float,
    y: float,
    radius: float,
) -> Optional[Dict[str, Optional[float]]]:
    """[O4] Surface material pooled by ENCLOSURE WEIGHT around a fragment.

    A surface statistic used to be a fixed window (the flanks' offset samples,
    or a region's own level): the window straddles the boundary, so the same
    fragment was described by a blend of figure and GROUND material. Here every
    pixel contributes `interior * gaussian`, so the enclosed side dominates
    without a hard mask. The planes are the front end's own:

      lum      the adapted luminance (0..1)
      sat      |opponent| = hypot(rg, by) (0..1-ish; the slot clamps)
      hue      circular mean of atan2(by, rg), in [0, 2*pi)
      tex      local |lum - local mean| normalised by the plane's p95,
               a second-order texture richness in [0, 1]

    Returns None when there is no field/planes; a per-key None means that
    plane's weighted mean had no support (all weights vanished) and the caller
    keeps its own fallback -- never a fabricated zero.
    """
    if interior is None or not planes:
        return None
    enc = interior.get("interior") if isinstance(interior, dict) else interior
    if enc is None:
        return None

    def _s(key: str) -> Optional[float]:
        p = planes.get(key)
        if p is None:
            return None
        return interior_weighted_sample(p, enc, x, y, radius)

    lum = _s("lum")
    sat = _s("sat")
    tc = _s("hue_cos")
    ts = _s("hue_sin")
    tex = _s("tex")
    hue: Optional[float] = None
    if tc is not None and ts is not None and (abs(tc) + abs(ts)) > 1e-12:
        hue = float(math.atan2(ts, tc) % (2.0 * math.pi))
    return {"lum": lum, "sat": sat, "hue": hue, "tex": tex}


def _symmetry_measurements(pts):
    """The symmetry SCORE and the symmetry AXIS ANGLE of a closed outline.

    The same computation contour_self_symmetry performs (lenses/
    derived_common.py), with the SAME resampling and chamfer helpers, but
    returning the CONTINUOUS score and the axis angle instead of their
    bins: the graded code needs the measurement the bins round off.

    The axis angle is None when the outline is isotropic (the score spread
    over the axes is below P.SYM_ISOTROPIC_SPREAD): there is no preferred
    axis, and the emitter's lookup key keeps the undefined sentinel.
    """
    R = _resample_closed(pts, P.SYM_RESAMPLE_N)
    if R is None:
        return 0.0, None
    R = R - R.mean(axis=0)
    rms = math.sqrt(float((R ** 2).sum(axis=1).mean())) + 1e-12
    tol = P.SYM_TAU * rms
    scores = []
    for k in range(P.SYM_N_AXES):
        phi = k * math.pi / P.SYM_N_AXES
        c2, s2 = math.cos(2 * phi), math.sin(2 * phi)
        M = np.array([[c2, s2], [s2, -c2]])
        scores.append(max(0.0, 1.0 - _chamfer(R @ M.T, R) / tol))
    best_k = int(np.argmax(scores))
    spread = max(scores) - min(scores)
    axis = (None if spread < P.SYM_ISOTROPIC_SPREAD
            else best_k * math.pi / P.SYM_N_AXES)
    return float(max(scores)), axis


def _region_shape_measurements(poly, observation, closed):
    """The CONTINUOUS measurements behind the REGION_SHAPE slots.

    polyline_shape_descriptor (lenses/derived_common.py) returns
    only the BINS; the graded code needs the pre-quantisation values, so
    they are recomputed here from the SAME polyline with the SAME formulas
    (the curvature histogram, the shoelace area and the elongation
    eigenvalue ratio), so the graded vector and the lookup index describe
    ONE measurement.

    Returns (hist_values, area_norm, elong_norm, sym_score, axis_angle).
    """
    n_pts = len(poly)
    periodic = bool(closed) and n_pts >= 3
    raw_area_sum = 0.0
    if periodic:
        for i in range(n_pts):
            p1 = poly[i]
            p2 = poly[(i + 1) % n_pts]
            raw_area_sum += p1[0] * p2[1] - p2[0] * p1[1]
    area = abs(raw_area_sum) / 2.0

    hist = [0.0] * P.REGION_SHAPE_CURV_BINS
    turns = [0.0] * n_pts
    _arc = 0.0
    for i in range(n_pts):
        p_prev = (poly[(i - 1) % n_pts] if periodic
                  else poly[max(0, i - 1)])
        p_curr = poly[i]
        p_next = (poly[(i + 1) % n_pts] if periodic
                  else poly[min(n_pts - 1, i + 1)])
        v1x = p_curr[0] - p_prev[0]
        v1y = p_curr[1] - p_prev[1]
        v2x = p_next[0] - p_curr[0]
        v2y = p_next[1] - p_curr[1]
        cross = v1x * v2y - v1y * v2x
        dot = v1x * v2x + v1y * v2y
        theta = math.atan2(cross, dot)
        if raw_area_sum < 0:
            theta = -theta
        turns[i] = theta
        bin_idx = int(
            math.floor(
                (theta + math.pi) / (2 * math.pi) * P.REGION_SHAPE_CURV_BINS
            )
        )
        bin_idx = min(P.REGION_SHAPE_CURV_BINS - 1, max(0, bin_idx))
        L_local = (math.hypot(v1x, v1y) + math.hypot(v2x, v2y)) / 2.0
        hist[bin_idx] += L_local
        _arc += L_local

    total_L = sum(hist)
    if total_L > 1e-6:
        hist = [h / total_L for h in hist]
    hist_values = [math.sqrt(h) for h in hist]

    img_area = _image_area(observation)
    area_norm = math.log10(max(area / img_area, 1e-6))

    _cx = sum(p[0] for p in poly) / n_pts
    _cy = sum(p[1] for p in poly) / n_pts
    _sxx = sum((p[0] - _cx) ** 2 for p in poly) / n_pts
    _syy = sum((p[1] - _cy) ** 2 for p in poly) / n_pts
    _sxy = sum((p[0] - _cx) * (p[1] - _cy) for p in poly) / n_pts
    _tr = _sxx + _syy
    _det = _sxx * _syy - _sxy * _sxy
    _disc = math.sqrt(max(0.0, _tr * _tr / 4.0 - _det))
    _l1 = _tr / 2.0 + _disc
    _l2 = _tr / 2.0 - _disc
    if _l2 > 1e-9:
        elong = math.sqrt(_l1 / _l2)
    elif _l1 > 1e-9:
        # A collinear / straight point set: the minor eigenvalue is zero, so
        # elongation is maximal (not 1.0, which would describe a circle).
        elong = 1e6
    else:
        elong = 1.0
    elong_norm = min(1.0, (elong - 1.0) / 4.0)

    sym_score, axis_angle = _symmetry_measurements(poly)
    return hist_values, area_norm, elong_norm, sym_score, axis_angle


def _shadow_mean_at_points(shadow_map, points_xy) -> Optional[float]:
    """[L15b] Mean shadow likelihood over (x, y) sample points.

    Points are (x, y) image coordinates (chain member vertices and
    anchor positions both use that convention -- verified against
    ``anchor_positions`` and the flank member ``vertex`` fields);
    indexing is ``shadow_map[iy, ix]`` with STRICT clipping:
    out-of-bounds and non-finite samples are skipped, never
    clamped onto an edge pixel.  Returns None when the map is
    missing/malformed (not 2-D, empty) or no usable sample exists
    -- the caller then leaves z unchanged."""
    if shadow_map is None:
        return None
    try:
        sm = np.asarray(shadow_map, float)
    except (TypeError, ValueError):
        return None
    if sm.ndim != 2 or sm.size == 0:
        return None
    h, w = sm.shape
    if points_xy is None:
        return None
    try:
        _plist = list(points_xy)
    except TypeError:
        return None
    vals = []
    for _p in _plist:
        try:
            _px, _py = float(_p[0]), float(_p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(_px) and math.isfinite(_py)):
            continue
        _ix, _iy = int(round(_px)), int(round(_py))
        if 0 <= _ix < w and 0 <= _iy < h:
            _v = float(sm[_iy, _ix])
            if math.isfinite(_v):
                vals.append(_v)
    if not vals:
        return None
    _m = float(np.mean(vals))
    return _m if math.isfinite(_m) else None


def _shadow_attenuated_z(z_val, shadow_mean) -> Any:
    """[L15b] Multiplicative shadow attenuation of a detection z:
    ``z * clip(1 - shadow_mean, 0.1, 1.0)``.  A zero shadow map
    preserves z identically (factor exactly 1.0 -- never REPLACE z
    with ``1 - shadow_mean``, which would inflate weak detections
    to full strength).  Any failure leaves z unchanged."""
    if shadow_mean is None:
        return z_val
    try:
        return float(float(z_val)
                     * float(np.clip(1.0 - float(shadow_mean), 0.1, 1.0)))
    except (TypeError, ValueError):
        return z_val


class SurfaceLens(HigherLens):
    """B12 [FIX v2] — V2/V4 Surface as Bounded Material Field (arity 7)."""

    # [L15b] opt-in shadow-confidence attenuation of emitted z
    # (default OFF -> legacy bit-identical; sigma.quantized and
    # population vectors are never modified either way).
    enable_l15b_shadow_conf: bool = False

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        observation: Optional[Any] = None,
        luminance: Optional[Any] = None,
        **kwargs,
    ) -> List[Detection]:
        if not current_detections:
            return []
        color_by = {d.alpha: d for d in current_detections.get("Color", [])}
        tex_by = {d.alpha: d for d in current_detections.get("Texture", [])}
        bo_by: Dict[Any, List[Any]] = defaultdict(list)
        for d in current_detections.get("BorderOwnership", []):
            bo_by[d.alpha].append(d)
        _bo_list = [d for group in bo_by.values() for d in group]
        _color_list = list(current_detections.get("Color", []))
        _tex_list = list(current_detections.get("Texture", []))

        # The FRAGMENT source: one surface per PEAK_CHAIN (a contour
        # fragment). There is no region and no entity any more -- the
        # material of a fragment is measured on its two flanks, with the
        # continuous interior field deciding which side is figure and which
        # is ground.
        chain_dets = list((current_detections or {}).get("PEAK_CHAIN", []))
        emitted = []
        if chain_dets:
            # Field entities: iterate anchors in the source's own order. Each
            # member of the chain contributes its flank contrast, so a chain
            # emits ONE detection per chain (not per member) whose slots are
            # the aggregate over members -- one figure, one surface.
            from perception.chain_flanks import (
                chain_flank_fields, flank_signature_slots,
            )
            # The front end's own colour planes, and the field's median
            # wavelength, are both derived from the SAME rgb plane the chain
            # lens was driven with. Probing the observation for them is not
            # usable here: the region-construction path carries no luminance
            # and no channels.
            channels = None
            med_wl = None
            shape = None
            rgb = luminance
            if rgb is None:
                rgb = getattr(observation, "_raw_image", None)
            if rgb is not None:
                rgb = np.asarray(rgb)
                if rgb.ndim >= 2:
                    shape = (int(rgb.shape[0]), int(rgb.shape[1]))
                if rgb.ndim == 3:
                    # planes_from_rgb gives the SAME adapted luminance the
                    # chains were derived from; the retinex lum_comp this
                    # replaced is a different plane (max difference 0.95).
                    channels = planes_from_rgb(rgb)
                    if channels is not None:
                        try:
                            f = field_from_luminance(
                                np.asarray(channels.get("lum", [0]),
                                           dtype=np.float32))
                            sfs = np.asarray(f["sfs"], dtype=np.float64)
                            med_wl = float(np.median(
                                1.0 / np.maximum(sfs, 1e-6)))
                        except (ValueError, TypeError, FloatingPointError):
                            med_wl = None

            # [O4] THE ENCLOSURE FIELD AND THE MATERIAL PLANES, computed ONCE
            # per frame. The surface of every fragment is pooled from these
            # planes by the continuous interior field, so a fragment's
            # material is the FIGURE's material and not a fixed window that
            # straddles the boundary. Built only when the front end's planes
            # exist: otherwise `pool_planes`/`interior` stay None and the
            # emission path is byte-identical to the pre-O4 path.
            pool_planes = None
            interior = None
            if channels is not None:
                _lum_p = np.asarray(channels.get("lum"), dtype=np.float64)
                _rg_p = np.asarray(channels.get("rg"), dtype=np.float64)
                _by_p = np.asarray(channels.get("by"), dtype=np.float64)
                if (_lum_p.ndim == 2 and _rg_p.shape == _lum_p.shape
                        and _by_p.shape == _lum_p.shape):
                    from scipy.ndimage import gaussian_filter as _gf
                    _hue_p = np.arctan2(_by_p, _rg_p) % (2.0 * math.pi)
                    _loc = _gf(_lum_p, sigma=2.0, mode="nearest")
                    _dev = np.abs(_lum_p - _loc)
                    _scale = float(np.percentile(_dev, 95.0)) if _dev.size else 0.0
                    if not np.isfinite(_scale) or _scale <= 1e-12:
                        _scale = float(_dev.max()) if _dev.size else 1.0
                    pool_planes = {
                        "lum": _lum_p,
                        "sat": np.hypot(_rg_p, _by_p),
                        "hue_cos": np.cos(_hue_p),
                        "hue_sin": np.sin(_hue_p),
                        "tex": np.clip(_dev / max(_scale, 1e-12), 0.0, 1.0),
                    }
                    try:
                        # [M53 / D2] Pass opponent chroma alongside luminance so isoluminant
                        # boundaries are preserved in the interior field.
                        _chroma_p = np.stack([_rg_p, _by_p], axis=-1).astype(np.float32)
                        interior = interior_field_for(None, luminance=_lum_p, chroma=_chroma_p)
                    except (ValueError, TypeError, KeyError, FloatingPointError):
                        interior = None
                        pool_planes = None

            for det in chain_dets:
                anchor = det.alpha
                flank = None
                if det is not None and med_wl and channels:
                    try:
                        fld = chain_flank_fields(
                            det, anchor_positions, med_wl, channels,
                            image_shape=shape)
                        if fld is not None:
                            # flatten the named slot dict into the flank dict
                            # so _emit_one reads plain keys, and keep the raw
                            # slot set too for diagnostics
                            fld.update(flank_signature_slots(fld))
                            fld["slots"] = fld
                            flank = fld
                    except (ValueError, TypeError, KeyError, FloatingPointError):
                        flank = None
                if _LENS_ANCHOR_RES:
                    # [M36/AUDIT-C2] EACH LOOKUP GOES THROUGH ITS PRODUCER'S BAND.
                    # `anchor` is a PEAK_CHAIN anchor (1e9 + 1e5 + k); `bo_by` is
                    # keyed by CONTOUR_PEAK anchors (1e9 + i) and `color_by`/
                    # `tex_by` by region ids, so all three .get() calls above miss
                    # on EVERY row.  The chain's own member peaks give its
                    # BorderOwnership rows; the nearest region-keyed Colour/Texture
                    # gives its material.
                    _pos = (anchor_positions or {}).get(anchor)
                    bo_field = _anchors.bo_for_chain(
                        det, bo_by, anchor_positions, bo_dets=_bo_list)
                    c_det = _anchors.nearest(_color_list, _pos, anchor_positions,
                                             name="surface.color")
                    t_det = _anchors.nearest(_tex_list, _pos, anchor_positions,
                                             name="surface.texture")
                else:
                    bo_field = bo_by.get(anchor, [])
                    c_det = color_by.get(anchor)
                    t_det = tex_by.get(anchor)
                emitted.append(self._emit_one(
                    t, anchor, 1.0, bo_field, c_det, t_det,
                    flank, current_detections, observation,
                    anchor_positions, interior, pool_planes))
        self._emitted_total += len(emitted)
        return emitted

    def _emit_one(
        self,
        t: int,
        anchor: Any,
        z_val: Any,
        bo_field: List[Any],
        c_det: Any,
        t_det: Any,
        flank: Optional[Dict[str, Any]],
        current_detections: Optional[Dict[str, List[Detection]]],
        observation: Optional[Any],
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
        interior: Optional[Dict[str, Any]] = None,
        pool_planes: Optional[Dict[str, Any]] = None,
    ) -> Detection:
        """One Surface detection for one entity, from either entity source.

        The material slots come from the entity's own Colour/Texture
        detections when present, else from the field region's surface sample
        -- that fallback is what keeps a field region emittable without the
        segmenter's region descriptors.
        """
        curvs = [
            slot_value(d.sigma, "BORDER_OWNERSHIP", "curvature", default=0.0)
            for d in bo_field
            if len(d.sigma.quantized) >= 4
        ]
        shape_bin = 0.0
        shape_c = 0.0
        if curvs:
            mean_c = sum(curvs) / len(curvs)
            var_c = sum((c - mean_c) ** 2 for c in curvs) / len(curvs)
            # the CONTINUOUS curvature spread (the emitter normalises it by
            # the same 12.25 the shape bin uses)
            shape_c = var_c / 12.25
            shape_bin = float(quantise(_SURFACE_SPEC["shape"], shape_c))

        # [O1] THE COLOUR IS READ BY NAME, FROM THE COLOUR'S OWN UNIT
        # TABLE -- not by position across a class boundary.  The surface's
        # lum/hue/sat slots carry the colour's own LEVELS (its bin index
        # on the colour's own axis), which is exactly what the unit table
        # says they are.
        c_q = ()
        if (c_det is not None
                and getattr(c_det.sigma, "class_", "") == "COLOR"
                and len(c_det.sigma.quantized) >= 5):
            c_q = c_det.sigma.quantized
        # [Audit-2] an axis no source has measured yet carries ABSENT,
        # not a fabricated 0.0 level (bin 0): the flank path below and
        # the pooled override fill what they measure, and whatever is
        # still ABSENT at the tuple is written as ABSENT -- the same
        # abstention `_surface_population` encodes as a flat vector.
        lum = slot_value(c_det.sigma, "COLOR", "lum", default=0.0) if c_q else ABSENT
        sat = slot_value(c_det.sigma, "COLOR", "sat", default=0.0) if c_q else ABSENT
        hue = slot_value(c_det.sigma, "COLOR", "hue", default=0.0) if c_q else ABSENT
        # [ROUND 10 / D] Texture. `texture_richness` already prefers the B4
        # rich signature (second-order statistics of the pooled Gabor complex
        # energy) when the region carries one; for a field-region surface with
        # no B4 detection, the flank fields' luminance variance is the
        # second-order stand-in computed from the same front-end energies.
        # Both are FRACTIONS in [0, 1] -- the unit table's unit for the
        # texture slot.
        tex = texture_richness(t_det) if t_det is not None else 0.0
        if tex <= 0.0 and flank is not None:
            tex = min(1.0, float(flank.get("lum_variance", 0.0)))

        # [O4] ENCLOSURE-WEIGHTED SURFACE POOLING. When the frame's interior
        # field and material planes exist, a fragment's material is the mean
        # of the planes weighted by the continuous interior field: pixels on
        # the FIGURE side dominate without a hard mask, so the surface is the
        # enclosed material and not a fixed window straddling the boundary.
        # `None` (no field / no planes) leaves every value below untouched,
        # so the pre-O4 emission path is byte-identical.
        _pooled: Optional[Dict[str, Optional[float]]] = None
        if interior is not None and pool_planes is not None:
            _pos = (anchor_positions or {}).get(anchor)
            if _pos is not None and len(_pos) >= 2:
                _radius = float(P.INTERIOR_PROBE_PX)
                if flank is not None and flank.get("offset_px"):
                    _radius = max(_radius, float(flank["offset_px"]))
                _radius = max(2.0, 2.0 * _radius)
                _pooled = _enclosure_pooled_material(
                    interior, pool_planes, float(_pos[0]), float(_pos[1]),
                    _radius)
                # The texture slot is a MATERIAL property in every path, so
                # the enclosure-pooled richness replaces the flank variance
                # whenever it is available.
                if _pooled is not None and _pooled.get("tex") is not None:
                    tex = float(_pooled["tex"])

        # [W1] A field region with no region-level Color/Texture detection
        # still carries a material description. Flank contrast is preferred
        # (Slice 2): it is what makes a field region emittable AND what makes
        # its slots vary -- Slice 0c showed the interior-only fallback
        # collapses 80 emissions to 3 signatures, which dedupe to 0 new graph
        # nodes. The interior sample is the last-resort fallback.
        if not c_q:
            if flank is not None:
                # [P1-10] The CONTINUOUS measurements the flank fields carry,
                # NOT the bins re-binned.
                #
                # The slots used to be built from `lum_level_bin`,
                # `sat_contrast_bin` and `lum_contrast_bin` -- the flank
                # fields' own 8-bin summaries, re-binned onto this class'
                # axes. That threw away the sub-bin position AND, for the hue
                # slot, half the axis: the luminance contrast (a fraction) was
                # carried through an 8-level intermediate and then placed on a
                # 16-cycle, so the lookup key could only ever name the lower
                # half of the hue axis.
                #
                # The flank fields carry the measurements themselves:
                #   mean_lum_left      the mean flank luminance level;
                #   mean_sat_contrast  the mean opponent magnitude difference;
                #   the members' lum_diff  the per-member luminance difference.
                # The levels below are those measurements expressed in the
                # slots' own level counts (the unit table's convention: the
                # level IS the bin index), so the lookup key and the graded
                # population name the SAME measurement.
                lum = (float(flank.get("mean_lum_left", 0.0))
                       * float(_SURFACE_SPEC["lum"].n_bins))
                sat = (float(flank.get("mean_sat_contrast", 0.0))
                       * float(_SURFACE_SPEC["sat"].n_bins))
                # [Audit-2] a None mean_hue is the UNMEASURED hue: it
                # must not raise in float(None), and it must not
                # fabricate RED (the 0.0 level).  It stays ABSENT --
                # aligned with `_surface_population`, which abstains
                # (flat vector) on the same axis -- and the hue cycle
                # below is never fed the sentinel (guarded there).
                _mean_hue = flank.get("mean_hue")
                hue = (float(_mean_hue) / (2.0 * math.pi) * 16.0
                       if _mean_hue is not None else ABSENT)
        # [O4] The enclosure-pooled material, when available, is the
        # surface's OWN measurement and supersedes the flank estimate.
        # [Audit] this override was trapped inside `if not c_q:`, so
        # the bins preferred c_det while `_surface_population`
        # preferred _pooled -- the two readings disagreed about the
        # source.  The pooled material now overrides c_det per axis
        # whenever _pooled provides that axis (a None pooled field
        # keeps the c_det/flank value); spans are the same
        # (lum/sat 0..1, hue 0..2*pi) mapped onto the slots' own
        # level counts, exactly as the flank path does.
        if _pooled is not None:
            if _pooled.get("lum") is not None:
                lum = (float(_pooled["lum"])
                       * float(_SURFACE_SPEC["lum"].n_bins))
            if _pooled.get("sat") is not None:
                sat = (float(_pooled["sat"])
                       * float(_SURFACE_SPEC["sat"].n_bins))
            if _pooled.get("hue") is not None:
                hue = (float(_pooled["hue"]) / (2.0 * math.pi) * 16.0)

        best = max(
            bo_field,
            key=lambda d: slot_value(d.sigma, "BORDER_OWNERSHIP", "strength",
                                     default=-1.0),
        ) if bo_field else None
        grad_mag_bin, grad_side = 0.0, 0.0
        if best is not None and len(best.sigma.quantized) >= 4:
            grad_side = slot_value(best.sigma, "BORDER_OWNERSHIP", "signed_dir",
                                   default=0.0)
            grad_mag_bin = slot_value(best.sigma, "BORDER_OWNERSHIP", "strength",
                                      default=0.0)

        # [Audit-2] ABSENT is written through as ABSENT and NEVER fed
        # to _level_bin / qi_circ (neither checks is_absent): an
        # unmeasured axis abstains in the bins exactly as
        # `_surface_population` abstains in the graded vectors.
        quantized = (
            float(shape_bin),
            float(ABSENT) if is_absent(lum)
            else float(_level_bin(_SURFACE_SPEC["lum"], lum)),
            # The hue slot carries the SOURCE detection's level: its bin IS
            # that level's index on the 16-cycle (the angular axis' index),
            # and the graded axis is that same axis. The level is written
            # directly because the level -> angle conversion is not exactly
            # invertible in floating point (11/16 of a turn is not a
            # representable multiple of pi/8).
            float(ABSENT) if is_absent(hue)
            else float(qi_circ(hue, 16.0, 16)),
            float(ABSENT) if is_absent(sat)
            else float(_level_bin(_SURFACE_SPEC["sat"], sat)),
            float(quantise(_SURFACE_SPEC["tex"], float(tex or 0.0))),
            float(_level_bin(_SURFACE_SPEC["grad_mag"], grad_mag_bin)),
            float(_level_bin(_SURFACE_SPEC["grad_side"], grad_side)),
        )

        # [GRADED POPULATION] The CONTINUOUS material measurements of the
        # patch, in the order the SURFACE_PATCH graded layout declares
        # (core.registries.POPULATION_SLOTS["SURFACE_PATCH"]): the shape
        # (the spread of the boundary curvature), the luminance, the hue,
        # the saturation, the texture richness, the gradient magnitude (the
        # ownership field's strength) and the gradient side (its signed
        # direction). The bins stay the lookup key; the activity vector
        # keeps the sub-bin position each bin rounds off.
        #
        # Two sources, both MEASUREMENTS, never a bin index:
        #   * the colour detection's own graded vectors (its CONTINUOUS
        #     luminance / saturation / hue), projected onto this axis: the
        #     colour's span (-1..1 for the luminance) and this axis' span
        #     (0..1) are the same affine map, so the projection is exact
        #     and the patch's vector IS the colour's vector;
        #   * the flank fields' continuous statistics (the mean flank
        #     luminance, the mean opponent contrast and the mean flank
        #     luminance difference), which is what the flank path measures.
        _pop = _surface_population(
            shape_c=shape_c,
            color_pop=(getattr(c_det.sigma, "population", ())
                       if c_det is not None else ()),
            flank=flank,
            has_color=bool(c_q),
            tex=clamp(float(tex or 0.0), 0.0, 1.0),
            grad_side_bin=grad_side,
            best_bo=best,
            pooled=_pooled,
        )
        if not _pop:
            # No continuous source for some axis: keep the coarse-bins
            # population (never a mis-shaped one) rather than dropping the
            # graded reading entirely.  [Audit-2] `population_for_bins`
            # does not check is_absent, so ABSENT bins are sanitized to
            # 0.0 for the call; [Audit-3] the vectors built for those
            # slots are then REPLACED with flat uniform abstentions
            # (1/n_bins, the `_absent_vec` idiom) instead of the sharp
            # bin-0.0 bump the sanitized input would have produced.
            # The stored lookup key keeps the sentinel either way.
            _pop = population_for_bins(
                "SURFACE_PATCH",
                tuple(0.0 if is_absent(_q) else _q for _q in quantized))
            if _pop and len(_pop) == len(quantized):
                from core.registries import POPULATION_AXES as _POP_AXES
                _axes = _POP_AXES.get("SURFACE_PATCH") or ()
                if len(_axes) == len(_pop):
                    _pop = tuple(
                        tuple([1.0 / float(_ax.n_bins)] * int(_ax.n_bins))
                        if (is_absent(_q) and int(_ax.n_bins) > 0) else _vec
                        for _q, _ax, _vec in zip(quantized, _axes, _pop))

        # [L15b] opt-in shadow attenuation of z ONLY (sigma.quantized
        # and the population vector are never modified).  Sample
        # points are the chain member vertices (x, y) when flank
        # fields exist, else the anchor position; a missing or
        # malformed shadow map leaves z unchanged.
        _z_out = z_val
        if getattr(self, "enable_l15b_shadow_conf", False):
            _pts_sh = []
            if flank is not None:
                for _m in (flank.get("members") or ()):
                    _v = _m.get("vertex") if isinstance(_m, dict) else None
                    if _v is not None:
                        _pts_sh.append(_v)
            if not _pts_sh:
                _pos_sh = (anchor_positions or {}).get(anchor)
                if _pos_sh is not None and len(_pos_sh) >= 2:
                    _pts_sh.append((_pos_sh[0], _pos_sh[1]))
            _smean = _shadow_mean_at_points(
                getattr(observation, "_shadow_map", None), _pts_sh)
            _z_out = _shadow_attenuated_z(z_val, _smean)

        return Detection(
            k="Surface",
            source_layer=1,
            scale=0,
            sigma=TypedSignature(
                kind="CANONICAL",
                class_="SURFACE_PATCH",
                relation="SURFACE_MATERIAL",
                quantized=quantized,
                population=_pop,
            ),
            alpha=anchor,
            z=_z_out,
            t=t,
            rho=(
                ("entity", anchor, 0, "+"),
                ("boundary", anchor, 0, "+"),
            ),
        )

class IllusoryContourLens(HigherLens):
    """B17 — V2 Modal Completion (Illusory Contours) (arity 3)."""

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        **kwargs,
    ) -> List[Detection]:
        if not current_detections:
            return []
        end_dets = current_detections.get("EndStopped", [])
        if not end_dets:
            end_dets = current_detections.get("Termination", [])
        if not end_dets or extraction_scale <= 0.0:
            return []

        max_gap = P.KAPPA_ILLUSORY_MAX_GAP * extraction_scale
        angle_tol = P.ILLUSORY_ANGLE_TOL_RAD
        candidates = []
        n_theta = P.ORIENTATION_N_THETA

        grid = defaultdict(list)
        for d in sorted(end_dets, key=_detection_sort_key):
            p = (anchor_positions or {}).get(d.alpha)
            if p is None and isinstance(d.alpha, tuple) and len(d.alpha) >= 2:
                p = d.alpha
            if p is not None and len(p) >= 2:
                grid[(int(p[0] // max_gap), int(p[1] // max_gap))].append((d, p))

        seen_pairs = set()
        for (cx, cy), cell in grid.items():
            neigh = []
            for off in itertools.product((-1, 0, 1), repeat=2):
                neigh.extend(grid.get((cx + off[0], cy + off[1]), ()))
            for i, (d1, p1) in enumerate(neigh):
                #: [D16] the input detections are EndStopped, not IllusoryContour: read the
                #: theta slot under the CORRECT class. Both map to slot 0 today, so this is
                #: bit-identical now, but it is a latent defect the moment the slot tables diverge.
                theta1_bin = slot_value(d1.sigma, "ENDSTOPPED", "theta",
                                        default=0.0)
                s1 = d1.z
                for d2, p2 in neigh[i + 1 :]:
                    _a1, _a2 = serialize_value(d1.alpha), serialize_value(d2.alpha)
                    pair_key = ((_a1, _a2) if _a1 <= _a2 else (_a2, _a1))
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    if d1.alpha == d2.alpha:
                        continue
                    theta2_bin = slot_value(d2.sigma, "ENDSTOPPED",
                                            "theta", default=0.0)
                    s2 = d2.z

                    dx = p2[0] - p1[0]
                    dy = p2[1] - p1[1]
                    dist = math.hypot(dx, dy)
                    if dist < 1e-6 or dist > max_gap:
                        continue

                    # EndStoppedLens stores the bar axis at theta_bin * pi / n_theta
                    # with a round quantizer (perception/filters._gabor_kernel:
                    # channel theta IS the bar tangent). No half-bin shift and no
                    # +pi/2 carrier rotation.
                    t1 = theta1_bin * math.pi / n_theta
                    t2 = theta2_bin * math.pi / n_theta
                    if _aang(t1, t2) > angle_tol:
                        continue
                    phi = math.atan2(dy, dx) % math.pi
                    if (
                        _aang(phi, t1) > angle_tol
                        or _aang(phi, t2) > angle_tol
                    ):
                        continue
                    if not (
                        _opens_toward(d1, (dx, dy), n_theta)
                        and _opens_toward(d2, (-dx, -dy), n_theta)
                    ):
                        continue

                    strength = s1 * s2 * math.exp(-dist / max_gap)
                    candidates.append((strength, t1, dist, p1, p2, d1, d2))

        candidates.sort(key=lambda x: (-x[0], serialize_value(x[5].alpha),
                                       serialize_value(x[6].alpha)))

        used, kept = set(), []
        for cand in candidates[: P.ILLUSORY_MAX_CANDIDATES]:
            k1 = serialize_value(cand[5].alpha)
            k2 = serialize_value(cand[6].alpha)
            if k1 in used or k2 in used:
                continue
            used.update((k1, k2))
            kept.append(cand)

        emitted = []
        for strength, theta, dist, p1, p2, d1, d2 in kept:
            if strength < 0.05:
                continue
            mid_x = (p1[0] + p2[0]) / 2.0
            mid_y = (p1[1] + p2[1]) / 2.0
            synthetic_anchor = hash_64(
                serialize_tuple([
                    serialize_value(d1.alpha),
                    serialize_value(d2.alpha),
                    serialize_int(int(round(mid_x))),
                    serialize_int(int(round(mid_y))),
                ])
            )
            alpha = synthetic_anchor
            # [UNIT TABLE] The bins come from the class' unit table
            # (core.registries.POPULATION_SLOTS["ILLUSORY_CONTOUR"]), so the
            # lookup index and the graded population are quantisations of the
            # SAME measurements in the SAME units.
            theta_bin = int(quantise(_ILLUSORY_SPEC["theta"], float(theta)))
            length_norm = min(1.0, dist / max_gap)
            length_bin = int(quantise(_ILLUSORY_SPEC["length"],
                                      float(length_norm)))
            # [Audit] the clamped strength_norm feeds BOTH the bin and
            # the graded population (it was computed then ignored, so a
            # strength > 1 saturated the bin but not the population).
            strength_norm = min(1.0, max(0.0, float(strength)))
            strength_bin = int(quantise(_ILLUSORY_SPEC["strength"],
                                        float(strength_norm)))

            # [GRADED POPULATION] The CONTINUOUS completion measurements: the
            # axial orientation (radians), the gap length as a fraction of
            # the maximum illusory gap, and the completion strength.
            _ic_pop = population_from_values(
                "ILLUSORY_CONTOUR",
                (float(theta), float(length_norm), float(strength_norm)),
            )

            emitted.append(
                Detection(
                    k="IllusoryContour",
                    source_layer=1,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_="ILLUSORY_CONTOUR",
                        relation="MODAL_COMPLETION",
                        quantized=(
                            float(theta_bin),
                            float(length_bin),
                            float(strength_bin),
                        ),
                        population=_ic_pop,
                    ),
                    alpha=alpha,
                    # z is a CONFIDENCE in [0, 1]: the completion strength.
                    z=float(min(1.0, max(0.0, strength))),
                    t=t,
                    rho=(
                        ("entity", alpha, 0, "+"),
                        ("inducer_1", d1.alpha, 0, "+"),
                        ("inducer_2", d2.alpha, 0, "+"),
                    ),
                )
            )
        self._emitted_total += len(emitted)
        return emitted

def _member_anchor(anchor: Any) -> Any:
    """The position-map key for a role anchor.

    [M60-C / C5] A `rho` role carries an ANCHOR TUPLE -- (anchor id, surface,
    region, label) -- while the position map is keyed by the ANCHOR ID ALONE.
    Looking the tuple up directly could never hit (measured: 40/40 misses on
    apple/1, so 0 contours ever reached the CurveComplex link rule), which
    silently disabled the whole grouping. A non-tuple anchor is returned as it
    is, so a map keyed by the tuple itself keeps working.
    """
    #: [Build B3 audit] unwrap ONLY the canonical typed role anchor
    #: (id, surface, region, label); keypoint/segment tuple anchors stay
    #: intact so one typed anchor contract applies everywhere.
    if (isinstance(anchor, tuple) and len(anchor) == 4
            and isinstance(anchor[0], int) and isinstance(anchor[1], int)
            and isinstance(anchor[2], int)):
        return anchor[0]
    return anchor


# [Audit] moved verbatim from the deleted perception/attachment.py
# (its only live consumers were the two helpers below).
def _members(det: Any) -> List[Any]:
    """Member anchors of a detection, in the ordinal order its `rho` gives."""
    pairs = []
    for role in (getattr(det, "rho", None) or ()):
        if len(role) >= 3 and role[0] == "member" and isinstance(role[2], int):
            pairs.append((role[2], role[1]))
    pairs.sort(key=lambda p: p[0])
    return [a for _o, a in pairs]


def _xy(positions: Dict[Any, Any], anchor: Any) -> Optional[Tuple[float, float]]:
    try:
        p = positions.get(anchor)
    except TypeError:
        return None
    if p is None or len(p) < 2:
        return None
    x, y = float(p[0]), float(p[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


class CurveComplexLens(HigherLens):
    """B.8 — V4 curve-bundles over Contour and Junction.

    Builds a neighbour graph over the V2 nodes from CONTOUR_CONTINUITY and
    JUNCTION_CONTOUR edges, then takes connected components that contain at
    least one Contour. The component's SHAPE_ARRANGEMENT signature (arity 24,
    matching CONSTITUTIONAL_RANGES["CURVE_COMPLEX"]) is:
        (n_contours, n_junctions, extent, closure,
         8 curvature-template bins, 12 template-population bins)
    """

    def __init__(self) -> None:
        super().__init__()
        self._skipped_no_position = 0
        self._skipped_no_component = 0
        self._candidates_evaluated = 0

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "emitted_total": self._emitted_total,
            "skipped_no_position": self._skipped_no_position,
            "skipped_no_component": self._skipped_no_component,
            "candidates_evaluated": self._candidates_evaluated,
        }

    # NOTE: retained as the documented reference implementation of the
    # geometric component rule. On c2f44b3 no live caller invokes it; it is
    # kept for A3 evaluation rather than silently deleted.
    @staticmethod
    def _geometric_components(
        node_id_to_detection: Dict[int, Detection],
        node_id_to_kind: Dict[int, str],
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
        extraction_scale: float,
    ) -> List[Set[int]]:
        """[STAGE 6 / R5] Components by the geometric link rule.

        One Contour per pattern node (the detection the lens already keeps),
        keyed by its node id; Junction-kind nodes at their anchor position.
        A Contour without a positioned member is its own component, as a
        degree-0 node was before."""
        from perception import complex_links as _cl

        pos = anchor_positions or {}
        contours = []
        junctions = []
        alone: List[Set[int]] = []
        for nid in sorted(node_id_to_detection):
            det = node_id_to_detection[nid]
            if node_id_to_kind[nid] == "Contour":
                # [M60-C / C5] THE POSITIONS WERE UNREACHABLE, so the whole
                # geometric link rule grouped NOTHING.
                #
                # `_members` returns the detections' role anchors as TUPLES
                # such as (205, 9, 0, 'simple') -- (anchor id, surface, region,
                # label). The position map is keyed by the ANCHOR ID ALONE
                # (measured: 649 keys, every one an int 0..648). So
                # `_xy(pos, (205, 9, 0, 'simple'))` was a dict lookup that could
                # NEVER hit, and returned None for every member of every
                # contour -- `contour_ends` was called 40 times on apple/1 with
                # ZERO points each time and returned None 40/40. Every contour
                # became its own `alone` component, `group()` received
                # (0 contours, 0 junctions), and the rule that exists to end
                # contour complexes out of gap and bend did nothing at all.
                #
                # Measured on apple/1: `_xy(pos, 205)` IS (190.0, 89.0) while
                # `_xy(pos, (205, 9, 0, 'simple'))` is None. The anchor id is
                # the first element of the role tuple, so it is unwrapped here.
                # Nothing is fabricated: a member whose anchor id is absent
                # from the map still yields None and is still skipped.
                pts = [q for q in (_xy(pos, _member_anchor(a))
                                   for a in _members(det))
                       if q is not None]
                cq = det.sigma.quantized
                theta = (((float(cq[1]) + 0.5) * math.pi
                          / float(P.ORIENTATION_N_THETA)) % math.pi
                         if len(cq) > 1 else None)
                ce = _cl.contour_ends(nid, pts, theta)
                if ce is None:
                    alone.append({nid})
                else:
                    contours.append(ce)
            else:
                # the same unwrap: a Junction's alpha is a role tuple as well
                q = _xy(pos, _member_anchor(det.alpha))
                if q is not None:
                    junctions.append((nid, q))
        comps, _stats = _cl.group(contours, junctions, float(extraction_scale))
        out = [set(cc) | set(jj) for cc, jj in comps] + alone
        out.sort(key=lambda c: min(c))
        return out

    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
    ) -> List[Detection]:
        if extraction_scale <= 0.0:
            self._skipped_no_position += 1
            return []

        contour_dets = current_detections.get("Contour", [])
        junction_dets = current_detections.get("Junction", [])
        if not contour_dets and not junction_dets:
            self._skipped_no_component += 1
            return []

        node_id_to_detection: Dict[int, Detection] = {}
        node_id_to_kind: Dict[int, str] = {}
        for det in sorted(contour_dets, key=_detection_sort_key):
            if len(det.sigma.quantized) < 4:
                continue
            nid = concept_graph.get_or_create_pattern_node(
                det.k,
                salted_sig_hash(det.k, _node_signature_hash(det.sigma),
                                getattr(det, 'alpha', None)), signature=det.sigma
            )
            node_id_to_detection.setdefault(nid, det)
            node_id_to_kind.setdefault(nid, "Contour")
        for det in sorted(junction_dets, key=_detection_sort_key):
            if len(det.sigma.quantized) < 3:
                continue
            nid = concept_graph.get_or_create_pattern_node(
                det.k,
                salted_sig_hash(det.k, _node_signature_hash(det.sigma),
                                getattr(det, 'alpha', None)), signature=det.sigma
            )
            node_id_to_detection.setdefault(nid, det)
            node_id_to_kind.setdefault(nid, "Junction")

        # Weight filter: THETA_CONTOUR_EDGE for BOTH edge types. V4 is
        # structural topology over pairs that have already proven their
        # continuity through the V2 EMA, so one gate is right; a second,
        # stricter gate would drop bundles whose junction links are
        # legitimately weaker than their contour links.
        # Every admitted V2 node enters the component graph, including
        # degree-0 nodes: an isolated contour is a singleton component and
        # may emit as topology class 0 (single closed loop) or 1 (single
        # open contour). Seeding only edge-endpoints made those classes
        # unreachable even after the size guard was lifted.
        G_v4: Dict[int, Set[int]] = defaultdict(set)
        for nid in node_id_to_detection:
            G_v4[nid]  # touch: register degree-0 nodes as components
        for nid in node_id_to_detection:
            for edge in concept_graph.get_outgoing_edges(nid):
                if edge.edge_type not in (
                    EdgeType.CONTOUR_CONTINUITY, EdgeType.JUNCTION_CONTOUR
                ):
                    continue
                #: [D15] use the association strength valid during step t, not edge.weight
                #: (the homeostatic EMA is only updated in Phase 5, after this tier).
                if edge_association_strength(edge, t) < P.THETA_CONTOUR_EDGE:
                    continue
                if edge.child not in node_id_to_detection:
                    continue
                G_v4[nid].add(edge.child)
                G_v4[edge.child].add(nid)
            for edge in concept_graph.get_incoming_edges(nid):
                if edge.edge_type not in (
                    EdgeType.CONTOUR_CONTINUITY, EdgeType.JUNCTION_CONTOUR
                ):
                    continue
                #: [D15] use the association strength valid during step t, not edge.weight
                if edge_association_strength(edge, t) < P.THETA_CONTOUR_EDGE:
                    continue
                if edge.parent not in node_id_to_detection:
                    continue
                G_v4[nid].add(edge.parent)
                G_v4[edge.parent].add(nid)

        visited: Set[int] = set()
        components: List[Set[int]] = []
        for start in sorted(G_v4.keys()):
            if start in visited:
                continue
            comp: Set[int] = set()
            stack = [start]
            visited.add(start)
            while stack:
                x = stack.pop()
                comp.add(x)
                for y in sorted(G_v4.get(x, ())):
                    if y not in visited:
                        visited.add(y)
                        stack.append(y)
            components.append(comp)


        emitted: List[Detection] = []
        for comp in components:
            # [Fix: unreachable topology classes] The old `len(comp) < 2`
            # guard skipped single-contour components, which made topology
            # classes 0 (single closed loop) and 1 (single open contour) --
            # two of the four classes this lens was designed to emit --
            # unreachable, and starved the whole Part/ObjectShape tier
            # whenever an object's structure condenses into one outline.
            # The contour-content check just below already rejects pure-
            # junction comps; size is not evidence.
            contour_ids = sorted(
                [n for n in comp if node_id_to_kind[n] == "Contour"]
            )
            junction_ids = sorted(
                [n for n in comp if node_id_to_kind[n] == "Junction"]
            )
            # A bundle of pure junctions carries no curve structure.
            if len(contour_ids) < 1:
                continue

            self._candidates_evaluated += 1

            # [UNIT TABLE] The bins come from the class' unit table
            # (core.registries.POPULATION_SLOTS["CURVE_COMPLEX"]), so the
            # lookup index and the graded population are quantisations of
            # the SAME measurements in the SAME units.
            n_c_bin = quantise(_CURVE_COMPLEX_SPEC["n_contours"],
                               float(len(contour_ids)))
            n_j_bin = quantise(_CURVE_COMPLEX_SPEC["n_junctions"],
                               float(len(junction_ids)))

            sorted_member_ids = sorted(comp)
            # alpha is a live observation anchor, so it is the FIRST
            # MEMBER's anchor, not a synthesised centroid (which would not be
            # a key in anchor_positions and could not be looked up later).
            first_member_node_id = sorted_member_ids[0]
            first_member_anchor = node_id_to_detection[
                first_member_node_id
            ].alpha

            # [Object-center pooling] Carry the complex's full V1 member
            # footprint ("member" anchor roles) so downstream lenses can
            # locate the structure CENTROID. Rim-only identity (first
            # member) sits on the object boundary; the footprint centroid
            # sits inside it. Deterministic: anchors deduplicated and
            # canonically ordered; ordinals re-indexed after ordering.
            footprint: List[Any] = []
            seen_anchor: Set[Any] = set()
            for mid in sorted_member_ids:
                for a in _extract_member_anchors(node_id_to_detection[mid]):
                    if a in seen_anchor:
                        continue
                    seen_anchor.add(a)
                    footprint.append(a)
            if not footprint:
                footprint = [first_member_anchor]
            footprint = sorted(footprint, key=serialize_value)

            # Spatial extent: normalised span of the component's anchors.
            _pts: List[Tuple[float, float]] = []
            for a in footprint:
                p = anchor_positions.get(a) if anchor_positions else None
                if p is not None and len(p) >= 2:
                    _pts.append((float(p[0]), float(p[1])))
            if len(_pts) >= 2:
                _span = max(
                    math.hypot(pa[0] - pb[0], pa[1] - pb[1])
                    for pa in _pts for pb in _pts
                )
            else:
                _span = 0.0
            _span_norm = min(1.0, _span / max(1.0, 6.0 * extraction_scale))
            extent_bin = quantise(_CURVE_COMPLEX_SPEC["extent"], _span_norm)

            # Closure: mean closure flag over the component's contours.
            _closure_sum = 0.0
            _valid_c = 0
            for cid in contour_ids:
                cq = node_id_to_detection[cid].sigma.quantized
                if len(cq) >= 4:
                    _closure_sum += float(cq[3])
                    _valid_c += 1
            _closure = _closure_sum / max(1, _valid_c)
            closure_bin = quantise(_CURVE_COMPLEX_SPEC["closure"],
                                   clamp(_closure, 0.0, 1.0))

            # Curvature-template bins over the contour members' sequences.
            template_hits = [0.0] * P.CURVE_COMPLEX_TEMPLATE_BINS
            for cid in contour_ids:
                cq = node_id_to_detection[cid].sigma.quantized
                if len(cq) >= 27:
                    seq = cq[7:27]
                    for k in range(20):
                        _v = float(seq[k])
                        if is_absent(_v):
                            continue
                        t_bin = int((k / 20.0) * P.CURVE_COMPLEX_TEMPLATE_BINS)
                        t_bin = min(P.CURVE_COMPLEX_TEMPLATE_BINS - 1, t_bin)
                        template_hits[t_bin] += (_v - 4.0) / 4.0
                elif len(cq) >= 7:
                    for idx, k in enumerate((4, 5, 6)):
                        _v = float(cq[k])
                        if is_absent(_v):
                            continue
                        t_bin = int((idx / 3.0) * P.CURVE_COMPLEX_TEMPLATE_BINS)
                        t_bin = min(P.CURVE_COMPLEX_TEMPLATE_BINS - 1, t_bin)
                        template_hits[t_bin] += (_v - 3.5) / 3.5
            _max_abs = max(1e-6, max(abs(h) for h in template_hits))
            # The CONTINUOUS template energies: each bin's accumulated
            # curvature energy, normalised by the bundle's strongest one.
            template_energies = [h / _max_abs for h in template_hits]
            template_bins = [
                float(quantise(_CURVE_COMPLEX_SPEC[f"template{i}"], e))
                for i, e in enumerate(template_energies)
            ]

            # Template-population bins over sampled curvature profiles.
            shape_pop = [0.0] * len(CURVATURE_TEMPLATES)
            _n_pops = 0
            for cid in contour_ids:
                prof = sample_curvature_profile(
                    node_id_to_detection[cid], anchor_positions, n=5
                )
                if prof is None or float(np.abs(prof).sum()) < 1e-6:
                    continue
                _best, _score, pop = match_templates(prof)
                for i in range(len(shape_pop)):
                    shape_pop[i] += float(pop[i])
                _n_pops += 1
            if _n_pops > 0:
                shape_pop = [v / _n_pops for v in shape_pop]
            shape_bins = [
                float(quantise(_CURVE_COMPLEX_SPEC[f"shape{i}"], v))
                for i, v in enumerate(shape_pop)
            ]

            # [PART 1 / BOUNDARY'S SPATIAL SIGNATURE] Carry WHERE the
            # boundary curved INTO the part. The child Contours hold the
            # arc-ordered signed-log-curvature sequence; the parent
            # CurveComplex was only holding it as a flat SUM of template
            # energies, which lost the sequence entirely — so excluding the
            # children deleted the boundary's spatial signature from the
            # matcher. The parent now carries the per-position envelope
            # across the bundle's members (extreme by |curvature|, sign
            # preserved, ties -> the member with the longer arc): the part
            # is a compositional carrier of its children, in arc order,
            # without the children entering the matcher themselves.
            _member_curv = []
            for cid_m in contour_ids:
                mq = node_id_to_detection[cid_m].sigma.quantized
                if len(mq) >= 27:
                    _member_curv.append(
                        (float(mq[0]), [float(b) for b in mq[7:27]]))
            _arc_bins = []
            _arc_vals = []
            for k in range(20):
                if not _member_curv:
                    # [M62 / F4] No member carries a curvature sequence: this position has NO
                    # measurement. ABSENT, never the flat 4.0 (a "straight here" claim the kernel
                    # would score as agreement on both sides).
                    from core.registries import ABSENT as _ABSENT
                    _arc_bins.append(_ABSENT)
                    _arc_vals.append(None)
                else:
                    # [M64 / PHASE 2.3] extreme by |curvature| this position; ties
                    # -> the member with the longer arc (member_count bin proxy).
                    # ABSENT members are EXCLUDED: `abs(ABSENT - 4.0)` is ~1e9,
                    # so an unmeasured slot would always win the max and
                    # fabricate a max-|curvature| reading (and a garbage
                    # continuous value) where there is no measurement. If every
                    # member's slot is ABSENT at this position, the position
                    # has NO measurement -> ABSENT, never a fabricated extreme.
                    from core.registries import ABSENT as _ABSENT
                    _measured = [
                        m for m in _member_curv if m[1][k] != _ABSENT
                    ]
                    if not _measured:
                        _arc_bins.append(_ABSENT)
                        _arc_vals.append(None)
                    else:
                        _arc_bins.append(
                            max(_measured,
                                key=lambda m: (abs(m[1][k] - 4.0), m[0]))[1][k])
                        _arc_vals.append((_arc_bins[-1] / 4.0) - 1.0)

            quantized = (
                (float(n_c_bin), float(n_j_bin),
                 float(extent_bin), float(closure_bin))
                + tuple(float(b) for b in template_bins)
                + tuple(float(b) for b in shape_bins)
                + tuple(float(b) for b in _arc_bins)
            )

            # [GRADED POPULATION] The CONTINUOUS bundle measurements, in the
            # order the CURVE_COMPLEX unit table declares: the contour count,
            # the junction count, the spatial extent (the normalised span),
            # the closure (the mean closure flag), the eight curvature-
            # template energies (each normalised to [-1, 1]), the twelve
            # curvature-template populations (the softmax weight of each
            # template) and the 20 arc-ordered signed-log-curvature
            # envelope axes (Part 1).
            _cc_pop = population_from_values(
                "CURVE_COMPLEX",
                (float(len(contour_ids)),
                 float(len(junction_ids)),
                 float(_span_norm),
                 float(clamp(_closure, 0.0, 1.0)))
                + tuple(float(e) for e in template_energies)
                + tuple(float(v) for v in shape_pop)
                + tuple(v if v is None else float(v) for v in _arc_vals),
            )

            emitted.append(Detection(
                k="CurveComplex", source_layer=2, scale=0,
                sigma=TypedSignature(
                    kind="CANONICAL", class_="CURVE_COMPLEX",
                    relation="SHAPE_ARRANGEMENT",
                    quantized=quantized,
                    population=_cc_pop,
                ),
                alpha=first_member_anchor,
                z=min(1.0, (len(contour_ids) + len(junction_ids)) / 6.0), t=t,
                rho=(("entity", first_member_anchor, 0, "+"),)
                    + tuple(
                        ("member", footprint[i], i, "+")
                        for i in range(len(footprint))
                    )
                    + tuple(
                        ("member_node", (sorted_member_ids[i],), i, "+")
                        for i in range(len(sorted_member_ids))
                    ),
            ))

        self._emitted_total += len(emitted)
        return emitted

class RegionShapeLens(HigherLens):
    """B14 + B22 — V4/IT Boundary Conformation & Self-Symmetry (arity 21)."""

    # [L15b] opt-in shadow-confidence attenuation of emitted z
    # (default OFF -> legacy bit-identical; sigma never modified).
    enable_l15b_shadow_conf: bool = False

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        **kwargs,
    ) -> List[Detection]:
        if observation is None:
            return []
        # The shape of a CONTOUR FRAGMENT: the chain's own member order,
        # closed only when the chain says it is a ring.
        from perception.chain_polylines import chain_polylines
        polys = chain_polylines(
            (current_detections or {}).get("PEAK_CHAIN", []),
            anchor_positions, with_closure=True)
        emitted = []
        for u, (poly, closed) in polys.items():
            if not poly or len(poly) < 3:
                continue
            (hist_bins, area_bin, elong_bin,
             sym_bin, axis_bin, fold_bin, _seq) = polyline_shape_descriptor(
                poly, observation, closed=closed
            )

            # [GRADED POPULATION] The CONTINUOUS shape measurements, in the
            # order the REGION_SHAPE unit table declares
            # (core.registries.POPULATION_SLOTS["REGION_SHAPE"]): the 16
            # curvature-histogram masses (the square root of the normalised
            # arc mass in each turn bin), the area (the log10 of the region's
            # area as a fraction of the image), the elongation (the
            # eigenvalue ratio, normalised), the symmetry score, the symmetry
            # AXIS (the axis angle in radians over the 12 registered axes)
            # and the fold count.
            # Every value is a measurement the emitter made; the axis is
            # None (an uninformative, uniform activity) when the outline is
            # isotropic and there is no preferred axis.
            (hist_values, area_norm, elong_norm,
             sym_score, axis_angle) = _region_shape_measurements(
                poly, observation, closed)
            if axis_angle is None:
                # The outline is isotropic: there is no preferred axis, so the
                # graded axis carries no measurement (a uniform activity) and
                # the lookup key keeps the undefined sentinel.
                axis_angle = None
                axis_bin_out = float(axis_bin)
            else:
                axis_bin_out = float(quantise(_REGION_SHAPE_SPEC["axis"],
                                              float(axis_angle)))

            missing_area = not closed
            _rs_pop = population_from_values(
                "REGION_SHAPE",
                tuple(float(v) for v in hist_values)
                + ((None if missing_area else float(area_norm)),
                   float(elong_norm),
                   float(sym_score),
                   (float(axis_angle) if axis_angle is not None else None),
                   # [Audit] fold slot spans 0..6 in 6 bins: the bin
                   # CENTRE (k + 0.5) is the graded reading, not the
                   # edge-scaled k/5*6 (which pinned bin 5 on the edge).
                   float(fold_bin) + 0.5),
            )

            quantized = hist_bins + ((ABSENT if missing_area else float(area_bin)),
                                     float(max(0.0, elong_bin)))
            quantized = quantized + (sym_bin, axis_bin_out, fold_bin)

            # [L15b] opt-in shadow attenuation of z ONLY.  Poly
            # vertices are (x, y) (anchor_positions convention);
            # missing/malformed shadow maps leave z unchanged.
            _z_rs = 1.0
            if getattr(self, "enable_l15b_shadow_conf", False):
                _smean_rs = _shadow_mean_at_points(
                    getattr(observation, "_shadow_map", None), poly)
                _z_rs = _shadow_attenuated_z(1.0, _smean_rs)

            _det = Detection(
                k="RegionShape",
                source_layer=0,
                scale=0,
                sigma=TypedSignature(
                    kind="CANONICAL",
                    class_="REGION_SHAPE",
                    relation="BOUNDARY_CONFORMATION",
                    quantized=quantized,
                    population=_rs_pop,
                ),
                alpha=u,
                z=_z_rs,
                t=t,
                rho=(("entity", u, 0, "+"),),
            )
            object.__setattr__(_det, "_curv_profile", _seq)
            emitted.append(_det)
        self._emitted_total += len(emitted)
        return emitted


```

### `matching/m70/frontend.py:1-85`

```python
"""Read both the dense field and graph evidence from one RGB snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import parameters as P
from graph.build import ImageGraph, without_classes
from graph.cache import get_or_build
from perception.local_difference import DenseField, dense_settings_key


@dataclass(frozen=True)
class ViewFields:
    image: np.ndarray
    dense: DenseField


@dataclass(frozen=True)
class ViewInput:
    fields: ViewFields
    graph: ImageGraph


def _resize_width(rgb: np.ndarray, width: int) -> np.ndarray:
    """Resize RGB pixels TO `width` px wide, preserving aspect.

    [Build P] honoring the working-size contract at load time bounds
    downstream dense-field/graph memory (native-res extraction OOMs:
    a 3072x2048 decode is ~19MB but the dense field + graph at that
    resolution are not).  Pixels already at `width` return the
    input array untouched, so callers passing the native width (or
    None, below) stay bit-identical."""
    h, w = rgb.shape[:2]
    if w == width or w <= 0:
        return rgb
    nh = max(1, int(round(h * float(width) / float(w))))
    resample = getattr(Image, "BICUBIC", None)
    if resample is None:
        resample = Image.Resampling.BICUBIC
    return np.asarray(
        Image.fromarray(rgb).resize((int(width), nh), resample),
        dtype=np.uint8)


@lru_cache(maxsize=4)
def _fields(encoded: bytes, settings_key: tuple,
            size: int | None = None) -> ViewFields:
    from perception.local_difference import dense_field

    with Image.open(BytesIO(encoded)) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    if size is not None:
        rgb = _resize_width(rgb, int(size))
    return ViewFields(rgb, dense_field(rgb))


def load_fields(path: str | Path, size: int | None = None) -> ViewFields:
    """Read pixels and their dense field, without building a graph.

    [Build P] `size` (optional working width in px) resizes the
    decoded pixels BEFORE the dense field is computed, so every
    downstream coordinate (field nodes, graph anchors, placemap
    places) lives in the resized frame consistently.  `size=None`
    (default) or an image already at `size` px wide is
    bit-identical to the historical native-res path."""
    return _fields(Path(path).read_bytes(), dense_settings_key(), size)


def load_view(path: str | Path, size: int | None = None) -> ViewInput:
    """Read graph evidence and dense measurements from the same RGB input.

    [Build P] `size` forwards to `load_fields` (see there); the
    image graph is built from the same (possibly resized) pixels,
    so graph anchors share the fields' frame."""
    fields = load_fields(path, size=size)
    graph = get_or_build(fields.image)
    if P.VIEWGRAPH_DROP_CLASSES:
        graph = without_classes(graph, P.VIEWGRAPH_DROP_CLASSES)
    return ViewInput(fields, graph)

```

### `perception/filters.py:1-465`

```python
"""Retinal, opponent-colour and oriented receptive-field filters."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve as fftconvolve
from scipy.ndimage import convolve as nd_convolve
from scipy.fft import next_fast_len
import math
from dataclasses import dataclass
from typing import Any
import parameters as P

def center_surround(lum, center_sigma=None, surround_sigma=None):
    """Difference-of-Gaussians retinal receptive field. Zero-mean by
    construction, so a uniform field produces no response."""
    if center_sigma is None:
        center_sigma = float(P.RETINAL_CENTER_SIGMA)
    if surround_sigma is None:
        surround_sigma = float(P.RETINAL_SURROUND_MULT) * center_sigma
    c = gaussian_filter(lum.astype(np.float32),
                        sigma=center_sigma, mode="reflect")
    s = gaussian_filter(lum.astype(np.float32),
                        sigma=surround_sigma, mode="reflect")
    return (c - s).astype(np.float32)

def split_on_off(lum, center_sigma=None):
    """Split luminance into non-negative retinal ON and OFF channels."""
    dog = center_surround(lum, center_sigma=center_sigma)
    on = np.maximum(dog, 0.0).astype(np.float32)
    off = np.maximum(-dog, 0.0).astype(np.float32)
    return on, off

def luminance_adapt(lum: np.ndarray) -> np.ndarray:
    """Divisive local luminance adaptation (Weber regime).

    R = L / (L + L0 + A * Lbar_local).

    Scaling the whole scene by k leaves R unchanged once k*Lbar >> L0, so a
    shadowed and a sunlit copy of the same material produce the SAME
    signature. Output in [0, 1).

    [B19 NOTE] R is in [0,1) but its MEAN is well below 1 (typically ~0.4-0.5),
    so every absolute threshold calibrated on raw luminance is now too high by
    roughly 2x. B18's noise floor must be measured on ADAPTED energy; see the
    B18 note. Re-measure the B1 block weights at the same time.
    """
    lum = np.clip(np.asarray(lum, np.float64), 0.0, None)
    s = max(2.0, P.LUM_ADAPT_FRAC * min(lum.shape[:2]))
    lbar = gaussian_filter(lum, sigma=s, mode="reflect")
    return (lum / (lum + P.LUM_ADAPT_L0 + P.LUM_ADAPT_A * lbar + _TINY)).astype(np.float32)

def _promote_rgb3(rgb) -> np.ndarray:
    """One canonical (H, W, 3) view of an image array.

    2D grayscale and (H, W, 1) / (H, W, <3) inputs are promoted by
    repeating the single measured channel (a grey pixel IS R=G=B);
    (H, W, >=3) inputs -- RGB or RGBA -- are sliced to the first three
    channels.  Without this, ``arr[..., :3]`` on a 2D array slices
    COLUMNS and ``arr[..., 1]`` raises on a 1-channel array.
    """
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3:
        if arr.shape[-1] >= 3:
            return arr[..., :3]
        grey = arr[..., 0]
        return np.stack([grey, grey, grey], axis=-1)
    return arr


def opponent_channels(rgb, *, linear_chroma: bool = True):
    """Retinal/LGN colour transform.

    Hurvich & Jameson 1957; De Valois 1960; Zeki 1980; Buchsbaum 1980.
    """
    arr = np.asarray(rgb)
    # Luminance is always linear BT.709 before any configured output transfer.
    # The old encoded-chroma readout stays available for frozen experiments.
    lum = linear_grey(arr)
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        rgb3 = arr[..., :3]
        if (rgb3.dtype == np.uint8 or np.issubdtype(rgb3.dtype, np.integer)
                or (rgb3.size and float(np.asarray(rgb3).max()) > 1.5)):
            rgb3 = rgb3.astype(np.float32) / 255.0
        if linear_chroma:
            rgb3 = srgb_to_linear(np.clip(rgb3, 0.0, 1.0))
        r, g, b = rgb3[..., 0], rgb3[..., 1], rgb3[..., 2]
        rg, by = r - g, b - 0.5 * (r + g)
    else:
        # Grayscale (2D or <3 channels): there is no chroma to measure.
        rg = np.zeros_like(lum, dtype=np.float32)
        by = np.zeros_like(lum, dtype=np.float32)
    return np.stack(
        [lum, rg, by], axis=-1
    ).astype(np.float32)

def color_contrast(channel, radius):
    surround = gaussian_filter(channel, sigma=radius / 2.0, mode="reflect")
    return np.abs(channel - surround).astype(np.float32)

def _rgb01(rgb) -> np.ndarray:
    """[Build F3] ONE input-scale normalisation for the illuminant helpers.

    Any integer dtype is scaled by 1/255 (the project's 8-bit convention,
    shared with ``opponent_channels``); float arrays with ``max > 1.5`` are
    on a 0..255 scale and are scaled identically; float arrays already in
    [0, 1] pass through.  Returning one canonical float64 [0, 1] sRGB array
    here stops ``color_constancy`` and ``illuminant_estimate`` disagreeing
    about what a float [0, 255] frame means.
    """
    arr = np.asarray(rgb)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64) / 255.0
    arr = arr.astype(np.float64)
    if arr.size and float(np.max(arr)) > 1.5:
        arr = arr / 255.0
    return arr


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Inverse of ``srgb_to_linear`` (standard sRGB electro-optical transfer)."""
    lin = np.asarray(lin, dtype=np.float64)
    return np.where(lin <= 0.0031308, 12.92 * lin,
                    1.055 * np.power(np.clip(lin, 0.0, None), 1.0 / 2.4) - 0.055)


def illuminant_estimate(rgb, top_frac):
    """Mean LINEAR-light RGB of the brightest pixels by BT.709 luminance.

    [Build F3] The estimate itself is computed in linear light: the
    brightest-pixel selection ranks by linear BT.709 luminance and the
    returned illuminant is the mean of the selected pixels' LINEAR RGB
    (normalised so its max component is 1).  Averaging gamma-encoded
    samples instead biases the estimate toward whichever channel the
    encoding inflates least.  The return value is therefore a linear-light
    illuminant, ready for a Von Kries division in linear light (see
    ``color_constancy``); callers must not treat it as sRGB.
    """
    # [Audit] promote grayscale FIRST: slicing [..., :3] a 2D array
    # would slice its columns, not its channels.
    srgb = np.clip(_rgb01(_promote_rgb3(rgb)), 0.0, 1.0)
    lin = srgb_to_linear(srgb)
    lum = (lin[..., 0] * BT709_Y[0] + lin[..., 1] * BT709_Y[1]
           + lin[..., 2] * BT709_Y[2]).astype(np.float32)

    flat = lum.flatten()
    k = max(1, int(len(flat) * top_frac))
    thresh = np.partition(flat, -k)[-k]
    mask = lum >= thresh
    if mask.sum() == 0:
        return np.ones(3, dtype=np.float32)
    mean_lin = lin[mask].mean(axis=0)
    m = float(mean_lin.max())
    if m > 0:
        return (mean_lin / m).astype(np.float32)
    return np.ones(3, dtype=np.float32)

def color_constancy(rgb, top_frac):
    """Illuminant normalization in LINEAR light, re-encoded to sRGB.

    [Build F3] Von Kries division is physically a linear-light operation:
    decode sRGB to linear, estimate the illuminant in linear light
    (``illuminant_estimate``), divide per channel, then re-encode to sRGB
    so callers keep receiving a float32 [0, 1] sRGB array exactly as
    before (``opponent_channels(corrected_rgb)`` in ``observation_2d``
    gamma-decodes again, so the round trip is consistent).  Integer
    dtypes and float arrays with max > 1.5 are normalised by the shared
    ``_rgb01`` helper.
    """
    srgb = np.clip(_rgb01(_promote_rgb3(rgb)), 0.0, 1.0)
    illum = illuminant_estimate(srgb, top_frac).astype(np.float64)
    lin = srgb_to_linear(srgb)
    corrected_lin = lin / np.maximum(illum, 1e-6)
    out = np.array(srgb, dtype=np.float64, copy=True)
    out[..., :3] = np.clip(_linear_to_srgb(np.clip(corrected_lin, 0.0, None)),
                           0.0, 1.0)
    return out.astype(np.float32)

M_srgb_to_xyz = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

M_xyz_to_lms = np.array([
    [ 0.4002, 0.7076, -0.0808],
    [-0.2263, 1.1653,  0.0457],
    [ 0.0000, 0.0000,  0.9182],
], dtype=np.float64)

def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Gamma-decode sRGB to linear RGB."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

#: [M38 / F3] THE ONE GREY.  Three callers used to compute their own luminance, and all three
#: disagreed: `opponent_channels` used the BT.601 luma weights (0.299 / 0.587 / 0.114) *on
#: gamma-encoded values* -- the wrong coefficients applied to the wrong domain -- while
#: `keypoints._gray`, `placement_shape._gray` and `node_frames_keypoint` each used a plain
#: `mean` of the three channels (weights 1/3, 1/3, 1/3), again on gamma-encoded values.  Measured
#: in M37: the resulting greys correlate 0.992 but their GRADIENTS disagree by more than 3 degrees
#: on 74 % of pixels (median 7.66 degrees), which is the quantity every downstream lens reads.
#: BT.709's `Y` is defined on LINEAR light, so the conversion is: decode sRGB, then weight.
BT709_Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def linear_grey(rgb: np.ndarray) -> np.ndarray:
    """sRGB (uint8, or float in [0, 1] / [0, 255]) -> BT.709 luminance on linear light.

    Used by opponent channels, keypoint detection and gradient geometry.
    A
    single-channel input is decoded as if R = G = B (a grey pixel), so the function is total.
    """
    a = np.asarray(rgb)
    if a.dtype == np.uint8 or np.issubdtype(a.dtype, np.integer):
        a = a.astype(np.float64) / 255.0
    else:
        a = a.astype(np.float64)
        if a.size and float(np.max(a)) > 1.5:
            a = a / 255.0
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 3:
        if a.shape[-1] >= 3:
            lin = srgb_to_linear(a[..., :3])
            y = (lin[..., 0] * BT709_Y[0] + lin[..., 1] * BT709_Y[1]
                 + lin[..., 2] * BT709_Y[2])
            #: [M39B / item 6c] ONE SWITCH, ONE OTHER GREY, AND IT IS NOT RUN UNTIL THE READ.
            #: `linear_grey` is the single definition every caller shares; `GREY_FORM` names the
            #: transfer applied to the luminance, and it defaults to "linear" -- the shipped
            #: reading.  "lstar" is the perceptual (CIE L*, on the 0..1 scale) reading, declared
            #: here so arm D of the read is one flag and not a second copy of this function.
            #: Nothing runs it before step 7: the pinned scores are measured under "linear".
            import parameters as _P
            if str(getattr(_P, "GREY_FORM", "linear")).lower() in ("lstar", "l*"):
                y = np.where(y > 216.0 / 24389.0,
                             116.0 * np.cbrt(y) - 16.0,
                             y * 24389.0 / 27.0) / 100.0
            return np.asarray(y, dtype=np.float32)
        a = a[..., 0]
    return srgb_to_linear(a).astype(np.float32)


def compute_opponent_retinex(rgb_img: np.ndarray, extraction_scale: float = 5.0) -> dict:
    """Computes Retinex-normalized log-opponent (Weber-scaled) channels."""
    eps = 1e-4
    # [Audit] grayscale/RGBA safety: promote to (H, W, 3) first (the
    # tensordot below contracts axis 2), guard the empty frame before
    # any .max(), and align the float-range threshold with
    # opponent_channels (> 1.5 means a 0..255 float frame).
    arr = _promote_rgb3(np.asarray(rgb_img))
    if arr.size == 0:
        _z = np.zeros(arr.shape[:2], dtype=np.float64)
        return {"lum_comp": _z, "rg_comp": _z.copy(), "by_comp": _z.copy(),
                "sat_norm": _z.copy(), "hue": _z.copy()}
    if arr.dtype == np.uint8 or np.issubdtype(arr.dtype, np.integer) or float(arr.max()) > 1.5:
        rgb_float = arr.astype(np.float64) / 255.0
    else:
        rgb_float = arr.astype(np.float64)
    rgb_float = np.clip(rgb_float, 0.0, None)
    lin = srgb_to_linear(rgb_float)

    xyz = np.tensordot(lin, M_srgb_to_xyz, axes=([2], [1]))
    lms = np.tensordot(xyz, M_xyz_to_lms, axes=([2], [1]))

    log_L = np.log(np.maximum(lms[..., 0], 0.0) + eps)
    log_M = np.log(np.maximum(lms[..., 1], 0.0) + eps)
    log_S = np.log(np.maximum(lms[..., 2], 0.0) + eps)

    sigma_fine = max(1.0, extraction_scale * P.COLOR_RETINEX_SIGMA_FINE_RATIO)
    sigma_coarse = max(2.0, sigma_fine * P.COLOR_RETINEX_SIGMA_COARSE_RATIO)

    # [AUDIT #14 FIX] Floor illuminant scale at a fraction of the image short side
    s_ill = max(2.0, max(sigma_fine, P.COLOR_ILLUM_FRAC * min(arr.shape[:2])))
    illum_L = gaussian_filter(log_L, sigma=s_ill)
    illum_M = gaussian_filter(log_M, sigma=s_ill)
    illum_S = gaussian_filter(log_S, sigma=max(sigma_coarse, s_ill))

    r_L = log_L - illum_L
    r_M = log_M - illum_M
    r_S = log_S - illum_S

    sigma_smooth = max(1.0, 0.1 * sigma_fine)
    r_L = gaussian_filter(r_L, sigma=sigma_smooth)
    r_M = gaussian_filter(r_M, sigma=sigma_smooth)
    r_S = gaussian_filter(r_S, sigma=sigma_smooth)

    lum_raw = r_L + r_M
    rg_raw = r_L - r_M
    by_raw = r_S - (r_L + r_M) / 2.0

    alpha_LM = P.COLOR_LOG_OPPONENT_ALPHA_LM
    alpha_S = P.COLOR_LOG_OPPONENT_ALPHA_S

    lum_raw = np.clip(lum_raw, -2.5 * alpha_LM, 2.5 * alpha_LM)
    rg_raw = np.clip(rg_raw, -2.5 * alpha_LM, 2.5 * alpha_LM)

    by_weighted_raw = by_raw * P.COLOR_BY_WEIGHT
    by_weighted_raw = np.clip(by_weighted_raw, -2.5 * alpha_S, 2.5 * alpha_S)

    hue = np.arctan2(by_weighted_raw, rg_raw) % (2 * math.pi)
    sat_raw = np.sqrt(rg_raw**2 + by_weighted_raw**2)

    # [AUDIT #14 FIX] Below achromatic threshold, hue is noise -> clamp to 0.0
    hue = np.where(sat_raw < P.COLOR_ACHROMATIC_EPS, 0.0, hue)

    sat_norm = np.clip(sat_raw / P.COLOR_SAT_SCALE, 0.0, 1.0)

    lum_comp = np.tanh(lum_raw / alpha_LM)
    rg_comp = np.tanh(rg_raw / alpha_LM)
    by_comp = np.tanh(by_weighted_raw / alpha_S)

    return {
        "lum_comp": lum_comp,
        "rg_comp": rg_comp,
        "by_comp": by_comp,
        "sat_norm": sat_norm,
        "hue": hue,
    }

def _gabor_kernel(theta, sf, phase, sigma_x, sigma_y, size):
    """One oriented Gabor: Gaussian envelope times a sine carrier.

    ``a0`` varies along array axis 0 and ``a1`` along array axis 1
    (``indexing="ij"``). The signs below are not conventional-looking but
    they are the ones that make the channel index mean what it says: with
    them, channel ``it`` responds to a bar at exactly ``it * pi / n_theta``
    in image coordinates (x = column, y = row). Verified empirically over
    all 12 channel angles in ``diagnostics/_q1_binding_exp.py`` (option C).

    The transpose of this matrix (``a0*ct + a1*st``) was in force before and
    is a MIRROR, not a rotation: every oblique orientation was reported
    negated (a 30-degree bar answered as 150 degrees, a 45-degree bar as
    135). Axis-aligned bars are self-mirrored, so the defect was invisible
    on horizontal/vertical fixtures while oblique contours silently lost
    their orientation. See ``diagnostics/_q1_kernel_check.py``.
    """
    half = size / 2.0
    g = np.arange(-half + 0.5, half + 0.5, 1.0)
    a0, a1 = np.meshgrid(g, g, indexing="ij")
    ct, st = math.cos(theta), math.sin(theta)
    x_t = a0 * ct - a1 * st
    y_t = a0 * st + a1 * ct
    env = np.exp(-0.5 * ((x_t / sigma_x) ** 2 + (y_t / sigma_y) ** 2))
    carrier = np.cos(2.0 * math.pi * sf * x_t + phase)
    k = env * carrier
    k -= k.mean()
    n = math.sqrt(float((k ** 2).sum()))
    if n > 0:
        k /= n
    return k.astype(np.float32)

@dataclass(frozen=True)
class GaborBank:
    """V1 Gabor filter bank.

    Hubel & Wiesel 1962; De Valois & De Valois 1988; Jones & Palmer 1987.
    """

    kernels: Any
    theta: Any
    sf: Any

    @classmethod
    def build_default(cls, scale: float = 1.0):
        """Build the bank. `scale` is _front_end_scale(h, w) of the frame:
        the cycles-per-pixel band is DIVIDED by it so the bank stays tuned to
        the same physical structures at any resolution (1.0 = the 256x256
        reference, i.e. the historical band).

        Note: the top of the band can exceed Nyquist at low resolution; those
        filters simply match nothing. The bank arity (n_sf) is deliberately
        NOT reduced, because signature class names embed it.
        """
        n_theta = P.GABOR_N_THETA
        s = max(float(scale), 1e-6)
        sfs = np.geomspace(P.GABOR_SF_MIN / s, P.GABOR_SF_MAX / s, P.GABOR_N_SF)
        phases = (0.0, math.pi / 2.0)
        specs = []
        max_size = 1
        for isf, sf in enumerate(sfs):
            sx = P.GABOR_SIGMA_X_FRAC / float(sf)
            sy = sx / P.GABOR_ASPECT
            # [FIX 1] With GABOR_KERNEL_SIZE_FROM_MAX_SIGMA on, size uses
            # max(sigma_x, sigma_y) = sigma_y (since GABOR_ASPECT=0.5 makes
            # sy = 2*sx). Otherwise the old behavior uses sigma_x, clipping
            # the bar-length envelope at 1.5 * sigma_y instead of 3 * sigma_y.
            sigma_for_size = max(sx, sy) if P.GABOR_KERNEL_SIZE_FROM_MAX_SIGMA else sx
            size = int(2 * math.ceil(3.0 * sigma_for_size)) + 1
            # [ROUND 11 / O3] GABOR_KERNEL_MAX is the support cap at the
            # 256x256 reference (scale 1.0). At a higher front-end scale the
            # SAME physical support occupies more pixels, so the cap scales
            # with it; a fixed pixel cap truncates the coarsest band at high
            # resolution and the field stops being degree-invariant (same
            # scene, different detections). The cap is kept odd so kernels
            # stay centred. At scale 1.0 this is exactly the old cap.
            cap = int(round(float(P.GABOR_KERNEL_MAX) * max(1.0, s)))
            if cap % 2 == 0:
                cap += 1
            size = min(size, cap)
            if size % 2 == 0:
                size += 1
            max_size = max(max_size, size)
            specs.append((isf, float(sf), sx, sy, size))
        padded = np.zeros(
            (n_theta, len(sfs), 2, max_size, max_size), dtype=np.float32
        )
        for isf, sf, sx, sy, size in specs:
            off = (max_size - size) // 2
            for it in range(n_theta):
                theta = it * math.pi / n_theta
                for ip, phase in enumerate(phases):
                    padded[
                        it, isf, ip, off:off + size, off:off + size
                    ] = _gabor_kernel(theta, sf, phase, sx, sy, size)
        return cls(
            kernels=padded,
            theta=np.array(
                [k * math.pi / n_theta for k in range(n_theta)],
                dtype=np.float32,
            ),
            sf=sfs.astype(np.float32),
        )

def _conv2d(img, kernel):
    """Same-size convolution under ONE padding convention (reflect/symmetric).

    Direct for small kernels; for large kernels the FFT path is used, but
    scipy.signal.fftconvolve has no padding-mode argument and mode="same"
    would ZERO-pad -- making large-kernel and small-kernel responses
    non-comparable at the border. Pad manually first so both paths
    reflect-pad identically. Mirrors contour_field._convolve_same (FIX 3).
    """
    if kernel.shape[0] <= P.FFT_KERNEL_THRESHOLD:
        return nd_convolve(img, kernel, mode="reflect").astype(np.float32)
    ph = pw = int(kernel.shape[0]) // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="symmetric")
    return fftconvolve(padded, kernel, mode="valid").astype(np.float32)

def compute_responses(bank, img):
    """Run the whole bank on ONE channel.

    [B.46 adoption] Returns a dict rather than a positional tuple, so
    the ON and OFF results cannot be positionally confused:
    {"simple": (n_theta, n_sf, n_phase, H, W),
     "complex": (n_theta, n_sf, H, W),
     "phase":   (n_theta, n_sf, H, W)}.
    The arrays are byte-identical to the former positional return. The
    key is "complex" (the tree's public name), not the draft
    snippet's "complex_" -- one spelling per array.
    """
    nt, nsf, nph = bank.kernels.shape[:3]
    h, w = img.shape
    simple = np.zeros((nt, nsf, nph, h, w), dtype=np.float32)
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                simple[it, isf, ip] = _conv2d(img, bank.kernels[it, isf, ip])
    complex_ = np.sqrt(simple[:, :, 0] ** 2 + simple[:, :, 1] ** 2)
    phase = np.arctan2(simple[:, :, 1], simple[:, :, 0])
    return {"simple": simple, "complex": complex_, "phase": phase}


_TINY = 1e-12


```
