                # says.  A texture that carries no measurable flank energy has no texture
                # step and therefore cannot win the comparison: an unmeasured flank is not a
                # zero divergence (see `texture_flank_evidence`).
                _color_step = min(1.0, max(d_contrast, d_ori))
                # [M57 / B3.3] THE TEXTURE STEP IS A DIVERGENCE, NOT A NOISE LEVEL.  A
                # divergence is measured only when it is above what an UNCHANGED texture
                # produces: two flanks of one grating, and of ONE noise field shared by the
                # two perpendicular samples, differ by a few hundredths of a radian and of an
                # octave.  Taking any nonzero divergence as "a texture step" re-declared
                # that jitter a boundary (measured: 0.017 rad against an opponent step of
                # 0.35, i.e. 5% of it, was being called the boundary).  The floors are the
                # floors `texture_flank_evidence` declares -- 6 degrees of axial orientation
                # and a quarter of an octave of scale -- so a divergence is measured exactly
                # when it is larger than the agreement of two identically textured flanks.
                if _tm is not None:
                    _dor = (max(0.0, float(_tm['dtheta']) - _TB_DTHETA_FLOOR)
                            / (math.pi / 2.0 - _TB_DTHETA_FLOOR))
                    #: [M58 / PART 2a, F5] `dlogsf` is now emitted SIGNED (its registered slot is
                    #: a ratio on [-1.5, +1.5], which a magnitude can never use below zero).  The
                    #: ROLE GATE is about the size of the divergence, so it takes the magnitude
                    #: here -- the sign belongs to the slot, not to the decision.
                    _dsf = (max(0.0, abs(float(_tm['dlogsf'])) - _TB_DLOGSF_FLOOR)
                            / (1.5 - _TB_DLOGSF_FLOOR))
                    _tex_step = min(1.0, max(min(1.0, _dor), min(1.0, _dsf)))
                else:
                    _tex_step = 0.0
                # A pair whose flanks show NO measured TEXTURE step is not a texture
                # boundary, whatever its colour does: naming it one is exactly the confusion
                # this repair removes, so it is counted and left to the colour role below.
                # (A genuinely flat pair -- no texture step and no colour step -- is counted
                # and skipped by the colour role in turn; neither name is earned.)
                _is_texture = _tm is not None and _tex_step > 0.0
                _cls = "TEXTURE_BOUNDARY" if _is_texture else "COLOR_BOUNDARY"
                # [B2] slots 1-2 of a COLOR boundary are the OPPONENT step
                # (direction and luminance ratio of the colour difference),
                # not whatever texture measurement happened to be available:
                # a texture measurement below its measurement floor (or an
                # unmeasured flank) used to overwrite both slots with ~0 for
                # a boundary whose class is COLOUR, so the colour step's own
                # (dtheta, dlogsf) never reached the signature.
                if not _is_texture:
                    dtheta = math.atan2(o1_l - o1_r, o0_l - o0_r) % math.pi
                    dlogsf = _dlogsf(la, lb)
                #: the verdict, kept on the lens for diagnostics and for the test that pins the
                #: decision (a reader cannot recover it from the emitted kind alone without
                #: re-deriving both steps).
                self._last_role_decision = {"is_texture": bool(_is_texture),
                                            "tex_step": float(_tex_step),
                                            "color_step": float(_color_step),
                                            "dtheta": float(dtheta),
                                            "dlogsf": float(dlogsf),
                                            "d_ori": float(d_ori),
                                            "d_contrast": float(d_contrast)}
                _spec = _TEXTURE_BOUNDARY_SPEC if _is_texture else _COLOR_BOUNDARY_SPEC
                _values = (frac, dtheta, dlogsf, d_contrast, d_ori, lum_dist,
                           conc_a, conc_b)
                _pop = population_from_values(_cls, _values)
                # [CONFIDENCE] z is a CONFIDENCE in [0, 1], the CONTINUOUS step this role was
                # chosen for, attenuated by the factor that says how much of it the luminance
                # alone already explains.
                if not _is_texture and _color_step <= 0.0:
                    # no measured texture step AND no measured colour step: this pair is not a
                    # boundary this lens can name.  Emitting it as a colour boundary would be
                    # the same mislabelling in the other direction.
                    self._skipped_no_measured_step += 1
                    continue
                if _is_texture:
                    z_conf = _texture_confidence(_tex_step, lum_dist)
                else:
                    # [A4#15] the colour arm keeps its own attenuation; z=0 is a
                    # LOW-CONFIDENCE colour edge, not a cull (see the note below).
                    z_conf = _texture_confidence(_color_step, lum_dist)
                if z_conf <= 0.0:
                    # [B8/FF-22b] counted, NOT skipped: the pair still
                    # emits below at z=0 (a low-confidence edge,
                    # [A4#15]).  The old name claimed a cull that
                    # never happens.
                    self._emitted_zero_confidence += 1
                _det = Detection(
                    k="TextureBoundary" if _is_texture else "ColorBoundary",
                    source_layer=1,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL", class_=_cls,
                        relation=("TEXTURE_STEP" if _is_texture
                                  else "COLOUR_STEP"),
                        quantized=tuple(
                            float(quantise(_spec[_name], _val))
                            for _name, _val in zip(
                                ("arc_pos", "dtheta", "dlogsf", "d_contrast",
                                 "d_ori", "lum_dist", "conc_a", "conc_b"),
                                _values)
                        ),
                        population=_pop,
                    ),
                    alpha=(anchor, int(vidx)),
                    z=float(z_conf),
                    t=t,
                    rho=(("entity", anchor, 0, "+"),
                         ("vertex", vidx, 0, "+")),
                )
                # [B2] the vertex's own place, on the detection AND in the
                # anchor map under the emitted alpha: without either, these
                # detections were invisible to surround suppression (B1) and
                # to every other position consumer of later steps.
                _vx = m.get('vertex')
                if _vx is not None:
                    try:
                        _place = (float(_vx[0]), float(_vx[1]))
                    except (TypeError, IndexError, ValueError):
                        _place = None
                    if _place is not None and all(
                            math.isfinite(v) for v in _place):
                        object.__setattr__(_det, "_place_pos", _place)
                        if anchor_positions is not None:
                            anchor_positions[(anchor, int(vidx))] = _place
                emitted.append(_det)
        self._emitted_total += len(emitted)
        return emitted

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "candidates_evaluated": self._candidates_evaluated,
            "emitted_total": self._emitted_total,
            "skipped_bad_input": self._skipped_bad_input,
            "field_errors": self._field_errors,
            "skipped_nonfinite": self._skipped_nonfinite,
            "emitted_zero_confidence": self._emitted_zero_confidence,
            "skipped_no_measured_step": self._skipped_no_measured_step,
        }


```

### `fixed_features/v4.py:1-1836`

```python
"""fixed_features/v4.py -- extracted from derived.py
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import numpy as np
import math
import itertools
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
import contracts._text as P

import fixed_features._anchors as _anchors
from fixed_features.v2 import edge_association_strength
def _lens_anchor_res() -> bool:
    # [A3] live read: settings_digest() hashes P live, so an
    # import-time snapshot desynced behaviour from the digest
    # whenever a harness flipped the flag at runtime.
    return bool(getattr(P, "LENS_ANCHOR_RESOLUTION", False))
from contracts.place_key import salted_sig_hash
from contracts.hashing import _detection_sort_key, _node_signature_hash, clamp, hash_64, serialize_int, serialize_tuple, serialize_value
from contracts.quantize import _aang, _opens_toward, carrier_to_tangent
from contracts.types import Detection, EdgeType, TypedSignature
from contracts.registries import ABSENT, is_absent, POPULATION_SLOTS, get_population_axes, population_axis, population_for_bins, population_for_slot_value, population_from_named_vectors, population_from_values, population_slot_vector, quantise, slot_axes
from contracts.population import soft_bump_from_value
from contracts.slots import slot_slice, slot_value
from contours_ownership.contour_field import field_from_luminance  # noqa: F401
from contours_ownership.chain_flanks import planes_from_rgb
from enclosure.interior_field import interior_field_for, interior_weighted_sample
from fixed_features.rich import texture_richness
from contours_ownership.depth import (  # noqa: F401
    _extract_member_anchors,
    spatial_clustering,
)
from fixed_features.derived_common import CURVATURE_TEMPLATES, _canonical_curvature_sequence, _chamfer, _resample_closed, _image_area, polyline_shape_descriptor, contour_self_symmetry, match_templates, qi, qi_circ, sample_curvature_profile  # [C2/FF-23] _image_area single-sourced here (was a verbatim twin in v4)
from fixed_features._anchors import _typed_anchor_key as _member_anchor  # [C2/FF-23] single-sourced (was a verbatim twin in v4)
from fixed_features.derived_base import (  # noqa: F401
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


def _area_from_shape() -> bool:
    # [A3] live read (see _lens_anchor_res).
    return bool(getattr(P, "LENS_AREA_FROM_SHAPE", False))


def _level_bin(spec, level: float) -> float:
    """A SOURCE detection's LEVEL, written back through the unit table.

    The material slots of a surface carry the level of the SOURCE detection
    (the colour detection's own bins, the ownership field's own bins): their
    bin IS that level's index and their graded axis is that level's axis.
    Expressing the level as the fraction of the axis keeps the two readings
    on the same level.
    """
    return float(quantise(spec, float(level) / float(spec.n_bins)))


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
        # [B7/FF-16] a FLAT (uniform) colour lum axis is an ABSTENTION,
        # not a measurement: re-basing its centre fabricated a peaked
        # mid-grey lum from no evidence.  Flat keeps _c_lum None, so
        # the axis falls through to flank/abstain like an unmeasured one.
        if color_lum_vec and (max(color_lum_vec)
                              - min(color_lum_vec) > 1e-9):
            from contracts.population import population_centre_bins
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
    # [B7/FF-16] SEPARATE FLANK SAT: the flank fields carry a saturation
    # CONTRAST (mean_sat_contrast = mean |left-right| opponent-magnitude
    # difference), which is not a saturation LEVEL.  Slotting the
    # contrast as the surface sat level asserted the material IS that
    # saturated.  The flank therefore fills lum (mean_lum_left, a level)
    # and hue (mean_hue, a level) but NEVER sat: sat abstains unless
    # pooled/colour measured a level.
    _f_lum: Optional[Tuple[float, ...]] = None
    _f_hue: Optional[Tuple[float, ...]] = None
    if flank is not None:
        _f_lum = _vec("lum", float(flank.get("mean_lum_left", 0.0)))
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
                   else (_c_sat or _absent_vec("sat")))
        # [B7/FF-16] NO NEIGHBOR-HUE FALLBACK: pooled material governs
        # [M54]; a None pooled hue means the enclosed material measured
        # no hue (achromatic floor) -- substituting the neighbouring
        # colour detection's hue (or the boundary-straddling flank hue)
        # fabricates hue for a surface the enclosure found achromatic.
        hue_vec = ((_vec("hue", float(pooled["hue"])))
                   if pooled.get("hue") is not None
                   else _absent_vec("hue"))
    elif has_color:
        if not c_vecs:
            # the colour detection carries no graded vector: its continuous
            # levels are unavailable, so NO population is claimed for the
            # patch (the bins path reads it instead).
            return ()
        lum_vec, sat_vec, hue_vec = _c_lum, _c_sat, _c_hue
    elif flank is not None:
        # [B7/FF-16] sat abstains here too (no level source; see the
        # _f_sat separation above).
        lum_vec, sat_vec, hue_vec = _f_lum, _absent_vec("sat"), _f_hue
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
    # [B3/FF-3] no ownership field measured (best_bo None): the grad
    # axes ABSTAIN (flat uniform), never a fabricated zero-strength peak.
    if best_bo is None:
        grad_mag_vec = _absent_vec("grad_mag")
        grad_side_vec = _absent_vec("grad_side")
        if not grad_mag_vec or not grad_side_vec:
            return ()
    else:
        grad_mag_vec = _vec("grad_mag", grad_strength)
        if not grad_mag_vec:
            return ()
        if grad_side_vec is None or len(grad_side_vec) != side_axis.n_bins:
            # no graded ownership vector: fall back to the signed direction
            # the bin names -- unless the bin itself abstains [B3/FF-3].
            if is_absent(grad_side_bin):
                grad_side_vec = _absent_vec("grad_side")
            else:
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


# [B3] pooled-chroma floor for claiming a hue (see _enclosure_pooled_material).
_POOLED_HUE_SAT_FLOOR = 0.01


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
    # [B3] ACHROMATIC ABSTENTION: the hue is claimed only when the pooled
    # CHROMA itself is above the opponent planes' quantization-noise
    # floor (~0.01 in rg/by units, about 2.5 levels at 8 bits) and the
    # pooled opponent vector does not vanish.  Below the floor the
    # angle is atan2(noise) -- unmeasured, so hue stays None.
    if (tc is not None and ts is not None and sat is not None
            and sat > _POOLED_HUE_SAT_FLOOR
            and math.hypot(tc, ts) > 1e-12):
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

    polyline_shape_descriptor (fixed_features/derived_common.py) returns
    only the BINS; the graded code needs the pre-quantisation values, so
    they are recomputed here from the SAME polyline with the SAME formulas
    (the curvature histogram, the shoelace area and the elongation
    eigenvalue ratio), so the graded vector and the lookup index describe
    ONE measurement.

    Returns (hist_values, area_norm, elong_norm, sym_score, axis_angle).
    """
    # [B6/FF-10] strip the trailing duplicate closing vertex of a ring
    # (poly[-1] == poly[0], appended for closed chains upstream): kept,
    # it manufactures two zero-vector turns at the seam (theta == 0
    # with real arc weight in the curvature histogram) and
    # double-counts the vertex in the centroid/eigen moments.
    # Periodic indexing closes the ring without it.
    if closed and len(poly) > 1 and poly[-1][0] == poly[0][0] \
            and poly[-1][1] == poly[0][1]:
        poly = poly[:-1]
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
        # [B6c] OPEN-ENDPOINT GUARD, mirroring polyline_shape_descriptor:
        # a clamped endpoint has a zero neighbour vector (theta == 0 by
        # construction); its arc weight must not pollute the curvature
        # histogram (the graded values drifted from the bins without it).
        if periodic or 0 < i < n_pts - 1:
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

    # [B6c] OPEN-CHAIN SYMMETRY ABSTENTION: symmetry is a property of a
    # closed outline; _symmetry_measurements resamples the polyline as a
    # RING, which for an open arc fabricates a score (and possibly an
    # axis) by wrapping the arc shut.  Open chains abstain (None, None);
    # the caller maps that to ABSENT/flat on the sym axis and the
    # registered undefined sentinel (12) on the axis slot.
    if periodic:
        sym_score, axis_angle = _symmetry_measurements(poly)
    else:
        sym_score, axis_angle = None, None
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
            from contours_ownership.chain_flanks import chain_flank_fields, flank_signature_slots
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
                if rgb.ndim == 2:
                    # [A5/FF-9] promote 2-D grayscale to 3 identical
                    # channels (matching TextureBoundaryLens at
                    # v2.py:2150): rg = by = 0, so hue abstains via
                    # the pooled saturation floor while lum/tex pool
                    # normally.  Previously channels stayed None and
                    # the whole enclosure-pooled path was skipped.
                    rgb = np.repeat(rgb[..., None], 3, axis=2)
                if rgb.ndim == 3:
                    # planes_from_rgb gives the SAME adapted luminance the
                    # chains were derived from; the retinex lum_comp this
                    # replaced is a different plane (max difference 0.95).
                    channels = planes_from_rgb(rgb)
                    if channels is not None:
                        try:
                            # [A4] read sfs from cached observation state
                            # instead of a full field_from_luminance pass.
                            from fixed_features.peak_lens import (
                                sfs_for_observation)
                            _lum_shape = np.asarray(
                                channels.get("lum", [0])).shape
                            sfs = sfs_for_observation(observation,
                                                      _lum_shape)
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
                    from contours_ownership.contour_field import \
                        front_end_scale as _fes
                    # [B7/FF-16] the texture-deviation sigma scales with
                    # the front end (2.0px at the 256 reference): a fixed
                    # 2.0 measured a different physical texture scale at
                    # every frame size (the same class of bug as the
                    # keypoint ladder).
                    _loc = _gf(_lum_p,
                               sigma=2.0 * float(_fes(int(_lum_p.shape[0]),
                                                      int(_lum_p.shape[1]))),
                               mode="nearest")
                    _dev = np.abs(_lum_p - _loc)
                    _scale = float(np.percentile(_dev, 95.0)) if _dev.size else 0.0
                    if not np.isfinite(_scale) or _scale <= 1e-12:
                        _scale = float(_dev.max()) if _dev.size else 1.0
                    # [B3] CHROMA-WEIGHTED hue pooling: the "hue_cos"/
                    # "hue_sin" planes carry rg/by THEMSELVES (= chroma *
                    # unit hue vector), not unit vectors.  Pooling unit
                    # vectors let achromatic pixels (hue = atan2(noise))
                    # outvote chromatic ones; pooling rg/by weights each
                    # pixel by its own chroma, which is the circular mean
                    # the consumer computes atan2 of.
                    pool_planes = {
                        "lum": _lum_p,
                        "sat": np.hypot(_rg_p, _by_p),
                        "hue_cos": _rg_p,
                        "hue_sin": _by_p,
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
                if _lens_anchor_res():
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
        # [B3/FF-3] ABSENT curvatures never enter the spread: a -1e9
        # sentinel in the mean/variance would saturate shape_bin.
        curvs = []
        for d in bo_field:
            if len(d.sigma.quantized) < 4:
                continue
            _c = slot_value(d.sigma, "BORDER_OWNERSHIP", "curvature",
                            default=0.0)
            if not is_absent(_c):
                curvs.append(_c)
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
        # [FIX-4] default=ABSENT (not 0.0): a COLOR detection missing an
        # axis abstains on it -- the old 0.0 default fabricated level 0
        # (black / grey / RED) from no measurement, contradicting the
        # Audit-2 abstention the quantized tuple below already encodes
        # via is_absent.  B3's achromatic hue=ABSENT then flows through
        # the same guarded path.
        lum = slot_value(c_det.sigma, "COLOR", "lum", default=ABSENT) if c_q else ABSENT
        sat = slot_value(c_det.sigma, "COLOR", "sat", default=ABSENT) if c_q else ABSENT
        hue = slot_value(c_det.sigma, "COLOR", "hue", default=ABSENT) if c_q else ABSENT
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
            # [A7/FF-22a] non-finite anchor position: no pooling
            # (the pooled-material helper would NaN every plane).
            if _pos is not None and len(_pos) >= 2:
                try:
                    _pos_ok = (math.isfinite(float(_pos[0]))
                               and math.isfinite(float(_pos[1])))
                except (TypeError, ValueError):
                    _pos_ok = False
                if not _pos_ok:
                    _pos = None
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
                # [B7/FF-16] flank sat contrast is NOT a sat level (see
                # _surface_population): sat stays ABSENT here unless a
                # colour/pooled level source measured it.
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
            elif _pooled.get("hue") is None:
                # [B7/FF-16] pooled governs: enclosed material measured
                # no hue -> ABSENT, never the neighbour colour det's hue.
                hue = ABSENT

        best = max(
            bo_field,
            key=lambda d: slot_value(d.sigma, "BORDER_OWNERSHIP", "strength",
                                     default=-1.0),
        ) if bo_field else None
        # [B3/FF-3] no ownership field measured -> ABSENT grad axes,
        # never a fabricated bin-0 gradient.
        grad_mag_bin, grad_side = float(ABSENT), float(ABSENT)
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
            # [B3/FF-3] ABSENT written through, never fed to
            # _level_bin (quantise does not check is_absent).
            float(ABSENT) if is_absent(grad_mag_bin)
            else float(_level_bin(_SURFACE_SPEC["grad_mag"], grad_mag_bin)),
            float(ABSENT) if is_absent(grad_side)
            else float(_level_bin(_SURFACE_SPEC["grad_side"], grad_side)),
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
                from contracts.registries import POPULATION_AXES as _POP_AXES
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
                # [A7/FF-22a] int(nan // gap) raises; a non-finite
                # terminator position just never enters the grid.
                try:
                    _gx, _gy = float(p[0]), float(p[1])
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(_gx) and math.isfinite(_gy)):
                    continue
                grid[(int(_gx // max_gap), int(_gy // max_gap))].append((d, p))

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
        import contours_ownership.complex_links as _cl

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

        # [FIX-5/FF-2] no CONTOUR_CONTINUITY/JUNCTION_CONTOUR edges in
        # the graph (build_graph mints none): fall back to the geometric
        # component rule instead of emitting every node as a singleton.
        if not any(G_v4[n] for n in G_v4):
            components = self._geometric_components(
                node_id_to_detection, node_id_to_kind, anchor_positions,
                float(extraction_scale))
        else:
            visited: Set[int] = set()
            components = []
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
                # [B1/FF-1] footprint anchors are rho ROLE tuples while
                # the position map is keyed by anchor id: try the raw
                # key, then the unwrapped member anchor (the raw
                # .get(tuple) always missed -> extent was always 0).
                _q = (_xy(anchor_positions, a)
                      or _xy(anchor_positions, _member_anchor(a))) \
                    if anchor_positions else None
                if _q is not None:
                    _pts.append(_q)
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
                    from contracts.registries import ABSENT as _ABSENT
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
                    from contracts.registries import ABSENT as _ABSENT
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
        from contours_ownership.chain_polylines import chain_polylines
        polys = chain_polylines(
            (current_detections or {}).get("PEAK_CHAIN", []),
            anchor_positions, with_closure=True)
        emitted = []
        for u, (poly, closed) in polys.items():
            if not poly or len(poly) < 3:
                continue
            # [A7/FF-22a] a NaN vertex abstains this fragment's shape
            # instead of NaN-ing the descriptor bins.
            try:
                if not np.all(np.isfinite(np.asarray(poly, dtype=float))):
                    continue
            except (TypeError, ValueError):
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
                # [B6c] an OPEN chain abstains on symmetry outright: its
                # axis bin is forced to the same registered undefined
                # sentinel (12 on slot 19's 12-cycle -- audited against
                # CIRCULAR_CYCLE_LENGTHS/P.SYM_AXIS_UNDEFINED_BIN and
                # found consistent, so the sentinel itself is unchanged).
                axis_angle = None
                axis_bin_out = (float(axis_bin) if closed
                                else float(P.SYM_AXIS_UNDEFINED_BIN))
            else:
                axis_bin_out = float(quantise(_REGION_SHAPE_SPEC["axis"],
                                              float(axis_angle)))

            missing_area = not closed
            _rs_pop = population_from_values(
                "REGION_SHAPE",
                tuple(float(v) for v in hist_values)
                + ((None if missing_area else float(area_norm)),
                   float(elong_norm),
                   # [B6c] None on an open chain: the graded sym axis
                   # abstains (flat) exactly as the bins carry ABSENT.
                   None if sym_score is None else float(sym_score),
                   (float(axis_angle) if axis_angle is not None else None),
                   # [Audit] fold slot spans 0..6 in 6 bins: the bin
                   # CENTRE (k + 0.5) is the graded reading, not the
                   # edge-scaled k/5*6 (which pinned bin 5 on the edge).
                   # [B6/FF-18] an OPEN chain has no fold count (the
                   # descriptor reads a wrapped arc as a ring): the
                   # graded fold abstains (None) beside the ABSENT bin.
                   None if not closed else float(fold_bin) + 0.5),
            )

            quantized = hist_bins + ((ABSENT if missing_area else float(area_bin)),
                                     float(max(0.0, elong_bin)))
            # [B6c] open chains abstain on the sym bin too (the descriptor
            # measured it on a wrapped-shut ring).  [B6/FF-18] fold joins
            # the abstention: on an open chain the descriptor's fold count
            # is a wrapped-arc reading, not a measurement.
            quantized = quantized + ((float(ABSENT) if not closed
                                      else float(sym_bin)),
                                     axis_bin_out,
                                     float(ABSENT) if not closed
                                     else fold_bin)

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

### `contours_ownership/chain_flanks.py:465-596` — def `chain_flank_fields`

```python
def chain_flank_fields(
    det: Any,
    anchor_positions: Optional[Dict[Any, Any]],
    median_wavelength: Optional[float],
    channels: Optional[Dict[str, Any]],
    image_shape: Optional[Tuple[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Both-flank statistics for every usable member of one chain.

    Returns None when there is nothing usable to say (no positions, no
    wavelength, no channels), so a caller emits nothing rather than a
    constant descriptor.

    Ownership per member is the signed flank difference of each statistic:
    positive means the left flank carries the larger value.
    """
    if det is None or anchor_positions is None:
        return None
    if median_wavelength is None or median_wavelength <= 0.0:
        return None
    from contours_ownership.chain_polylines import chain_polyline_for_detection
    g = chain_polyline_for_detection(det, anchor_positions, min_points=2)
    if g is None:
        return None
    pts = g['points']
    if not pts:
        return None

    sampler = ChannelSampler(channels, image_shape)
    offset = float(PERPENDICULAR_SCALE) * float(median_wavelength)
    offsets = perpendicular_offsets(pts, offset, closed=bool(g.get('closed', False)))

    members = []
    for i, fl in enumerate(offsets):
        if fl is None:
            continue
        lx, ly, rx, ry = fl
        ls = sampler.sample(lx, ly)
        rs = sampler.sample(rx, ry)
        if ls is None or rs is None:
            continue
        members.append(dict(
            index=i,
            vertex=(float(pts[i][0]), float(pts[i][1])),
            left=ls, right=rs,
        ))
    if not members:
        return None

    # per-member ownership: signed difference, left minus right
    # [B3] the per-member side is THREE-WAY: +1 left flank brighter,
    # -1 right flank brighter, 0 ABSTAIN (no measurable luminance
    # difference).  The old binary {0, 1} forced a verdict on an
    # isoluminant member (lum_diff == 0 read as "left brighter") and
    # conflated "right brighter" with "no difference" in every mean.
    _FLANK_SIDE_EPS = 1e-6
    for m in members:
        (ll, la, lb) = m['left']
        (rl, ra, rb) = m['right']
        m['lum_diff'] = ll - rl
        m['opp0_diff'] = la - ra
        m['opp1_diff'] = lb - rb
        m['side'] = (1 if m['lum_diff'] > _FLANK_SIDE_EPS
                     else (-1 if m['lum_diff'] < -_FLANK_SIDE_EPS else 0))

    n = len(members)
    mean_lum = sum(m['left'][0] for m in members) / n
    mean_lum_r = sum(m['right'][0] for m in members) / n
    sat = [abs(math.hypot(m['left'][1], m['left'][2]) -
               math.hypot(m['right'][1], m['right'][2])) for m in members]
    var_lum = sum((m['left'][0] - mean_lum) ** 2 for m in members) / n
    # [M57 / 3.8] THE HUE IS A MEASURED ANGLE, NOT A LUMINANCE CONTRAST.
    # The surface lens' flank path had no hue measurement at all: it put the mean |luminance
    # difference| into the hue slot as an angle (`lum_diff * 2*pi`), so a bright/dark edge and a
    # red/green edge were the same "hue", and the class' hue axis described contrast.  The
    # opponent values each flank ALREADY carries are the hue: `atan2(by, rg)` per side, and the
    # boundary's hue step is the circular difference between the two sides' hues.  Measured here,
    # where the samples are, so every consumer of the flank reads one measurement.
    # [Audit] the hue is CHROMA-WEIGHTED and achromatic chains ABSTAIN:
    # an unweighted mean over atan2(0, 0) samples reads 0.0 (RED) for a
    # purely luminance boundary, fabricating a hue that was never
    # measured.  Each flank sample weighs by its own chroma
    # hypot(rg, by); when the total chroma (or the resultant length,
    # i.e. the hues cancel) is at the numerical floor, mean_hue is
    # None -- consumers map that to ABSENT / a flat population.
    _HUE_CHROMA_FLOOR = 1e-6
    _wsum = 0.0
    _cs = 0.0
    _sn = 0.0
    hue_steps = []
    for m in members:
        lo0, lo1 = float(m['left'][1]), float(m['left'][2])
        ro0, ro1 = float(m['right'][1]), float(m['right'][2])
        _wl = math.hypot(lo0, lo1)
        if _wl > _HUE_CHROMA_FLOOR:
            _cs += lo0
            _sn += lo1
            _wsum += _wl
        # the step needs BOTH flanks chromatic; achromatic members
        # carry no step evidence and are skipped (the record keeps a
        # float step, 0.0 when no member qualifies).
        if _wl > _HUE_CHROMA_FLOOR and math.hypot(ro0, ro1) > _HUE_CHROMA_FLOOR:
            hl = math.atan2(lo1, lo0)
            hr = math.atan2(ro1, ro0)
            d = (hr - hl) % (2.0 * math.pi)
            hue_steps.append(min(d, 2.0 * math.pi - d))
    if _wsum > _HUE_CHROMA_FLOOR and \
            math.hypot(_cs, _sn) > _HUE_CHROMA_FLOOR * _wsum:
        mean_hue = math.atan2(_sn, _cs) % (2.0 * math.pi)
    else:
        mean_hue = None

    return dict(
        members=members,
        n_members=n,
        mean_lum_left=mean_lum,
        mean_lum_right=mean_lum_r,
        mean_sat_contrast=(sum(sat) / n) if sat else 0.0,
        #: [M57 / 3.8] the circular mean hue of the chain's neighbours, in [0, 2*pi), and the
        #: mean circular hue STEP across the boundary's two sides.
        #: [Audit] mean_hue is None on an achromatic chain (no chroma
        #: was measured); mean_hue_step stays a float (0.0 when no
        #: member had chromatic flanks on both sides).
        mean_hue=mean_hue,
        mean_hue_step=(float(sum(hue_steps) / len(hue_steps))
                       if hue_steps else 0.0),
        lum_variance=var_lum,
        closed=bool(g['closed']),
        area=g['area'],
        offset_px=offset,
        median_wavelength=float(median_wavelength),
    )
```

### `contours_ownership/chain_flanks.py:599-641` — def `flank_signature_slots`

```python
def flank_signature_slots(f: Dict[str, Any]) -> Dict[str, float]:
    """Binned slots summarising a chain's flank contrast.

    0 lum_contrast_bin  graded 0..7  mean |left-right| luminance across
                        the chain's members
    1 sat_contrast_bin  graded 0..7  mean |left-right| opponent magnitude
    2 lum_level_bin     graded 0..7  mean left-flank luminance level
    3 side_bin          graded 0..7  the members' THREE-WAY side mean
                        ([B3] in [-1, 1]: +1 left brighter, -1 right
                        brighter, 0 abstain) mapped onto 0..7, so the
                        middle bins are a mixed/abstaining chain

    All four are graded differences or levels -- none is a thresholded flag,
    so a chain with weak contrast still occupies its measured position
    rather than being silently binned to zero.

    Returned as a dict keyed by slot name so a consumer reads a name rather
    than a positional index: the earlier positional form was read with the
    wrong key names downstream and silently yielded 0.0 for every slot,
    which is exactly how a working signal gets lost.
    """
    def _g(v: float, hi: float, n: int = 8) -> float:
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return 0.0
        q = int(v / hi * n)
        return float(min(n - 1, max(0, q)))

    n = f['n_members']
    lum_c = sum(abs(m['lum_diff']) for m in f['members']) / n
    sat_c = sum(abs(math.hypot(m['opp0_diff'], m['opp1_diff']))
                for m in f['members']) / n
    side = sum(m['side'] for m in f['members']) / n
    return {
        "lum_contrast_bin": _g(lum_c, 1.0),
        "sat_contrast_bin": _g(sat_c, 1.0),
        #: [M57 / 3.8] hue step in radians on the class' 16-cycle over pi
        #: (mean_hue_step is an axial difference in [0, pi]).
        "hue_step_bin": _g(float(f.get("mean_hue_step", 0.0)), math.pi, n=16),
        "lum_level_bin": _g(f['mean_lum_left'], 1.0),
        # [B3] `side` is now the mean of the three-way per-member side
        # in [-1, 1]; (side + 1) / 2 puts it on the graded 0..1 span.
        "side_bin": _g((side + 1.0) / 2.0, 1.0),
    }
```

### `contours_ownership/chain_flanks.py:130-169` — def `planes_from_rgb`

```python
def planes_from_rgb(rgb: Any, *, linear_chroma: bool = False) -> Optional[Dict[str, Any]]:
    #: [Build L / #13 audit] the ``linear_chroma=False`` default is
    #: DELIBERATE: the lens consumers (lenses/v2.py, lenses/v4.py) and
    #: tests/test_m57_surface_hue.py call this with the default and
    #: were built on gamma-coded opponent channels, while
    #: local_difference._planes passes ``linear_chroma=True``
    #: explicitly.  Flipping the default here would silently change
    #: every lens flank plane; consumers that want linear chroma must
    #: say so (as local_difference does).
    """The front-end planes, from ONE luminance path, for every flank consumer.

    Before this existed, chain geometry came from
    `luminance_adapt(opponent_channels(rgb)[..., 0])` while the flank
    samplers read `compute_opponent_retinex(rgb)['lum_comp']`. Measured
    directly, those two planes differ by up to 0.95 in absolute value
    (retinex mean -0.06 / min -0.53 / max 0.87; adapted mean 0.48 / range
    0.40-0.60). A flank therefore had its contrast measured on a plane the
    chain it belongs to was never derived from.

    Both now use the SAME adapted luminance, so a flank's two samples and
    the contour linking them live on one plane. The opponent channels stay
    raw and signed: `luminance_adapt` is a Weber-regime divisive transform
    defined for luminance, and applying it to a signed red-green axis would
    map it into [0,1) and destroy the sign that ownership is computed from.
    """
    if rgb is None:
        return None
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    from fixed_features.filters import luminance_adapt, opponent_channels
    opp = opponent_channels(a.astype(np.float32), linear_chroma=linear_chroma)
    lum = luminance_adapt(opp[..., 0])
    if np.asarray(lum).ndim != 2 or np.asarray(lum).size == 0:
        return None
    return {"lum": np.asarray(lum, dtype=np.float64),
            "rg": np.asarray(opp[..., 1], dtype=np.float64),
            "by": np.asarray(opp[..., 2], dtype=np.float64)}
```
