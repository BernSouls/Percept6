"""fixed_features/v2.py -- extracted from derived.py
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import numpy as np
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
import contracts._text as P

import fixed_features._anchors as _anchors
def _lens_anchor_res() -> bool:
    # [A3] live read: settings_digest() hashes P live, so an
    # import-time snapshot desynced behaviour from the digest
    # whenever a harness flipped the flag at runtime.
    return bool(getattr(P, "LENS_ANCHOR_RESOLUTION", False))
from contours_ownership.ownership import ownership_signed
from contracts.place_key import salted_sig_hash
from contracts.hashing import _detection_sort_key, _node_signature_hash, clamp, serialize_tuple, serialize_value
from contracts.slots import orientation_theta, orientation_theta_radians
from contracts.quantize import _q_signed, _q_unsigned, q_linear
from contracts.quantize import _aang, carrier_to_tangent
from contracts.registries import ABSENT, is_absent, POPULATION_SLOTS, population_from_values, population_values_in_span, quantise, slot_spec
from contracts.types import Detection, EdgeType, TypedSignature
from contracts.spatial import _pos_dist
from fixed_features.derived_common import JUNCTION_FAMILY_KINDS, JUNCTION_RESIDUAL_KIND, _JUNCTION_CANONICAL_BINS, _arm_tangent_stats, _collect_continuity_neighbours, _contour_measurements, _contour_slots_from_measurements, qi
from fixed_features.derived_base import (  # noqa: F401
    HigherLens,
)

# [UNIT TABLE] The unit table of the classes this module emits, looked up BY
# NAME (never by position), so the bins path and the graded population read
# the SAME declaration of every quantity: its unit, its span, its level count
# and its quantiser. core.registries.POPULATION_SLOTS is that table.
_JUNCTION_SPEC = {s.name: s for s in POPULATION_SLOTS["JUNCTION"]}

#: [D1/CO-R1] Presence-strength scale of the grazing-tangency T tier
#: (topo 7): a stem that hugs the through bar is a real T geometrically,
#: but its contact is ill-localised along the bar, so it emits at half
#: the arm-count presence of a clean T. Tier membership is machine-
#: readable in the topo slot (7 within the declared [0, 8) range).
_GRAZING_T_Z_SCALE = 0.5
_TEXTURE_BOUNDARY_SPEC = {
    s.name: s for s in POPULATION_SLOTS["TEXTURE_BOUNDARY"]}
#: [M57 / B3.3] the COLOUR role's unit table: the same eight slots, the same units, so the
#: two roles are described by the same declaration and a slot cannot drift between them.
_COLOR_BOUNDARY_SPEC = {
    s.name: s for s in POPULATION_SLOTS["COLOR_BOUNDARY"]}
#: [B5] the BORDER_OWNERSHIP unit table, same by-name lookup: the emitter's
#: bins are quantise()d through these specs so the lookup key and the graded
#: population name the same six measurements (incl. the owner vector).
_BORDER_OWNERSHIP_SPEC = {
    s.name: s for s in POPULATION_SLOTS["BORDER_OWNERSHIP"]}

#: [B5] below this |enclosure| the calibrated owner_prob carries no
#: information (sigmoid of ~the intercept alone), so z falls back to
#: |signed| instead of routing the near-constant probability.
_BO_ENCLOSURE_EPS = 1e-6

#: [M57 / B3.3] THE TEXTURE DIVERGENCE FLOORS.  How far apart two flanks of the SAME texture
#: measure -- 6 degrees of axial orientation and a quarter of an octave of dominant spatial
#: frequency -- which is what the probe's own noise floor is, measured on one grating sampled
#: on both sides of a contour (0.017 rad / 0.016 oct on a 160x160 grating).  A divergence below
#: these is not a texture step; it is the agreement of two flanks that see the same texture.
_TB_DTHETA_FLOOR = math.radians(6.0)
_TB_DLOGSF_FLOOR = 0.25


def _tb_slot_dtheta(v: float) -> float:
    """The orientation divergence in the unit `dtheta` is REGISTERED in ([0, pi], 24 bins).

    The raw axial distance lives in [0, pi/2]; measured on this corpus it spans 0.00-0.13 rad,
    i.e. the first bin.  The quantity, above the floor this lens measured for two identically
    textured flanks, as a fraction of the span left -- a number on [0, 1], written where the slot's
    own span puts it.
    """
    # Map the axial divergence natively into the registered [0, pi] span
    # (its first half); do not stretch [floor, pi/2] over the full pi axis,
    # which doubled the measured orientation step.
    return min(math.pi / 2.0, max(0.0, abs(float(v)) - _TB_DTHETA_FLOOR))


def _tb_slot_dlogsf(v: float) -> float:
    """M58 / PART 2a: measured INERT on this corpus -- see `TEXTURE_BOUNDARY_GABOR` in parameters.

    The scale divergence in the unit `dlogsf` is REGISTERED in ([-1.5, +1.5], signed).

    SIGNED, which is the other half of the defect: the raw emitter wrote a magnitude into a slot
    whose table admits the sign, so the lower half of the span could never be used.  The sign is
    kept; the magnitude is rescaled by the same above-the-floor rule as `dtheta`.
    """
    mag = max(0.0, abs(float(v)) - _TB_DLOGSF_FLOOR) / (1.5 - _TB_DLOGSF_FLOOR)
    return math.copysign(min(1.0, mag) * 1.5, float(v)) if v else 0.0

def _contour_tangent(det: Any,
                      anchor_positions: Optional[Dict[Any, Any]],
                      chains: Optional[List[Any]] = None,
                      ) -> Optional[Tuple[float, float]]:
    """The travel direction of the CONTOUR that owns ``det``'s anchor.

    [U25 V1] The direction is read from the PEAK_CHAIN that owns the anchor,
    in the chain's ordinal member order.  The figure-ground gate tests the
    neighbour's LATERAL displacement against this tangent; a neighbour that
    continues ALONG the tangent carries no side information, so the gate runs
    on lateral displacement only.

    ``chains`` is the step's PEAK_CHAIN detections (``None`` -> the single
    ``det`` is treated as its own chain, the legacy call shape).

    [Audit] ``det.alpha`` must be a PEAK_CHAIN MEMBER anchor (the
    peak band): the caller passes the resolved BorderOwnership
    detection (whose alpha is the fragment's member peak on the
    fragment path), NOT the region/orientation detection whose
    anchor the chains' member roles can never match.  The tangent
    is LOCAL to the matched member (central difference of its
    neighbours, wrapping around a closed ring) -- the old
    end-to-end chord is ~0 or meaningless on a closed ring and
    ignores the member entirely on an open one.
    """
    src = det.alpha
    chains = list(chains) if chains is not None else [det]
    for chain in chains:
        ordinals: List[int] = []
        anchors_m: List[Any] = []
        pts_m: List[Tuple[float, float]] = []
        for role in (getattr(chain, "rho", None) or ()):
            if len(role) < 3 or role[0] != "member":
                continue
            try:
                o = int(role[2])
            except (TypeError, ValueError):
                # [Audit-2] a malformed ordinal skips that role; it
                # must not crash the gate.
                continue
            a = role[1]
            p = (anchor_positions or {}).get(a)
            if p is None or len(p) < 2:
                continue
            ordinals.append(o)
            anchors_m.append(a)
            pts_m.append((float(p[0]), float(p[1])))
        if not pts_m or not any(a == src for a in anchors_m):
            continue
        if len(pts_m) < 2:
            continue
        try:
            from contours_ownership.chain_polylines import chain_is_closed
            _closed = bool(chain_is_closed(chain))
        except Exception:
            _closed = False
        anchors = list(anchors_m)
        pts = list(pts_m)
        if _closed and len(pts) >= 3:
            # [Audit-2] a ring's rho order need not be its travel order.
            # Reorder EXACTLY as fragment_ownership._travel_members does
            # (the producer of `signed`): peak indices from the anchor
            # band, link order = rho order; _travel_members then keeps
            # it only if it is a valid ring walk.  Mirroring the call
            # guarantees this tangent uses the same travel direction
            # that produced the ownership sign this gate tests against.
            _base = int(P.PEAK_ANCHOR_BASE)
            _idxs: List[int] = []
            for _a in anchors:
                try:
                    _idxs.append(int(_a) - _base)
                except (TypeError, ValueError):
                    _idxs.append(len(_idxs))
            _order = None
            try:
                from contours_ownership.chain_polylines import order_ring_positions
                _order = order_ring_positions(
                    list(pts), list(_idxs),
                    link_order=list(range(len(pts))))
            except Exception:
                _order = None
            if _order is not None and len(_order) == len(pts):
                anchors = [anchors[_i] for _i in _order]
                pts = [pts[_i] for _i in _order]
        else:
            _paired = sorted(zip(ordinals, anchors, pts),
                             key=lambda _t: _t[0])
            anchors = [_a for _o, _a, _p in _paired]
            pts = [_p for _o, _a, _p in _paired]
        _idx = next(_i for _i, _a in enumerate(anchors) if _a == src)
        _n = len(pts)
        if _closed and _n >= 3:
            _prev = pts[(_idx - 1) % _n]
            _next = pts[(_idx + 1) % _n]
        elif _idx == 0:
            _prev, _next = pts[0], pts[1]
        elif _idx == _n - 1:
            _prev, _next = pts[_n - 2], pts[_n - 1]
        else:
            _prev, _next = pts[_idx - 1], pts[_idx + 1]
        tx = _next[0] - _prev[0]
        ty = _next[1] - _prev[1]
        mag = math.hypot(tx, ty)
        if mag < 1e-9:
            # [Audit-2] degenerate neighbours (duplicate points /
            # hairpin): genuine ONE-SIDED fallbacks through the matched
            # member itself -- first (member - prev), then
            # (next - member).  (The previous fallback recomputed
            # next - prev, the same zero vector, for every interior
            # vertex.)
            _cands = ((pts[_idx][0] - _prev[0], pts[_idx][1] - _prev[1]),
                      (_next[0] - pts[_idx][0], _next[1] - pts[_idx][1]))
            for _ctx, _cty in _cands:
                _cmag = math.hypot(_ctx, _cty)
                if _cmag >= 1e-9:
                    tx, ty, mag = _ctx, _cty, _cmag
                    break
            else:
                return None
        return (tx / mag, ty / mag)
    return None


def _ownership_contradicts(signed: float,
                           tang: Tuple[float, float],
                           dx: float, dy: float) -> bool:
    """[Audit] True when a neighbour at displacement (dx, dy) from a
    fragment lies on the OPPOSITE side of the fragment's travel
    direction from the side its signed ownership claims.  Ambiguous
    ownership (|signed| < 0.5) or a purely longitudinal neighbour
    (cross ~ 0) never contradicts -- no lateral evidence either way."""
    if abs(signed) < 0.5:
        return False
    cross = tang[0] * dy - tang[1] * dx
    if abs(cross) < 1e-9:
        return False
    side = 1.0 if cross > 0.0 else -1.0
    return side * signed < 0.0


class BorderOwnershipLens(HigherLens):
    """B.6 [FIX v2] — V2 figure-ground as a PER-BOUNDARY-POINT FIELD.

    Emits ONE BORDER_OWNERSHIP detection per sampled boundary vertex.
    Signature (arity 6, linear) [B5]:
        (arc_pos_bin, signed_dir_bin, curvature_bin, strength_bin,
         owner_nx_bin, owner_ny_bin)
    `alpha` is the live region anchor `a`; rho carries entity/neighbour/vertex.

    Field length <= BO_FIELD_SAMPLE_COUNT per boundary. Open AND closed arcs
    are sampled (the prior region-level body only handled closed polygons,
    silently dropping the many open chains). Cues are region-level (constant
    along this vertex set) except curvature, which is per-vertex.
    """

    def __init__(self) -> None:
        super().__init__()
        self._skipped_no_boundary = 0
        self._skipped_nonfinite = 0
        self._candidates_evaluated = 0

    def get_diagnostics(self) -> Dict[str, int]:
        # [A4#11] the two retired counters (never incremented) are gone.
        return {
            "emitted_total": self._emitted_total,
            "skipped_no_boundary": self._skipped_no_boundary,
            "skipped_nonfinite": self._skipped_nonfinite,
            "candidates_evaluated": self._candidates_evaluated,
        }

    def _emit_fragment_ownership(
        self,
        t: int,
        current_detections: Dict[str, List[Detection]],
        anchor_positions: Dict[Any, Tuple[float, ...]],
        extraction_scale: float,
        observation: Optional[Any],
    ) -> List[Detection]:
        """[ROUND 10 / C] One BORDER_OWNERSHIP per chain member (edge fragment).

        The signed slot is a SIGNED LINEAR scalar: + means the owner (figure) is
        on the LEFT of the chain's travel direction, magnitude is the confidence,
        near zero is ambiguous. The `neighbor` rho role names the occlusion
        (divergent) fragment; `partner` names the same-figure fragment. The
        binder turns those into a negative OCCLUSION and a positive
        EDGE_BORDER_OWNERSHIP respectively.
        """
        chain_dets = (current_detections or {}).get("PEAK_CHAIN", [])
        if not chain_dets:
            self._skipped_no_boundary += 1
            return []
        from contours_ownership.fragment_ownership import fragment_ownership_records
        records = fragment_ownership_records(
            chain_dets, anchor_positions,
            observation=observation, extraction_scale=extraction_scale)
        emitted = []
        for r in records:
            # [A4#14] a NaN arc/signed/curvature/strength reached the
            # quantisers and the population through the single reader.
            # [B6b] curvature may be None (the producer abstains when no
            # turn was measurable): that abstains the curvature AXIS --
            # ABSENT bin, flat population -- it does not kill the record
            # and must never reach float() (TypeError).
            _curv = r.get("curvature")
            _nrm = r.get("normal") or (0.0, 0.0)
            vals = (r["arc"], r["signed"],
                    _curv if _curv is not None else 0.0, r["strength"],
                    _nrm[0], _nrm[1])
            if not all(math.isfinite(float(v)) for v in vals):
                self._skipped_nonfinite += 1
                continue
            signed = float(r["signed"])
            #: [Commit E/F21] owner-direction unit vector =
            #: sign(signed) * left-normal (points INTO the figure);
            #: appended as quantized slots [4]/[5] (8-bin signed,
            #: decode (q+0.5)/8*2-1).  Legacy 4-slot signatures read
            #: as vec-absent downstream.
            #: [Remediation R2] ambiguous signed == 0.0 (possible:
            #: tanh of a zero turn) has NO owner side -- emit the zero
            #: vector, never a full-strength +normal.  _q_signed(0)
            #: decodes to +0.125/component (8-bin centres cannot hit
            #: exact 0).  [B3/FF-8] slots 4/5 carry ABSENT here
            #: (structural abstention); the graded axes carry None.
            # [B3/FF-8] signed == 0.0 -> ABSENT owner vector (slots
            # 4/5): there is NO owner side, and the legacy (0,0)
            # quantised to bin 4/4 (a +45 deg decode of +0.125 per
            # component) whose only silence mechanism was the
            # strength==|signed|==0.0 weight.  ABSENT makes the
            # abstention structural in the signature itself.
            _sgn = (0.0 if signed == 0.0
                    else (1.0 if signed > 0 else -1.0))
            # [B5] the bins are quantise()d through the class' unit table and
            # the graded population carries the SAME six continuous values,
            # so lookup key and population name one measurement set --
            # including the owner vector the population used to drop.
            # [B3/CO-R2] CHOICE: slot 3 (strength bin) and the graded
            # strength value both read _z_conf -- the ENCLOSURE-GATED
            # calibrated confidence (owner_prob when |enclosure| >
            # _BO_ENCLOSURE_EPS and finite, else |signed|).  r["strength"]
            # is |signed| (fragment_ownership:865), so the ungated
            # reading is unchanged; the gated reading now agrees with
            # detection z instead of leaving the calibration z-only.
            # NEVER raw owner_prob into slot 3.
            _owner = (_sgn * float(_nrm[0]), _sgn * float(_nrm[1]))
            _bo_spec = _BORDER_OWNERSHIP_SPEC
            # [B3/CO-R2] enclosure-gated calibrated confidence, hoisted
            # BEFORE the slots so slot 3 can bin it.  [B5] owner_prob
            # (fitted on |enclosure|) when the enclosure cue measured
            # something; |signed| when it did not (~0 enclosure, where
            # owner_prob is just sigmoid(intercept), a constant).
            _enc = abs(float(r.get("enclosure", 0.0)))
            _op = r.get("owner_prob")
            # [A7/FF-22a] finite-guard BEFORE any binning/min/max: a NaN
            # owner_prob falls back to |signed|, never propagates.
            _z_conf = abs(signed)
            if _op is not None and _enc > _BO_ENCLOSURE_EPS:
                try:
                    _op_f = float(_op)
                except (TypeError, ValueError):
                    _op_f = float("nan")
                if math.isfinite(_op_f):
                    _z_conf = _op_f
            slots = (
                float(quantise(_bo_spec["arc"], float(r["arc"]))),
                float(quantise(_bo_spec["signed_dir"], signed)),
                # [B6b] an abstained curvature carries ABSENT, never a
                # fabricated centre bin and never a float(None) crash.
                float(ABSENT) if _curv is None else float(
                    quantise(_bo_spec["curvature"], float(_curv))),
                # [B3/CO-R2] bins the enclosure-gated _z_conf (== |
                # signed| ungated, so only gated reads move).
                float(quantise(_bo_spec["strength"], _z_conf)),
                # [B3/FF-8] ABSENT on signed == 0.0 (see above);
                # the graded axes carry None below.
                float(ABSENT) if signed == 0.0 else float(
                    quantise(_bo_spec["owner_nx"], _owner[0])),
                float(ABSENT) if signed == 0.0 else float(
                    quantise(_bo_spec["owner_ny"], _owner[1])),
            )
            # [B3/FF-8] population also abstains on signed == 0.0:
            # per-slot None (never a manufactured (0,0) vector).
            _bo_vals = (float(r["arc"]), signed, _curv, _z_conf,
                        None if signed == 0.0 else _owner[0],
                        None if signed == 0.0 else _owner[1])
            _bo_pop = population_from_values("BORDER_OWNERSHIP", _bo_vals)
            rho: Tuple[Tuple[str, Any, int, str], ...] = (
                ("entity", r["alpha"], 0, "+"),
                ("vertex", int(r["vertex"]), 0, "+"),
            )
            if r.get("neighbor") is not None:
                rho += (("neighbor", r["neighbor"], 0, "+"),)
            if r.get("partner") is not None:
                rho += (("partner", r["partner"], 0, "+"),)
            emitted.append(Detection(
                k="BorderOwnership", source_layer=1, scale=0,
                sigma=TypedSignature(
                    kind="CANONICAL", class_="BORDER_OWNERSHIP",
                    relation="FIGURE_SIDE_FIELD",
                    quantized=slots,
                    population=_bo_pop,
                ),
                alpha=r["alpha"], z=min(1.0, max(0.0, _z_conf)), t=t, rho=rho,
            ))
        self._candidates_evaluated += len(records)
        return emitted

    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        update_homeostasis: bool = True,
        object_envelope: Optional[
            Tuple[float, float, float, float]
        ] = None,
        scale_level: int = 0,
    ) -> List[Detection]:
        """[ROUND 10 / C] Fragment ownership is the DEFAULT: ownership is a
        property of an ORIENTED EDGE FRAGMENT (a chain member), never of a
        segmenter or field-region entity.

        """
        if extraction_scale <= 0.0 or not anchor_positions:
            return []
        if bool(getattr(P, "BO_FRAGMENT_OWNERSHIP_ENABLED", True)):
            emitted = self._emit_fragment_ownership(
                t, current_detections, anchor_positions, extraction_scale,
                observation)
            self._emitted_total += len(emitted)
            return emitted
        return []


# --- [U20 LEAD 2] ONE PHYSICAL CONTOUR = ONE IDENTITY ----------------------
#
# Two spines sample the same physical contour: the FIELD spine (PEAK_CHAIN
# over the continuous contour field) and the ORIENTATION spine (Contour over
# Orientation segments).  Where both see the contour, the field spine owns the
# identity (U19 authority decision); where only the orientation spine sees it,
# it keeps its own anchor.  The mechanism is CANONICAL-ANCHOR SUBSTITUTION:
# the mapped Contour is emitted with the chain's canonical anchor, instead of
# a shared-identity link node (a link is bookkeeping, not a feature with
# content, presence and adjacency -- see the session's framework statement).
#
# The MAPPING is geometric and derived from the data: a contour is the same
# physical contour as a chain when each polyline's members are within one half
# of the other's OWN sampling step (the median inter-member gap), in BOTH
# directions (mutual coverage >= 0.5).  No absolute tolerance, no fitted
# constant (B27).

IDENTITY_MUTUAL_COVERAGE = 0.5


def _segment_distance(p: Tuple[float, float],
                      a: Tuple[float, float],
                      b: Tuple[float, float]) -> float:
    """Distance from `p` to the segment a-b (0-length segments allowed)."""
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    if den <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / den
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _polyline_distance(p: Tuple[float, float],
                       pts: List[Tuple[float, float]],
                       closed: bool = False) -> float:
    """Distance from `p` to an open (or closed) polyline; inf when it has
    no segments at all (a single point is not a polyline)."""
    if not pts:
        return math.inf
    if len(pts) == 1:
        return math.hypot(p[0] - pts[0][0], p[1] - pts[0][1])
    best = math.inf
    pairs = list(zip(pts, pts[1:]))
    if closed and len(pts) > 2:
        pairs.append((pts[-1], pts[0]))
    for a, b in pairs:
        d = _segment_distance(p, a, b)
        if d < best:
            best = d
    return best


def _sampling_step(polylines: List[List[Tuple[float, float]]]) -> Optional[float]:
    """Median inter-member gap over the given polylines (the data's own step).

    This is the scale the identity tolerance is expressed in: half a step is
    the largest distance a point can sit from the other spine's polyline while
    still being 'the same contour sampled differently'.
    """
    gaps: List[float] = []
    for pts in polylines:
        for a, b in zip(pts, pts[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            if math.isfinite(d) and d > 0.0:
                gaps.append(d)
    if not gaps:
        return None
    gaps.sort()
    mid = len(gaps) // 2
    med = gaps[mid] if len(gaps) % 2 else 0.5 * (gaps[mid - 1] + gaps[mid])
    return float(med) if med > 0.0 else None


def chain_member_positions(det: Detection,
                           anchor_positions: Optional[Dict[Any, Tuple[float, ...]]]
                           ) -> List[Tuple[float, float]]:
    """A PEAK_CHAIN's member positions, in rho ordinal order.

    The members are the chain's own peaks; their anchors are owned by PeakLens.
    A member whose anchor has no live position is skipped (never defaulted to
    the origin, which would fabricate geometry).
    """
    if not anchor_positions:
        return []
    pairs: List[Tuple[int, Tuple[float, float]]] = []
    for role in det.rho:
        # [A4#13] length BEFORE indexing (an empty role raised IndexError), and
        # int() instead of isinstance(int) (numpy integers were dropped).
        if len(role) < 3 or role[0] != "member":
            continue
        try:
            ordinal = int(role[2])
        except (TypeError, ValueError):
            continue
        pos = anchor_positions.get(role[1])
        if pos is None or len(pos) < 2:
            continue
        pairs.append((ordinal, (float(pos[0]), float(pos[1]))))
    pairs.sort(key=lambda p: p[0])
    return [p for _, p in pairs]


def _coverage(a_pts: List[Tuple[float, float]],
              b_pts: List[Tuple[float, float]],
              tol: float, closed_b: bool = False) -> float:
    """Fraction of `a_pts` within `tol` of the `b` polyline."""
    if not a_pts:
        return 0.0
    hit = sum(1 for p in a_pts if _polyline_distance(p, b_pts, closed_b) <= tol)
    return hit / float(len(a_pts))


def canonical_anchor_map(
    contours: List[Tuple[List[Tuple[float, float]], bool]],
    chains: List[Tuple[Any, List[Tuple[float, float]]]],
    *,
    mutual_coverage: float = IDENTITY_MUTUAL_COVERAGE,
) -> Dict[int, Any]:
    """Map contour index -> canonical (chain) anchor for doubly-seen contours.

    Args:
        contours: [(member positions, closed flag)] in emission order.
        chains:   [(canonical anchor, member positions)] of the field spine.

    Returns a 1:1 assignment {contour_index: chain_anchor}.  Ambiguous pairs are
    resolved deterministically by (mutual coverage desc, contour index asc,
    chain index asc), and each chain is claimed by at most one contour, so the
    substitution cannot merge two physical contours onto one identity.
    """
    if not contours or not chains:
        return {}
    # [A4#7] Per-population tolerance: a contour point must be within half
    # the CHAIN's own step and vice versa, so neither population is scored at
    # whichever sampling happens to be coarser.
    step_c = _sampling_step([pts for pts, _ in contours])
    step_k = _sampling_step([pts for _, pts in chains])
    if step_c is None or step_k is None:
        return {}
    half_c, half_k = _canonical_tolerances(step_c, step_k)
    pad = max(half_c, half_k)

    def _bbox(pts):
        xs_ = [p[0] for p in pts]
        ys_ = [p[1] for p in pts]
        return (min(xs_), min(ys_), max(xs_), max(ys_))

    c_boxes = [_bbox(p) if p else None for p, _ in contours]
    k_boxes = [_bbox(p) if p else None for _, p in chains]
    pairs: List[Tuple[float, int, int]] = []
    for ci, (c_pts, c_closed) in enumerate(contours):
        if not c_pts or c_boxes[ci] is None:
            continue
        cb = c_boxes[ci]
        for ki, (anchor, k_pts) in enumerate(chains):
            if not k_pts or k_boxes[ki] is None:
                continue
            kb = k_boxes[ki]
            # bounding-box reject: two polylines further apart than the pad
            # cannot cover each other
            if (cb[2] + pad < kb[0] or kb[2] + pad < cb[0]
                    or cb[3] + pad < kb[1] or kb[3] + pad < cb[1]):
                continue
            c_cov = _coverage(c_pts, k_pts, half_k, closed_b=False)
            if c_cov < mutual_coverage:
                continue
            k_cov = _coverage(k_pts, c_pts, half_c, closed_b=c_closed)
            if k_cov < mutual_coverage:
                continue
            pairs.append((-min(c_cov, k_cov), ci, ki))
    pairs.sort()
    out: Dict[int, Any] = {}
    used_chains: Set[int] = set()
    for _score, ci, ki in pairs:
        if ci in out or ki in used_chains:
            continue
        out[ci] = chains[ki][0]
        used_chains.add(ki)
    return out


def _retarget_contour(det: Detection, canonical_anchor: Any) -> Detection:
    """The same Contour, with the canonical identity.

    Only the IDENTITY moves: `alpha` and the `entity` role become the chain's
    canonical anchor.  Every `member` role (the Orientation anchors) is kept
    verbatim, so the members -- and therefore the 26% only the orientation
    spine sees -- are untouched.
    """
    rho = tuple(
        (("entity", canonical_anchor, 0, "+") if role[0] == "entity" else role)
        for role in det.rho
    )
    # [A4#12] Detection is IMMUTABLE and not a dataclass: dataclasses.replace
    # raises TypeError and copy.copy raises AttributeError (core/types.py:580
    # refuses __setattr__), so the copy is explicit and lists every field.
    return Detection(
        k=det.k, source_layer=det.source_layer, scale=det.scale,
        sigma=det.sigma, alpha=canonical_anchor, z=det.z, t=det.t, rho=rho,
        substrate_hash=det.substrate_hash,
    )


#: The detection kinds that are ALL one physical oriented segment. The V1
#: emitter produces both families for the same anchor (the polarised one adds
#: the polarity relation slot); the binder's continuity edges pick one
#: representative per anchor, preferring ORIENTATION_POL (see the binder's
#: _run_orientation_continuity).  A lens that reads only one of the two
#: buckets mints a node
#: identity for the segment that no edge in the graph refers to -- measured:
#: 0 of 48 endpoint ids shared, diagnostics/_u21_id_mismatch.json.
_ORIENTATION_FAMILY_KINDS = ("Orientation", "OrientationPol")
_ORIENTATION_FAMILY_CLASSES = (
    "ORIENTATION", "ORIENTATION_POL", "ORIENTATION_GABOR",
    # [M60 / PART 2b] ORIENTATION_SEGMENT is the mode the boundary-polyline path
    # emits (lenses/base.py:2125-2148; arity 4: theta, arc_len, chain_id,
    # chain_pos).  It was omitted here, and on the DEV views EVERY Orientation
    # detection is a SEGMENT, so orientation_representatives() returned {} and
    # Contour/Junction emitted 0 nodes, starving CurveComplex -- which is why
    # CONTOUR_CONTINUITY, ORIENTATION_JUNCTION and CURVE_CONTAINMENT could
    # never be emitted by any view.  Omission, not a decision: no parameter,
    # comment or consumer excludes it.  Rule, pushed BEFORE this change:
    # Topology/M60_PART2B_RULE.md.
    "ORIENTATION_SEGMENT",
)


def orientation_representatives(
    current_detections: Dict[str, List[Detection]],
) -> Dict[Any, Detection]:
    """ONE representative detection per ANCHOR, across the orientation families.

    The same rule the binder applies when it lays the continuity edges (prefer
    ORIENTATION_POL, deterministic tie-break by the canonical detection sort),
    so the node ids this returns are the ids those edges connect.  One anchor
    is one physical segment, so this is also the one-node-one-identity rule,
    not a merge of distinct structure.
    """
    rep: Dict[Any, Detection] = {}
    dets = []
    for kind in _ORIENTATION_FAMILY_KINDS:
        dets.extend(current_detections.get(kind, []) or [])
    for det in sorted(dets, key=_detection_sort_key):
        if getattr(det.sigma, "class_", None) not in _ORIENTATION_FAMILY_CLASSES:
            continue
        if len(det.sigma.quantized) < 3:
            continue
        cur = rep.get(det.alpha)
        if cur is None or (
            det.sigma.class_ == "ORIENTATION_POL"
            and cur.sigma.class_ != "ORIENTATION_POL"
        ):
            rep[det.alpha] = det
    return rep


def edge_association_strength(edge: Any, t: int) -> float:
    """The association strength valid DURING step `t`.

    `Edge.weight` is the channel's homeostatic EMA and is written by
    `ConceptGraph.step_28_update_edges`, which the pipeline runs in Phase 5 --
    AFTER the higher-lens tier.  Reading `weight` from a lens therefore reads
    the PREVIOUS step's value, and 0.0 for an edge's first step, so a freshly
    laid edge can never clear a threshold: measured, all 56 continuity edges
    of a fresh step read `weight 0.0` while carrying `pending_signal` 0.17-0.70
    (diagnostics/_u21_id_mismatch.json).  The raw signal recorded by the binder
    at upsert time is the field that describes the edge while the tier runs.
    """
    if getattr(edge, "observed_at", -1) == int(t):
        return float(getattr(edge, "pending_signal", 0.0))
    return float(getattr(edge, "weight", 0.0))


def _local_continuity_edges(inst_det, anchor_positions, extraction_scale):
    """[FIX-5/FF-2] Geometric continuity between orientation representatives.

    The graph path authorises links only from stored
    ORIENTATION_CONTINUITY/CURVATURE edges, but build_graph() mints none
    (the binder that laid them is deleted), so ContourLens saw an empty
    G_c and emitted nothing.  This fallback links instance pairs that
    are (a) within the continuity link radius, (b) axially aligned in
    orientation (<= ALIGNMENT_TOL), and (c) axially aligned with their
    own bearing -- the same three conditions the stored edges encoded.
    Uniform-grid bucketed (cell = link radius); returns instance-index
    pairs (i, j), i < j.  No position or no theta reading -> no link.
    """
    from contours_ownership.chain_formation import ALIGNMENT_TOL
    link_radius = max(float(P.KAPPA_CONTOUR_CONTINUITY)
                       * float(extraction_scale), 1e-6)
    cell = link_radius
    pts = []
    for i, det in enumerate(inst_det):
        a = det.alpha
        if a not in anchor_positions:
            continue
        p = anchor_positions[a]
        if p is None or len(p) < 2:
            continue
        try:
            theta = float(orientation_theta_radians(det.sigma))
        except (AttributeError, TypeError, ValueError, KeyError):  # [C2/FF-21] slot-read helper
            continue
        if not (math.isfinite(theta) and math.isfinite(float(p[0]))
                and math.isfinite(float(p[1]))):
            continue
        pts.append((i, float(p[0]), float(p[1]), theta))
    grid: Dict[Tuple[int, int], List[Tuple[int, float, float, float]]] = {}
    for rec in pts:
        grid.setdefault((int(math.floor(rec[1] / cell)),
                         int(math.floor(rec[2] / cell))), []).append(rec)

    def _axial_diff(u: float, v: float) -> float:
        return abs((u - v + math.pi / 2.0) % math.pi - math.pi / 2.0)

    pairs: Set[Tuple[int, int]] = set()
    for i, x, y, th_i in pts:
        gx, gy = int(math.floor(x / cell)), int(math.floor(y / cell))
        for cx in (gx - 1, gx, gx + 1):
            for cy in (gy - 1, gy, gy + 1):
                for j, xj, yj, th_j in grid.get((cx, cy), ()):
                    if j <= i:
                        continue
                    dx, dy = xj - x, yj - y
                    d = math.hypot(dx, dy)
                    if d < 1e-9 or d > link_radius:
                        continue
                    if _axial_diff(th_i, th_j) > ALIGNMENT_TOL:
                        continue
                    bearing = math.atan2(dy, dx)
                    if (_axial_diff(bearing, th_i) > ALIGNMENT_TOL
                            or _axial_diff(bearing, th_j) > ALIGNMENT_TOL):
                        continue
                    pairs.add((i, j))
    return pairs


class ContourLens(HigherLens):
    """B.6 — V2 contour chains over Orientation segments.

    Builds a neighbour graph over Orientation pattern nodes from
    ORIENTATION_CONTINUITY and CURVATURE edges, prunes edges running
    against the figure-ground direction implied by BorderOwnership, then
    takes connected components of degree <= 2 as contour chains.
    """

    #: how many contours adopted a field-spine anchor in THIS step (U20 lead 2)
    #: [A4#11] reset at the top of step(); it kept the previous step's value
    #: whenever `pending` was empty, and the read counters had no defaults.
    _canonical_mapped = 0
    _candidates_evaluated = 0
    _skipped_no_position = 0

    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        update_homeostasis: bool = True,
        object_envelope: Optional[
            Tuple[float, float, float, float]
        ] = None,
        scale_level: int = 0,
    ) -> List[Detection]:
        self._canonical_mapped = 0
        if extraction_scale <= 0.0:
            self._skipped_no_position += 1
            return []

        # Node ids of the Orientation segments, which are the contour's
        # members. Arity must be 3 (theta, elongation, anchor trunk).
        #
        # [U21 LEAD 1] ONE NODE PER PHYSICAL SEGMENT.  The V1 emitter produces
        # two detection families for the same anchor (ORIENTATION and
        # ORIENTATION_POL), and the binder's continuity edges pick one
        # representative per anchor, preferring the polarised family. Reading
        # only the "Orientation" bucket minted a node id per segment that NO
        # stored edge referenced: 445 detections resolved to 289 ORIENTATION
        # nodes, every continuity edge joined ORIENTATION_POL nodes, and the
        # intersection was empty (diagnostics/_u21_id_mismatch.json). The
        # member set is therefore built from the anchor representatives, which
        # is also what makes it one identity per segment rather than two.
        # [U25 LEAD 4 / V2] ONE INSTANCE PER PHYSICAL SEGMENT, carrying the
        # pattern id that AUTHORISES adjacency.  G_c is keyed by INSTANCE
        # index, so two same-signature segments at distant positions can no
        # longer collapse into one pattern node (the teleportation bug); the
        # pattern id only AUTHORISES a link and the spatial distance within
        # the link radius FORMS it.
        rep_dets: List[Detection] = []
        # [A4#11] same default as JunctionLens: one parameter, one reading.
        if getattr(P, "ORIENTATION_SPINE_WIRED", True):
            rep_dets = sorted(
                orientation_representatives(current_detections).values(),
                key=_detection_sort_key,
            )
        else:
            rep_dets = sorted(
                (
                    det
                    for det in (current_detections.get("Orientation") or [])
                    if len(det.sigma.quantized) >= 3
                ),
                key=_detection_sort_key,
            )
        inst_nid: Dict[int, int] = {}
        nid_to_inst: Dict[int, List[int]] = defaultdict(list)
        for i, det in enumerate(rep_dets):
            nid = concept_graph.get_or_create_pattern_node(
                det.k,
                salted_sig_hash(det.k, _node_signature_hash(det.sigma),
                                getattr(det, 'alpha', None)), signature=det.sigma
            )
            inst_nid[i] = nid
            nid_to_inst[nid].append(i)
        inst_det: List[Detection] = rep_dets

        bo_by_anchor: Dict[Any, Detection] = {}
        for det in sorted(
            current_detections.get("BorderOwnership", []),
            key=_detection_sort_key,
        ):
            bo_by_anchor.setdefault(det.alpha, det)
        _bo_list = sorted(current_detections.get("BorderOwnership", []),
                         key=_detection_sort_key)

        # 1. Build G_c by explicit incident-edge iteration. Per-node
        # get_outgoing/get_incoming avoids inventing a graph-wide iterator;
        # sets make the two passes idempotent.
        G_c: Dict[int, Set[int]] = defaultdict(set)
        authorised: Set[Tuple[int, int]] = set()
        for nid in sorted({inst_nid[i] for i in inst_nid}):
            for edge in concept_graph.get_outgoing_edges(nid):
                if edge.edge_type not in (
                    EdgeType.ORIENTATION_CONTINUITY, EdgeType.CURVATURE
                ):
                    continue
                if edge_association_strength(edge, t) < P.THETA_CONTOUR_EDGE:
                    continue
                if edge.child in nid_to_inst:
                    authorised.add((nid, edge.child))
            for edge in concept_graph.get_incoming_edges(nid):
                if edge.edge_type not in (
                    EdgeType.ORIENTATION_CONTINUITY, EdgeType.CURVATURE
                ):
                    continue
                if edge_association_strength(edge, t) < P.THETA_CONTOUR_EDGE:
                    continue
                if edge.parent in nid_to_inst:
                    authorised.add((edge.parent, nid))
        link_radius = max(float(P.KAPPA_CONTOUR_CONTINUITY) * extraction_scale,
                          1e-6)
        for pa, pb in sorted(authorised):
            for i in nid_to_inst.get(pa, ()):
                for j in nid_to_inst.get(pb, ()):
                    if i == j:
                        continue
                    ai = inst_det[i].alpha
                    aj = inst_det[j].alpha
                    if ai not in anchor_positions or aj not in anchor_positions:
                        continue
                    if _pos_dist(anchor_positions[ai], anchor_positions[aj]) <= link_radius:
                        G_c[i].add(j)
                        G_c[j].add(i)
        # [FIX-5/FF-2] no stored continuity edges at all (build_graph
        # mints none): fall back to local geometric continuity so the
        # contour tier is not starved by the deleted binder.
        if not authorised:
            for _li, _lj in _local_continuity_edges(
                    inst_det, anchor_positions, extraction_scale):
                G_c[_li].add(_lj)
                G_c[_lj].add(_li)
        # [U25 V2] same-signature instances at the same position are duplicate
        # observations of one segment: link them so they form a chain instead
        # of being silently dropped (no teleport across distance).
        for nid, insts in nid_to_inst.items():
            for a in range(len(insts)):
                for b in range(a + 1, len(insts)):
                    i, j = insts[a], insts[b]
                    ai = inst_det[i].alpha
                    aj = inst_det[j].alpha
                    if ai not in anchor_positions or aj not in anchor_positions:
                        continue
                    if _pos_dist(anchor_positions[ai], anchor_positions[aj]) <= link_radius:
                        G_c[i].add(j)
                        G_c[j].add(i)

        # 2. Figure-ground gating. With no BorderOwnership reading for the
        # source anchor there is no evidence either way, so the edge stays.
        # [Audit] BOTH endpoints are tested: the u<v loop previously
        # consulted only u's ownership, so an edge contradicted from
        # v's side (its own fragment's figure lying away from u)
        # survived purely by index order.  The edge is dropped when
        # EITHER endpoint's ownership places the other instance on
        # the wrong side of its contour -- a continuity link joining
        # across an owned boundary is suspect from either side.
        edges_to_remove: Set[Tuple[int, int]] = set()
        _chains_for_tangent = list(
            current_detections.get("PEAK_CHAIN", []) or [])

        def _endpoint_contradicts(src_i: int, other_i: int) -> bool:
            a_src = inst_det[src_i].alpha
            a_other = inst_det[other_i].alpha
            if a_src not in anchor_positions \
                    or a_other not in anchor_positions:
                return False
            pos_src = anchor_positions[a_src]
            pos_other = anchor_positions[a_other]
            if _lens_anchor_res():
                # [M36/AUDIT-C2] `a_src` is an ORIENTATION anchor (a
                # region id); `bo_by_anchor` is keyed by CONTOUR_PEAK
                # anchors (1e9 + i), so the direct lookup below is
                # always None.  Resolve through the peak band by
                # position instead.
                bo_det = _anchors.bo_for_region(
                    a_src, _bo_list, anchor_positions, name="contour.bo")
            else:
                bo_det = bo_by_anchor.get(a_src)
            if bo_det is None or len(bo_det.sigma.quantized) < 1:
                return False
            if bo_det.sigma.relation != "FIGURE_SIDE_FIELD":
                return False
            # [F4] The signed ownership is a SIGNED SCALAR in [-1,1]
            # (read with the single reader,
            # perception.ownership.ownership_signed), NOT an angle:
            # comparing it with the edge's bearing over 2*pi was the
            # category error ownership.py documents.  The well-typed
            # comparison is the SIDE of the neighbour relative to the
            # SOURCE CONTOUR's travel direction, against the side the
            # ownership says the figure is on.
            signed = ownership_signed(bo_det)
            if abs(signed) < 0.5:
                return False
            # [Audit] the tangent is resolved from the BO detection
            # itself: on the fragment path its alpha IS the chain
            # member peak, which is what _contour_tangent matches
            # against the chains' member roles.  (Passing the
            # orientation instance here compared a region anchor
            # against peak anchors and always returned None.)
            tang = _contour_tangent(bo_det, anchor_positions,
                                    _chains_for_tangent)
            if tang is None:
                return False
            # [Audit-2] measure the displacement from the point where
            # tang and signed were evaluated -- the BO anchor's own
            # position -- falling back to the instance position only
            # when the BO anchor has no valid 2D position.  (The
            # region anchor and its nearest peak can sit on opposite
            # sides of the neighbour's line, flipping the verdict.)
            _bo_pos = (anchor_positions or {}).get(
                getattr(bo_det, "alpha", None))
            if _bo_pos is not None and len(_bo_pos) >= 2:
                _bx, _by = float(_bo_pos[0]), float(_bo_pos[1])
            else:
                _bx, _by = float(pos_src[0]), float(pos_src[1])
            # signed > 0: the figure is on the LEFT of the fragment's
            # travel direction.  Contradiction = neighbour on the
            # OTHER side.
            return _ownership_contradicts(
                signed, tang,
                float(pos_other[0]) - _bx,
                float(pos_other[1]) - _by)

        for u in sorted(G_c.keys()):
            for v in sorted(G_c[u]):
                if u >= v:
                    continue
                if _endpoint_contradicts(u, v) \
                        or _endpoint_contradicts(v, u):
                    edges_to_remove.add((u, v))
        for (u, v) in edges_to_remove:
            G_c[u].discard(v)
            G_c[v].discard(u)

        # 3. Connected components.
        visited: Set[int] = set()
        components: List[Set[int]] = []
        for start in sorted(G_c.keys()):
            if start in visited:
                continue
            comp: Set[int] = set()
            stack = [start]
            visited.add(start)
            while stack:
                x = stack.pop()
                comp.add(x)
                for y in sorted(G_c.get(x, ())):
                    if y not in visited:
                        visited.add(y)
                        stack.append(y)
            components.append(comp)

        emitted: List[Detection] = []
        # [U20 LEAD 2] Contours are held until every component has been walked:
        # the canonical-anchor mapping is a property of the whole step (one
        # contour per chain), so emission happens after the mapping exists.
        pending: List[Tuple[Detection, Optional[List[Tuple[float, float]]],
                             bool]] = []

        def _emit_chain(chain: List[int], closed: bool) -> None:
            """Emit one Contour detection for `chain` ([B5] curvature sequence)."""
            if len(chain) < 2:
                return
            self._candidates_evaluated += 1
            n_theta = P.ORIENTATION_N_THETA
            # [O2] The chain members' THETA, by name (the member
            # may be an ORIENTATION, an ORIENTATION_POL or an
            # ORIENTATION_SEGMENT).
            # [U21] RADIANS from the shared family reader, then to this
            # lens's bin: a GABOR member's theta is a bank index over a
            # 12-channel bank, so reading it as a 24-bin geometry slot would
            # halve it (base.py records that exact back-read bug).
            # [A4#5] floor, not round: a bin centre lands on exactly i + 0.5
            # after the scale, and Python's round() goes to EVEN, so the bins
            # alternated by +-1 (2.5 -> 2, 3.5 -> 4). floor(+eps) is the same
            # bin for every centre.
            bins = [
                int(math.floor(orientation_theta_radians(
                    inst_det[m].sigma)
                    * n_theta / math.pi + 1e-9)) % n_theta
                for m in chain
            ]
            member_anchors = [inst_det[m].alpha for m in chain]

            # Real geometry when every member anchor is live; otherwise
            # uniform spacing and no geometric turn resolution.
            pts = None
            if all(a in anchor_positions for a in member_anchors):
                pts = [
                    (float(anchor_positions[a][0]), float(anchor_positions[a][1]))
                    for a in member_anchors
                ]
                # [A7/FF-22a] non-finite geometry abstains to the
                # uniform-spacing fallback instead of NaN turns.
                if not all(math.isfinite(_x) and math.isfinite(_y)
                           for _x, _y in pts):
                    pts = None

            # [GRADED POPULATION] The CONTINUOUS contour measurements, in
            # the order the CONTOUR graded layout declares
            # (core.registries.POPULATION_SLOTS["CONTOUR"]): the arc length
            # (in members), the mean AXIAL orientation, the circular
            # variance, the closure flag, the log-compressed total turn,
            # the corner count, the net signed turn (chirality) and the 20
            # signed, log-compressed curvatures of the canonical sequence.
            # The bins stay the lookup key; the activity vector keeps the
            # sub-bin position each bin rounds off.
            #
            # [P1-7] THE CLOSURE IS TOPOLOGICAL. Open and closed are two
            # states of a property, not two points on a scale: there is no
            # quantity between them, so the slot is a FLAG and the
            # population carries it as a 0/1 activity on the unit table's
            # two-level "closure" axis -- never as a fake gradient that
            # would read "nearly closed".
            _cm = _contour_measurements(bins, closed, pts)
            quantized = _contour_slots_from_measurements(_cm)
            _contour_pop = population_from_values(
                "CONTOUR",
                population_values_in_span(
                    "CONTOUR",
                    (
                        # the arc length in MEMBERS (the unit table's span is
                        # [0, 32] members over 8 levels, the same quarter
                        # count the bin names)
                        float(_cm["n"]),
                        float(_cm["mean_theta"]),
                        float(_cm["circ_var"]),
                        1.0 if _cm["closed"] else 0.0,
                        float(_cm["total_turn"]),
                        float(_cm["corners"]),
                        float(_cm["chirality"]),
                    ) + tuple(
                        # [M60-C / C4] THE POPULATION ABSTAINS TOO, and by the
                        # channel it already has: `population_values_in_span`
                        # documents None as "NO MEASUREMENT for this slot" and
                        # the population then holds uniform activity. The slot
                        # the sequencer declared ABSENT must not assert a
                        # continuous zero here, or the coarse channel would say
                        # "unmeasured" while the graded channel said "flat".
                        None if is_absent(sq) else float(c)
                        for sq, c in zip(_cm["seq"], _cm["curv"])
                    ),
                ),
            )

            # alpha must be a live observation anchor: the FIRST MEMBER's
            # anchor by lowest node id (direction-invariant).
            first_member_node_id = min(chain)
            first_member_anchor = inst_det[first_member_node_id].alpha

            _det = Detection(
                k="Contour", source_layer=1, scale=0,
                sigma=TypedSignature(
                    kind="CANONICAL", class_="CONTOUR",
                    relation="ARC_FRAGMENT",
                    quantized=quantized,
                    population=_contour_pop,
                ),
                alpha=first_member_anchor,
                z=min(1.0, len(chain) / 8.0), t=t,
                rho=(("entity", first_member_anchor, 0, "+"),)
                    + tuple(("member", member_anchors[i], i, "+") for i in range(len(chain)))
                    + tuple(("member_node", (inst_nid[chain[i]],), i, "+") for i in range(len(chain))),
            )
            # [M60-C / C3] THE ORDER-ALONG-CHAIN RELATION.
            #
            # A chain has ONE successor for the chain as a whole: the second
            # member, after the orientation anchor (which is the FIRST member by
            # lowest node id). It is O(1) per chain, not O(n^2), and it is the
            # "this landmark precedes that one" fact the binder cannot otherwise
            # recover -- the pair relations are all proximity.
            #
            # ABSTAIN, never fabricate: if the successor's position is unknown we
            # store None and the binder emits no successor edge. A broken or
            # occluded chain simply has no successor, which is the truth about it.
            #
            # Units follow EDGE_BOUNDARY_SUCCESSOR's own schema: arc_gap in
            # WAVELENGTHS (0..1.1) and turn in radians (0..pi/2).
            _succ = None
            if len(chain) >= 2 and not closed:
                _p0 = anchor_positions.get(member_anchors[0])
                _p1 = anchor_positions.get(member_anchors[1])
                if _p0 is not None and _p1 is not None:
                    _wl = max(float(link_radius), 1e-6)
                    _gap = math.hypot(_p1[0] - _p0[0], _p1[1] - _p0[1]) / _wl
                    # The turn between the anchor member and its successor, in
                    # radians, taken AXIAL (mod pi: these are ORIENTATION axes,
                    # so a half-cycle jump is the SAME axis and has no turn --
                    # the same rule _contour_turns applies).
                    _turn = None
                    if len(bins) >= 2:
                        _half = n_theta // 2
                        _d = (bins[1] - bins[0]) % n_theta
                        if _d > _half:
                            _d -= n_theta
                        _turn = float(abs(_d) * (math.pi / n_theta))
                    _succ = (1, float(_gap), _turn, bool(closed))
            object.__setattr__(_det, "_chain_successor", _succ)
            pending.append((_det, pts, closed))

        for comp in components:
            branch_nodes = sorted(n for n in comp if len(G_c.get(n, ())) > 2)

            if branch_nodes:
                # [Fix 2] Split at branch points into arms.
                #
                # Pre-fix rule deleted the ENTIRE component when any node
                # branched. Corpus measurement (config C, ETH-80): 648
                # components / 10,809 nodes discarded this way — a third
                # of all contour structure, and the sole cause of the
                # single true zero-CC image (car14-map: closed silhouette
                # ring, 97 nodes, lattice-staircase degree-3 artefacts).
                #
                # Arm = maximal simple path between two branch nodes or
                # between a branch node and a dead end. Every edge belongs
                # to exactly one arm; `used` tracks edge membership with
                # undirected key `(min, max)`.
                #
                # Closure detection (self-audit A.1 fix): if the walk
                # returns to its OWN starting branch node (`curr == bn`),
                # it has traced a cycle — strip the duplicate terminal
                # node and emit `closed=True`. If it terminates at a
                # DIFFERENT branch node (or a dead end), emit
                # `closed=False`. The pre-audit draft hardcoded
                # `closed=False` for all branch arms, silently losing
                # closure information on lollipop components.
                branch_set = set(branch_nodes)
                used: Set[Tuple[int, int]] = set()
                for bn in branch_nodes:
                    for nb in sorted(G_c.get(bn, ())):
                        e_key = (min(bn, nb), max(bn, nb))
                        if e_key in used:
                            continue
                        used.add(e_key)
                        arm = [bn, nb]
                        prev, curr = bn, nb
                        while curr not in branch_set:
                            nxts = [
                                x for x in G_c.get(curr, ()) if x != prev
                            ]
                            if not nxts:
                                break
                            nxt = min(nxts)
                            e2 = (min(curr, nxt), max(curr, nxt))
                            if e2 in used:
                                break
                            used.add(e2)
                            arm.append(nxt)
                            prev, curr = curr, nxt
                        # Closure: only when the walk returned to its OWN
                        # starting branch node. A walk ending at a
                        # different branch node is an inter-branch arm
                        # and is correctly open. A walk ending on a dead
                        # end or a used edge is also correctly open.
                        is_closed_arm = (curr == bn)
                        if is_closed_arm:
                            # Strip the duplicate terminal node so rho
                            # carries each node exactly once. The stripped
                            # arm has >= 3 nodes: a cycle through a
                            # degree->=3 node traverses >= 2 intermediate
                            # nodes, so `_emit_chain`'s `len < 2` guard
                            # is not reached from this path.
                            arm = arm[:-1]
                        _emit_chain(arm, closed=is_closed_arm)
                continue

            # ---- Unbranched component: pre-fix behaviour preserved ----
            if len(comp) < 2:
                continue

            degree_one = [n for n in comp if len(G_c.get(n, ())) == 1]
            if len(degree_one) == 2:
                # Open chain: walk from the lowest-id endpoint.
                start = min(degree_one)
                chain = [start]
                prev = None
                current = start
                for _ in range(len(comp) + 1):
                    neighbors = [
                        n for n in G_c.get(current, ()) if n != prev
                    ]
                    if not neighbors:
                        break
                    nxt = min(neighbors)
                    if nxt == start:
                        break
                    chain.append(nxt)
                    prev, current = current, nxt
                closed = False
            elif len(degree_one) == 0 and all(
                len(G_c.get(n, ())) == 2 for n in comp
            ):
                # Cycle: enter it at its lowest-id node, deterministically.
                component_sorted = sorted(comp)
                start = component_sorted[0]
                neighbors = sorted(G_c[start])
                current = neighbors[0]
                chain = [start, current]
                prev = start
                for _ in range(len(comp) + 1):
                    neighbors = [
                        n for n in G_c.get(current, ()) if n != prev
                    ]
                    if not neighbors:
                        break
                    nxt = min(neighbors)
                    if nxt == start:
                        break
                    chain.append(nxt)
                    prev, current = current, nxt
                closed = True
            else:
                # Structurally impossible under connectedness; retained
                # so a corrupted G_c cannot be silently mislabelled.
                continue

            _emit_chain(chain, closed=closed)

        # [U20 LEAD 2] One physical contour, one identity.  Where this contour
        # and a field-spine PEAK_CHAIN are the same contour, the Contour adopts
        # the chain's canonical anchor; where no chain samples it, the contour
        # keeps its orientation anchor (the 26% is preserved verbatim).
        if pending:
            mapping: Dict[int, Any] = {}
            if bool(getattr(P, "SPINE_IDENTITY_UNIFIED", True)):
                chains_geo = []
                for det in sorted(current_detections.get("PEAK_CHAIN", []),
                                  key=_detection_sort_key):
                    pts_k = chain_member_positions(det, anchor_positions)
                    if len(pts_k) >= 2:
                        chains_geo.append((det.alpha, pts_k))
                mapping = canonical_anchor_map(
                    [(pts_c if pts_c is not None else [], closed_c)
                     for _det, pts_c, closed_c in pending],
                    chains_geo,
                )
            self._canonical_mapped = len(mapping)
            for i, (det, _pts, _closed) in enumerate(pending):
                anchor = mapping.get(i)
                emitted.append(det if anchor is None
                               else _retarget_contour(det, anchor))
        self._emitted_total += len(emitted)
        return emitted

def _texture_confidence(material: Any, lum_dist: Any) -> float:
    """[U25 V5] z for a TextureBoundary: material discontinuity attenuated
    by the luminance distance.  Pure texture (d_contrast/d_ori high, lum_dist
    ~0) survives; a luminance-explained boundary (lum_dist >= 0.5) scores 0."""
    _material = min(1.0, max(0.0, float(material)))
    return _material * (1.0 - min(1.0, float(lum_dist) / 0.5))


#: [A4#8] One 8-bit level. The floor keeps math.log finite near black: with
#: the old +1e-9 the ratio of a 0.5 flank to a black one reached log(5e8) = 20
#: and the value dominated every other cue.
_LUM_FLOOR = 1.0 / 255.0


def _dlogsf(brighter: Any, darker: Any) -> float:
    """[U25 V6] Log-ratio of the BRIGHTER to the DARKER flank.

    [A4#8] This is >= 0 by construction -- it is direction-independent BY
    DESIGN, so it cannot also be signed. The caller therefore has to pick the
    flanks by luminance (see `_step_field`), not by `lum_diff`'s sign.
    """
    # [B8/FF-22b] log2 (OCTAVES), not natural log: the dlogsf slot
    # family is octave-denominated (texture path's _compute_subbin is
    # log2; _TB_DLOGSF_FLOOR is "a quarter of an octave"), so ln fed
    # the colour slot values 0.693x the registered unit.
    return math.log2(max(float(brighter), _LUM_FLOOR)
                     / max(float(darker), _LUM_FLOOR))


def _canonical_tolerances(step_c: Any, step_k: Any) -> Tuple[float, float]:
    """[U25 V8] Per-population canonical-anchor tolerance: half each step."""
    return (0.5 * float(step_c), 0.5 * float(step_k))


def _arm_bearing_clusters(pairs: Any, tol: float) -> List[Any]:
    """[U25 V9] Angular NMS on the arm candidate list: keep the nearest
    neighbour per bearing cluster (separation <= tol).  Eliminates the
    zero wrap-around gap case (wrap-around is merged)."""
    if not pairs:
        return []
    ordered = sorted(pairs, key=lambda p: p[0])
    clusters: List[List[Any]] = []
    for p in ordered:
        # [D2] seed-anchored, NOT single-linkage chaining: membership is
        # measured from the cluster's FIRST bearing, so a cluster's
        # width is bounded by tol.  The old last-member comparison
        # chained (0deg, 4deg, 8deg at tol=5deg -> one arm), letting a
        # drift of near-duplicate bearings collapse a genuine 3-arm T
        # into a 2-arm corner.
        if clusters and (p[0] - clusters[-1][0][0]) <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    # wrap-around merge
    if len(clusters) > 1:
        last = clusters[-1]
        first = clusters[0]
        if (2.0 * math.pi - last[-1][0] + first[0][0]) <= tol:
            merged = last + first
            clusters = [merged] + clusters[1:-1]
    # [A4#6] the key is the DISTANCE (p[3]); p[2] is the instance index.
    return [min(cl, key=lambda p: p[3]) for cl in clusters]


def _hub_order(G: Any, comp: Any) -> List[int]:
    """[A4#2] Junction-hub CANDIDATES of one component, highest degree first.

    A component may contain several junctions; the caller used to take
    ``max(comp, key=degree)`` and collapse all but one.  Spatial suppression
    happens in the lens, AFTER pass-throughs are ruled out (a pass-through must
    not reserve the position of a real junction).
    """
    return sorted(
        (n for n in comp if len(G.get(n, ())) >= 2),
        key=lambda n: (-len(G[n]), n),
    )


def _is_pass_through(topo: int, n_ang: int) -> bool:
    """[U25 V3] A two-arm straight continuation is a pass-through, not a
    junction (topo 0, n_ang 2)."""
    return int(topo) == 0 and int(n_ang) == 2


def junction_family(topo: int, n_arms: int) -> str:
    """[U20 LEAD 3] The FAMILY of one JunctionLens candidate.

    The topo classes are JunctionLens' own hand-written classifier (see the
    `topo` assignment below); this function only NAMES the family, so the
    decision is one lookup instead of a second classifier.

    Families (each a node kind with its own presence condition):

    ======  ==========================================================
    Corner  exactly two boundary arms meet at a non-collinear angle
            (the boundary turns; nothing continues through)
    T       exactly three arms meet and one PAIR is collinear: one
            boundary continues through, a third terminates against it.
            Topo 7 is the grazing tier of the same family (the stem
            hugs the through bar; emitted at reduced presence).
    Y       exactly three arms meet, no pair collinear, every gap
            <= pi: three boundary segments meet at a common point
    ======  ==========================================================

    Residual "Junction" (kept, aliased) covers the geometries the three
    families do not describe: the two-arm continuation (topo 0, a straight
    boundary with no junction at all), the four-arm crossing (topo 4), the
    five-plus star (topo 5) and the reflex three-arm figure (topo 6, all
    three arms inside one half-plane -- a crow's foot, not a Y).
    """
    t = int(topo)
    if n_arms == 2 and t == 1:
        return "Corner"
    if n_arms == 3 and t == 2:
        return "T"
    if n_arms == 3 and t == 7:
        return "T"  # [D1/CO-R1] grazing-tangency tier (half presence)
    if n_arms == 3 and t == 3:
        return "Y"
    return JUNCTION_RESIDUAL_KIND


def _junction_percentile(values: List[float], q: float) -> float:
    """Deterministic q-th percentile (linear interp); transplanted from the
    deleted binder's soft channel gate so JunctionLens keeps gating its
    pattern edges identically without the binder."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def _junction_soft_gate_weight(norm_sig: float, threshold: float,
                               band: float, noise_floor: float) -> float:
    """Graded weight in [0,1] rising smoothly across a band around
    `threshold` (deleted binder's `_soft_gate_weight`, transplanted)."""
    if norm_sig <= 0.0:
        return 0.0
    if norm_sig <= threshold - band:
        w = 0.0
    elif norm_sig >= threshold + band:
        w = 1.0
    else:
        w = (norm_sig - (threshold - band)) / (2.0 * band) if band > 0.0 else 1.0
    return clamp(w, 0.0, 1.0)


def _junction_candidate_key_bytes(key) -> bytes:
    return serialize_tuple([serialize_value(v) for v in key])


class JunctionLens(HigherLens):
    """B.7 + B21 — V2 junctions over Orientation segments.

    Builds an instance-level spatial graph of Orientation detections,
    gated by pattern-level ORIENTATION_BEND/JUNCTION edges. Computes
    a rotation-invariant shape descriptor (topology + canonical gaps)
    anchored by the absolute reference angle of the canonical arm,
    with arm support, arm sharpness, and pairwise angle distribution (arity 19).
    """

    def __init__(self) -> None:
        super().__init__()
        # [Build G] Local ORIENTATION_BEND / ORIENTATION_JUNCTION channel
        # state (the deleted binder's homeostatic gate, transplanted so
        # this lens keeps its pattern-edge gate without the binder).
        self._pattern_channels: Dict[str, Dict[str, Any]] = {}
        self._pattern_steps_done: int = 0
        self._pattern_key_cache: Dict[int, Tuple[Any, ...]] = {}

    def _spine_classes(self) -> Tuple[str, ...]:
        # [D1] ORIENTATION_SEGMENT restored: the spine family is every
        # class the Orientation lens emits (the same tuple
        # _ORIENTATION_FAMILY_CLASSES names above).  SEGMENT was
        # omitted here, so on boundary-polyline views (where every
        # Orientation detection is a SEGMENT) the angle-relation
        # candidate generation saw an EMPTY spine and emitted no
        # bend/junction pattern edges -- JunctionLens then found no
        # authorised pairs and produced nothing, starving CurveComplex.
        # The family tuple above already carries SEGMENT (M60/PART 2b);
        # this list now derives from it instead of restating a subset.
        if getattr(P, "ORIENTATION_SPINE_WIRED", True):
            extra = tuple(cls for _lens, cls in
                          (getattr(P, "ORIENTATION_SPINE_EXTRA", ()) or ()))
            return tuple(_ORIENTATION_FAMILY_CLASSES) + extra
        return ("ORIENTATION", "ORIENTATION_POL")

    def _canonical_pair_key(self, cg: Any, u: int, v: int) -> Tuple[Any, ...]:
        table = getattr(cg, "_pattern_node_id_by_key", None) or {}

        def node_key(nid: int):
            got = self._pattern_key_cache.get(int(nid))
            if got is not None:
                return got
            key = (str(nid),)
            for k, n in table.items():
                if int(n) == int(nid):
                    key = (str(k[0]), bytes(k[1]))
                    break
            self._pattern_key_cache[int(nid)] = key
            return key

        a, b = node_key(u), node_key(v)
        return (a, b) if a <= b else (b, a)

    def _pattern_channel_gate(self, name: str, candidates, cg: Any, t: int,
                              first_step: bool) -> List[Tuple[int, int]]:
        """One bend/junction channel's gate: cap, soft/hard threshold with
        hysteresis, M_prev bookkeeping and the homeostatic update --
        the deleted binder's `_channel_process` restricted to presence
        (this lens only ever read WHICH pairs were emitted)."""
        cap = 9712
        if len(candidates) > cap:
            from heapq import nlargest
            candidates = nlargest(
                cap, candidates,
                key=lambda c: (c[2], bytes(
                    255 - b for b in _junction_candidate_key_bytes(
                        self._canonical_pair_key(cg, c[0], c[1])))))
        st = self._pattern_channels.get(name)
        if st is None:
            st = {"theta": float(P.THETA_CHANNEL_BASE_INIT), "r_bar": 0.0,
                  "C": 0.0, "F": 0.0, "M_prev": {}, "last_seen": {}}
            self._pattern_channels[name] = st
        max_sig = max((c[2] for c in candidates), default=0.0)
        passing: List[Tuple[int, int]] = []
        if max_sig > 0.0:
            theta_eff = clamp(
                st["theta"] - P.ETA_CTX_CHANNEL * st["C"]
                + P.ETA_FAT_CHANNEL * st["F"],
                P.THETA_ACT_FLOOR, P.THETA_ACT_MAX)
            soft = bool(getattr(P, "FE_SOFT_CHANNEL_GATE", False))
            band = float(getattr(P, "FE_SOFT_GATE_BAND", 0.10))
            noise_floor = float(getattr(P, "FE_SOFT_GATE_NOISE_FLOOR", 0.05))
            norm_denom = max_sig
            if soft:
                norm_denom = _junction_percentile(
                    [c[2] for c in candidates],
                    float(getattr(P, "FE_SOFT_GATE_PERCENTILE", 0.95)))
                if norm_denom <= 0.0:
                    norm_denom = max_sig
            centre_shift = float(getattr(P, "FE_SOFT_GATE_CENTRE_SHIFT", 0.0))
            M_prev: Dict[bytes, float] = st["M_prev"]
            passing_weights: Dict[bytes, float] = {}
            for a_id, b_id, signal, key in candidates:
                key_b = _junction_candidate_key_bytes(key)
                norm_sig = signal / norm_denom if norm_denom > 0.0 else 0.0
                if first_step:
                    threshold = theta_eff
                else:
                    prev = M_prev.get(key_b, 0.0)
                    threshold = theta_eff + P.DELTA_CHANNEL_HYST * (1 - 2 * prev)
                if soft:
                    w = _junction_soft_gate_weight(
                        norm_sig, threshold + centre_shift, band, noise_floor)
                    if w >= noise_floor:
                        passing.append((a_id, b_id))
                        passing_weights[key_b] = w
                else:
                    if norm_sig >= threshold:
                        passing.append((a_id, b_id))
                        passing_weights[key_b] = 1.0
            new_M_prev = dict(M_prev)
            for _a, _b, _s, key in candidates:
                key_b = _junction_candidate_key_bytes(key)
                new_M_prev[key_b] = passing_weights.get(key_b, 0.0)
                st["last_seen"][key_b] = t
            if len(new_M_prev) > 50_000:
                to_drop = len(new_M_prev) - 25_000
                ordered = sorted(new_M_prev.keys(),
                                 key=lambda k: (st["last_seen"].get(k, -1), k))
                for k in ordered[:to_drop]:
                    new_M_prev.pop(k, None)
                    st["last_seen"].pop(k, None)
            st["M_prev"] = new_M_prev
        emitted = len(passing)
        n_active = len(candidates)
        r = emitted / (n_active + P.EPSILON) if n_active > 0 else 0.0
        st["r_bar"] = (1.0 - P.KAPPA_R_CHANNEL) * st["r_bar"] + P.KAPPA_R_CHANNEL * r
        st["theta"] = clamp(
            st["theta"] + P.KAPPA_CHANNEL_THETA * (st["r_bar"] - P.RHO_CHANNEL_TARGET),
            P.THETA_CHANNEL_MIN, P.THETA_CHANNEL_MAX)
        had = 1.0 if emitted > 0 else 0.0
        st["C"] = (1.0 - P.KAPPA_C_CHANNEL) * st["C"] + P.KAPPA_C_CHANNEL * had
        st["F"] = P.BETA_F_CHANNEL * st["F"] + (1.0 - P.BETA_F_CHANNEL) * had
        return passing

    def _local_pattern_edges(self, concept_graph: Any, orient_dets, det_to_nid,
                             anchor_positions, extraction_scale, t) -> Set[Tuple[int, int]]:
        """Bend/junction pattern pairs computed locally (Build G).

        Replicates the deleted binder's `_run_orientation_angle_relation`
        candidate generation + channel gate, restricted to the pairs this
        lens can use.  Returns empty when the binder's own early returns
        would have fired (no positions / <2 anchors / no scale)."""
        if not anchor_positions or len(anchor_positions) < 2:
            return set()
        if extraction_scale <= 0.0:
            return set()
        spine_classes = self._spine_classes()
        rep: Dict[Any, Any] = {}
        rep_idx: Dict[Any, int] = {}
        for i, d in enumerate(orient_dets):
            if d.sigma.class_ not in spine_classes:
                continue
            if d.alpha not in anchor_positions:
                continue
            if d.alpha not in rep:
                rep[d.alpha] = d
                rep_idx[d.alpha] = i
        anchors = sorted(rep.keys(), key=serialize_value)
        if len(anchors) < 2:
            return set()
        if len(anchors) > 4096:
            anchors = anchors[:4096]
        tau_gap = P.ORIENTATION_ANGLE_RELATION_KAPPA * extraction_scale
        sigma_theta = P.ORIENTATION_ANGLE_RELATION_SIGMA_THETA
        bend: List[Tuple[int, int, float, Tuple[Any, ...]]] = []
        junc: List[Tuple[int, int, float, Tuple[Any, ...]]] = []
        # [Build G speed] The binder scanned ALL anchor pairs and rejected
        # dist > 3*tau_gap; a grid of cell 3*tau_gap examines exactly the
        # pairs that can pass that gate, so the candidate set (and hence
        # the gate outcome) is identical -- only the wasted tests are gone.
        reach = 3.0 * tau_gap
        cell = reach if reach > 0 else 1.0
        thetas: List[float] = []
        nids: List[Any] = []
        for a in anchors:
            d = rep[a]
            thetas.append(orientation_theta_radians(d.sigma)
                          if len(d.sigma.quantized) >= 1 else 0.0)
            nids.append(det_to_nid.get(rep_idx[a])
                        if len(d.sigma.quantized) >= 1 else None)
        grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for ii, a in enumerate(anchors):
            pa = anchor_positions[a]
            grid[(int(pa[0] // cell), int(pa[1] // cell))].append(ii)
        for ii in range(len(anchors)):
            nid_a = nids[ii]
            if nid_a is None:
                continue
            pa = anchor_positions[anchors[ii]]
            theta_a = thetas[ii]
            cx, cy = int(pa[0] // cell), int(pa[1] // cell)
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for jj in grid.get((gx, gy), ()):
                        if jj <= ii:
                            continue
                        nid_b = nids[jj]
                        if nid_b is None or nid_b == nid_a:
                            continue
                        d_theta = abs(theta_a - thetas[jj])
                        d_theta = min(d_theta, math.pi - d_theta)
                        in_bend = math.pi / 6.0 <= d_theta < math.pi / 3.0
                        in_junc = math.pi / 3.0 <= d_theta <= math.pi / 2.0
                        if not (in_bend or in_junc):
                            continue
                        pb = anchor_positions[anchors[jj]]
                        dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                        if dist > reach:
                            continue
                        centre = (math.pi / 4.0 if in_bend
                                  else 5.0 * math.pi / 12.0)
                        signal = (math.exp(-((d_theta - centre) / sigma_theta) ** 2)
                                  * math.exp(-dist / (tau_gap + P.EPSILON)))
                        if signal <= 0.0:
                            continue
                        a_id, b_id = ((nid_a, nid_b) if nid_a < nid_b
                                      else (nid_b, nid_a))
                        (bend if in_bend else junc).append(
                            (a_id, b_id, signal, (a_id, b_id)))
        first_step = self._pattern_steps_done == 0
        out: Set[Tuple[int, int]] = set()
        for name, cands in (("ORIENTATION_BEND", bend),
                            ("ORIENTATION_JUNCTION", junc)):
            for a_id, b_id in self._pattern_channel_gate(
                    name, cands, concept_graph, t, first_step):
                out.add((a_id, b_id))
                out.add((b_id, a_id))
        self._pattern_steps_done += 1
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
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        update_homeostasis: bool = True,
        object_envelope: Optional[
            Tuple[float, float, float, float]
        ] = None,
        scale_level: int = 0,
    ) -> List[Detection]:
        if extraction_scale <= 0.0:
            self._skipped_no_position += 1
            return []

        # [U21] The same member set the continuity edges join: every family
        # that IS an oriented segment, so the pattern edges laid over the
        # polarised family are visible here as well as the GABOR geometry
        # (the two families occupy DISJOINT anchor sets -- measured 0 shared
        # anchors -- so this is a union, not a merge of two views of one
        # segment).
        if getattr(P, "ORIENTATION_SPINE_WIRED", True):
            orient_dets = sorted(
                [d for _kind in _ORIENTATION_FAMILY_KINDS
                 for d in (current_detections.get(_kind, []) or [])],
                key=_detection_sort_key,
            )
        else:
            orient_dets = sorted(
                current_detections.get("Orientation", []),
                key=_detection_sort_key,
            )
        if not orient_dets:
            return []

        det_to_nid: Dict[int, int] = {}
        for i, det in enumerate(orient_dets):
            # [Audit] < 3, matching orientation_representatives: every
            # spine-family class has arity >= 3 (ORIENTATION 3,
            # ORIENTATION_POL/SEGMENT 4, GABOR 7), and nothing
            # downstream of this lens reads quantized[2] (angles come
            # from anchor geometry; theta reads are name-based and
            # length-guarded) -- a 2-slot row is malformed, not a
            # leaner spelling of a family member.
            if len(det.sigma.quantized) < 3:
                continue
            nid = concept_graph.get_or_create_pattern_node(
                det.k,
                salted_sig_hash(det.k, _node_signature_hash(det.sigma),
                                getattr(det, 'alpha', None)), signature=det.sigma
            )
            det_to_nid[i] = nid

        pattern_edges: Set[Tuple[int, int]] = set()
        for nid in set(det_to_nid.values()):
            for edge in concept_graph.get_outgoing_edges(nid):
                if edge.edge_type in (EdgeType.ORIENTATION_BEND, EdgeType.ORIENTATION_JUNCTION):
                    pattern_edges.add((nid, edge.child))
                    pattern_edges.add((edge.child, nid))
            for edge in concept_graph.get_incoming_edges(nid):
                if edge.edge_type in (EdgeType.ORIENTATION_BEND, EdgeType.ORIENTATION_JUNCTION):
                    pattern_edges.add((edge.parent, nid))
                    pattern_edges.add((nid, edge.parent))

        # [Build G] The binder that used to lay these pattern edges is
        # deleted; compute the bend/junction pairs locally and union them
        # with any edges a caller did lay down (legacy callers).
        pattern_edges |= self._local_pattern_edges(
            concept_graph, orient_dets, det_to_nid, anchor_positions,
            extraction_scale, t)

        G_j: Dict[int, Set[int]] = defaultdict(set)
        junction_radius = getattr(P, "KAPPA_JUNCTION_RADIUS", 2.0) * extraction_scale
        cell_size = max(junction_radius, 1e-6)
        metric_epsilon = 1e-3 * max(junction_radius, 1e-6)

        grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for i, det in enumerate(orient_dets):
            if i not in det_to_nid:
                continue
            pos = anchor_positions.get(det.alpha)
            if pos and len(pos) >= 2:
                cell = (int(pos[0] // cell_size), int(pos[1] // cell_size))
                grid[cell].append(i)

        for i, det in enumerate(orient_dets):
            if i not in det_to_nid:
                continue
            pos_i = anchor_positions.get(det.alpha)
            if not pos_i or len(pos_i) < 2:
                continue
            cell = (int(pos_i[0] // cell_size), int(pos_i[1] // cell_size))
            nid_i = det_to_nid[i]

            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in grid.get((cell[0] + dx, cell[1] + dy), []):
                        if i >= j:
                            continue
                        nid_j = det_to_nid[j]
                        if (nid_i, nid_j) not in pattern_edges:
                            continue
                        pos_j = anchor_positions.get(orient_dets[j].alpha)
                        if not pos_j or len(pos_j) < 2:
                            continue
                        if _pos_dist(pos_i, pos_j) <= junction_radius:
                            G_j[i].add(j)
                            G_j[j].add(i)

        CONTINUITY_NBR = _collect_continuity_neighbours(
            concept_graph, orient_dets, det_to_nid, anchor_positions,
            junction_radius, grid
        )
        # [B2/FF-7] geometric continuity fallback: build_graph mints
        # no ORIENTATION_CONTINUITY edges, so the collector above
        # returns all-empty and arm support starved (the same gap
        # FIX-5 closed for ContourLens).  Derive neighbours from the
        # local geometric continuity pairs, radius-filtered.
        if not any(CONTINUITY_NBR.values()):
            for _i, _j in _local_continuity_edges(
                    orient_dets, anchor_positions, extraction_scale):
                _pi = anchor_positions.get(orient_dets[_i].alpha)
                _pj = anchor_positions.get(orient_dets[_j].alpha)
                if (not _pi or not _pj or len(_pi) < 2 or len(_pj) < 2):
                    continue
                if _pos_dist(_pi, _pj) <= junction_radius:
                    CONTINUITY_NBR[_i].add(_j)
                    CONTINUITY_NBR[_j].add(_i)

        visited: Set[int] = set()
        components: List[Set[int]] = []
        for start in sorted(G_j.keys()):
            if start in visited:
                continue
            comp: Set[int] = set()
            stack = [start]
            visited.add(start)
            while stack:
                x = stack.pop()
                comp.add(x)
                for y in sorted(G_j.get(x, ())):
                    if y not in visited:
                        visited.add(y)
                        stack.append(y)
            components.append(comp)

        emitted: List[Detection] = []
        for comp in components:
            if len(comp) < 3:
                continue

            # [A4#2] EVERY hub candidate, not one per component.
            accepted_hubs: List[Tuple[float, float]] = []
            for hub_idx in _hub_order(G_j, comp):
                # [B2/FF-7] never nominate a smooth-curve interior
                # node (degree 0 in the pattern graph) as a hub.
                if len(G_j.get(hub_idx, ())) < 1:
                    continue
                hub_pos = anchor_positions.get(orient_dets[hub_idx].alpha)
                if not hub_pos or len(hub_pos) < 2:
                    continue
                # [B2/FF-7] candidate arms stay G_j[hub] (pattern
                # neighbours).  DEVIATION from the literal B2 union,
                # measured on synthetic T/Y/X/square through
                # build_graph: unioning continuity neighbours (with
                # or without raw local segments) manufactured false
                # T x4 at square corners (a mid-edge hub sees both
                # along-edge bearings + the turning edge), while the
                # T fixture was already detected pre-change.  The
                # continuity fallback above still feeds
                # _arm_tangent_stats: arm_support/sharp bins went
                # 1/ABSENT -> 7/7 on the T fixture.  Y->Y and
                # X->topo4 remain hub-offset-limited (pre-existing;
                # pre-change Y emitted no 3-arm junction at all).
                hub_neighbors = sorted(G_j[hub_idx])

                pairs: List[Tuple[float, Any, int, float]] = []
                seen_anchors: Set[Any] = set()
                for j in hub_neighbors:
                    a = orient_dets[j].alpha
                    if a in seen_anchors:
                        continue
                    pos_j = anchor_positions.get(a)
                    if not pos_j or len(pos_j) < 2:
                        continue
                    dx = pos_j[0] - hub_pos[0]
                    dy = pos_j[1] - hub_pos[1]
                    if math.hypot(dx, dy) <= metric_epsilon:
                        continue
                    seen_anchors.add(a)
                    # [A4#10] The arm tangent was computed here and NEVER read (it
                    # gated nothing), so the call did work and could raise on a
                    # malformed signature. The arm is accepted; the bearing
                    # clustering below governs the count (V4 stays relaxed).
                    # [A4#6] carry the DISTANCE: the cluster key is the nearest
                    # neighbour per bearing, not the lowest instance index.
                    pairs.append((math.atan2(dy, dx) % (2 * math.pi), a, j,
                                  math.hypot(dx, dy)))

                # [A4#6] This helper existed and was never called, so two arms on
                # nearly the same bearing still counted as two arms (a 2-arm
                # corner scored as a 3-arm T). Tolerance is PROVISIONAL.
                pairs = _arm_bearing_clusters(
                    pairs, float(P.JUNCTION_ARM_CLUSTER_TOL))
                n_ang = len(pairs)
                if n_ang < 2:
                    continue

                self._candidates_evaluated += 1

                pairs.sort(key=lambda p: (p[0], serialize_value(p[1])))
                angles = [p[0] for p in pairs]
                member_anchors = [p[1] for p in pairs]
                arm_idx = [p[2] for p in pairs]

                gaps: List[float] = []
                for i in range(n_ang):
                    g = (angles[(i + 1) % n_ang] - angles[i]) % (2 * math.pi)
                    gaps.append(g)

                gap_bins_for_sort = [
                    math.floor(g * _JUNCTION_CANONICAL_BINS / (2 * math.pi))
                    for g in gaps
                ]
                rotations = [
                    tuple(gap_bins_for_sort[i:] + gap_bins_for_sort[:i])
                    for i in range(n_ang)
                ]
                min_seq = min(rotations)
                indices = [i for i, r in enumerate(rotations) if r == min_seq]
                min_shift = indices[0]
                ref_is_unambiguous = len(indices) == 1

                angles = angles[min_shift:] + angles[:min_shift]
                gaps = gaps[min_shift:] + gaps[:min_shift]
                member_anchors = member_anchors[min_shift:] + member_anchors[:min_shift]
                arm_idx = arm_idx[min_shift:] + arm_idx[:min_shift]

                ref_theta = angles[0]

                topo = 0
                if n_ang == 2:
                    gap = min(gaps[0], 2 * math.pi - gaps[0])
                    if abs(gap - math.pi) < P.JUNCTION_COLLINEAR_TOL:
                        topo = 0
                    else:
                        topo = 1
                elif n_ang == 3:
                    tol = P.JUNCTION_COLLINEAR_TOL
                    if any(abs(g - math.pi) < tol for g in gaps):
                        topo = 2
                        # [D1/CO-R1] grazing tangency: the stem arm runs
                        # alongside one arm of the through pair (the
                        # smallest gap is within the graze tol of zero),
                        # so the contact is near-tangent to the bar
                        # rather than terminating across it. Same T
                        # geometry, separate lower-confidence tier.
                        if min(gaps) <= float(P.JUNCTION_GRAZE_TOL):
                            topo = 7
                    elif max(gaps) > math.pi + tol:
                        topo = 6
                    else:
                        topo = 3
                elif n_ang == 4:
                    diff_0_2 = (angles[2] - angles[0]) % (2 * math.pi)
                    diff_1_3 = (angles[3] - angles[1]) % (2 * math.pi)
                    pair_0_opposite = abs(diff_0_2 - math.pi) < P.JUNCTION_COLLINEAR_TOL
                    pair_1_opposite = abs(diff_1_3 - math.pi) < P.JUNCTION_COLLINEAR_TOL
                    if pair_0_opposite and pair_1_opposite:
                        topo = 4
                    else:
                        topo = 0
                else:
                    expected_gap = (2 * math.pi) / n_ang
                    tol = max(min(0.25 * expected_gap, P.JUNCTION_STAR_TOL), math.pi / 36.0)
                    if all(abs(g - expected_gap) < tol for g in gaps):
                        topo = 5
                    else:
                        topo = 0

                if _is_pass_through(topo, n_ang):
                    continue
                # [B2/FF-7] a 3+ arm "junction" whose arms all point
                # within pi/6 of one bearing is a thick blob edge,
                # not a junction: require at least one arm pair
                # separated by >= pi/6 (directed bearing difference).
                if n_ang >= 3:
                    _max_pair = 0.0
                    for _ia in range(n_ang):
                        for _ib in range(_ia + 1, n_ang):
                            _dth = abs(angles[_ia] - angles[_ib]) % (2 * math.pi)
                            _dth = min(_dth, 2 * math.pi - _dth)
                            _max_pair = max(_max_pair, _dth)
                    if _max_pair < math.pi / 6.0:
                        continue
                # [A4#2] a pass-through must not suppress a real junction, so
                # the radius test runs only AFTER it is ruled out.
                if any(_pos_dist(hub_pos, q) <= junction_radius
                       for q in accepted_hubs):
                    continue
                accepted_hubs.append((float(hub_pos[0]), float(hub_pos[1])))

                is_symmetric = (topo in (4, 5)) or (topo == 0 and n_ang == 2)

                if is_symmetric or not ref_is_unambiguous:
                    ref_theta_bin = ABSENT
                    emit_ref_arm = False
                else:
                    ref_theta_bin = float(quantise(
                        _JUNCTION_SPEC["ref_theta"], float(ref_theta)))
                    emit_ref_arm = True

                expected_gap = (2 * math.pi) / n_ang
                spread = sum((g - expected_gap) ** 2 for g in gaps) / n_ang
                var_max = (2 * math.pi) ** 2 * (1.0 - 1.0 / n_ang) / n_ang
                spread_norm = spread / var_max if var_max > 1e-9 else 0.0
                spread_bin = float(quantise(
                    _JUNCTION_SPEC["spread"], float(spread_norm)))
                n_branches_bin = float(quantise(
                    _JUNCTION_SPEC["degree"], float(n_ang)))

                gap_bins = [
                    (float(quantise(_JUNCTION_SPEC[f"gap{i}"], float(gaps[i])))
                     if i < n_ang else ABSENT)
                    for i in range(4)
                ]

                stats = [
                    _arm_tangent_stats(j, hub_idx, G_j, orient_dets, CONTINUITY_NBR)
                    for j in arm_idx
                ]
                support = sum(n_ for n_, _ in stats) / max(1, len(stats))
                measured = [r for n_, r in stats if n_ > 1]
                sharp_mean = (sum(measured) / len(measured)) if measured else 0.0
                sharp_min = min(measured) if measured else 0.0

                pair_hist = [0] * 8
                for ia in range(n_ang):
                    for ib in range(ia + 1, n_ang):
                        d = abs(angles[ia] - angles[ib]) % (2 * math.pi)
                        d = min(d, 2 * math.pi - d)
                        pair_hist[min(7, int(d / math.pi * 8))] += 1
                pair_hist_f = [
                    float(quantise(_JUNCTION_SPEC[f"arm_angle{i}"], float(c)))
                    for i, c in enumerate(pair_hist)
                ]

                extra = (
                    float(quantise(_JUNCTION_SPEC["arm_support"], float(support))),
                    (float(quantise(_JUNCTION_SPEC["arm_sharp_mean"], sharp_mean))
                     if measured else ABSENT),
                    (float(quantise(_JUNCTION_SPEC["arm_sharp_min"], sharp_min))
                     if measured else ABSENT),
                ) + tuple(pair_hist_f)

                quantized = (
                    n_branches_bin,
                    ref_theta_bin,
                    float(quantise(_JUNCTION_SPEC["topo"], float(topo))),
                    spread_bin,
                    gap_bins[0],
                    gap_bins[1],
                    gap_bins[2],
                    gap_bins[3],
                ) + extra
                # [GRADED POPULATION] The CONTINUOUS junction measurements, in
                # the order the JUNCTION unit table declares
                # (core.registries.POPULATION_SLOTS["JUNCTION"]): the arm count,
                # the reference orientation (radians), the topology class, the
                # NORMALISED gap spread, the four arm gaps (RADIANS), the arm
                # support (the mean number of oriented segments per arm), the two
                # arm-sharpness statistics (a doubled-angle resultant in [0, 1])
                # and the eight pairwise arm-angle counts.
                # Every value is in the unit the table declares for its slot, so
                # the graded bump and the bin above name the same measurement.
                _jn_pop = population_from_values(
                    "JUNCTION",
                    (float(n_ang),
                     (float(ref_theta) if emit_ref_arm else None),
                     float(topo), float(spread_norm),
                     (float(gaps[0]) if n_ang > 0 else None),
                     (float(gaps[1]) if n_ang > 1 else None),
                     (float(gaps[2]) if n_ang > 2 else None),
                     (float(gaps[3]) if n_ang > 3 else None),
                     float(support),
                     float(sharp_mean) if measured else None,
                     float(sharp_min) if measured else None,
                     ) + tuple(float(c) for c in pair_hist))

                # [U20 LEAD 3] The FAMILY is the node kind.  The signature is
                # untouched (class JUNCTION, same quantized tuple and population),
                # so identity -- the signature hash -- cannot move: the family is
                # carried by `k`, not by the signature.
                node_kind = (junction_family(topo, n_ang)
                             if getattr(P, "JUNCTION_FAMILY_SPLIT", True)
                             else JUNCTION_RESIDUAL_KIND)
                # Preserve the historical U20 classifier outside the product
                # profile; its two missing physical families are explicit here.


                hub_anchor = orient_dets[hub_idx].alpha
                rho = [("entity", hub_anchor, 0, "+")]
                if emit_ref_arm:
                    rho.append(("ref_arm", member_anchors[0], 0, "+"))
                for i, a in enumerate(member_anchors):
                    rho.append(("member", a, i, "+"))
                for i, j in enumerate(arm_idx):
                    if j in det_to_nid:
                        rho.append(("member_node", (det_to_nid[j],), i, "+"))

                _z_junction = min(1.0, max(0.0, n_ang / max(float(P.JUNCTION_SATURATION_ARMS), 1e-9)))
                if topo == 7:
                    _z_junction *= _GRAZING_T_Z_SCALE
                emitted.append(Detection(
                    k=node_kind,
                    source_layer=1,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_="JUNCTION",
                        relation="ANGLE_RELATION",
                        quantized=quantized,
                        # [GRADED POPULATION] The CONTINUOUS junction
                        # measurements the population was built from (the arm
                        # count, the reference orientation, the topology class,
                        # the normalised gap spread, the four arm gaps, the arm
                        # support, the two arm-sharpness statistics and the
                        # eight pairwise arm-angle counts).
                        population=_jn_pop,
                    ),
                    alpha=hub_anchor,
                    z=_z_junction,
                    t=t,
                rho=tuple(rho),
                ))

        self._emitted_total += len(emitted)
        return emitted


class TextureBoundaryLens(HigherLens):
    """B20 — texture-defined boundary as a NODE field (arity 8).
    One detection per sampled boundary vertex whose two flanks differ in
    (theta, sf) energy distribution.
    """

    # [A4#11] class-level defaults: the step counters are read by
    # get_diagnostics and must exist before the first step runs.
    _emitted_total = 0
    _candidates_evaluated = 0
    _skipped_bad_input = 0
    _field_errors = 0
    _skipped_nonfinite = 0
    _emitted_zero_confidence = 0

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._emitted_total = 0
        self._candidates_evaluated = 0
        self._skipped_bad_input = 0
        self._field_errors = 0
        self._skipped_nonfinite = 0
        self._emitted_zero_confidence = 0
        #: [M57 / B3.3] pairs whose flanks showed no measured step in texture OR in colour.
        self._skipped_no_measured_step = 0

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[Tuple[Tuple[float, float, float, float], ...]] = None,
        observation: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Detection]:
        return self._step_field(
            t, anchor_positions, current_detections, extraction_scale,
            observation, luminance=kwargs.get("luminance"))

    def _step_field(
        self,
        t: int,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Optional[Dict[str, List[Detection]]],
        extraction_scale: float,
        observation: Any,
        luminance: Any = None,
    ) -> List[Detection]:
        """[W1] Field-arm texture boundary: material discontinuity ACROSS a
        chain, measured on the front end's own planes.

        One detection per chain vertex where the two flanks differ, with the
        same (arc_pos, dtheta, dlogsf, lum_dist, conc_a, conc_b) slot layout
        as the legacy arm so the two are comparable slot-for-slot.

        The legacy arm's (theta, sf) profile comparison is unavailable here
        because the observation built on the region path carries no gabor
        bank and no `sample_texture_profile_at`. Substituting luminance and
        opponent contrast for the (theta, sf) energy distribution is the
        honest available measure -- it is the material difference across the
        contour, which is what "texture-defined boundary" means -- and it is
        labelled as such rather than pretending to be the gabor profile.
        """
        if anchor_positions is None:
            return []
        if observation is None:
            return []
        rgb = luminance if luminance is not None else getattr(
            observation, "_raw_image", None)
        if rgb is None:
            return []
        rgb = np.asarray(rgb)
        # [B2] a 2-D grey plane is a legitimate input (grey views have no
        # colour bands): promote it to three identical bands instead of
        # discarding the whole field arm.  planes_from_rgb then yields
        # zero opponent planes and a real luminance plane, so luminance /
        # texture steps are measured and only colour steps abstain.
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        # [A4#9] say WHY, and require an image: a caller passing a 2-D plane
        # named `luminance` silently emitted nothing, and a 2-band plane read
        # shape[2] as 2.
        if rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
            self._skipped_bad_input += 1
            return []
        from contours_ownership.chain_flanks import planes_from_rgb
        channels = planes_from_rgb(rgb)
        if channels is None:
            return []
        if "lum" not in channels:
            return []
        lum_plane = np.asarray(channels["lum"], dtype=np.float32)
        if lum_plane.ndim != 2 or lum_plane.size == 0:
            return []
        if not np.all(np.isfinite(lum_plane)):
            return []
        # [A4#9] counted, not swallowed: a broken front end used to look like
        # "no texture boundaries", and an empty sfs gave a NaN median silently.
        # [A4] sfs from cached observation state, not a redundant field pass.
        try:
            from fixed_features.peak_lens import sfs_for_observation
            sfs = sfs_for_observation(observation, lum_plane.shape)
        except (ValueError, TypeError, AttributeError):
            self._field_errors += 1
            return []
        if sfs.size == 0 or not np.all(np.isfinite(sfs)):
            self._field_errors += 1
            return []
        med_wl = float(np.median(1.0 / np.maximum(sfs, 1e-6)))
        if not (math.isfinite(med_wl) and med_wl > 0.0):
            self._field_errors += 1
            return []
        from contours_ownership.chain_flanks import (
            chain_flank_fields, texture_flank_evidence)
        chain_dets = list((current_detections or {}).get("PEAK_CHAIN", []))
        if not chain_dets:
            return []

        emitted: List[Detection] = []
        for det in chain_dets:
            anchor = det.alpha
            fl = chain_flank_fields(det, anchor_positions, med_wl, channels,
                                    image_shape=(int(rgb.shape[0]),
                                                 int(rgb.shape[1])))
            if fl is None:
                continue
            n_mem = fl['n_members']
            _tex = None
            if bool(getattr(P, "TEXTURE_BOUNDARY_GABOR", False)):
                # [M57 / B3.3] MEASURE TEXTURE, NOT COLOUR.  The flank descriptors below are
                # the opponent planes: `dtheta` is the direction of the COLOUR difference
                # between the two sides and `d_contrast`/`d_ori` are its magnitudes, so a
                # boundary that differs only in colour is indistinguishable from one that
                # differs in texture, and a pure texture step against an isoluminant pattern
                # measures as nothing.  `texture_flank_evidence` measures the same two flanks
                # on the front end's own oriented bank (orientation and spatial frequency
                # either side), which is what the class name claims.  The colour measurements
                # are KEPT in slots 3-5 so nothing downstream loses information; slots 1-2
                # (dtheta, dlogsf) and the confidence now carry the texture measurement.
                _tex = texture_flank_evidence(
                    det, anchor_positions, med_wl, channels,
                    image_shape=(int(rgb.shape[0]), int(rgb.shape[1])),
                    _lum_plane=lum_plane)
            _tex_by_index = {int(m['index']): m for m in (_tex or {}).get('members', [])}
            for m in fl['members']:
                lum_l, o0_l, o1_l = m['left']
                lum_r, o0_r, o1_r = m['right']
                # [A4#9] non-finite flanks would reach atan2/quantise.
                if not all(math.isfinite(float(v)) for v in
                           (lum_l, o0_l, o1_l, lum_r, o0_r, o1_r)):
                    self._skipped_nonfinite += 1
                    continue
                vidx = int(m['index'])
                # [A4#8] pick the flanks by LUMINANCE, not by `lum_diff`'s
                # assumed sign: _dlogsf is a brighter/darker ratio and must not
                # depend on which side the member list calls left.
                if lum_l >= lum_r:
                    (la, oa0, oa1), (lb, ob0, ob1) = m['left'], m['right']
                else:
                    (la, oa0, oa1), (lb, ob0, ob1) = m['right'], m['left']
                lum_dist = abs(la - lb)
                conc_a = min(1.0, math.hypot(oa0, oa1))
                conc_b = min(1.0, math.hypot(ob0, ob1))
                self._candidates_evaluated += 1
                # The two slots the SIX-slot version was missing: the
                # opponent-contrast DROP across the boundary and the
                # opponent-VECTOR difference. The class registers EIGHT slots
                # (CONSTITUTIONAL_RANGES["TEXTURE_BOUNDARY"]), so the arm
                # that emits six violates the class contract.
                d_contrast = abs(math.hypot(o0_l, o1_l)
                                 - math.hypot(o0_r, o1_r))
                d_ori = math.sqrt(0.5 * ((o0_l - o0_r) ** 2
                                         + (o1_l - o1_r) ** 2))
                # [M57 / B3.3] the texture measurements replace the colour-direction reading of
                # the two divergence slots and of the confidence; the colour magnitudes stay.
                _tm = _tex_by_index.get(vidx)
                if _tm is not None:
                    #: [M58 / PART 2a, F5] A MEASURED DIVERGENCE IS THE DIVERGENCE.  Emitting the
                    #: raw value put everything inside the first bin of a 24-bin slot: measured on
                    #: apple1/000-000, `dtheta` runs 0.000-0.134 rad against a pi/2 usable span, and
                    #: `dlogsf` -0.122..+0.153 octaves against the +-1.5 the slot declares -- two
                    #: bins of eight.  The floors below are this lens's own measured agreement
                    #: (6 deg of axial orientation, a quarter octave of scale: what two identically
                    #: textured flanks show), and both slots are RATIOS OF THE SAME QUANTITY, so the
                    #: divergence ABOVE THE FLOOR, expressed as a fraction of the span that remains,
                    #: is the same measurement in the unit the slot is registered in.  It is applied
                    #: identically to both signs, so it cannot manufacture the sign; the signed
                    #: reading of `dlogsf` (the other half of F5) is preserved.
                    dtheta = _tb_slot_dtheta(float(_tm['dtheta']))
                    dlogsf = _tb_slot_dlogsf(float(_tm['dlogsf']))
                else:
                    dtheta = math.atan2(o1_l - o1_r, o0_l - o0_r) % math.pi
                    dlogsf = _dlogsf(la, lb)
                frac = (vidx + 0.5) / max(1, n_mem)
                # [UNIT TABLE] The bins are written through the class' unit
                # table (core.registries.POPULATION_SLOTS["TEXTURE_BOUNDARY"]),
                # so the lookup index and the graded population are
                # quantisations of the SAME measurement in the SAME unit.
                _tb_spec = _TEXTURE_BOUNDARY_SPEC
                # [M57 / B3.3] TWO ROLES, ONE EMITTER, TWO DETECTION KINDS.
                #
                # This lens walks the two flanks of every chain.  Each flank carries BOTH a
                # texture measurement (orientation and spatial frequency either side, from
                # `texture_flank_evidence`) and a colour measurement (the opponent planes on
                # either side, `chain_flank_fields`).  Historically only the colour one
                # reached the slots, under the class name TEXTURE_BOUNDARY; with
                # TEXTURE_BOUNDARY_GABOR the texture measurement is in slots 1-2.
                #
                # What is emitted where is decided by which one is a BOUNDARY:
                #
                #   * the TEXTURE step is the larger of the orientation divergence (over
                #     pi/2) and the scale divergence (over 1.5 octaves) -- the two quantities
                #     a texture step is made of;
                #   * the COLOUR step is the opponent vector distance in [0, 1].
                #
                #   texture step >= colour step  ->  TextureBoundary, TEXTURE_BOUNDARY slots
                #   colour step  >  texture step ->  ColorBoundary,    COLOR_BOUNDARY slots
                #
                # so a colour-only boundary is a colour boundary (it is NOT a texture
                # boundary with a colour number inside it) and a texture-only boundary is a
                # texture boundary with a measured divergence, which is what the class name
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

