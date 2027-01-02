### `fixed_features/derived_common.py:1-1244`

```python
"""fixed_features/derived_common.py -- shared constants and helpers for the derived lenses (Move 3.5, part 2)."""
from __future__ import annotations

import numpy as np
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, Sequence
import contracts._text as P
from contracts.quantize import carrier_to_tangent
from contracts.slots import orientation_theta_radians
from contracts.registries import CONSTITUTIONAL_RANGES
from contracts.types import Detection, EdgeType
from contracts.spatial import _pos_dist
from contours_ownership.depth import (  # noqa: F401
    _extract_member_anchors,
)
from fixed_features.filters import _TINY


EPSILON = 1e-9

# =============================================================================
# [P0-1] THE LENS INPUT CONTRACT -- ONE PLACE, READ BY THE PIPELINE
# =============================================================================
#
# The higher tier used to be a hand-written sequence in the Pipeline: the
# order in which the lenses ran, and the order in which their outputs were
# bound, lived in the Pipeline's code, and the set of detections each lens
# actually READ lived inside each lens. Two lists of the same fact, so they
# drifted: a lens could be scheduled before the lens it reads (and then
# quietly saw nothing), and nothing noticed.
#
# This table is the ONE declaration. For every higher lens it says:
#
#   name      the lens's name (the key the Pipeline uses);
#   attribute the Pipeline attribute that holds the lens instance;
#   produces  the detection kind the lens emits;
#   reads     EVERY detection kind the lens reads;
#   required  the input GROUPS without which the lens cannot emit anything.
#             A group is a tuple of ALTERNATIVE kinds (any-of); all groups
#             must be non-empty for the lens to run. A lens with no required
#             group reads the observation (the front end's own field), not
#             another lens's output.
#
# The Pipeline READS this table: it derives the tier's ORDER from it (a
# topological sort over "reads a kind another lens produces", with this
# table's order as the tie-break) and it checks the required inputs BEFORE
# a lens runs. So the order and the alarm cannot disagree with what the
# lenses actually read: there is one list.
#
# The order the sort produces (with the declaration order below as the
# tie-break) is the order the tier has always run in, so the derivation
# reproduces the shipped behaviour instead of replacing it.


# [U20 LEAD 3] THE JUNCTION FAMILIES.
#
# A junction is not one feature: what a Corner, a T and a Y SHARE is only the
# word "junction"; their presence conditions, content and adjacency patterns
# are different features, so they are separate node kinds.  The generic
# "Junction" kind survives as the RESIDUAL class (two-arm continuations,
# four-arm crossings, five-plus stars, and the reflex three-arm figure) and as
# the compatibility ALIAS in the shared detection dict: every reader that asks
# for `current_detections["Junction"]` gets the union of the families plus the
# residual, so no consumer silently loses junctions.
JUNCTION_FAMILY_KINDS: Tuple[str, ...] = ("Corner", "T", "Y")
from contracts.junction_families import JUNCTION_FAMILY_EXTENSIONS

#: The residual, non-family junction kind (kept; never removed).
JUNCTION_RESIDUAL_KIND = "Junction"

#: Every kind the JunctionLens can emit.
JUNCTION_EMITTED_KINDS: Tuple[str, ...] = (
    JUNCTION_RESIDUAL_KIND,
) + JUNCTION_FAMILY_KINDS + JUNCTION_FAMILY_EXTENSIONS


def _area_from_shape() -> bool:
    # [A3] live read (see _lens_anchor_res).
    return bool(getattr(P, "LENS_AREA_FROM_SHAPE", False))


def _image_area(observation) -> float:
    """[M36/AUDIT-B1] THE FRAME AREA, FROM THE ATTRIBUTE THE FRAME ACTUALLY HAS.

    `getattr(observation, "image_area", 0.0) or 1.0` never found `image_area`:
    `Observation2D` exposes `image_shape` (and no `image_area`), so the divisor was
    always the fallback 1.0, `log10(area / 1.0) >= 0` for every region, and the
    area slot saturated on its top bin on 98/98 measured observations.  ON, the area
    comes from the shape; an observation with neither attribute still falls back to
    1.0 rather than raising.
    """
    if not _area_from_shape():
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

def is_junction_kind(kind: Any) -> bool:
    """True for every kind that belongs to the junction tier.

    This is the ONE predicate readers use instead of `kind == "Junction"`.
    """
    return kind in JUNCTION_EMITTED_KINDS


def junction_alias(detections: Any) -> List[Any]:
    """The compatibility alias: `Junction` == families + residual.

    Returns the junction-tier detections of `detections`, in the order given.
    The pipeline installs this list under the "Junction" key of the shared
    detection dict, so CurveComplexLens and the binder keep seeing one
    junction stream while each node carries its own family kind.
    """
    return [d for d in detections if is_junction_kind(getattr(d, "k", None))]


@dataclass(frozen=True)
class LensInputDeclaration:
    """What ONE higher lens reads, and what it emits.

    `produces` is the kind readers look up.  `also_produces` lists the further
    kinds the lens emits under their own names (the junction families); the
    shared dict still carries them under `produces` through `junction_alias`.
    """

    name: str
    attribute: str
    produces: str
    reads: Tuple[str, ...]
    required: Tuple[Tuple[str, ...], ...] = ()
    also_produces: Tuple[str, ...] = ()

    def missing_inputs(self, available: Dict[str, List[Any]]) -> Tuple[str, ...]:
        """The declared input kinds that are EMPTY in `available`.

        A group is satisfied when AT LEAST ONE of its kinds has detections.
        A group with no kind at all available is reported by its names.
        """
        missing: List[str] = []
        for group in self.required:
            if not any(available.get(k) for k in group):
                missing.extend(group)
        return tuple(missing)


def missing_inputs_runs_empty(
    available: Dict[str, List[Any]], produced: int,
) -> Optional[Dict[str, Any]]:
    """[M60 / PART 2b] The POST-RUN half of the gate: a lens that ran and emitted nothing.

    `LensInputDeclaration.missing_inputs` answers only "was the declared KIND
    non-empty?", which is necessary and not sufficient.  Contour and Junction on
    the DEV views are the counter-example that cost this mission a diagnosis: the
    declared kind `Orientation` WAS populated (6 detections), so the gate opened,
    the lens ran, and it discarded every detection internally -- emitting 0 nodes
    for the entire mission while `skipped_lenses` reported only CurveComplex,
    which was merely the lens starved *downstream* of them.

    A lens that consumed non-empty input and produced nothing is a fault, not a
    quiet no-op, so it is recorded under `RAN_EMPTY` alongside its input counts.
    Returning `None` means "healthy": either it emitted, or it never ran because
    the declared-input check already named it.

    Rule: Topology/M60_PART2B_RULE.md, item 2.
    """
    if produced:
        return None
    return {
        "reason": "RAN_EMPTY",
        "inputs": {str(k): len(v or ()) for k, v in available.items()},
    }


# The tier, in the order the lenses are DECLARED. The order is also the
# tie-break of the topological sort, so lenses that do not depend on each
# other keep a stable, stated order.
#
# [U22.5] TIER CONTRACT.  Every entry below is annotated with its biological
# tier.  Tier 1 (retinotopic fields) emits no node, so it contributes no
# declaration -- it is the input the first Tier 2 entries read.  Tier 2 is 1D
# structural events; Tier 3 is 2D surfaces and material.
#
# The DECLARATION ORDER IS DELIBERATELY NOT REORDERED: it is the tie-break of
# the topological sort, and U22.5 must return an identical
# `declared_lens_order()`.  The invariant the annotations assert is the one
# that matters biologically -- a lens never reads a kind produced by a HIGHER
# tier -- and `diagnostics/_u22_5_lens_tiers.py` checks it.
#
#   Tier 1  retinotopic fields   (no declaration: CONTOUR_PEAK's field,
#                                 ENDSTOPPED's map, POLARITY's local sign)
#   Tier 2  Peak, Chain, BorderOwnership, Contour, Junction, Corner,
#           EndStopped, Polarity, TextureBoundary, IllusoryContour
#   Tier 3  Surface, RegionShape, CurveComplex
LENS_INPUT_DECLARATIONS: Tuple[LensInputDeclaration, ...] = (
    # Tier 2 -- 1D structural event: the peak field quantised.
    LensInputDeclaration(
        name="Peak",
        attribute="peak_lens",
        produces="CONTOUR_PEAK",
        reads=(),
        required=(),
    ),
    # Tier 2 -- 1D structural event: peaks grouped along a ridge.
    LensInputDeclaration(
        name="Chain",
        attribute="chain_lens",
        produces="PEAK_CHAIN",
        # The chain groups the FIELD's peaks; the peak tier is what turns
        # that list into detections, and the chain's members are addressed
        # by the peak list's own index. So the chain consumes the peak
        # tier's output.
        reads=("CONTOUR_PEAK",),
        required=(("CONTOUR_PEAK",),),
    ),
    # Tier 2 -- 1D border event (which side the boundary owns).  Read by the
    # Tier 2 contour AND by the Tier 3 surface, so it must stay at Tier 2 for
    # the dependency flow to be non-decreasing.
    LensInputDeclaration(
        name="BorderOwnership",
        attribute="border_ownership_lens",
        produces="BorderOwnership",
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 3 -- 2D surface: the material carrier (one per chain).
    LensInputDeclaration(
        name="Surface",
        attribute="surface_lens",
        produces="Surface",
        reads=("PEAK_CHAIN", "BorderOwnership", "Boundary", "Color",
               "Texture"),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D structural event (the contour spine).
    LensInputDeclaration(
        name="Contour",
        attribute="contour_lens",
        produces="Contour",
        # [U20 LEAD 2] PEAK_CHAIN is READ (not required): the identity
        # unification maps a contour onto the field-spine chain that samples
        # the same physical contour and adopts that chain's canonical anchor.
        # Keeping it out of `required` means the lens still runs when the
        # field spine is empty (its own spine is then the only one).
        # [U21 LEAD 1] The POLARISED family is read explicitly: it is a
        # separate family with its own anchors (measured: 0 anchors shared
        # with the GABOR family), and it is the family the binder's
        # continuity edges actually join on the 2D path.  Neither family is
        # required alone -- the lens runs when EITHER is present -- because a
        # modality may offer only one.
        reads=("Orientation", "OrientationPol", "BorderOwnership",
               "PEAK_CHAIN"),
        required=(("Orientation", "OrientationPol"),),
    ),
    # Tier 2 -- 1D structural event (junction families + residual).
    LensInputDeclaration(
        name="Junction",
        attribute="junction_lens",
        # `produces="Junction"` is the ALIAS (families + residual).  The
        # families are emitted under their own kinds and are listed so the
        # contract test can see that the alias is not a lie.
        produces="Junction",
        also_produces=JUNCTION_FAMILY_KINDS + JUNCTION_FAMILY_EXTENSIONS,
        # [U21 LEAD 1] the polarised family too: its pattern edges
        # (ORIENTATION_BEND / ORIENTATION_JUNCTION) are laid over it.
        reads=("Orientation", "OrientationPol"),
        required=(("Orientation", "OrientationPol"),),
    ),
    # Tier 2 -- 1D structural event.
    LensInputDeclaration(
        name="Corner",
        attribute="corner_lens",
        produces="Corner",
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D structural event: a terminated ridge.
    LensInputDeclaration(
        name="EndStopped",
        attribute="endstopped_lens",
        produces="EndStopped",
        reads=(),
        required=(),
    ),
    # Tier 3 -- 2D global shape descriptor.
    LensInputDeclaration(
        name="RegionShape",
        attribute="region_shape_lens",
        produces="RegionShape",
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D local event: luminance sign at an anchor.
    LensInputDeclaration(
        name="Polarity",
        attribute="polarity_lens",
        produces="Polarity",
        reads=(),
        required=(),
    ),
    # Tier 2 -- 1D structural event at a material discontinuity.
    # [M57 / B3.3] This lens now emits TWO roles, so its declaration names both: a chain whose
    # flanks differ in TEXTURE is a TextureBoundary, one whose flanks differ in COLOUR is a
    # ColorBoundary.  Both are 1D events on the same contours, so the inputs are unchanged.
    LensInputDeclaration(
        name="TextureBoundary",
        attribute="texture_boundary_lens",
        produces="TextureBoundary",
        also_produces=("ColorBoundary",),
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D completed structure.
    LensInputDeclaration(
        name="IllusoryContour",
        attribute="illusory_contour_lens",
        produces="IllusoryContour",
        reads=("EndStopped", "Termination"),
        required=(("EndStopped", "Termination"),),
    ),
    # Tier 3 -- 2D global shape / curve complex.
    LensInputDeclaration(
        name="CurveComplex",
        attribute="curve_complex_lens",
        produces="CurveComplex",
        reads=("Contour", "Junction"),
        # EITHER a contour or a junction is enough: the lens builds its
        # components over the union of the two.
        required=(("Contour", "Junction"),),
    ),
)

LENS_DECLARATION_BY_NAME: Dict[str, LensInputDeclaration] = {
    d.name: d for d in LENS_INPUT_DECLARATIONS
}


def declared_lens_order() -> Tuple[str, ...]:
    """The tier's ORDER, DERIVED from the declared inputs.

    A lens must run after every lens that produces a kind it reads. The
    order is a topological sort of that relation, with the declaration
    order as the tie-break, so lenses that do not depend on each other keep
    the stated, stable order.

    Raises ValueError on a cycle: a cycle in the declared inputs is a
    contradiction in the contract, not something to paper over.
    """
    order_index = {d.name: i for i, d in enumerate(LENS_INPUT_DECLARATIONS)}
    producer_of: Dict[str, str] = {}
    for d in LENS_INPUT_DECLARATIONS:
        if d.produces:
            producer_of[d.produces] = d.name

    # the edges of the dependency graph
    deps: Dict[str, Set[str]] = {d.name: set() for d in LENS_INPUT_DECLARATIONS}
    for d in LENS_INPUT_DECLARATIONS:
        for kind in d.reads:
            src = producer_of.get(kind)
            if src is not None and src != d.name:
                deps[d.name].add(src)

    ready = sorted(
        (n for n, ds in deps.items() if not ds),
        key=lambda n: order_index[n],
    )
    out: List[str] = []
    remaining = dict(deps)
    while ready:
        name = ready.pop(0)
        out.append(name)
        for other, ds in remaining.items():
            if name in ds:
                ds.discard(name)
                if not ds and other not in out and other not in ready:
                    ready.append(other)
        ready.sort(key=lambda n: order_index[n])
    if len(out) != len(LENS_INPUT_DECLARATIONS):
        raise ValueError(
            "the declared lens inputs contain a cycle: "
            f"{sorted(set(deps) - set(out))}"
        )
    return tuple(out)


BO_CURVATURE_WEIGHT = getattr(P, "BO_CURVATURE_WEIGHT", 0.4)

BO_TEXTURE_WEIGHT = getattr(P, "BO_TEXTURE_WEIGHT", 0.30)

BO_COLOR_WEIGHT = getattr(P, "BO_COLOR_WEIGHT", 0.20)

BO_GRAVITY_WEIGHT = getattr(P, "BO_GRAVITY_WEIGHT", 0.1)

BO_CUE_SCALE = getattr(P, "BO_CUE_SCALE", 2.0)

BO_GRAVITY_SCALE = getattr(P, "BO_GRAVITY_SCALE", 10.0)

BO_TEXTURE_BIN_MAX = getattr(P, "BO_TEXTURE_BIN_MAX", 9.0)

BO_RICHNESS_FALLBACK = getattr(P, "BO_RICHNESS_FALLBACK", 0.0)

# Import-time guard to catch arity/range drift between primitives and parameters
_CONTOUR_RANGES = CONSTITUTIONAL_RANGES["CONTOUR"]

if (
    len(_CONTOUR_RANGES) != 7 + P.CONTOUR_N_SEQ
    or any(r != P.CONTOUR_SEQ_LEVELS - 1 for r in _CONTOUR_RANGES[7:])
    or P.ORIENTATION_N_THETA % 2 != 0
):
    raise RuntimeError(
        "[B5] CONSTITUTIONAL_RANGES['CONTOUR'] is out of sync with "
        "CONTOUR_N_SEQ / CONTOUR_SEQ_LEVELS / ORIENTATION_N_THETA"
    )

_THETA_FRAME_SIGN = 1

def _signed_log_level(v: float, n_levels: int, v_ref: float) -> int:
    """Antisymmetric signed-log quantizer: level(-v) == (n_levels-1) - level(v)."""
    half = (n_levels - 1) // 2
    a = min(abs(v), math.pi)
    u = math.log1p(a / v_ref) / math.log1p(math.pi / v_ref)
    m = int(math.floor(u * half + 0.5))
    return half - m if v < 0.0 else half + m


def _signed_continuous(v: float, v_ref: float) -> float:
    """The SIGNED, log-compressed curvature of one sequence slot, in [-1, 1].

    The CONTINUOUS companion of `_signed_log_level`: the level is the
    coarse index, this value is the measurement the level rounds off.
    The same compression, so floor((value + 1) / 2 * levels) names the
    same level the quantiser does (up to the rounding the level itself
    applies), and the graded code keeps the sub-level position.
    """
    a = min(abs(v), math.pi)
    u = math.log1p(a / v_ref) / math.log1p(math.pi / v_ref)
    return -u if v < 0.0 else u

def _contour_turns(bins: List[int], periodic: bool, pts: Optional[List[Tuple[float, float]]]):
    """Per-corner (mags in orientation-bin units, signed turns in radians)."""
    n = len(bins)
    m = n if periodic else n - 1
    n_theta = P.ORIENTATION_N_THETA
    half_cycle = n_theta // 2
    unit = math.pi / n_theta
    band_lo = half_cycle - P.CONTOUR_GEOM_BAND_BINS
    tangents = None
    mags, turns = [], []
    for k in range(m):
        j = (k + 1) % n
        d = (bins[j] - bins[k]) % n_theta
        if d > half_cycle:
            d -= n_theta
        mag = abs(d)
        if pts is not None and mag >= band_lo:
            if tangents is None:
                tangents = _oriented_tangents(bins, pts, periodic)
            tu, tw = tangents[k], tangents[j]
            if tu is not None and tw is not None:
                cross = tu[0] * tw[1] - tu[1] * tw[0]
                dot = tu[0] * tw[0] + tu[1] * tw[1]
                ang = math.atan2(cross, dot)
                turns.append(ang)
                mags.append(int(math.floor(abs(ang) / unit + 0.5)))
                continue
        turns.append(0.0 if 2 * mag == n_theta else d * unit)
        mags.append(mag)
    return mags, turns

def _turn_positions(n: int, periodic: bool, pts: Optional[List[Tuple[float, float]]]) -> List[float]:
    m = n if periodic else n - 1
    gaps = None
    if pts is not None:
        gaps = [math.hypot(pts[(k + 1) % n][0] - pts[k][0],
                           pts[(k + 1) % n][1] - pts[k][1]) for k in range(m)]
        if sum(gaps) <= 1e-9:
            gaps = None
    if gaps is None:
        gaps = [1.0] * m
    total = math.fsum(gaps)
    x, s = [], 0.0
    for g in gaps:
        x.append((s + 0.5 * g) / total)
        s += g
    return x

def _splat(x, t, n_seq: int, periodic: bool = True):
    seq = np.zeros(n_seq)
    u = np.asarray(x, dtype=float) * n_seq - 0.5
    j0 = np.floor(u).astype(np.int64)
    f = u - j0
    lo, hi = j0, j0 + 1
    if periodic:
        lo, hi = lo % n_seq, hi % n_seq
    else:
        lo, hi = np.clip(lo, 0, n_seq - 1), np.clip(hi, 0, n_seq - 1)
    np.add.at(seq, lo, t * (1.0 - f))
    np.add.at(seq, hi, t * f)
    return seq

#: [M60-C / C4] A splatted turn below this magnitude is NO MEASUREMENT.
#:
#: `_splat` writes a turn into the two slots it falls between, so an untouched
#: slot is exactly 0.0. The epsilon exists only so that floating-point dust from
#: `x % 1.0` at the wrap boundary cannot turn a genuinely empty slot into a
#: measured one; it is many orders of magnitude below the smallest level.
_SEQ_ABSENT_EPS = 1.0e-12


def _canonical_curvature_measurements(mags, turns, x, periodic: bool = True):
    """(encoded_levels, canonical_signed_total_turn_radians, continuous_levels).

    `continuous_levels` are the SIGNED log-compressed curvature of each
    sequence slot in [-1, 1] -- the PRE-QUANTISATION value of the level
    the bins carry, so the graded population can be built from the
    measurement instead of echoing the level.
    """
    n_seq, levels = P.CONTOUR_N_SEQ, P.CONTOUR_SEQ_LEVELS
    v_ref = math.pi / P.ORIENTATION_N_THETA
    X, T = np.asarray(x, dtype=float), np.asarray(turns, dtype=float)

    def encode(xs, ts):
        s = _splat(xs, ts, n_seq, periodic)
        # [M60-C / C4] A SLOT WITH NO TURN ABSTAINS. It cannot be a curvature
        # measurement, so it must not be counted as agreement.
        #
        # `_splat` accumulates a turn into the two neighbouring slots, so a slot
        # holding no turn has s == 0 EXACTLY. Before this, that slot encoded to
        # the median level (levels//2) -- numerically identical to "flat here",
        # which is a claim. Every contour then carried a curvature sequence whose
        # empty slots asserted flatness, and the similarity kernel's `pairs` list
        # (which skips only `is_absent`) treated them as measurements on both
        # sides and scored them as AGREEMENT. That is the "zero-credit chain node
        # counted as agreement" the step-4 rule forbids: measured in step 1, 68%
        # of Contour nodes carry no curvature landmark at all.
        #
        # ABSENT (never a sentinel constant that could collide with a level) is
        # written, and `matching.structural_similarity` already excludes it from
        # the curvature term's `pairs` -- so an unmeasured slot is excluded from
        # the kernel rather than zero-weighted, no slot is deleted, and the
        # remaining slots keep their full weight.
        from contracts.registries import ABSENT as _ABSENT
        return (tuple(_ABSENT if abs(float(v)) <= _SEQ_ABSENT_EPS
                      else _signed_log_level(float(v), levels, v_ref) for v in s),
                tuple(_signed_continuous(float(v), v_ref) for v in s))

    def total(ts):
        return float(math.fsum(float(v) for v in ts))

    # [M62 / F4] An empty contour (no turns at all) has NO curvature measurement, so EVERY slot
    # abstains -- ABSENT, never the flat median level (levels//2) and never a zero continuous
    # value.  The flat fallback asserted "straight here" for a contour that carries no curvature
    # measurement, which the kernel then scored as AGREEMENT on both sides (the step-4
    # "zero-credit counted as agreement" rule).  ABSENT is excluded from the kernel's `pairs`,
    # so the empty contour contributes nothing rather than a fabricated flat.
    from contracts.registries import ABSENT as _ABSENT
    if len(X) == 0 or len(T) == 0:
        return (tuple([_ABSENT] * n_seq), 0.0,
                tuple([None] * n_seq))
    if periodic:
        views = ((X, T), ((1.0 - X) % 1.0, -T))
        top = max(mags) if len(mags) > 0 else 0
        cands = [c for c, g in enumerate(mags) if g == top] if len(mags) > 0 else [0]
        best = None
        best_cont = None
        best_total = total(T)
        for xs, ts in views:
            for c in cands:
                q, q_cont = encode((xs - xs[c]) % 1.0, ts)
                if best is None or q > best:
                    best = q
                    best_cont = q_cont
                    best_total = total(ts)
        if best is None:
            # [M62 / F4] defensive: no encode was attempted -> no measurement -> ABSENT (see above)
            return (tuple([_ABSENT] * n_seq), best_total,
                    tuple([None] * n_seq))
        return best, best_total, best_cont
    q0, c0 = encode(X, T)
    q1, c1 = encode(1.0 - X, -T)
    if q0 >= q1:
        return q0, total(T), c0
    return q1, total(-T), c1


def _canonical_curvature_sequence(mags, turns, x, periodic: bool = True):
    """Return (encoded_levels, canonical_signed_total_turn_radians)."""
    levels, total_turn, _continuous = _canonical_curvature_measurements(
        mags, turns, x, periodic)
    return levels, total_turn

def _contour_measurements(bins: List[int], closed: bool,
                          pts: Optional[List[Tuple[float, float]]]) -> Dict[str, Any]:
    """The CONTINUOUS measurements behind the CONTOUR slots.

    Every quantity the CONTOUR graded layout declares
    (core.registries.POPULATION_SLOTS["CONTOUR"]) is returned here in the
    units of that layout, next to the coarse bins `_contour_slots` derives
    from them. The lens builds the population from THESE, so the graded
    code and the lookup index always describe the same measurement.
    """
    n = len(bins)
    n_theta = P.ORIENTATION_N_THETA
    unit = math.pi / n_theta
    periodic = bool(closed) and n >= 3

    ang2 = [2.0 * (b + 0.5) * unit for b in bins]
    s2 = math.fsum(math.sin(a) for a in ang2) / n
    c2 = math.fsum(math.cos(a) for a in ang2) / n
    R = math.hypot(s2, c2)
    if R > 1e-9:
        mean_theta = (0.5 * math.atan2(s2, c2)) % math.pi
        mean_bin = int(math.floor(mean_theta * n_theta / math.pi)) % n_theta
    else:
        mean_theta = 0.0
        mean_bin = 0

    circ_var_bin = min(7, int((1.0 - R) * 8.0))

    mags, turns = _contour_turns(bins, periodic, pts)
    x = _turn_positions(n, periodic, pts)
    seq, canonical_total, curv = _canonical_curvature_measurements(
        mags, turns, x, periodic)

    # [B6/FF-18] total bending is sum(|turn|) over the SIGNED turns
    # (radians), not sum(mags)*unit: mags charges a half-cycle jump a
    # pi turn while the turn model records it as 0.0 (axial identity:
    # anti-parallel is the same orientation), so the proxy taxed
    # every half-cycle flip pi radians of bending that never turned.
    total = sum(abs(float(t)) for t in turns)
    total_bin = min(7, int(8.0 * math.log1p(total) / math.log1p(P.CONTOUR_TOTAL_TURN_MAX)))
    # [M60-C / STEP 2] THE CORNER THRESHOLD WAS IN THE WRONG UNITS, so `corners`
    # was ALWAYS 0.
    #
    # `_contour_turns` documents its return: "mags in orientation-bin units, signed
    # turns in radians". A bin-unit magnitude spans 0..n_theta/2 = 0..6 here. The
    # threshold read `P.CONTOUR_CORNER_TURN_FRAC * n_theta`, and that parameter's own
    # declaration (`parameters/_text.py:1538`) defines the quantity as
    # "corner if |turn| > 0.25 * pi" -- 0.7854 RADIANS. Multiplying pi-fractions by a
    # COUNT gave 0.25 * 12 = 3.0 bin units, which no magnitude can exceed, so
    # `corner_count` was constant 0 on every contour of every view (measured: mode
    # share 1.0000 in Topology/m60c_contour_step1.json).
    #
    # The fix converts the bin magnitude to radians (the unit `_contour_turns` uses
    # for `turns`), so the comparison matches the parameter's stated units:
    #     corner  <=>  |turn_radians| > CONTOUR_CORNER_TURN_FRAC * pi
    # And the count must read `turns`, not `mags`: `_contour_turns` records a
    # HALF-CYCLE jump as turn 0.0 (two anti-parallel members are the same AXIAL
    # orientation, so there is no turn to measure) while its `mags` entry is still
    # n_theta/2. Counting magnitudes therefore reports a corner for a turn of
    # exactly zero -- the one case the turn model is most explicit about. The
    # parameter is defined on the TURN, so the turn is what is read.
    corners = sum(1 for r in turns
                  if abs(r) > (P.CONTOUR_CORNER_TURN_FRAC * math.pi))
    chir = max(-1.0, min(1.0, canonical_total / (2.0 * math.pi)))
    chirality_bin = min(7, max(0, int(math.floor((chir + 1.0) * 4.0))))

    return {
        # the arc length, in members (the bin names the quarter count)
        "length": n / 4.0,
        "n": n,
        # the mean AXIAL orientation, in radians over [0, pi)
        "mean_theta": mean_theta,
        "mean_bin": mean_bin,
        # the circular variance of the member orientations, in [0, 1]
        "circ_var": 1.0 - R,
        "circ_var_bin": circ_var_bin,
        # the closure flag (a measurement, not a lookup class)
        "closed": bool(closed),
        # the total turn, log-compressed and normalised to [0, 1]
        "total_turn": (math.log1p(total)
                       / math.log1p(P.CONTOUR_TOTAL_TURN_MAX)),
        "total_bin": total_bin,
        # the corner count (a count of members over the turn threshold)
        "corners": corners,
        # the net signed turn over 2pi, in [-1, 1]
        "chirality": chir,
        "chirality_bin": chirality_bin,
        # the canonical signed curvature sequence, and its CONTINUOUS
        # (signed, log-compressed) counterpart
        "seq": seq,
        "curv": curv,
    }


def _contour_slots_from_measurements(m: Dict[str, Any]) -> Tuple[float, ...]:
    """The coarse CONTOUR bins of an already-computed measurement set."""
    return (
        float(min(7, m["n"] // 4)), float(m["mean_bin"]), float(m["circ_var_bin"]),
        float(1 if m["closed"] else 0), float(m["total_bin"]), float(min(7, m["corners"])),
        float(m["chirality_bin"]),
    ) + tuple(float(q) for q in m["seq"])


def _contour_slots(bins: List[int], closed: bool, pts: Optional[List[Tuple[float, float]]]) -> Tuple[float, ...]:
    return _contour_slots_from_measurements(
        _contour_measurements(bins, closed, pts))

_JUNCTION_CANONICAL_BINS = 64

def qi(v: float, n: int, lo: float = 0.0, hi: float = 1.0) -> float:
    if not math.isfinite(v):
        return float(n // 2)
    u = (min(max(v, lo), hi) - lo) / (hi - lo)
    return float(min(n - 1, int(u * n)))

def qi_circ(v: float, period: float, n: int) -> float:
    return float(int(((v % period) / period) * n) % n)

def texture_richness(det: Optional[Detection]) -> float:
    # [C2] ONE implementation: rich.texture_richness is the guarded
    # accessor (ABSENT/non-finite slots read 0.0, divisor BO_TEXTURE_
    # BIN_MAX).  This local copy fabricated richness from ABSENT slots
    # and is deleted; the name is re-exported for existing readers.
    from fixed_features.rich import texture_richness as _rich_texture_richness
    return _rich_texture_richness(det)

_TINY = 1e-12

def _resample_closed(pts, n: int):
    P_ = np.asarray(pts, np.float64)
    if P_.ndim != 2 or P_.shape[0] < 3 or P_.shape[1] < 2:
        return None
    seg = np.hypot(*(np.roll(P_, -1, axis=0) - P_).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    if tot < _TINY:
        return None
    s = np.linspace(0.0, tot, n, endpoint=False)
    Q = np.concatenate([P_, P_[:1]], axis=0)
    return np.stack([np.interp(s, cum, Q[:, 0]),
                     np.interp(s, cum, Q[:, 1])], axis=1)

def _chamfer(A, B):
    d = np.hypot(A[:, None, 0] - B[None, :, 0],
                 A[:, None, 1] - B[None, :, 1])
    return float(d.min(axis=1).mean())

def contour_self_symmetry(pts):
    R = _resample_closed(pts, P.SYM_RESAMPLE_N)
    if R is None:
        return 0.0, float(P.SYM_AXIS_UNDEFINED_BIN), 0.0
    R = R - R.mean(axis=0)
    rms = math.sqrt(float((R ** 2).sum(axis=1).mean())) + _TINY
    tol = P.SYM_TAU * rms
    scores = []
    for k in range(P.SYM_N_AXES):
        phi = k * math.pi / P.SYM_N_AXES
        c2, s2 = math.cos(2 * phi), math.sin(2 * phi)
        M = np.array([[c2, s2], [s2, -c2]])
        scores.append(max(0.0, 1.0 - _chamfer(R @ M.T, R) / tol))
    best_k = int(np.argmax(scores))
    spread = max(scores) - min(scores)
    axis_bin = (float(P.SYM_AXIS_UNDEFINED_BIN)
                if spread < P.SYM_ISOTROPIC_SPREAD else float(best_k))

    fold = 1
    for k in range(2, 7):
        a = 2 * math.pi / k
        Rk = np.array([[math.cos(a), -math.sin(a)],
                       [math.sin(a), math.cos(a)]])
        if max(0.0, 1.0 - _chamfer(R @ Rk.T, R) / tol) >= P.SYM_FOLD_THRESHOLD:
            fold = k
    return float(qi(max(scores), 8)), float(axis_bin), float(fold - 1)

def _arm_tangent_stats(
    j: int,
    hub_idx: int,
    G_j: Any,
    orient_dets: List[Detection],
    CONTINUITY_NBR: Optional[Dict[int, Set[int]]] = None,
) -> Tuple[int, float]:
    """Support and doubled-angle concentration of the oriented segments on an arm.

    [B21] Support = how many ORIENTATION_CONTINUITY segments the arm is made
    of; sharpness = how well those segments agree in direction (doubled-angle
    resultant, because orientation is axial).
    """
    members = {j} | set((CONTINUITY_NBR or {}).get(j, ()))
    ang2 = []
    for m in members:
        if m >= len(orient_dets):
            continue
        q = orient_dets[m].sigma.quantized
        if len(q) < 1:
            continue
        # [U25 LEAD 4 / V4] THE SHARED FAMILY READER (see the JunctionLens arm
        # filter): the doubled-angle concentration uses the signature's own
        # orientation family, not bin arithmetic over ORIENTATION_N_THETA.
        # orientation_theta_radians already returns the bar/segment tangent
        # (the Gabor bank's channel theta is the bar axis); no +pi/2 rotation.
        tan = orientation_theta_radians(orient_dets[m].sigma)
        ang2.append(2.0 * tan)
    if not ang2:
        return 0, 0.0
    s = sum(math.sin(a) for a in ang2) / len(ang2)
    c = sum(math.cos(a) for a in ang2) / len(ang2)
    return len(ang2), min(1.0, math.hypot(s, c))

def _collect_continuity_neighbours(
    concept_graph: Any,
    orient_dets: List[Detection],
    det_to_nid: Dict[int, int],
    anchor_positions: Dict[Any, Tuple[float, ...]],
    junction_radius: float,
    grid: Dict[Tuple[int, ...], List[int]],
) -> Dict[int, Set[int]]:
    """Builds instance-level neighbor lookup over outward ORIENTATION_CONTINUITY edges."""
    continuity_nbr: Dict[int, Set[int]] = defaultdict(set)
    if not concept_graph or not orient_dets or not det_to_nid:
        return continuity_nbr

    pattern_continuity: Set[Tuple[int, int]] = set()
    for nid in set(det_to_nid.values()):
        for edge in concept_graph.get_outgoing_edges(nid):
            if edge.edge_type == EdgeType.ORIENTATION_CONTINUITY:
                pattern_continuity.add((nid, edge.child))
                pattern_continuity.add((edge.child, nid))
        for edge in concept_graph.get_incoming_edges(nid):
            if edge.edge_type == EdgeType.ORIENTATION_CONTINUITY:
                pattern_continuity.add((edge.parent, nid))
                pattern_continuity.add((nid, edge.parent))

    for cell, indices in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbor_cell = (cell[0] + dx, cell[1] + dy)
                for j in grid.get(neighbor_cell, []):
                    for i in indices:
                        if i >= j:
                            continue
                        nid_i = det_to_nid.get(i)
                        nid_j = det_to_nid.get(j)
                        if nid_i is None or nid_j is None:
                            continue
                        if (nid_i, nid_j) not in pattern_continuity:
                            continue
                        pos_i = anchor_positions.get(orient_dets[i].alpha)
                        pos_j = anchor_positions.get(orient_dets[j].alpha)
                        if not pos_i or not pos_j or len(pos_i) < 2 or len(pos_j) < 2:
                            continue
                        if _pos_dist(pos_i, pos_j) <= junction_radius:
                            continuity_nbr[i].add(j)
                            continuity_nbr[j].add(i)
    return continuity_nbr

def _envelope_cov(env: np.ndarray) -> np.ndarray:
    # [C2] delegate to rich._envelope_cov (the one implementation;
    # identical arithmetic, _TINY = 1e-12 both sides).
    from fixed_features.rich import _envelope_cov as _rich_envelope_cov
    return _rich_envelope_cov(env)

def compute_endstopped_map(
    Eg: np.ndarray,
    thetas: Sequence[float],
    sfs: Sequence[float],
    prep: Optional[Dict[str, Any]] = None,
    kappa: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V1/V2 Continuous Length-Tuned Hypercomplex Filter.
    Hubel & Wiesel (1965); Dobbins, Zucker & Cynader (1987).

    Continuous length tuning: evaluates center length L_opt against
    extended inhibitory end-zones (2.2 * L_opt).
    """
    from scipy import ndimage
    nt, nsf, H, W = Eg.shape
    rel_s = np.zeros_like(Eg)
    rel_d = np.zeros_like(Eg)
    side = np.zeros(Eg.shape, dtype=np.int8)

    for it, th in enumerate(thetas):
        ay, ax = math.sin(th), math.cos(th)

        for isf in range(nsf):
            if sfs[isf] <= 0:
                continue

            # [B7] no 0.05 sf floor: a fine band (sf < 0.05) used to be
            # silently treated as sf = 0.05, shrinking its flank; the
            # band's own sf denominates (positivity guarded above).
            sx = P.GABOR_SIGMA_X_FRAC / max(float(sfs[isf]), 1e-6)
            L_opt = max(1.5, kappa * sx)
            L_long = L_opt * 2.2

            c = Eg[it, isf]

            # Receptive field center vs end-zone flank shifts
            f_pos_opt = ndimage.shift(c, (ay * L_opt, ax * L_opt), order=1, mode="nearest")
            f_neg_opt = ndimage.shift(c, (-ay * L_opt, -ax * L_opt), order=1, mode="nearest")
            f_pos_long = ndimage.shift(c, (ay * L_long, ax * L_long), order=1, mode="nearest")
            f_neg_long = ndimage.shift(c, (-ay * L_long, -ax * L_long), order=1, mode="nearest")

            denom = c + P.ENDSTOP_EPS

            # Continuous suppression index
            supp_pos = np.maximum(0.0, c - f_pos_long) / denom
            supp_neg = np.maximum(0.0, c - f_neg_long) / denom
            double_supp = np.maximum(0.0, c - np.maximum(f_pos_long, f_neg_long)) / denom

            rel_s[it, isf] = np.maximum(supp_pos, supp_neg)
            rel_d[it, isf] = double_supp
            side[it, isf] = np.where(f_neg_opt < f_pos_opt, 1, -1)

    return rel_s, rel_d, side


def _endstopped_fp(Eg, thetas, kappa):
    """[A7/FF-22a] Parameter/content fingerprint for the endstopped-map
    memo: (kappa, double-ratio, thetas, Eg shape/dtype/content hash).
    The memo previously keyed on the observation alone, so a kappa /
    bank / energy change silently reused the stale map."""
    import hashlib as _hl
    _a = np.ascontiguousarray(np.asarray(Eg))
    return (float(kappa), float(P.ENDSTOP_DOUBLE_RATIO),
            tuple(float(t) for t in thetas), _a.shape, _a.dtype.str,
            _hl.blake2b(_a.tobytes(), digest_size=16).digest())


def endstopped_map_for(observation):
    """[U30 R-D3] The endstopped evidence for the chord gate, once per
    observation, memoised on the observation.

    Returns (rel_best, side, thetas, eg) where:
      rel_best : (n_theta, n_sf, H, W) float32  — the endstopped MAP at its
          matched channel (max(rel_s, rel_d) per the EndStoppedLens
          convention).  THIS is the evidence plane.  NOT field["complex"],
          NOT field["endstop"] (the ratio), NOT the field peak flag.
      side       : (n_theta, n_sf, H, W) int8 — the map's open-side sign
          (see compute_endstopped_map); the direction condition reads it.
      thetas     : list[float] — the channel axis angle per index (the
          bank's own it * pi / n_theta convention for the default bank).
      eg         : (n_theta, n_sf, H, W) float32 — the observation's Gabor
          complex cache, passed through so the chord gate can apply the
          lens's energy gate exactly as the lens does; never used as
          evidence itself.

    Returns None when the observation exposes no Gabor complex cache
    (region-construction path) or the map cannot be computed — the chord
    gate then abstains everywhere (no rejections), which is the
    subtractive-only contract.
    """
    if observation is None:
        return None
    Eg = getattr(observation, "_gabor_complex", None)
    thetas = getattr(observation, "_gabor_thetas", None)
    sfs_l = getattr(observation, "_gabor_sfs", None)
    cached = getattr(observation, "_endstopped_map_cache", None)
    _fp = None
    if cached is not None:
        # [A7] honour the memo only when the fingerprint matches the
        # current bank/energy/parameters (or cannot be computed
        # because the observation no longer exposes them -- legacy
        # trust path for region-built doubles).
        if Eg is None or thetas is None:
            return cached
        _fp = _endstopped_fp(Eg, thetas, P.ENDSTOP_FLANK_KAPPA)
        if getattr(observation, "_endstopped_map_fp", None) == _fp:
            return cached
    if Eg is None or thetas is None or sfs_l is None:
        return None
    if _fp is None:
        _fp = _endstopped_fp(Eg, thetas, P.ENDSTOP_FLANK_KAPPA)
    rel_s, rel_d, side = compute_endstopped_map(
        Eg, thetas, sfs_l, kappa=P.ENDSTOP_FLANK_KAPPA)
    rel_best = np.where(rel_d >= P.ENDSTOP_DOUBLE_RATIO * rel_s,
                        rel_d, rel_s)
    out = (np.ascontiguousarray(rel_best),
           np.ascontiguousarray(side),
           list(thetas),
           np.ascontiguousarray(Eg))
    try:
        observation._endstopped_map_fp = _fp
        observation._endstopped_map_cache = out
        # [A4] the lens also needs the uncombined planes (strength is
        # their max, ends==0 their ratio test); stash them alongside
        # without changing the public 4-tuple contract.
        observation._endstopped_rel_cache = (
            np.ascontiguousarray(rel_s), np.ascontiguousarray(rel_d))
    except (AttributeError, TypeError):
        pass
    return out

_TIE_MIN_COS = 0.25

def _oriented_tangents(
    bins: Sequence[float],
    pts: Sequence[Tuple[float, float]],
    periodic: bool,
) -> List[Optional[Tuple[float, float]]]:
    n = len(bins)
    unit = math.pi / float(P.ORIENTATION_N_THETA)
    out: List[Optional[Tuple[float, float]]] = []
    for i in range(n):
        if periodic:
            a, b = pts[(i - 1) % n], pts[(i + 1) % n]
        else:
            a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        cx, cy = b[0] - a[0], b[1] - a[1]
        cn = math.hypot(cx, cy)
        # ORIENTATION_SEGMENT / ORIENTATION_GABOR bins are already bar
        # tangents (filters._gabor_kernel); no carrier_to_tangent rotation.
        tang_th = (float(bins[i]) + 0.5) * unit
        tx, ty = math.cos(tang_th), math.sin(tang_th)
        dot = cx * tx + cy * ty
        if cn < 1e-6 or abs(dot) < _TIE_MIN_COS * cn:
            out.append(None)
        else:
            sgn = 1.0 if dot > 0 else -1.0
            out.append((sgn * tx, sgn * ty))
    return out

CURVATURE_TEMPLATES = [
    ("convex",       [ 1.0,  0.8,  0.6,  0.4,  0.2]),
    ("concave",      [-1.0, -0.8, -0.6, -0.4, -0.2]),
    ("saddle",       [ 1.0,  0.5, -0.2, -0.6, -0.9]),
    ("s_curve",      [ 1.0,  0.6,  0.0, -0.6, -1.0]),
    ("spiral_cw",    [ 0.2,  0.5,  0.8,  0.9,  1.0]),
    ("spiral_ccw",   [-0.2, -0.5, -0.8, -0.9, -1.0]),
    ("corner_n",     [ 0.0,  0.0,  1.0,  0.0,  0.0]),
    ("corner_e",     [ 1.0,  0.7,  0.0,  0.0,  0.0]),
    ("corner_s",     [ 0.0,  0.0, -1.0,  0.0,  0.0]),
    ("corner_w",     [ 0.0,  0.0,  0.0,  0.7,  1.0]),
    ("t_shape",      [ 0.5,  0.5,  1.0,  0.5,  0.5]),
    ("y_shape",      [-0.5, -0.5, -1.0, -0.5, -0.5]),
]

def sample_curvature_profile(contour_det, anchor_positions, n=5):
    """Sample a signed, max-normalized curvature profile along a contour.

    Anchors come from the contour detection's member roles; the profile is
    arc-length resampled to n points (menger curvature at interior points).
    """
    anchors = _extract_member_anchors(contour_det)
    # [B1/FF-1] role-tuple anchors vs id-keyed map: fall back to the
    # unwrapped member anchor (same rule as v4._member_anchor,
    # replicated here to avoid the v4<->derived_common cycle).
    def _unwrap(_a):
        if (isinstance(_a, tuple) and len(_a) == 4
                and isinstance(_a[0], int) and isinstance(_a[1], int)
                and isinstance(_a[2], int)):
            return _a[0]
        return _a
    pts = []
    for _a in anchors:
        if _a in anchor_positions:
            pts.append(anchor_positions[_a])
        elif _unwrap(_a) in anchor_positions:
            pts.append(anchor_positions[_unwrap(_a)])
    if len(pts) < 3:
        return np.zeros(n, dtype=np.float32)
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(
            cum[-1]
            + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        )
    total = cum[-1]
    if total < 1e-6:
        return np.zeros(n, dtype=np.float32)
    sample_arcs = np.linspace(0, total, n)
    sampled = []
    j = 0
    for arc in sample_arcs:
        while j < len(cum) - 1 and cum[j + 1] < arc:
            j += 1
        if j >= len(cum) - 1:
            sampled.append(pts[-1])
        else:
            t = (arc - cum[j]) / (cum[j + 1] - cum[j] + 1e-9)
            sampled.append(
                (
                    pts[j][0] + t * (pts[j + 1][0] - pts[j][0]),
                    pts[j][1] + t * (pts[j + 1][1] - pts[j][1]),
                )
            )
    curv = np.zeros(n, dtype=np.float32)
    for i in range(1, n - 1):
        p0, p1, p2 = sampled[i - 1], sampled[i], sampled[i + 1]
        a = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        b = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        c = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
        if a < 1e-6 or b < 1e-6 or c < 1e-6:
            continue
        cross = (
            (p1[0] - p0[0]) * (p2[1] - p1[1])
            - (p1[1] - p0[1]) * (p2[0] - p1[0])
        )
        area2 = abs(cross)
        if a * b * c < 1e-6:
            continue
        kappa = 2.0 * area2 / (a * b * c)
        curv[i] = math.copysign(kappa, cross)
    m = np.abs(curv).max()
    if m > 1e-6:
        curv = curv / m
    return curv.astype(np.float32)

def match_templates(profile):
    """Score a curvature profile against CURVATURE_TEMPLATES.

    Returns (best_index, best_score, softmax_population).
    """
    scores = np.zeros(len(CURVATURE_TEMPLATES), dtype=np.float32)
    for i, (_, tmpl) in enumerate(CURVATURE_TEMPLATES):
        scores[i] = float(
            np.dot(profile, np.array(tmpl, dtype=np.float32)) / 5.0
        )
    exp_s = np.exp((scores - scores.max()) / 0.2)
    pop = exp_s / (exp_s.sum() + 1e-9)
    best = int(np.argmax(scores))
    return best, float(scores[best]), pop



def polyline_shape_descriptor(poly, observation, closed: bool = True):
    """Shared RegionShape/HolisticShape descriptor; preserve binning order.

    `closed` says whether the polyline is a ring: it selects the periodic
    curvature encoding and whether the walk wraps. A closing edge is only
    real for a ring, so an open walk is not given spurious wrap turns.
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
    arc_x = [0.0] * n_pts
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
        arc_x[i] = _arc
        bin_idx = int(
            math.floor(
                (theta + math.pi) / (2 * math.pi) * P.REGION_SHAPE_CURV_BINS
            )
        )
        bin_idx = min(P.REGION_SHAPE_CURV_BINS - 1, max(0, bin_idx))
        L_local = (math.hypot(v1x, v1y) + math.hypot(v2x, v2y)) / 2.0
        # [Audit] on an OPEN polyline the clamped endpoints have a
        # zero neighbour vector (theta == 0 by construction): their
        # arc weight must not pollute the curvature histogram.  The
        # turn/arc sequences below still need every i, endpoints
        # included -- only the histogram accumulation is guarded.
        if periodic or 0 < i < n_pts - 1:
            hist[bin_idx] += L_local
        _arc += L_local

    total_L = sum(hist)
    if total_L > 1e-6:
        hist = [h / total_L for h in hist]
    hist_bins = tuple(
        float(qi(math.sqrt(h), P.REGION_SHAPE_HIST_LEVELS, 0.0, 1.0))
        for h in hist
    )

    img_area = _image_area(observation)
    area_norm = math.log10(max(area / img_area, 1e-6))
    area_bin = float(qi(area_norm, P.REGION_SHAPE_AREA_BINS, -6.0, 0.0))

    _prof_turns = [turns[i] for i in range(n_pts)]
    _curv_unit = math.pi / max(1, getattr(P, "CONTOUR_SEQ_LEVELS", 9) - 1)
    total_arc = max(_arc, 1e-6)
    arc_x_norm = [a / total_arc for a in arc_x]
    _seq, _total = _canonical_curvature_sequence(
        [int(round(abs(t_) / _curv_unit)) for t_ in _prof_turns],
        _prof_turns,
        arc_x_norm,
        periodic=periodic,
    )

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
        # straight / collinear points: maximal elongation, not a circle
        elong = 1e6
    else:
        elong = 1.0
    elong_norm = min(1.0, (elong - 1.0) / 4.0)
    elong_bin = min(7.0, math.floor(elong_norm * P.REGION_SHAPE_ASPECT_BINS))
    sym_bin, axis_bin, fold_bin = contour_self_symmetry(poly)
    return hist_bins, area_bin, elong_bin, sym_bin, axis_bin, fold_bin, _seq


# --------------------------------------------------------------------------
# [W1] Entity source: chain-derived field regions, or the segmenter's.
#
# The Shape/identity lenses used to iterate observation.entity_indices and
# read a segmenter polyline per entity. With the segmenter removed they have
# nothing to iterate. This returns the same two things -- an iterable of
# entity anchors and a polyline accessor -- from whichever source is enabled,
# so a lens body needs no knowledge of which produced them.
#
# Neural analogue: a closed contour in V2/V4 acts as a figure and acquires
# surface properties; the field-derived entity is that figure.

```

### `fixed_features/filters.py:1-623`

```python
"""Retinal, opponent-colour and oriented receptive-field filters."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve as fftconvolve
from scipy.ndimage import convolve as nd_convolve
from scipy.fft import next_fast_len
import math
from dataclasses import dataclass, field
from typing import Any
import contracts._text as P

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover - cv2 is a hard env dependency
    _cv2 = None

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

#: [A5] defined above first use (was at module bottom, line ~464).
_TINY = 1e-12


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
                or _max_gt_1p5(rgb3)):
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

def _max_gt_1p5(arr) -> bool:
    """[A7/FF-22a] True when a float array's scale is 0..255, not [0, 1].

    Empty arrays never need scaling; NaN pixels must not suppress it
    (``float(arr.max())`` is NaN -> False, leaving a 0..255 frame
    unscaled), so the max is taken with nanmax.  An all-NaN array
    reads False (nothing to scale)."""
    a = np.asarray(arr)
    if a.size == 0:
        return False
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        try:
            m = float(np.nanmax(a))
        except (ValueError, TypeError):
            return False
    return bool(m > 1.5)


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
    if _max_gt_1p5(arr):
        arr = arr / 255.0
    return arr


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Inverse of ``srgb_to_linear`` (standard sRGB electro-optical transfer)."""
    lin = np.asarray(lin, dtype=np.float64)
    return np.where(lin <= 0.0031308, 12.92 * lin,
                    1.055 * np.power(np.clip(lin, 0.0, None), 1.0 / 2.4) - 0.055)


#: [R5/FF-20] linear clip ceiling for illuminant candidacy --
#: MUST match channels_placemap.placemap_v2_precompute.V2_CLIP_MAX
#: (kept local: fixed_features does not import channels_placemap).
_ILLUM_CLIP_MAX = 0.985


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

    #: [R5/FF-20] clipped pixels (any linear channel >= the clip
    #: ceiling, mirroring placemap_v2_precompute.V2_CLIP_MAX) are not
    #: illuminant evidence: a saturated coloured specular highlight
    #: otherwise wins the brightest-pixel selection and tints the
    #: estimate.  placemap's border illuminant already excludes
    #: them (_illuminant_valid_mask); the front-end estimate now
    #: agrees.  k stays sized on the full frame and the pool is
    #: filled by luminance rank, so highlight-free frames select
    #: identically; an all-clipped frame falls back to the
    #: unfiltered selection below.
    _pool = lin.max(axis=-1) < _ILLUM_CLIP_MAX
    if _pool.any():
        flat = np.where(_pool, lum, -np.inf).flatten()
    else:
        flat = lum.flatten()
    k = max(1, int(len(flat) * top_frac))
    thresh = np.partition(flat, -k)[-k]
    mask = lum >= thresh
    if _pool.any():
        mask = mask & _pool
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

    [D5/FF-20] Alignment re-verified end-to-end (the Build F3 repair
    above is the fix; no further change): the illuminant is estimated
    in linear light and max-normalised, the division happens in
    linear light, and the re-encoded sRGB feeds opponent_channels'
    decode.  Measured: exact identity on neutral grey (max err 0.0),
    and a warm cast is estimated at its linear illuminant and
    corrected to neutral.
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
        if _max_gt_1p5(a):
            a = a / 255.0
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 3 and a.shape[-1] >= 3:
        lin = srgb_to_linear(a[..., :3])
        y = (lin[..., 0] * BT709_Y[0] + lin[..., 1] * BT709_Y[1]
             + lin[..., 2] * BT709_Y[2])
    elif a.ndim == 3:
        y = srgb_to_linear(a[..., 0])
    else:
        y = srgb_to_linear(a)
    #: [M39B / item 6c] ONE SWITCH, ONE OTHER GREY, AND IT IS NOT RUN UNTIL THE READ.
    #: `linear_grey` is the single definition every caller shares; `GREY_FORM` names the
    #: transfer applied to the luminance, and it defaults to "linear" -- the shipped
    #: reading.  "lstar" is the perceptual (CIE L*, on the 0..1 scale) reading, declared
    #: here so arm D of the read is one flag and not a second copy of this function.
    #: Nothing runs it before step 7: the pinned scores are measured under "linear".
    #: [A5] the switch now applies AFTER merging the 2D/3D paths, so a 2D
    #: grey frame and its equal-channel 3D twin read identically under
    #: GREY_FORM="lstar" (previously only the 3D branch transferred).
    import contracts._text as _P
    if str(getattr(_P, "GREY_FORM", "linear")).lower() in ("lstar", "l*"):
        y = np.where(y > 216.0 / 24389.0,
                     116.0 * np.cbrt(y) - 16.0,
                     y * 24389.0 / 27.0) / 100.0
    return np.asarray(y, dtype=np.float32)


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
    if arr.dtype == np.uint8 or np.issubdtype(arr.dtype, np.integer) or _max_gt_1p5(arr):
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
    #: [Speedup Step 2] precomputed per-kernel convolution prep:
    #: (shape_key, {(it,isf,ip): (cv2_kernel|None, fallback_kernel)}).
    #: cv2_kernel is the cropped, flipped, contiguous float32 kernel
    #: ready for cv2.filter2D (odd sizes only); fallback_kernel is
    #: exactly what the legacy _conv2d received (cropped view when
    #: the symmetric-crop condition holds, else the full kernel).
    cropped: Any = field(default=None, repr=False, compare=False)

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
        bank = cls(
            kernels=padded,
            theta=np.array(
                [k * math.pi / n_theta for k in range(n_theta)],
                dtype=np.float32,
            ),
            sf=sfs.astype(np.float32),
        )
        return bank

def _crop_kernel(k):
    """Legacy symmetric-crop view of one padded bank kernel.

    Returns the cropped view when the bank's own centring makes the
    zero flanks symmetric (equal offsets both sides, odd extents) --
    the exact condition compute_responses always applied -- else
    the full kernel.  Zero rows/cols contribute nothing either way.
    """
    _kh, _kw = k.shape
    _nzr = np.nonzero(np.any(k != 0.0, axis=1))[0]
    _nzc = np.nonzero(np.any(k != 0.0, axis=0))[0]
    if _nzr.size and _nzc.size:
        _r0, _r1 = int(_nzr[0]), int(_nzr[-1]) + 1
        _c0, _c1 = int(_nzc[0]), int(_nzc[-1]) + 1
        if (_r0 == _kh - _r1 and _c0 == _kw - _c1
                and (_r1 - _r0) % 2 == 1 and (_c1 - _c0) % 2 == 1):
            return k[_r0:_r1, _c0:_c1]
    return k


def _prepare_bank_kernels(kernels):
    """[Speedup Step 2] ONCE per bank: cropped+flipped cv2 kernels.

    Replaces the per-response np.nonzero crop scan (1,440 scans per
    10 frames) and the per-call kernel flip with a cached prep dict.
    cv2.filter2D correlates, scipy.ndimage.convolve convolves, so
    the stored kernel is pre-flipped; BORDER_REFLECT is exactly
    scipy mode="reflect" (verified bit-identical on the direct
    path, <=1e-6 vs the FFT path).  Even-sized kernels keep the
    legacy scipy/FFT path (cv2 anchor centring differs there).
    """
    nt, nsf, nph = kernels.shape[:3]
    prep = {}
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                _kc = _crop_kernel(np.asarray(kernels[it, isf, ip]))
                if (_cv2 is not None and _kc.shape[0] % 2 == 1
                        and _kc.shape[1] % 2 == 1
                        and _kc.dtype == np.float32):
                    _cv2k = np.ascontiguousarray(
                        _kc[::-1, ::-1], dtype=np.float32)
                else:
                    _cv2k = None
                prep[(it, isf, ip)] = (_cv2k, _kc)
    return (tuple(kernels.shape), prep)


def _bank_prep(bank):
    prep = getattr(bank, "cropped", None)
    if prep is not None and prep[0] == tuple(np.asarray(bank.kernels).shape):
        return prep[1]
    prep = _prepare_bank_kernels(np.asarray(bank.kernels))
    try:
        object.__setattr__(bank, "cropped", prep)
    except Exception:
        pass
    return prep[1]


def _conv2d(img, kernel):
    """Same-size convolution under ONE padding convention (reflect/symmetric).

    [Speedup Step 2] odd-sized float32 kernels on float32/float64
    images run through cv2.filter2D (correlation with the flipped
    kernel == convolution; BORDER_REFLECT == scipy "reflect").
    Large odd kernels previously took the manual symmetric-pad +
    fftconvolve path; cv2 measured faster AND within 1e-6 of it.
    Even-sized kernels and exotic dtypes keep the exact legacy
    scipy/FFT paths below (cv2's even-kernel anchor differs).
    """
    kernel = np.asarray(kernel)
    if (_cv2 is not None and kernel.shape[0] % 2 == 1
            and kernel.shape[1] % 2 == 1
            and kernel.dtype == np.float32
            and np.asarray(img).dtype in (np.float32, np.float64)):
        _kf = np.ascontiguousarray(kernel[::-1, ::-1],
                                    dtype=np.float32)
        return _cv2.filter2D(np.asarray(img), -1, _kf,
                             borderType=_cv2.BORDER_REFLECT
                             ).astype(np.float32)
    # [A7/FF-22a] BOTH dims gate the FFT path and pad independently:
    # a non-square kernel took its padding from shape[0] alone and
    # thresholded on rows only, misaligning the valid-mode output.
    if (kernel.shape[0] <= P.FFT_KERNEL_THRESHOLD
            and kernel.shape[1] <= P.FFT_KERNEL_THRESHOLD):
        return nd_convolve(img, kernel, mode="reflect").astype(np.float32)
    ph = int(kernel.shape[0]) // 2
    pw = int(kernel.shape[1]) // 2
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
    img_arr = np.asarray(img)
    _prep = _bank_prep(bank)
    _fast = _cv2 is not None and img_arr.dtype in (np.float32, np.float64)
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                # [Speedup Step 2] cached cropped/flipped kernels,
                # prepared ONCE per bank (see _prepare_bank_kernels);
                # the convolution itself is numerically the legacy
                # reflect convolution (parity < 1e-5, tests pin it).
                _cv2k, _kc = _prep[(it, isf, ip)]
                if _fast and _cv2k is not None:
                    simple[it, isf, ip] = _cv2.filter2D(
                        img_arr, -1, _cv2k,
                        borderType=_cv2.BORDER_REFLECT)
                else:
                    simple[it, isf, ip] = _conv2d(img, _kc)
    complex_ = np.sqrt(simple[:, :, 0] ** 2 + simple[:, :, 1] ** 2)
    phase = np.arctan2(simple[:, :, 1], simple[:, :, 0])
    return {"simple": simple, "complex": complex_, "phase": phase}


```

### `fixed_features/frontend.py:1-104`

```python
"""Read both the dense field and graph evidence from one RGB snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import contracts._text as P
from fixed_features.build import ImageGraph, without_classes
from fixed_features.cache import get_or_build
from fixed_features.local_difference import DenseField, dense_settings_key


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
    from fixed_features.local_difference import dense_field

    with Image.open(BytesIO(encoded)) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    if size is not None:
        rgb = _resize_width(rgb, int(size))
    fields = ViewFields(rgb, dense_field(rgb))
    #: [A1] the LRU master must be immutable: no caller mutates dense
    #: maps in place (verified by grep), so write-protect the shared
    #: arrays once; load_fields copies the containers per call.
    fields.image.setflags(write=False)
    for _arr in fields.dense.maps.values():
        if isinstance(_arr, np.ndarray):
            _arr.setflags(write=False)
    return fields


def _copy_fields(fields: ViewFields) -> ViewFields:
    """Container copy of cached fields (arrays shared, read-only)."""
    import copy as _copy

    dense = _copy.copy(fields.dense)
    dense.maps = dict(fields.dense.maps)
    dense.stats = dict(fields.dense.stats)
    return ViewFields(fields.image, dense)


def load_fields(path: str | Path, size: int | None = None) -> ViewFields:
    """Read pixels and their dense field, without building a graph.

    [Build P] `size` (optional working width in px) resizes the
    decoded pixels BEFORE the dense field is computed, so every
    downstream coordinate (field nodes, graph anchors, placemap
    places) lives in the resized frame consistently.  `size=None`
    (default) or an image already at `size` px wide is
    bit-identical to the historical native-res path."""
    return _copy_fields(_fields(Path(path).read_bytes(),
                                 dense_settings_key(), size))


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

### `fixed_features/higher.py:1-191`

```python
"""Dispatch for the declared higher perceptual lens tier."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from contracts.types import Detection
from fixed_features.observation import make_signature_provider
from fixed_features.derived_common import LENS_DECLARATION_BY_NAME
from fixed_features.v2 import BorderOwnershipLens, ContourLens, JunctionLens, TextureBoundaryLens
from fixed_features.v4 import CurveComplexLens, IllusoryContourLens, RegionShapeLens, SurfaceLens
from fixed_features.derived_base import EndStoppedLens


# [P0-1] HOW EACH LENS'S OUTPUT ENTERS THE SHARED DETECTION DICT.
#
# The canonical order every reader of the dict sees is the detection sort
# key. The V1/V2 lenses' outputs are sorted before they enter the dict; the
# ONE-ROUTE group (EndStopped, RegionShape, Polarity, TextureBoundary)
# enters in the lens's own order, which is what it always did. The
# declaration table says what each lens READS; this table says how its
# output is ORDERED, and the two are different facts.
_HIGHER_LENS_OUTPUT_SORTED: Dict[str, bool] = {
    "Peak": True,
    "Chain": True,
    "BorderOwnership": True,
    "Surface": True,
    "Contour": True,
    "Junction": True,
    "Corner": True,
    "EndStopped": False,
    "RegionShape": False,
    "Polarity": False,
    "TextureBoundary": False,
    "IllusoryContour": True,
    "CurveComplex": False,
}


class HigherLensRunner:
    """Shared dispatch for the episode pipeline and the single-view builder."""

    def _run_higher_lens(
        self,
        name: str,
        t: int,
        cg: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        current_detections_by_k: Dict[str, List[Detection]],
        extraction_scale: float,
        observation: Any,
    ) -> List[Detection]:
        """Run ONE higher lens with the arguments it has always been given.

        The dispatch is per lens because the CALLS differ (some lenses take
        the whole detection dict, some a named subset; some read the
        observation, some do not; the V1/V2 lenses take the providers'
        signature provider and the field lenses the floor's). The ORDER of
        the calls is NOT decided here: it is derived from the declared
        inputs (see `declared_lens_order`).
        """
        lens = getattr(self, LENS_DECLARATION_BY_NAME[name].attribute)
        by_k = current_detections_by_k
        if name == "Peak":
            return lens.step(
                t, cg, self.signature_provider,
                anchor_positions, None, {},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name == "Chain":
            return lens.step(
                t, cg, self.signature_provider,
                anchor_positions, None,
                {"Orientation": by_k.get("Orientation", [])},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name == "BorderOwnership":
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                dict(by_k), extraction_scale,
                observation=observation,
            )
        if name == "Surface":
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                {
                    "Boundary": by_k.get("Boundary", []),
                    "BorderOwnership": by_k.get("BorderOwnership", []),
                    "Color": by_k.get("Color", []),
                    "Texture": by_k.get("Texture", []),
                    # [A] the surface is a property of a FRAGMENT, so the
                    # lens must see the chains.
                    "PEAK_CHAIN": by_k.get("PEAK_CHAIN", []),
                },
                extraction_scale=extraction_scale,
                # [A] without the observation the lens has no image plane,
                # so every material slot falls back to the emitter's
                # constant zero.
                observation=observation,
            )
        if name == "Contour":
            return lens.step(
                t, cg, self.signature_provider,
                anchor_positions, None,
                {
                    "Orientation": by_k.get("Orientation", []),
                    # [U21 LEAD 1] the family the continuity edges join
                    "OrientationPol": by_k.get("OrientationPol", []),
                    "BorderOwnership": by_k.get("BorderOwnership", []),
                    # [U20 LEAD 2] the field spine, for the identity mapping
                    "PEAK_CHAIN": by_k.get("PEAK_CHAIN", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "Junction":
            return lens.step(
                t, cg, self.signature_provider,
                anchor_positions, None,
                {
                    "Orientation": by_k.get("Orientation", []),
                    # [U21 LEAD 1] the family its pattern edges join
                    "OrientationPol": by_k.get("OrientationPol", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "Corner":
            return lens.step(
                t, cg, self.signature_provider,
                anchor_positions, None,
                {"PEAK_CHAIN": list(by_k.get("PEAK_CHAIN", []))},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name in ("EndStopped", "RegionShape", "Polarity",
                    "TextureBoundary"):   # (its ColorBoundary role steps with it)
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                dict(by_k),
                extraction_scale=extraction_scale,
                envelope_mask=None,
                observation=observation,
            )
        if name == "IllusoryContour":
            return lens.step(
                t, cg, self.signature_provider,
                anchor_positions, None,
                {
                    "EndStopped": by_k.get("EndStopped", []),
                    "Termination": by_k.get("Termination", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "CurveComplex":
            return lens.step(
                t, cg, self.signature_provider,
                anchor_positions, None,
                {
                    "Contour": by_k.get("Contour", []),
                    "Junction": by_k.get("Junction", []),
                },
                extraction_scale=extraction_scale,
            )
        raise ValueError(f"unknown higher lens {name!r}")


class HigherLensTier(HigherLensRunner):
    """Own the lenses for an independent view graph."""

    def __init__(self, cg):
        from fixed_features.base import PolarityLens
        from fixed_features.chain_lens import ChainLens
        from fixed_features.corner_lens import CornerLens
        from fixed_features.peak_lens import PeakLens

        self.concept_graph = cg
        self.signature_provider = make_signature_provider(cg)
        self.border_ownership_lens = BorderOwnershipLens()
        self.surface_lens = SurfaceLens()
        self.contour_lens = ContourLens()
        self.junction_lens = JunctionLens()
        self.peak_lens = PeakLens()
        self.chain_lens = ChainLens()
        self.corner_lens = CornerLens()
        self.illusory_contour_lens = IllusoryContourLens()
        self.curve_complex_lens = CurveComplexLens()
        self.region_shape_lens = RegionShapeLens()
        self.polarity_lens = PolarityLens()
        self.endstopped_lens = EndStoppedLens()
        self.texture_boundary_lens = TextureBoundaryLens()

```
