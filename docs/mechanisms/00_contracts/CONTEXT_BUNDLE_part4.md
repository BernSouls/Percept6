### `core/slots.py:1-371`

```python
"""core/slots.py -- the ONE registry-driven accessor for signature slots.

WHY THIS EXISTS.  Every signature class' slots used to be addressed by
POSITION: `sig.quantized[3]`.  A reader could not say WHAT it was reading,
the writer could not say what it was writing, and a silent slot reorder
inside an emitter changed the meaning of every stored memory with no
error anywhere.  The codebase already had the cure for the analogous
problem in the EDGE domain (core/schema.py's edge unit table) and in the
POPULATION_AXES layout (which names the graded axes of 22 classes), but
the node-side bins had no name table at all.

THE CONTRACT.

  * A class' slot names live in SLOT_NAMES, keyed by the class' `class_`
    string, in SLOT ORDER.
  * A reader asks for a NAME.  `slot_value(sig, "COLOR", "hue")`.
  * A writer asks for a NAME too, and the emitter registry test
    (tests/core/test_named_slots_contract.py) fails the build if a
    registered class is read by a raw integer index anywhere outside this
    module.

THE TABLE is assembled from three sources, in priority order:

  1. POPULATION_AXES -- the graded layout, which for most classes names
     every slot (22 classes).
  2. The explicit tables below, for the classes whose graded layout is a
     strict SUBSET of the bins (PEAK_CHAIN) or which have no graded
     layout at all (BOUNDARY, COLOR_LEGACY, MOTION_POPULATION, ...).
  3. The rich classes' unit tables (core.registries.b1_slot_layout /
     b4_slot_layout), which the rich emitters also derive their spans
     from -- so a rich slot's name, span and period all come from one
     place.

NOTHING here invents a value.  The accessor only renames positions; the
measurement, the quantiser and the writer are unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import math

from core.registries import (
    CIRCULAR_CYCLE_LENGTHS,
    CONSTITUTIONAL_RANGES,
    GABOR_NSF,
    GABOR_NT,
    POPULATION_AXES,
    b1_slot_layout,
    b4_slot_layout,
)

# ---------------------------------------------------------------------------
# THE EXPLICIT TABLES.
#
# Only for classes whose slots are NOT already named by POPULATION_AXES, or
# whose graded layout names a strict subset of the bins.  The names are the
# writer's own semantics, read off the emitter that fills the slot.
# ---------------------------------------------------------------------------

_EXPLICIT: Dict[str, Tuple[str, ...]] = {
    # --- V1 lens classes ---
    "BOUNDARY": ("circularity", "complexity"),
    "BOUNDARY_ANCHORED": ("circularity", "complexity", "anchor_class"),
    "BOUNDARY_CONTENT": ("circularity", "complexity"),
    "COLOR_LEGACY": ("r", "g", "b"),
    "COLOR_LEGACY_CONTENT": ("hue", "sat"),
    "COLOR_CONTENT": ("hue", "sat"),
    "TEXTURE": ("roughness", "isotropy"),
    "SIZE": ("radius", "aspect"),
    "POSITION": ("dx", "dy", "dz"),
    "RELATIVE_POSITION": ("dx", "dy"),
    "ONSET": ("recency",),
    "ORIENTATION": ("theta", "elongation", "anchor_class"),
    "ORIENTATION_CONTENT": ("theta", "elongation"),
    "ORIENTATION_SEGMENT": ("theta", "arc_len", "chain_id", "chain_pos"),
    "ORIENTATION_GABOR": (
        "theta_idx", "sf_idx", "phase", "contrast", "elongation",
        "is_complex", "asymmetry",
    ),
    "ORIENTATION_GABOR_CONTENT": ("theta_idx", "sf_idx"),
    "MOTION": ("vx", "vy", "vz", "speed"),
    "MOTION_POPULATION": (
        "dir_energy_0", "dir_energy_1", "dir_energy_2", "dir_energy_3",
        "dir_energy_4", "dir_energy_5", "dir_energy_6", "dir_energy_7",
        "coherence", "speed", "transparency", "dir_primary", "dir_secondary",
        "divergence", "curl", "shear",
    ),
    "MOTION_CONTENT": ("dir_primary", "dir_secondary", "transparency"),
    # --- the singular-point vocabulary ---
    # PEAK_CHAIN's graded layout names only 4 of its 6 bins (the graded
    # part); the two leading bins are the member count and the mean
    # member orientation.
    "PEAK_CHAIN": (
        "n_peaks", "mean_theta", "theta_var", "closure", "curvature", "length",
    ),
    # --- the content projections ---
    "CONTOUR_CONTENT": (
        "length", "closure", "total_turn", "corner_count", "chirality",
    ),
    "ILLUSORY_CONTOUR_CONTENT": ("theta",),
    "REGION_SHAPE_CONTENT": (
        "curv0", "curv1", "curv2", "curv3", "curv4", "curv5", "curv6",
        "curv7", "curv8", "curv9", "curv10", "curv11", "curv12", "curv13",
        "curv14", "curv15", "elong", "sym", "fold",
    ),
    "ENDSTOPPED_CONTENT": ("theta", "sf"),
}


def _build_slot_names() -> Dict[str, Tuple[str, ...]]:
    names: Dict[str, Tuple[str, ...]] = {}

    # 1. the graded layout, where it names every bin.
    for cls, axes in POPULATION_AXES.items():
        arity = len(CONSTITUTIONAL_RANGES.get(cls, ()))
        axis_names = tuple(a.name for a in axes)
        if arity and len(axis_names) == arity:
            names[cls] = axis_names
        elif arity and cls not in _EXPLICIT:
            # A graded layout that names a strict SUBSET of the bins: the
            # names it gives are still true of the slots it covers, but they
            # do not enumerate the class, so the class is left to an
            # explicit table rather than being mis-described.
            pass

    # 2. the explicit tables win.
    names.update(_EXPLICIT)

    # 3. the rich classes: the unit table is the single source for their
    #    names, spans and periods.
    for cls, layout in (
        ("ORIENTATION_RICH", b1_slot_layout(GABOR_NT, GABOR_NSF)),
        ("TEXTURE_RICH", b4_slot_layout(GABOR_NT, GABOR_NSF)),
    ):
        names[cls] = tuple(n for (n, *_rest) in layout)
    # the content projections of the rich classes are slices of them.
    b1_names = names["ORIENTATION_RICH"]
    names["ORIENTATION_RICH_CONTENT"] = b1_names[:60]
    b4_names = names["TEXTURE_RICH"]
    names["TEXTURE_RICH_CONTENT"] = b4_names[-4:]

    # 4. the rich classes' CONTENT projections of the OTHER classes are
    #    slices of the source class' names; name them here so a reader of
    #    the content class can also ask by name.
    names.setdefault("SURFACE_PATCH_CONTENT",
                     names.get("SURFACE_PATCH", ())[:6])
    names.setdefault("CURVE_COMPLEX_CONTENT",
                     names.get("CURVE_COMPLEX", ())[2:])
    names.setdefault("TEXTURE_BOUNDARY_CONTENT",
                     names.get("TEXTURE_BOUNDARY", ())[1:])
    names.setdefault("JUNCTION_CONTENT", names.get("JUNCTION", ())[:12])
    return names


SLOT_NAMES: Dict[str, Tuple[str, ...]] = _build_slot_names()


class SlotNameError(KeyError):
    """Raised when a slot name is not part of a class' registered layout."""


def slot_names(class_name: str) -> Tuple[str, ...]:
    """The slot names of a class, in slot order.  Empty when the class has
    no registered name table (the caller must then use positional access,
    which the static contract test flags)."""
    names = SLOT_NAMES.get(class_name)
    if names is not None:
        return names
    # The two RICH classes are shape-dependent (ORIENTATION_RICH_12_5),
    # but their layout is fixed by the layout function, so resolve the
    # base name and rebuild it for the class' own bank shape.
    base = _rich_base_name(class_name)
    if base is not None:
        nt, nsf = _rich_shape(class_name)
        layout = (b1_slot_layout(nt, nsf) if base == "ORIENTATION_RICH"
                  else b4_slot_layout(nt, nsf))
        return tuple(n for (n, *_rest) in layout)
    return ()


def _rich_base_name(class_name: str) -> Optional[str]:
    for base in ("ORIENTATION_RICH", "TEXTURE_RICH"):
        if class_name == base or class_name.startswith(base + "_"):
            if class_name.endswith("_CONTENT"):
                continue
            return base
    return None


def _rich_shape(class_name: str) -> Tuple[int, int]:
    parts = class_name.rsplit("_", 2)
    return int(parts[-2]), int(parts[-1])



def has_slot_names(class_name: str) -> bool:
    return bool(slot_names(class_name))


def slot_index(class_name: str, name: str) -> int:
    """The SLOT POSITION of a named slot.  Raises SlotNameError when the
    class has no name table or the name is not one of its slots -- a
    misspelled slot name must fail loudly, not read a neighbour."""
    names = slot_names(class_name)
    if not names:
        raise SlotNameError(
            f"class {class_name!r} has no registered slot-name table")
    try:
        return names.index(name)
    except ValueError:
        raise SlotNameError(
            f"class {class_name!r} has no slot named {name!r}; "
            f"its slots are {list(names)}") from None



def slot_value(sig: Any, class_name: str, name: str,
               default: Optional[float] = None) -> float:
    """Read one slot of a signature BY NAME.

    `default` is returned when the signature is too short for the slot
    (a stale arity), which is the only tolerated failure: a short
    signature is a real possibility in a live graph and must not crash a
    reader.  A MISSING NAME is always an error.
    """
    idx = slot_index(class_name, name)
    q = getattr(sig, "quantized", ())
    if idx >= len(q):
        if default is None:
            raise IndexError(
                f"{class_name}.{name} is slot {idx} but the signature has "
                f"{len(q)} slots")
        return float(default)
    return float(q[idx])


def slot_values(sig: Any, class_name: str,
                names: Sequence[str]) -> Tuple[float, ...]:
    """Read several slots of a signature BY NAME, in the order asked."""
    return tuple(slot_value(sig, class_name, n) for n in names)


def slot_slice(sig: Any, class_name: str,
               names: Sequence[str]) -> Tuple[float, ...]:
    """The slots of a signature named `names`, IN THE SIGNATURE'S OWN SLOT
    ORDER (not the order asked for).  Used by the content projections,
    which slice a source class' tail or head."""
    want = {slot_index(class_name, n) for n in names}
    q = getattr(sig, "quantized", ())
    return tuple(float(q[i]) for i in sorted(want) if i < len(q))


# ---------------------------------------------------------------------------
# CLASS-LOCAL SLOT RULES.
#
# A few slots carry a rule that is only meaningful for their own class: the
# value of one slot decides whether another slot's value is a measurement at
# all.  These rules used to live INSIDE the generic similarity kernel, with
# the class name, the slot index and the magic threshold written into it --
# so every class in the system passed through a branch written for one
# other class, and a re-registration of that class silently misfired.
#
# A comparator returns the slot's DISTANCE when the class declares a rule
# for it, or None to let the generic distance stand.
# ---------------------------------------------------------------------------

# The REGION_SHAPE symmetry AXIS is only defined when a symmetry was
# detected: the symmetry SCORE slot below 2 means "no symmetry", and the
# axis bin is then an arbitrary direction rather than a measurement, so it
# must not be read as a disagreement.  The rule is preserved EXACTLY as it
# was written inside the generic kernel -- this is a RELOCATION, not a
# re-specification, so the comparison's values do not change.
_REGION_SHAPE_AXIS_SLOT = 19
_REGION_SHAPE_SYMMETRY_SLOT = 18
_REGION_SHAPE_UNDEFINED_AXIS = 12.0
_REGION_SHAPE_NO_SYMMETRY = 2.0


def _region_shape_slot_distance(index: int, a: float, b: float,
                                sig_a: Any, sig_b: Any) -> Optional[float]:
    if index != _REGION_SHAPE_AXIS_SLOT:
        return None
    if a >= _REGION_SHAPE_UNDEFINED_AXIS or b >= _REGION_SHAPE_UNDEFINED_AXIS:
        return 0.0
    qa = getattr(sig_a, "quantized", ())
    qb = getattr(sig_b, "quantized", ())
    if len(qa) > _REGION_SHAPE_SYMMETRY_SLOT and len(qb) > _REGION_SHAPE_SYMMETRY_SLOT:
        if (qa[_REGION_SHAPE_SYMMETRY_SLOT] < _REGION_SHAPE_NO_SYMMETRY
                or qb[_REGION_SHAPE_SYMMETRY_SLOT] < _REGION_SHAPE_NO_SYMMETRY):
            return 0.0
    return None


_CLASS_SLOT_RULES = {
    "REGION_SHAPE": _region_shape_slot_distance,
}


def class_slot_distance(class_name: str, index: int, a: float, b: float,
                        sig_a: Any, sig_b: Any) -> Optional[float]:
    """The class' OWN rule for one slot's distance, or None for the
    generic distance."""
    rule = _CLASS_SLOT_RULES.get(class_name)
    if rule is None:
        return None
    return rule(index, a, b, sig_a, sig_b)


# ---------------------------------------------------------------------------
# THE ORIENTATION CLASSES.
#
# The Orientation lens emits THREE different classes depending on what the
# observation could offer (a boundary segment, a whole region's major
# axis, or the polarised major axis), and all three carry a THETA in slot
# 0.  A reader that wants "the orientation" must not have to know which
# class it is holding.
# ---------------------------------------------------------------------------

ORIENTATION_CLASSES: Tuple[str, ...] = (
    "ORIENTATION", "ORIENTATION_POL", "ORIENTATION_SEGMENT",
)


def orientation_class(sig: Any) -> str:
    """The orientation class of a signature, defaulting to ORIENTATION."""
    cls = getattr(sig, "class_", "") or ""
    if cls in ORIENTATION_CLASSES:
        return cls
    return "ORIENTATION"


def orientation_theta(sig: Any, default: float = 0.0) -> float:
    """The THETA slot of whichever orientation class a signature is."""
    return slot_value(sig, orientation_class(sig), "theta", default=default)


def orientation_theta_radians(sig: Any, default: float = 0.0) -> float:
    """The AXIAL orientation in RADIANS, for every orientation family.

    The families do not share a convention, and reading one with another's
    constant silently halves or doubles the angle:

      * ORIENTATION / ORIENTATION_POL / ORIENTATION_SEGMENT: a BIN over
        [0, pi) whose declared cycle length is 24, read at the bin CENTRE
        ((q + 0.5) * pi / 24) -- the convention every geometry consumer in
        this tree already uses.
      * ORIENTATION_GABOR: a filter-BANK CHANNEL index, one channel of a
        pi-wide bank of GABOR_NT channels, at the channel CENTRE
        i * pi / GABOR_NT.  base.py records the historical bug of reading
        this index with ORIENTATION_N_THETA (=24) instead of the bank's 12:
        "measured in the read-back as a 90-degree pair scoring 45 degrees".

    This is the reader the ORIENTATION SPINE uses, so both of its sides (the
    binder that lays the continuity edges and the lens that chains them) read
    the same angle from the same signature.
    """
    cls = getattr(sig, "class_", "") or ""
    if cls in ("ORIENTATION_GABOR", "ORIENTATION_GABOR_CONTENT"):
        idx = slot_value(sig, cls, "theta_idx", default=default)
        return float(idx) * math.pi / GABOR_NT
    if cls in ("ORIENTATION_CONTENT",):
        q = slot_value(sig, "ORIENTATION_CONTENT", "theta", default=default)
        return (float(q) + 0.5) * math.pi / 24.0
    if cls in ORIENTATION_CLASSES:
        q = slot_value(sig, cls, "theta", default=default)
        n = CIRCULAR_CYCLE_LENGTHS.get(cls, {}).get(0, 24)
        return (float(q) + 0.5) * math.pi / float(n)
    return float(default)



```

### `core/spatial.py:1-107`

```python
"""core/spatial.py -- spatial hashing, box queries, image pyramids.

MOVE ONLY from primitives.py. Zero project imports except core.hashing and
parameters (a leaf module).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from core.hashing import clamp, serialize_value

import parameters as P

class SpatialHash:
    """Uniform grid over 2D anchor positions.

    Deterministic iteration; cells keyed by (int, int). Neighbors
    queries return [(anchor_id, (x, y)), ...].
    """
    def __init__(self, positions, cell_size):
        self.cell_size = max(float(cell_size), 1e-9)
        self._cells = defaultdict(list)
        for anchor, pos in positions.items():
            if pos is None or len(pos) < 2:
                continue
            ci = int(pos[0] // self.cell_size)
            cj = int(pos[1] // self.cell_size)
            self._cells[(ci, cj)].append(
                (anchor, (float(pos[0]), float(pos[1]))))
        for key in self._cells:
            self._cells[key].sort(key=lambda ap: serialize_value(ap[0]))

    def neighbors(self, pos, radius):
        r_cells = int(math.ceil(radius / self.cell_size)) + 1
        ci = int(pos[0] // self.cell_size)
        cj = int(pos[1] // self.cell_size)
        r2 = radius * radius
        out = []
        for di in range(-r_cells, r_cells + 1):
            for dj in range(-r_cells, r_cells + 1):
                for anchor, p in self._cells.get((ci + di, cj + dj), ()):
                    dx = p[0] - pos[0]
                    dy = p[1] - pos[1]
                    if dx * dx + dy * dy <= r2:
                        out.append((anchor, p))
        return out

def anchor_in_boxes(anchor_pos, boxes):
    """True if (x, y) lies inside any (x0, y0, x1, y1) box."""
    if not boxes:
        return True
    x, y = anchor_pos
    for (x0, y0, x1, y1) in boxes:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False

def tangent_at(polyline, at_start, span=3):
    """Local tangent at one end of an ordered polyline."""
    n = len(polyline)
    if n < 2:
        return 0.0
    span = max(1, min(span, n - 1))
    if at_start:
        p1, p2 = polyline[0], polyline[span]
    else:
        p1, p2 = polyline[n - 1 - span], polyline[n - 1]
    return math.atan2(p2[0] - p1[0], p2[1] - p1[1])

def normalize_2d(response, sigma=None, pool_radius=None):
    """Divisive normalization with an isotropic Gaussian pool.

    Heeger 1992; Carandini & Heeger 2012; Carandini et al. 1997.
    """
    sigma = P.DIVISIVE_SIGMA if sigma is None else sigma
    pool_radius = (
        P.DIVISIVE_POOL_RADIUS if pool_radius is None else pool_radius
    )
    pooled = gaussian_filter(
        response.astype(np.float32), sigma=pool_radius, mode="reflect"
    )
    return (response / (sigma + pooled)).astype(np.float32)

def _blur_2x(img):
    b = gaussian_filter(img, sigma=1.0, mode="reflect")
    return b[::2, ::2]

def build_pyramid(img, n_levels=None):
    """Gaussian pyramid; levels[0] is the input, each next level halves."""
    n_levels = n_levels or P.PYRAMID_N_LEVELS
    img = img.astype(np.float32)
    levels = [img]
    for _ in range(n_levels - 1):
        levels.append(_blur_2x(levels[-1]))
    return levels


# --- geometry ---
def _pos_dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    """Euclidean distance over at most 3 dims (workspace is 2D/3D)."""
    dims = min(len(a), len(b), 3)
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(dims)))

```

### `core/types.py:1-921`

```python
"""Signatures, detections, and edge types shared across layers."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import parameters as P  # noqa: F401  (leaf config; see the note above)
from core.registries import (  # noqa: F401
    ABSENT,
    CIRCULAR_CYCLE_LENGTHS,
    get_population_axes,
    get_similarity_ranges,
    get_slot_weights,
)
from core.population import (
    aligned_population_similarity,
    population_similarity,
)
from core.slots import class_slot_distance  # noqa: F401
from parameters import EPSILON  # noqa: F401


#: [M17 / O5] A SIGNATURE'S PAYLOAD IS PART OF WHAT AN ARM NEEDS.
#:
#: The graded population vector rides in the signature payload but NOT in the graph
#: cache key's node content, so a graph built with `KP_GRADED_POPULATION` off carries
#: no payload -- and before this counter existed, the population arm read it anyway,
#: silently scoring on the plain kernel and reporting itself as the population reading.
#: Mission 16's equivalence build caught it by accident (identical node keys, different
#: AUC); this makes it impossible to miss: every such comparison is counted here, and
#: `KP_POPULATION_PAYLOAD_STRICT` turns it into an exception.
POPULATION_PAYLOAD_MISSES: Dict[str, int] = {}


class PopulationPayloadMissing(RuntimeError):
    """A population arm was handed a signature that carries no population payload."""


def record_population_payload_miss(class_: str) -> None:
    POPULATION_PAYLOAD_MISSES[class_] = POPULATION_PAYLOAD_MISSES.get(class_, 0) + 1
    import parameters as _P
    if bool(getattr(_P, "KP_POPULATION_PAYLOAD_STRICT", False)):
        raise PopulationPayloadMissing(
            "class %r has registered population axes and the population arm is on, but "
            "this signature carries no population payload: the graph it came from was "
            "built with KP_GRADED_POPULATION off (that flag is in the front-end digest, "
            "so this is a graph built outside the cache path, or a signature made by "
            "hand).  Reading it would score on the plain kernel and call itself the "
            "population arm." % (class_,))

from core.hashing import (
    hash_64,
    hash_64_signed,
    serialize_bytes,
    serialize_float,
    serialize_int,
    serialize_set,
    serialize_tuple,
    serialize_value,
)


# --- from binder.py: edge-type enum ---
class EdgeType(Enum):
    CO_ACTIVATION = 0
    TRANSITION = 1
    CO_MOTION = 2
    CONTRAST = 3
    PERIODICITY = 4
    PERSISTENCE = 5
    TOPOLOGY = 6
    DEGREE = 7
    CONTACT = 8
    SEQUENCE = 9
    SYNCHRONY = 13  # [P2-2] phase-locked onset synchrony (undirected)
    ORIENTATION_CONTINUITY = 14  # [v8] collinear oriented edges
    SURFACE_GROUPING = 15  # [v8] similar surface properties
    CURVATURE = 16  # [v9] adjacent-segment bend
    OCCLUSION = 17  # [v9] occlusion relation
    # v32 cross-lens binders
    CO_LOCATED = 18
    ORIENTATION_BEND = 19
    ORIENTATION_JUNCTION = 20
    # [PHASE B] Higher-tier structure (futurework3.md B.11). Emitted by
    # Binder.emit_pending_edges, partitioned by level: v2 = 21/22,
    # v4 = 23, lo_pit = 24/25, ait = 26.
    CONTOUR_CONTINUITY = 21
    JUNCTION_CONTOUR = 22
    CURVE_CONTAINMENT = 23
    PART_CONTAINMENT = 24
    REGION_CONTENT = 25
    # [PHASE B] B.11 values 27/28: the V2 lenses' link back to the
    # Orientation segments they summarize. Added in Step 3 (the final
    # spec's B.11 lists eight types, not six).
    CONTOUR_ORIENTATION = 27
    JUNCTION_ORIENTATION = 28
    # [V9 Track 2 - B.8] values 29-32. Additive registration: the
    # emitters land later in Track 2/3, so nothing reads these yet.
    PARALLEL = 31
    # [Pass 12] Relational edge types E8–E11
    SYMMETRY = 34
    BORDER_OWNERSHIP_EDGE = 37
    # [Pass 16] Relational edge types
    CURVATURE_SIGN_CONTINUITY = 38
    AMODAL_LINK = 39
    COCIRCULAR = 40
    SHARED_BOUNDARY = 41

    # [Pass 23] V4 non-Cartesian + chromatic/motion/3D relational edges
    CONCENTRICITY = 42
    TEXTURE_BOUNDARY_EDGE = 43
    SURFACE_FOLD = 44
    RADIALITY = 45
    SPIRALITY = 46
    COLOR_OPPONENT_BORDER = 47
    MOTION_OPPOSITION = 48
    CROSS_SCALE_IDENTITY = 49
    BINOCULAR_DISPARITY = 50
    LINE_TERMINATION = 51
    # [STAGE 6 / R1-R3] measured relations a correspondence can grow along
    BOUNDARY_ATTACHMENT = 52    # host boundary -> a local feature on it
    BOUNDARY_SUCCESSOR = 53     # consecutive member peaks of one chain
    ILLUSORY_INDUCER = 54       # illusory contour -> each of its inducers
    # [PLACEMENT] source -> target, carrying WHERE the target sits in the
    # SOURCE's OWN frame.  Directed (the frame belongs to the source), and
    # distinct from ORIENTATION_CONTINUITY so the shipped matcher's edge term
    # (which is frozen this mission) never consumes it.
    SOURCE_FRAME_PLACEMENT = 55

    # [MISSION 36 / PART C] THE DENSE LAYER, JOINED TO THE SPARSE PLACES.
    #
    # `DENSE_IN_PLACE` is place -> dense node: the place OWNS the dense content it
    # covers, and the payload is that dense node's position in the PLACE's own
    # axial frame.  This is the edge that gives a place a degree: before the join
    # every one of a cell's 518 places sat at degree 0 because the placement vector
    # was written into the matcher payload only, never into the graph.
    #
    # `DENSE_PROXIMITY` is dense -> dense, between two dense nodes that share a
    # place, carrying the TARGET's position in the SOURCE's own frame (the same
    # convention as SOURCE_FRAME_PLACEMENT: the frame belongs to the source).
    # Both are new values at the end of the enum so no shipped ordering changes.
    DENSE_IN_PLACE = 56
    DENSE_PROXIMITY = 57


# --- from binder.py: edge-type registries ---
_UNDIRECTED_EDGE_TYPES_BASE: FrozenSet[EdgeType] = frozenset(
    {
        EdgeType.CO_ACTIVATION,
        EdgeType.CO_MOTION,
        EdgeType.PERIODICITY,
        EdgeType.DEGREE,
        EdgeType.CONTACT,
        EdgeType.SYNCHRONY,
        EdgeType.ORIENTATION_CONTINUITY,
        EdgeType.SURFACE_GROUPING,
        EdgeType.CURVATURE,
        EdgeType.CO_LOCATED,
        EdgeType.ORIENTATION_BEND,
        EdgeType.ORIENTATION_JUNCTION,
        # [PHASE B] B.11: CONTOUR_CONTINUITY (a chain is continuous with
        # its neighbour either way) and PART_CONTENT (content membership
        # is unordered). The other four higher-tier types are directed
        # containment/relation and are deliberately absent here.
        EdgeType.CONTOUR_CONTINUITY,
        EdgeType.REGION_CONTENT,
        # [V9 B.8] unordered relations: co-circular arc membership,
        # parallelism, and the co-located-channel link.
        EdgeType.COCIRCULAR,
        EdgeType.PARALLEL,
        EdgeType.SYMMETRY,
        EdgeType.CURVATURE_SIGN_CONTINUITY,
        EdgeType.AMODAL_LINK,
        EdgeType.SHARED_BOUNDARY,
        # [Pass 23] undirected among the new vocabulary
        EdgeType.TEXTURE_BOUNDARY_EDGE,
        EdgeType.RADIALITY,
        EdgeType.SPIRALITY,
        EdgeType.COLOR_OPPONENT_BORDER,
        EdgeType.LINE_TERMINATION,
        # [STAGE 6 / R2] a chain's member order is the chain former's choice
        # (a gauge), so "successor" has no direction of its own
        EdgeType.BOUNDARY_SUCCESSOR,
    }
)


class _UndirectedEdgeTypes(frozenset):
    """[U31] The undirected-edge set, category-aware under `in`.

    Before U31 the set held EdgeType members only, so `category in
    UNDIRECTED_EDGE_TYPES` was False for all 8 U30 categories and every
    category edge was treated as directed: CONTAINMENT/OCCLUSION (genuinely
    directed) were right by accident, and the other six lost their
    (min, max) canonicalisation, so one relation stored under both
    orientations scored as two different edges.

    `__contains__` answers a category from EDGE_CATEGORY_DIRECTED and every
    EdgeType from the plain frozenset, so legacy call sites are bit-identical
    without being touched.
    """

    __slots__ = ()

    def __contains__(self, edge_type) -> bool:
        if isinstance(edge_type, EdgeCategory):
            return edge_type not in EDGE_CATEGORY_DIRECTED
        return frozenset.__contains__(self, edge_type)


UNDIRECTED_EDGE_TYPES = _UndirectedEdgeTypes(_UNDIRECTED_EDGE_TYPES_BASE)


def is_undirected_edge(edge_type) -> bool:
    """[U31] Directedness of an EdgeType OR an EdgeCategory."""
    return edge_type in UNDIRECTED_EDGE_TYPES


REPRODUCIBLE_EDGE_TYPES: FrozenSet[EdgeType] = frozenset({
    EdgeType.CO_ACTIVATION,
    EdgeType.CO_MOTION,
    EdgeType.CONTRAST,
    EdgeType.PERSISTENCE,
    EdgeType.TOPOLOGY,
    EdgeType.DEGREE,
    EdgeType.CONTACT,
    EdgeType.ORIENTATION_CONTINUITY,
    EdgeType.SURFACE_GROUPING,
    EdgeType.CURVATURE,
    EdgeType.OCCLUSION,
    EdgeType.CO_LOCATED,
    EdgeType.ORIENTATION_BEND,
    EdgeType.ORIENTATION_JUNCTION,
    # [PHASE B] B.11: all six higher-tier types are added IMMEDIATELY —
    # they are structural containment relations, not onset transients.
    # Without membership, consolidator.prune_path strips them from ACTION
    # cores and the higher tier never reaches a crystallized concept.
    EdgeType.CONTOUR_CONTINUITY,
    EdgeType.JUNCTION_CONTOUR,
    EdgeType.CURVE_CONTAINMENT,
    EdgeType.PART_CONTAINMENT,
    EdgeType.REGION_CONTENT,
    EdgeType.CONTOUR_ORIENTATION,
    EdgeType.JUNCTION_ORIENTATION,
    # [V9 B.8] 29-32: geometric/relational structure, not onset
    # transients -- the same reasoning as the six higher-tier types.
    EdgeType.AMODAL_LINK,
    EdgeType.COCIRCULAR,
    EdgeType.PARALLEL,
    EdgeType.SYMMETRY,
    EdgeType.BORDER_OWNERSHIP_EDGE,
    EdgeType.CURVATURE_SIGN_CONTINUITY,
    EdgeType.SHARED_BOUNDARY,
    # [Pass 23] all 10 new types are reproducible
    EdgeType.CONCENTRICITY,
    EdgeType.TEXTURE_BOUNDARY_EDGE,
    EdgeType.SURFACE_FOLD,
    EdgeType.RADIALITY,
    EdgeType.SPIRALITY,
    EdgeType.COLOR_OPPONENT_BORDER,
    EdgeType.MOTION_OPPOSITION,
    EdgeType.CROSS_SCALE_IDENTITY,
    EdgeType.BINOCULAR_DISPARITY,
    EdgeType.LINE_TERMINATION,
    # [STAGE 6] structural: a feature's place on its boundary is geometry
    EdgeType.BOUNDARY_ATTACHMENT,
    EdgeType.BOUNDARY_SUCCESSOR,
    EdgeType.ILLUSORY_INDUCER,
})

HEBBIAN_BOOST_TYPES: FrozenSet[EdgeType] = frozenset({
    EdgeType.CO_ACTIVATION,
    EdgeType.CO_MOTION,
    EdgeType.CONTRAST,
    EdgeType.PERIODICITY,
    EdgeType.PERSISTENCE,
    EdgeType.TOPOLOGY,
    EdgeType.DEGREE,
    EdgeType.CONTACT,
    EdgeType.SYNCHRONY,
    EdgeType.ORIENTATION_CONTINUITY,
    EdgeType.SURFACE_GROUPING,
    EdgeType.CURVATURE,
    EdgeType.OCCLUSION,
    EdgeType.CO_LOCATED,
    EdgeType.ORIENTATION_BEND,
    EdgeType.ORIENTATION_JUNCTION,
    # [PHASE B] B.11: all six higher-tier types boost — they are
    # corroborated by the structure they describe, which is exactly the
    # evidence the Hebbian term is meant to reinforce.
    EdgeType.CONTOUR_CONTINUITY,
    EdgeType.JUNCTION_CONTOUR,
    EdgeType.CURVE_CONTAINMENT,
    EdgeType.PART_CONTAINMENT,
    EdgeType.REGION_CONTENT,
    EdgeType.CONTOUR_ORIENTATION,
    EdgeType.JUNCTION_ORIENTATION,
    # [V9 B.8] corroborated by the geometry they describe.
    EdgeType.AMODAL_LINK,
    EdgeType.COCIRCULAR,
    EdgeType.PARALLEL,
    EdgeType.SYMMETRY,
    EdgeType.BORDER_OWNERSHIP_EDGE,
    EdgeType.CURVATURE_SIGN_CONTINUITY,
    EdgeType.SHARED_BOUNDARY,
    # [Pass 23] geometrically corroborated
    EdgeType.CONCENTRICITY,
    EdgeType.TEXTURE_BOUNDARY_EDGE,
    EdgeType.SURFACE_FOLD,
    EdgeType.RADIALITY,
    EdgeType.SPIRALITY,
    EdgeType.COLOR_OPPONENT_BORDER,
    EdgeType.MOTION_OPPOSITION,
    EdgeType.CROSS_SCALE_IDENTITY,
    EdgeType.BINOCULAR_DISPARITY,
    EdgeType.LINE_TERMINATION,
    # [STAGE 6] corroborated by the geometry they describe
    EdgeType.BOUNDARY_ATTACHMENT,
    EdgeType.BOUNDARY_SUCCESSOR,
    EdgeType.ILLUSORY_INDUCER,
})


# --- typed signatures ---
_SIM_MODE = P.SIMILARITY_MODE

def _typed_signature_bytes(sig: "TypedSignature") -> bytes:
    if sig is None:
        # A detection carrying no signature at all (short/abstaining) serializes
        # as empty bytes; the decoder reads its length below.
        return serialize_bytes(b"")
    if sig.kind == "CANONICAL":
        parts = [
            serialize_int(0),
            serialize_bytes(sig.class_.encode()),
            serialize_bytes(sig.relation.encode()),
            serialize_tuple([serialize_float(f) for f in sig.quantized]),
        ]
        return serialize_tuple(parts)
    elif sig.kind == "OPAQUE":
        parts = [
            serialize_int(1),
            serialize_bytes(sig.type_tag.encode()),
            serialize_int(sig.hash_value),
        ]
        return serialize_tuple(parts)
    else:
        raise ValueError(f"Unknown sig kind: {sig.kind}")

@dataclass(frozen=True)
class TypedSignature:
    kind: str
    type_tag: str = ""
    hash_value: int = 0
    class_: str = ""
    relation: str = ""
    quantized: Tuple[float, ...] = ()
    # [POPULATION CODING] Graded activity vectors, one per declared axis (see
    # core/registries.POPULATION_AXES). Deliberately EXCLUDED from the byte
    # serialization / hash / equality: the quantized bins are the coarse INDEX
    # (node identity, edge extraction), while the population is the graded
    # truth the similarity reads. Empty => bins-only (all legacy signatures).
    population: Tuple[Tuple[float, ...], ...] = ()

    def __post_init__(self):
        b = _typed_signature_bytes(self)
        object.__setattr__(self, "_bytes_cache", b)
        object.__setattr__(self, "_hash_cache", hash_64_signed(b))

    @staticmethod
    def opaque(type_tag: str, hash_value: int) -> "TypedSignature":
        return TypedSignature(kind="OPAQUE", type_tag=type_tag, hash_value=hash_value)

    def __hash__(self) -> int:
        return self._hash_cache

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TypedSignature):
            return False
        if self.kind != other.kind:
            return False
        if self.kind == "CANONICAL":
            return (
                self.class_ == other.class_
                and self.relation == other.relation
                and self.quantized == other.quantized
            )
        return self.type_tag == other.type_tag and self.hash_value == other.hash_value

    def serialize(self) -> bytes:
        return self._bytes_cache

    def compatible(self, other) -> bool:
        """Structural compatibility (§A.6): CANONICAL signatures match on
        class, relation, and quantized arity regardless of values."""
        if self.kind == "CANONICAL" and getattr(other, "kind", None) == "CANONICAL":
            return (
                self.class_ == other.class_
                and self.relation == other.relation
                and len(self.quantized) == len(other.quantized)
            )
        return False

    def similarity(self, other, context: Any = None) -> float:
        """Phase A dispatcher: Gaussian (default) or legacy linear L1.

        SIMILARITY_MODE is snapshotted at import (see _SIM_MODE). Both
        branches preserve the §2.21.5 contract (OPAQUE hash equality,
        CANONICAL class/relation/arity gate, unregistered class → 0.0).
        """
        base = _SIMILARITY_IMPL(self, other, context=context)
        from core.graded_features import feature_similarity
        return feature_similarity(self, other, base)

# --- detections ---
_SIGMA_FALLBACK_RANGE0 = P.SIGMA_FALLBACK_FOR_RANGE0

_SIM_MODE = P.SIMILARITY_MODE

def _population_skipping_absent(self, other, axes):
    """Compare population axes named by slots, excluding missing readings.

    Returns None when there are no ABSENT markers, leaving the shipped path
    untouched. A comparison with no common measured axis returns zero.

    [MERGE FIX] The mechanism addresses a population axis BY ITS SLOT NAME.
    A class whose population axes are NOT slot-named therefore cannot be
    compared by it -- and the old code took the mechanism anyway (it is
    entered whenever ANY slot is ABSENT), found no addressable axis, and
    returned ZERO.  MEASURED: two IDENTICAL TEXTURE_RICH_12_5 signatures
    (whose axes are theta_marginal / sf_marginal / joint, while its 244
    slots are ac_peak_* / xchan_* / orient_conc / ...) scored 0.0 instead
    of 1.0, because contrast_energy is ABSENT for that window.

    The fix is the mechanism's own scope: it applies only to a class that
    HAS a slot-named population axis.  Otherwise it leaves the shipped path
    untouched (None), which is the correct answer for a class it cannot
    read.  A class whose axes ARE slot-named keeps the new behaviour: the
    absent readings are skipped, and a comparison with no common measured
    axis is zero.
    """
    qa, qb = self.quantized, other.quantized
    if not any(v == ABSENT for v in qa) and not any(v == ABSENT for v in qb):
        return None
    from core.slots import slot_names
    from core.population import axis_similarity_measured
    names = slot_names(self.class_)
    indices = {name: i for i, name in enumerate(names)}
    addressable = [i for i, axis in enumerate(axes) if axis.name in indices]
    if not addressable:
        # this class's population axes are not slot-named: the mechanism
        # cannot read it, so the shipped path stands
        return None
    total = weight = 0.0
    for i in addressable:
        axis = axes[i]
        idx = indices[axis.name]
        if idx >= len(qa) or idx >= len(qb):
            continue
        if qa[idx] == ABSENT or qb[idx] == ABSENT:
            continue
        if i >= len(self.population) or i >= len(other.population):
            continue
        va, vb = self.population[i], other.population[i]
        if len(va) != axis.n_bins or len(vb) != axis.n_bins:
            continue
        #: [M39B / item 2] an axis either side left FLAT is not measured here; it is skipped
        #: (`axis_similarity_measured` -> None), never scored as 0.0.  With nothing measured the
        #: helper returns None and the caller falls back to the bins, which is this module's
        #: convention for "no graded reading".
        got = axis_similarity_measured(va, vb)
        if got is None:
            continue
        total += axis.weight * got
        weight += axis.weight
    return total / weight if weight else None


def _similarity_gaussian(self, other, context: Any = None) -> float:
    other_kind = getattr(other, "kind", None)
    if self.kind == "OPAQUE" and other_kind == "OPAQUE":
        return 1.0 if self == other else 0.0
    if self.kind == "CANONICAL" and other_kind == "CANONICAL":
        if self.class_ != other.class_ or self.relation != other.relation:
            return 0.0
        # [POPULATION CODING] If both sides carry a graded population for this
        # class, similarity IS the chance-corrected overlap of the activity
        # vectors; the quantized bins below are only the fallback index.
        _pop_axes = get_population_axes(self.class_)
        _pa = self.population
        _pb = getattr(other, "population", ())
        if _pop_axes is not None and not _pa and not _pb:
            # [M17 / O5] the arm is on, the axes are registered, and neither side carries
            # the payload.  Counted, and refused when strict.
            import parameters as _P
            if bool(getattr(_P, "KP_GRADED_POPULATION", False)):
                record_population_payload_miss(self.class_)
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED):
            _without_absent = _population_skipping_absent(self, other, _pop_axes)
            if _without_absent is not None:
                return _without_absent
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED
                and len(_pa) == len(_pop_axes) == len(_pb)):
            #: [M39B / item 2] None means "no axis was measured on both sides": the graded
            #: reading is undefined here, so the bins below are the reading (they are the coarse
            #: index of the same content), rather than a 0.0 that would read as maximally distant.
            _strict = population_similarity(_pa, _pb, _pop_axes)
            if _strict is not None:
                return _strict
        # [P2] The layout may declare more graded axes than this writer
        # fills (the CONTOUR_PEAK end-stop magnitude, the PEAK_CHAIN
        # closure).  The strict comparison above would then return 0.0 (a
        # layout mismatch) and SILENTLY disable the graded comparison for
        # the class; the aligned comparison skips the axes neither side
        # carries instead, so the class keeps its graded reading and the
        # new axes start to contribute as soon as the writer fills them.
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED):
            _aligned = aligned_population_similarity(_pa, _pb, _pop_axes)
            if _aligned is not None:      # None = nothing measured; 0.0 is a reading
                return _aligned
        if len(self.quantized) != len(other.quantized):
            return 0.0
        # [O1] AN ABSENT SLOT IS NO INFORMATION, NOT A MEASUREMENT.  A slot
        # the writer could not measure carries the ABSENT marker; it
        # contributes neither distance nor weight, and the remaining slots
        # are re-normalised over the slots that WERE measured.  When every
        # slot is absent the comparison scores 0.0 -- the house convention
        # for a missing group ("absent is not zero").
        if all(a == ABSENT or b == ABSENT
               for a, b in zip(self.quantized, other.quantized)):
            return 0.0
        if self.quantized == other.quantized:
            return 1.0
        ranges = get_similarity_ranges(self.class_)
        if ranges is None or len(ranges) != len(self.quantized):
            return 0.0
        cycle_lengths = CIRCULAR_CYCLE_LENGTHS.get(self.class_)
        weights = get_slot_weights(self.class_, len(ranges), context=context)
        W_sum = float(sum(weights)) if weights else float(len(self.quantized))
        if W_sum <= 0.0:
            W_sum = float(len(self.quantized)) or 1.0

        absent = [i for i, (a, b) in enumerate(zip(self.quantized, other.quantized))
                  if a == ABSENT or b == ABSENT]

        total_sq = 0.0
        W_used = 0.0
        for i, (a, b) in enumerate(zip(self.quantized, other.quantized)):
            if a == ABSENT or b == ABSENT:
                continue
            d = abs(a - b)
            if cycle_lengths and i in cycle_lengths:
                n = cycle_lengths[i]
                d = min(d, n - d)
            # [O1] The class' OWN rule for this slot, when it has one
            # (core/slots.py).  The generic kernel no longer knows about
            # any individual class.
            override = class_slot_distance(self.class_, i, a, b, self, other)
            if override is not None:
                d = override
            if ranges[i] > 0.0:
                sigma = ranges[i] / 3.0
            else:
                sigma = _SIGMA_FALLBACK_RANGE0
            w = weights[i] if (weights and i < len(weights)) else 1.0
            if absent:
                # Re-normalise over the measured slots only.
                total_sq += w * (d / sigma) ** 2
                W_used += w
            else:
                total_sq += (w / W_sum) * (d / sigma) ** 2
        if absent:
            if W_used <= 0.0:
                return 0.0
            return math.exp(-total_sq / W_used)
        return math.exp(-total_sq)
    return 0.0

def _similarity_linear(self, other, context: Any = None) -> float:
    other_kind = getattr(other, "kind", None)
    if self.kind == "OPAQUE" and other_kind == "OPAQUE":
        return 1.0 if self == other else 0.0
    if self.kind == "CANONICAL" and other_kind == "CANONICAL":
        if self.class_ != other.class_ or self.relation != other.relation:
            return 0.0
        # [POPULATION CODING] See _similarity_gaussian: population overlap wins
        # when both sides carry one for this class; bins remain the index.
        _pop_axes = get_population_axes(self.class_)
        _pa = self.population
        _pb = getattr(other, "population", ())
        if _pop_axes is not None and not _pa and not _pb:
            # [M17 / O5] the arm is on, the axes are registered, and neither side carries
            # the payload.  Counted, and refused when strict.
            import parameters as _P
            if bool(getattr(_P, "KP_GRADED_POPULATION", False)):
                record_population_payload_miss(self.class_)
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED):
            _without_absent = _population_skipping_absent(self, other, _pop_axes)
            if _without_absent is not None:
                return _without_absent
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED
                and len(_pa) == len(_pop_axes) == len(_pb)):
            #: [M39B / item 2] undefined -> the bins are the reading (see _similarity_gaussian)
            _strict = population_similarity(_pa, _pb, _pop_axes)
            if _strict is not None:
                return _strict
        # [P2] The layout may declare more graded axes than this writer
        # fills (the CONTOUR_PEAK end-stop magnitude, the PEAK_CHAIN
        # closure).  The strict comparison above would then return 0.0 (a
        # layout mismatch) and SILENTLY disable the graded comparison for
        # the class; the aligned comparison skips the axes neither side
        # carries instead, so the class keeps its graded reading and the
        # new axes start to contribute as soon as the writer fills them.
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED):
            _aligned = aligned_population_similarity(_pa, _pb, _pop_axes)
            if _aligned is not None:      # None = nothing measured; 0.0 is a reading
                return _aligned
        if len(self.quantized) != len(other.quantized):
            return 0.0
        # [O1] An all-absent comparison carries no information: 0.0, the
        # house convention for a missing group.
        if all(a == ABSENT or b == ABSENT
               for a, b in zip(self.quantized, other.quantized)):
            return 0.0
        if self.quantized == other.quantized:
            return 1.0
        ranges = get_similarity_ranges(self.class_)
        if ranges is None or len(ranges) != len(self.quantized):
            return 0.0
        weights = get_slot_weights(self.class_, len(ranges), context=context)
        cycle_lengths = CIRCULAR_CYCLE_LENGTHS.get(self.class_)
        total_diff = 0.0
        total_weight = 0.0
        for i, (a, b) in enumerate(zip(self.quantized, other.quantized)):
            if a == ABSENT or b == ABSENT:
                continue
            d = abs(a - b)
            if cycle_lengths and i in cycle_lengths:
                n = cycle_lengths[i]
                d = min(d, n - d)
            # [O1] The class' OWN rule for this slot (core/slots.py).
            override = class_slot_distance(self.class_, i, a, b, self, other)
            if override is not None:
                d = override
            total_diff += weights[i] * d
            total_weight += weights[i] * ranges[i]
        if total_weight <= 0.0:
            return 0.0
        return max(0.0, 1.0 - total_diff / max(total_weight, EPSILON))
    return 0.0

_SIMILARITY_IMPL = (
    _similarity_gaussian if _SIM_MODE == "gaussian" else _similarity_linear
)

def _serialize_any(value: Any) -> bytes:
    if isinstance(value, bool):
        return serialize_int(int(value))
    if isinstance(value, int):
        return serialize_int(value)
    if isinstance(value, str):
        return serialize_bytes(value.encode())
    if isinstance(value, bytes):
        return serialize_bytes(value)
    if isinstance(value, float):
        return serialize_float(value)
    if isinstance(value, TypedSignature):
        return value.serialize()
    if isinstance(value, tuple):
        return serialize_tuple([_serialize_any(v) for v in value])
    if isinstance(value, (frozenset, set, list)):
        return serialize_set([_serialize_any(v) for v in value])
    raise TypeError(f"Unsupported detection value type: {type(value).__name__}")

def serialize_detection(det: "Detection") -> bytes:
    return serialize_tuple(
        [
            serialize_bytes(det.k.encode()),
            serialize_int(det.source_layer),
            serialize_int(det.scale),
            serialize_bytes(_typed_signature_bytes(det.sigma)),
            _serialize_any(det.alpha),
            serialize_float(det.z),
            serialize_int(det.t),
            _serialize_any(det.rho),
            serialize_int(det.substrate_hash),
        ]
    )

class Detection:
    """Frozen value object for lens/binder-emitted detections.

    Deliberately NOT a @dataclass. The dataclass decorator's interaction
    with class-body __hash__ / __eq__ has produced a tp_hash desync on
    Python 3.11.9 where hash(d) dispatches to a slot wrapper instead of
    the class-dict __hash__, silently bypassing the cached serialized
    hash. An explicit class with __slots__ guarantees the declared
    methods are the ones actually invoked by hash() and ==.
    """

    __slots__ = (
        "k",
        "source_layer",
        "scale",
        "sigma",
        "alpha",
        "z",
        "t",
        "rho",
        "substrate_hash",
        "_hash_cache",
        "_curv_profile",
        # [STAGE 6 / R1] a ContourFragment's own midpoint and chord direction.
        # Carried like `_curv_profile`: not part of the signature, the
        # equality or the hash, so the node is the same node.  Read by
        # perception/attachment.py.
        "_frag_mid",
        "_frag_tangent",
        "_frag_host_arc",
        # [MISSION 6] A detection's OWN measured place position, in pixels.
        #
        # The node position used to be looked up in the step map by
        # `d.alpha`, and for the tiling lenses that key is the REGION index,
        # so every node took the region CENTROID.  A lens that measures a
        # better position (the Gabor pixel anchor, the keypoint layer) had
        # nowhere to put it.  Carried like `_frag_mid`: not part of the
        # signature, equality or hash, so the node is the same node and a
        # dark flag cannot move a single default bit.
        "_place_pos",
        # [L11] A keypoint detection's OWN anisotropy side-car:
        # (theta_normal, var_across, var_along, dim) in the keypoint's
        # frame.  Carried like `_place_pos`: not part of the signature,
        # the equality or the hash, so the node is the same node and a
        # dark flag cannot move a single default bit.  Read only by
        # opt-in anisotropic-kp consumers (deform / correspondence /
        # memory attention) as a measurement side-car.
        "_kp_aniso",
        # [M60-C / C3] The ORDER-ALONG-CHAIN successor of a Contour landmark.
        #
        # A contour chain is the grouping BACKBONE; the identity lives in the
        # curvature landmarks ON it, and their ORDER along the chain is the one
        # relation that says "this landmark precedes that one". Without it the
        # binder can only relate contour pairs by proximity -- which is what
        # CURVATURE_SIGN_CONTINUITY turned out to be doing (see C3), because the
        # chirality gate it rests on is constant on this corpus and the gate
        # therefore passes for every pair within 2R.
        #
        # Held WITHOUT duplicate mass: the value is the tuple
        #     (member_ordinal, arc_offset_wavelengths, turn_radians, closed)
        # for the successor member, and the successor is derived from `rho`'s
        # own ordinals, so it adds ORDER and no new node. Carried like
        # `_curv_profile`: not part of the signature, equality or hash, so the
        # contour node is the same node and a dark flag moves no default bit.
        "_chain_successor",
    )

    def __init__(
        self,
        k: str,
        source_layer: int,
        scale: int,
        sigma: TypedSignature,
        alpha: Any,
        z: float,
        t: int,
        rho: Tuple[Tuple, ...],
        substrate_hash: int = 0,
    ):
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "source_layer", source_layer)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "substrate_hash", substrate_hash)
        object.__setattr__(self, "_curv_profile", None)
        object.__setattr__(self, "_frag_mid", None)
        object.__setattr__(self, "_frag_tangent", None)
        object.__setattr__(self, "_frag_host_arc", None)
        object.__setattr__(self, "_place_pos", None)
        object.__setattr__(self, "_kp_aniso", None)
        object.__setattr__(self, "_chain_successor", None)
        object.__setattr__(
            self, "_hash_cache", hash_64_signed(serialize_detection(self))
        )

    def __setattr__(self, name, value):
        raise AttributeError(f"Detection is immutable; cannot set attribute {name!r}")

    def __delattr__(self, name):
        raise AttributeError(
            f"Detection is immutable; cannot delete attribute {name!r}"
        )

    def __hash__(self) -> int:
        return self._hash_cache

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Detection):
            return NotImplemented
        return (
            self.k == other.k
            and self.source_layer == other.source_layer
            and self.scale == other.scale
            and self.sigma == other.sigma
            and self.alpha == other.alpha
            and serialize_float(self.z) == serialize_float(other.z)
            and self.t == other.t
            and self.rho == other.rho
            and self.substrate_hash == other.substrate_hash
        )

    def __repr__(self) -> str:
        return (
            f"Detection(k={self.k!r}, source_layer={self.source_layer}, "
            f"scale={self.scale}, z={self.z}, t={self.t}, "
            f"substrate_hash={self.substrate_hash})"
        )


# [U30] The 8 physical edge categories -- the ontology ruling for the U30
# taxonomy migration. Coexist ADDITIVELY with the legacy EdgeType
# enumeration; nothing maps legacy names onto legacy semantics via this slot.
# See diagnostics/_u29_percept2_mergebook.md (tier classification) and
# diagnostics/_u30_inventory.md for the disposition of every legacy member.


class EdgeCategory(Enum):
    PROXIMITY = 1001
    CONTINUITY = 1002
    CONTAINMENT = 1003
    OCCLUSION = 1004
    JUNCTION = 1005
    SURFACE = 1006
    SHAPE = 1007
    MATERIAL = 1008


EDGE_CATEGORY_NAMES: frozenset = frozenset(x.name for x in EdgeCategory)

EDGE_CATEGORY_TIER: Dict[EdgeCategory, int] = {
    EdgeCategory.PROXIMITY: 0,
    EdgeCategory.CONTINUITY: 1,
    EdgeCategory.CONTAINMENT: 2,
    EdgeCategory.OCCLUSION: 2,
    EdgeCategory.JUNCTION: 1,
    EdgeCategory.SURFACE: 2,
    EdgeCategory.SHAPE: 3,
    EdgeCategory.MATERIAL: 3,
}

# Legacy-to-category disposition map (U30, post-rulings R1-R4 + A1-A5 --
# see diagnostics/_u30_inventory.md §Decisions).  This table is EVIDENCE, not
# wiring: it is the audit trail of the member population the migration has
# to satisfy.  BORDER_OWNERSHIP_EDGE is deliberately mapped to OCCLUSION
# (the two-sided / anti-phase case, R3(i)); the one-sided legacy
# BO-node -> owner-surface attachment routes to CONTAINMENT at the emitter
# (R3(ii)) and carries ownership_strength/side instead of the depth axes.
LEGACY_TO_CATEGORY = {
    EdgeType.OCCLUSION: EdgeCategory.OCCLUSION,             # depth order
    EdgeType.BORDER_OWNERSHIP_EDGE: EdgeCategory.OCCLUSION,  # R3(i) two-sided; one-sided -> CONTAINMENT at the emitter
    EdgeType.BINOCULAR_DISPARITY: EdgeCategory.OCCLUSION,   # A4 (dormant), depth order
    EdgeType.LINE_TERMINATION: EdgeCategory.OCCLUSION,      # A3, source_cue=line_termination
    EdgeType.BOUNDARY_ATTACHMENT: EdgeCategory.CONTAINMENT,  # [STAGE 6] a feature ON its boundary
    EdgeType.BOUNDARY_SUCCESSOR: EdgeCategory.CONTINUITY,    # [STAGE 6] next along the chain
    EdgeType.ILLUSORY_INDUCER: EdgeCategory.CONTINUITY,      # [STAGE 6] completion -> inducer
    EdgeType.MOTION_OPPOSITION: EdgeCategory.OCCLUSION,     # R3, source_cue=kinetic (dormant on static frames)
    EdgeType.CO_MOTION: EdgeCategory.SURFACE,               # R3, kinematic axis (dormant on static frames)
    EdgeType.ORIENTATION_CONTINUITY: EdgeCategory.CONTINUITY,
    EdgeType.CONTOUR_CONTINUITY: EdgeCategory.CONTINUITY,
    EdgeType.CURVATURE_SIGN_CONTINUITY: EdgeCategory.CONTINUITY,
    EdgeType.ORIENTATION_BEND: EdgeCategory.CONTINUITY,
    EdgeType.AMODAL_LINK: EdgeCategory.CONTINUITY,
    EdgeType.CURVATURE: EdgeCategory.CONTINUITY,            # A5 (was SHAPE)
    EdgeType.CO_LOCATED: EdgeCategory.PROXIMITY,
    EdgeType.CONTACT: EdgeCategory.PROXIMITY,
    EdgeType.TOPOLOGY: EdgeCategory.PROXIMITY,
    EdgeType.DEGREE: EdgeCategory.PROXIMITY,
    EdgeType.CROSS_SCALE_IDENTITY: EdgeCategory.PROXIMITY,
    EdgeType.JUNCTION_CONTOUR: EdgeCategory.CONTAINMENT,    # A1 (was JUNCTION)
    EdgeType.JUNCTION_ORIENTATION: EdgeCategory.CONTAINMENT,  # A1 (was JUNCTION)
    EdgeType.ORIENTATION_JUNCTION: EdgeCategory.JUNCTION,   # the only JUNCTION emitter
    EdgeType.SURFACE_GROUPING: EdgeCategory.SURFACE,
    EdgeType.SHARED_BOUNDARY: EdgeCategory.SURFACE,
    EdgeType.SURFACE_FOLD: EdgeCategory.SURFACE,
    EdgeType.CURVE_CONTAINMENT: EdgeCategory.CONTAINMENT,
    EdgeType.PART_CONTAINMENT: EdgeCategory.CONTAINMENT,
    EdgeType.REGION_CONTENT: EdgeCategory.CONTAINMENT,
    EdgeType.CONTOUR_ORIENTATION: EdgeCategory.CONTAINMENT,
    EdgeType.PARALLEL: EdgeCategory.SHAPE,
    EdgeType.SYMMETRY: EdgeCategory.SHAPE,
    EdgeType.COCIRCULAR: EdgeCategory.SHAPE,
    EdgeType.CONCENTRICITY: EdgeCategory.SHAPE,
    EdgeType.RADIALITY: EdgeCategory.SHAPE,
    EdgeType.SPIRALITY: EdgeCategory.SHAPE,
    EdgeType.TEXTURE_BOUNDARY_EDGE: EdgeCategory.MATERIAL,
    EdgeType.COLOR_OPPONENT_BORDER: EdgeCategory.MATERIAL,
    # Activation/temporal members (R1) are intentionally absent: their
    # emission is OFF and their reader paths are DELETED in Phase 3; the
    # members are deleted at Phase 4.
}

#: [U30] v2 category directedness.  CONTAINMENT (whole -> part) and
#: OCCLUSION (near -> far / figure -> ground) are DIRECTED.  The other six
#: canonicalize (min_id, max_id) at the merge step, which is also what
#: makes cross-channel contributions to one (src, dst, category) merge into
#: a single edge.
EDGE_CATEGORY_DIRECTED = frozenset({
    EdgeCategory.CONTAINMENT,
    EdgeCategory.OCCLUSION,
})

```

### `matching/m70/contracts.py:1-856`

```python
"""[M70] Typed immutable contracts: Place, PlaceReadouts, GeometryEdge,
ChannelGeometry, SharedAlignment, Evidence.

Every type is a frozen dataclass with tuple-coerced, finite-float fields, a
``schema`` version string, JSON-safe ``to_dict()`` / ``from_dict()`` round-trips
(typed: wrong/missing schema refuses), and the Directed Frame Rule baked into
construction: every angle is normalized to canonical ``[0, 2*pi)`` at build time,
so a frame bearing can never silently become an undirected mod-pi axis.

Storage contract (Item 2 reads these fields, never pixel-grid internals):
  * ``Place.anchor`` / ``Place.centroid`` are pixels of the view image and come
    strictly from the graph and dense-field measurements (never masks);
  * ``Place.r_norm`` (r/extent) and ``Place.theta`` are the scale-normalized
    object-centered polar coordinates in the Place's DIRECTED frame;
  * ``Place.curvature_norm`` is the scale-normalized curvature of the supporting
    contour/ridge at the anchor;
  * readouts are four separable slots per Place (``PlaceReadouts``), one per
    channel, with no cross-channel mixing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

from matching.m70 import CHANNELS

TWO_PI = 2.0 * math.pi

#: Schema keys -- bump the suffix on any field change; ``from_dict`` refuses others.
SCHEMA_PLACE = "m70-place-v3"        #: [v2.1] signed isophote curvature_norm
SCHEMA_READOUTS = "m70-readouts-v7"   #: [1D.5a] COLOUR edge-sided slot 60 (was v6 58/60/33/29; v5 39/57/33/7)
SCHEMA_EDGE = "m70-geometry-edge-v2"   #: [M3] scale_ratio field removed
SCHEMA_GEOMETRY = "m70-channel-geometry-v4"  #: [v2.2] channel-distinct selection
SCHEMA_ALIGNMENT = "m70-shared-alignment-v1"
SCHEMA_EVIDENCE = "m70-evidence-v1"
SCHEMA_PLACEMAP = "m70-place-map-v6"   #: [1D.5a] COLOUR dim 60->61
COLOUR_CONSTANCY_MODES = ("none", "grey_world", "retinex", "border_illuminant")

#: [v2.1] Fixed-mode agreement kernel selectable in every entry point.
#: ``per_dim`` (DEFAULT): mean_d exp(-dz_d^2 / T_ch) -- one outlier
#: dimension can no longer collapse the whole channel to 0; identical to
#: variable_similarity's kernel.  ``legacy``: exp(-mean_d dz_d^2 / T_ch) --
#: kept only for ablation / old-number comparison.
KERNEL_MODES: Tuple[str, ...] = ("per_dim", "legacy")
KERNEL_MODE: str = "per_dim"

#: [AUDIT 2/3] The canonical readout layout: 3 polar rings x 8 sectors = 24
#: sector cells per channel vector.  READOUT_DIMS lives here (the contract,
#: not the builder): BOUNDARY 24 + corner/junction/border-own/curvature +
#: T-junction occlusion / 3D-vertex (Y/L/ARROW) presence + contour
#: termination presence + 8 axial oriented-energy bins; COLOUR 48
#: (a*, b*) pairs + 3 circular chroma (cos 2theta, sin 2theta, coh) +
#: anchor (L, a*, b*) + 3 coarse low-frequency dims (L* mean, L*
#: contrast, coarse chroma mean); SURFACE 24 + roughness/isotropy/mean
#: activity/mean coh/cos2phi/sin2phi + 3 smooth-shading gradient dims;
#: STRUCTURE (radius, axial canonical cos/sin, local landmark density,
#: elongation, directional dispersion, radial alignment) = 7.
#: [Part 4 extended representations] append-only modules (old slots
#: bit-identical): BOUNDARY 39->58 (chroma-only axial hist8 +
#: log(E_chroma/E_lum) + weighted isophote-curvature moments +
#: orientation entropy + 2nd-harmonic tensor energy + signed normal
#: polarity + normal-profile phase: detrended lag-1 autocorrelation
#: and Gabor energies at lambda=4/8px); COLOUR 57->61 (inner-outer
#: ΔL*, inner-outer Δchroma, chroma_share = dAB/(dL+dAB), and
#: [1D.5a] edge-sided oriented Lab contrast across the dominant
#: gradient normal at slot 60);
#: STRUCTURE 7->29 (contour-tangent orientation hist 3 rings x 4
#: axial bins + chromatic contour hists for opponents o1/o2 (4+4) +
#: annulus valid-pixel fraction + annulus gradient energy).
#: Ablation gate for FIT splits: list any appended slot in
#: FEATURE_META_DIMS_V1 to exclude it from every channel distance
#: without touching readout construction.
READOUT_DIMS_V1: Dict[str, int] = {
    "BOUNDARY": 58, "COLOUR": 61, "SURFACE": 33, "STRUCTURE": 29,
}
#: [Part 3] the compact v2 descriptor (READOUT_DIMS_V2 etc.) is DELETED:
#: superseded by the atoms v3 basis for learned scoring and by this v1
#: contract for m70 place readouts.  ``descriptor_version`` plumbing is
#: kept (public API) but only "v1" is valid.
DESCRIPTOR_VERSIONS: Tuple[str, ...] = ("v1",)
DEFAULT_DESCRIPTOR_VERSION: str = "v1"
_DESCRIPTOR_DIMS: Dict[str, Dict[str, int]] = {
    "v1": READOUT_DIMS_V1,
}
READOUT_DIMS: Dict[str, int] = READOUT_DIMS_V1


def readout_dims_for(version: str = DEFAULT_DESCRIPTOR_VERSION) -> Dict[str, int]:
    """Readout dimensions for a descriptor version (fail loud on unknown)."""
    if version not in _DESCRIPTOR_DIMS:
        raise ValueError("unknown descriptor_version %r" % (version,))
    return dict(_DESCRIPTOR_DIMS[version])


def descriptor_version_for_dims(dims: Mapping[str, int]) -> str:
    """Recover the descriptor version from an exact four-channel dim map."""
    got = {ch: int(dims.get(ch, -1)) for ch in CHANNELS}
    for version, ref in _DESCRIPTOR_DIMS.items():
        if got == ref:
            return version
    raise ValueError("readout dims do not match any descriptor version: %r"
                     % (got,))


def descriptor_version_of_readouts(readouts) -> str:
    """Recover descriptor version from PlaceReadouts (never guesses)."""
    seq = tuple(readouts)
    if not seq:
        raise ValueError("cannot infer descriptor version from empty readouts")
    dims = {ch: len(getattr(seq[0], ch.lower())) for ch in CHANNELS}
    return descriptor_version_for_dims(dims)


def descriptor_version_of_map(pm) -> str:
    """Recover descriptor version from a PlaceMap's readouts."""
    return descriptor_version_of_readouts(pm.readouts)

#: [AUDIT 2] FIXED cross-image scales for readout comparison -- division
#: only, NO per-view mean/std subtraction (a per-view z-score erases
#: absolute colour/texture identity: red vs green becomes "both average").
#:
#: These are the FROZEN per-dim population standard deviations of the fit32
#: readouts (all 32 FIT objects, stored 000-000 + query 090-022 views,
#: n = 9600 Places, label-free -- no outcomes/chance/null involved), derived
#: once and hardcoded; SD_FLOOR 0.05 guards near-constant dims.
#: [2026-12-20 re-fit] recomputed by work/tools/m70_fit_readouts.py:
#: pool_mode=point, frame_mode=radial, all_places=True, n_per_view=all,
#: views=(090-022, 000-000, 045-000), n_total=14400 (96 views), kernel=per_dim
#: (T solved for random-pair mean per-dim agreement == e^-1).
#: [1D.4] the Part-4 EXTENDED appends below are hand-set PLACEHOLDER
#: scales (mirrored hist bins / round fractions), NOT fitted values:
#: a FIT refit needs the cat/ETH corpus, which is Step-2 benchmarking
#: territory.  Until then READOUT_SCALE_FLOORS guarantees the physical
#: minima on every bounded extended slot (a placeholder below its
#: floor, e.g. STRUCTURE annulus-valid 0.20 < 0.25, is raised by the
#: floor application below -- effective scale, literal kept).
READOUT_SCALES: Dict[str, Tuple[float, ...]] = {
    "BOUNDARY": (3.0225, 3.1227, 3.2103, 3.1160, 3.1035, 3.2569, 3.1990, 3.0398, 2.6903, 2.8058, 3.1060, 3.1409, 3.1485, 2.9468, 2.8301, 2.6746, 2.4508, 2.7018, 3.0929, 3.0245, 3.0318, 2.9292, 2.6527, 2.4884, 0.4236, 0.2500, 0.5000, 3.2047, 0.2500, 0.2500, 0.3850, 0.1924, 0.1446, 0.1202, 0.1000, 0.1000, 0.1093, 0.1374, 0.1867,
                 # [Part 4 extended] chroma hist8 (mirror lum scales) +
                 # logratio + curv moments + entropy/harmonic/polarity/phase
                 0.1924, 0.1446, 0.1202, 0.1000, 0.1000, 0.1093, 0.1374, 0.1867,
                 1.5000, 1.0000, 1.0000, 0.3000, 0.5000, 0.3000, 0.3000, 0.5000,
                 0.5000, 0.3000, 0.3000),
    "COLOUR": (10.5757, 31.4048, 10.8016, 31.7852, 11.0854, 32.0053, 11.3244, 32.2710, 11.3134, 32.2936, 11.0832, 32.1008, 10.7801, 31.7388, 10.5747, 31.4446, 9.9114, 29.8215, 10.4476, 31.1431, 11.2544, 32.3077, 11.7540, 32.5747, 11.7584, 32.4949, 11.2555, 32.3811, 10.4891, 31.2150, 9.9223, 29.8360, 9.1524, 27.8330, 10.0004, 30.1981, 11.3341, 32.4618, 11.9238, 32.3677, 11.9847, 32.4305, 11.3668, 32.6364, 10.0201, 30.1758, 9.1770, 27.8555, 0.7597, 0.6429, 0.1875, 19.8634, 10.6459, 31.2522, 13.6293, 3.5860, 10.5508,
                 # [Part 4 extended + 1D.5a] ΔL/100, Δchroma/100,
                 # chroma_share, edge-sided dAB/100 (placeholder)
                 0.0800, 0.0500, 0.2500, 0.0500),
    "SURFACE": (0.1594, 0.1616, 0.1662, 0.1674, 0.1675, 0.1659, 0.1628, 0.1585, 0.1554, 0.1591, 0.1635, 0.1586, 0.1612, 0.1618, 0.1582, 0.1551, 0.1492, 0.1573, 0.1639, 0.1628, 0.1619, 0.1623, 0.1568, 0.1480, 0.1529, 0.2191, 0.2500, 0.0973, 0.4754, 0.3674, 69.7800, 0.7782, 0.5497),
    # C4 ETH-80 FIT-only calibration; see docs/wiring.md.
    "STRUCTURE": (0.13844090283475205, 0.6984584516640034, 0.7086894911514621,
                  0.25, 0.2960763470099562, 0.2574040960566302, 0.23846152741417245,
                  # [Part 4 extended] tangent hist 3x4 + chroma contour 4+4
                  # + annulus valid frac + annulus energy
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000,
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000,
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 3.0000),
}
#: [v2.1] Physical minimum scale per (channel, slot).  Sparse / bounded
#: flag slots must NEVER collapse to the old 0.05 generic floor: a 0.05
#: scale on a [0, 1] corner fraction turns a single flag mismatch into
#: dz = 20 (exp(-400/T) = 0).  Floors: [0, 1] corner/junction fractions
#: -> 0.25; [-1, 1] signed border ownership -> 0.5; mean activity and
#: local landmark density (bounded physical quantities) -> 0.25; orientation
#: energy bins -> 0.10; shading direction cos/sin -> 0.5.  The 0.05 floor is
#: kept ONLY for genuinely continuous small-scale dims.  m70_fit_readouts
#: applies these floors and m70_patch_contracts validates them.
READOUT_SCALE_FLOORS: Dict[str, Dict[int, float]] = {
    "BOUNDARY": {24: 0.25, 25: 0.25, 26: 0.50, 28: 0.25, 29: 0.25,
                 30: 0.25, 31: 0.10, 32: 0.10, 33: 0.10, 34: 0.10,
                 35: 0.10, 36: 0.10, 37: 0.10, 38: 0.10,
                 #: [1D.4] extended slots 39..57: chroma hist8 bins are
                 #: orientation-energy bins (0.10, like 31..38); frac /
                 #: entropy / harmonic / Gabor are [0,1] -> 0.25;
                 #: imbalance / polarity / autocorr are signed [-1,1]
                 #: -> 0.50.  Log-ratio (47) and curvature moments
                 #: (48, 49) are continuous: SD_FLOOR regime.
                 39: 0.10, 40: 0.10, 41: 0.10, 42: 0.10, 43: 0.10,
                 44: 0.10, 45: 0.10, 46: 0.10, 50: 0.25, 51: 0.50,
                 52: 0.25, 53: 0.25, 54: 0.50, 55: 0.50, 56: 0.25,
                 57: 0.25},
    #: [1D.4] slot 59 chroma_share is a [0,1] fraction -> 0.25;
    #: 57 (signed dL/100) and 58 (dAB/100) are continuous.
    "COLOUR": {59: 0.25},
    "SURFACE": {26: 0.25, 30: 0.25, 31: 0.50, 32: 0.50},
    #: [1D.4] extended tangent/chroma hist bins 7..26 are [0,1]
    #: orientation fractions -> 0.10 bin floor; annulus valid
    #: fraction (27) -> 0.25 (its 0.20 placeholder was below the
    #: physical floor and is raised by the application below);
    #: annulus energy (28) is continuous.
    "STRUCTURE": {3: 0.25, 5: 0.10, 6: 0.10,
                  **{s: 0.10 for s in range(7, 27)}, 27: 0.25},
}
SD_FLOOR: float = 0.05
#: [v2.1] slots above carry their physical floor (not the old 0.05).
for _ch, _dims in READOUT_SCALE_FLOORS.items():
    _vals = list(READOUT_SCALES[_ch])
    for _slot, _floor in _dims.items():
        #: [v2.3 Block A] non-destructive floor: never overwrite a fitted
        #: scale that is already above its physical floor.
        _vals[_slot] = max(float(_vals[_slot]), float(_floor))
    READOUT_SCALES[_ch] = tuple(_vals)

#: [v2.3 Block A] import-time invariant: every live scale is finite, > 0
#: and >= its declared physical floor.
for _ch, _dims in READOUT_SCALE_FLOORS.items():
    for _slot, _floor in _dims.items():
        _v = float(READOUT_SCALES[_ch][_slot])
        if (not math.isfinite(_v)) or _v < float(_floor) - 1e-12:
            raise ImportError(
                "READOUT_SCALES[%s][%d] = %r below physical floor %r"
                % (_ch, _slot, _v, _floor))
for _ch, _vals in READOUT_SCALES.items():
    for _slot, _v in enumerate(_vals):
        if (not math.isfinite(float(_v))) or float(_v) <= 0.0:
            raise ImportError(
                "READOUT_SCALES[%s][%d] must be finite > 0, got %r"
                % (_ch, _slot, _v))

for _ch, _dim in READOUT_DIMS.items():                # fail loud, not -O-able
    if len(READOUT_SCALES.get(_ch, ())) != _dim:
        raise ImportError("READOUT_SCALES[%s] length %d != READOUT_DIMS %d"
                          % (_ch, len(READOUT_SCALES.get(_ch, ())), _dim))
#: [AUDIT 2 / root-cause fix] per-channel similarity TEMPERATURE.
#: [v2.1] Calibrated for the DEFAULT per-dim kernel
#: mean_d exp(-dz_d^2 / T_ch): m70_fit_readouts solves T_ch by bisection
#: so the mean random-pair per-dim agreement equals e^-1 (the legacy
#: exp(-mean dz^2/T) has the same e^-1 target at T = mean random-pair
#: dz^2).  Fitted label-free on fit32 (32 objects x 400 seeded random
#: cross-view pairs each, stored 000-000 vs query 090-022).  No outcomes/
#: chance/null involved -- pure distance statistics of the fit32 split.
READOUT_TEMPERATURE: Dict[str, float] = {
    "BOUNDARY": 0.0771, "COLOUR": 0.1695, "SURFACE": 0.4415, "STRUCTURE": 0.3593578805181601,
}


for _ch in READOUT_DIMS:
    if READOUT_TEMPERATURE.get(_ch, 0.0) <= 0.0:
        raise ImportError("READOUT_TEMPERATURE[%s] must be > 0" % _ch)


def readout_scales_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                       ) -> Dict[str, Tuple[float, ...]]:
    """Readout scales (v1 fitted; the v2 tables were deleted in Part 3)."""
    if version == "v1":
        return READOUT_SCALES
    raise ValueError("unknown descriptor_version %r" % (version,))


def readout_temperature_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                            ) -> Dict[str, float]:
    """Similarity temperatures (fit-only; never shared across versions)."""
    if version == "v1":
        return READOUT_TEMPERATURE
    raise ValueError("unknown descriptor_version %r" % (version,))


def readout_scale_floors_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                             ) -> Dict[str, Dict[int, float]]:
    """Physical scale floors (v1; v2 floors deleted in Part 3)."""
    if version == "v1":
        return READOUT_SCALE_FLOORS
    raise ValueError("unknown descriptor_version %r" % (version,))

#: Landmark families the master map may declare (Item 2 fills the extractor).
#: [Part 2C-IND] v1 readout slots that are METADATA, not features:
#: BOUNDARY slot 16 (strength) is an energy scalar used as a gate, not
#: a feature dim; COLOUR slots 51..53 are the anchor LAB re-encoding of
#: slots 0..5's a*/b* content (using them double-counts anchor chroma in
#: every COLOUR distance), and slot 56 (coarse chroma mean) is a
#: low-frequency duplicate of the 48 sector cells.  STRUCTURE has no
#: metadata slot (all 7 dims are orientation/position features).
FEATURE_META_DIMS_V1 = {
    "BOUNDARY": (16,),
    "COLOUR": (51, 52, 53, 56),
}


def feature_dims(channel: str):
    """[Part 2C-IND] indices of the FEATURE dims of a channel's v1
    readout (all dims minus FEATURE_META_DIMS_V1).  Channel
    distance/agreement math must run over exactly these dims --
    metadata slots (strength gates, anchor re-encodings,
    coarse duplicates) otherwise dominate or double-count in
    distances."""
    _all = READOUT_DIMS_V1[channel]
    _meta = FEATURE_META_DIMS_V1.get(channel, ())
    return tuple(d for d in range(int(_all)) if d not in _meta)


LANDMARK_FAMILIES = ("corner", "junction", "blob", "peak", "sample")


def _finite(x: Any, name: str) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("%s must be finite, got %r" % (name, x))
    return v


def _mod2pi(x: Any, name: str) -> float:
    """Directed-angle normalization: canonical [0, 2*pi). Never fold to pi."""
    return _finite(x, name) % TWO_PI


def _f2(v: Any, name: str) -> Tuple[float, float]:
    seq = tuple(v)
    if len(seq) != 2:
        raise ValueError("%s must be a 2-vector, got %r" % (name, v))
    return (_finite(seq[0], name), _finite(seq[1], name))


def _flist(v: Any, name: str) -> Tuple[float, ...]:
    if v is None:
        return ()
    if isinstance(v, (str, bytes)):
        raise ValueError("%s must be a sequence of floats, got %r" % (name, type(v)))
    return tuple(_finite(x, name) for x in v)


def _schema(d: Mapping[str, Any], want: str) -> None:
    got = d.get("schema")
    if got != want:
        raise ValueError("schema mismatch: expected %r, got %r" % (want, got))


@dataclass(frozen=True)
class Place:
    """One local Patch-Place in one view (Item 2's unit of shared identity)."""
    place_id: str
    view_id: str                    # f"{object_id}:{view_index}"
    object_id: str
    landmark: str                   # one of LANDMARK_FAMILIES
    anchor: Tuple[float, float]     # pixel (x, y) in the view image
    centroid: Tuple[float, float]   # perception-derived object centroid (pixel)
    extent: float                   # active-object extent scale (px), > 0
    frame_angle: float              # DIRECTED frame axis, canonical [0, 2*pi)
    r_norm: float                   # object-centered radius, r/extent, >= 0
    theta: float                    # object-centered angle in the directed frame, [0, 2*pi)
    curvature_norm: float           # scale-normalized supporting curvature
    n_rings: int                    # polar rings in the patch support
    n_sectors: int                  # angular sectors per ring
    #: [v2 / future fovea+3D hook] optional depth slot for the planned
    #: motion-grouped sparse constellation (x, y, z, sigma_z).  Defaults are
    #: inert 0.0: no 2D readout reads them yet, and no 3D machinery exists.
    #:
    #: [M70 Pack 1] ``observable_z`` is the observability gate for those
    #: slots.  HAZARD: ``z = 0.0`` alone is a SENTINEL for "never lifted",
    #: never a measurement of zero depth -- a reader MUST gate on
    #: ``observable_z`` (set True only by a lift whose Depth.observable was
    #: True) before trusting ``z`` / ``sigma_z``.  The default False keeps
    #: every pre-Pack-1 dict / JSON / frozen artifact loading unchanged
    #: (``from_dict`` reads the key with a False fallback, schema unchanged).
    z: float = 0.0
    sigma_z: float = 0.0
    observable_z: bool = False
    #: [Build A2] mask-free soft figure-ground weight in [0, 1].  1.0 means
    #: the figure gate abstained (cluttered / non-uniform backdrop) or the
    #: Place is fully figure; 0.0 means backdrop. Never a hard delete.
    figure_weight: float = 1.0
    #: [Build F2] boundary side-car flags carried on the Place for v2 edges
    #: (corner/junction/border_own/t_junction/vertex_junction/termination).
    #: Empty for v1 so the v1 serialized schema is byte-identical.
    edge_flags: Tuple[Tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ("place_id", "view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        if self.landmark not in LANDMARK_FAMILIES:
            raise ValueError("landmark %r not in %r" % (self.landmark, LANDMARK_FAMILIES))
        object.__setattr__(self, "anchor", _f2(self.anchor, "anchor"))
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "frame_angle", _mod2pi(self.frame_angle, "frame_angle"))
        r = _finite(self.r_norm, "r_norm")
        if r < 0.0:
            raise ValueError("r_norm must be >= 0, got %r" % (r,))
        object.__setattr__(self, "r_norm", r)
        object.__setattr__(self, "theta", _mod2pi(self.theta, "theta"))
        object.__setattr__(self, "curvature_norm", _finite(self.curvature_norm,
                                                           "curvature_norm"))
        z = _finite(self.z, "z")
        sz = _finite(self.sigma_z, "sigma_z")
        if sz < 0.0:
            raise ValueError("sigma_z must be >= 0, got %r" % (sz,))
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_z", sz)
        if not isinstance(self.observable_z, bool):
            raise ValueError("observable_z must be a JSON boolean")
        if self.observable_z and (not math.isfinite(z) or not math.isfinite(sz)
                                  or sz <= 0.0):
            raise ValueError("observable depth requires finite z and sigma_z > 0")
        fw = _finite(self.figure_weight, "figure_weight")
        if fw < 0.0 or fw > 1.0:
            raise ValueError("figure_weight must be in [0, 1], got %r" % (fw,))
        object.__setattr__(self, "figure_weight", fw)
        flags = tuple((str(k), _finite(v, "edge_flags"))
                      for k, v in (self.edge_flags or ()))
        object.__setattr__(self, "edge_flags", flags)
        for name in ("n_rings", "n_sectors"):
            n = int(getattr(self, name))
            if n < 1:
                raise ValueError("%s must be >= 1, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, n)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA_PLACE, "place_id": self.place_id, "view_id": self.view_id,
            "object_id": self.object_id, "landmark": self.landmark,
            "anchor": list(self.anchor), "centroid": list(self.centroid),
            "extent": self.extent, "frame_angle": self.frame_angle,
            "r_norm": self.r_norm, "theta": self.theta,
            "curvature_norm": self.curvature_norm,
            "n_rings": self.n_rings, "n_sectors": self.n_sectors,
            "z": self.z, "sigma_z": self.sigma_z,
            "observable_z": self.observable_z,
            "figure_weight": self.figure_weight,
        }
        #: v1 keeps the exact old serialization; v2 side-car flags are added
        #: only when present (atomic v2 metadata, no v1 schema break).
        if self.edge_flags:
            out["edge_flags"] = [[k, float(v)] for k, v in self.edge_flags]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Place":
        _schema(d, SCHEMA_PLACE)
        return cls(place_id=d["place_id"], view_id=d["view_id"], object_id=d["object_id"],
                   landmark=d["landmark"], anchor=tuple(d["anchor"]),
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   frame_angle=d["frame_angle"], r_norm=d["r_norm"], theta=d["theta"],
                   curvature_norm=d["curvature_norm"], n_rings=int(d["n_rings"]),
                   n_sectors=int(d["n_sectors"]), z=float(d.get("z", 0.0)),
                   sigma_z=float(d.get("sigma_z", 0.0)),
                   #: Older schema-v3 artifacts may omit this field.
                   observable_z=(d.get("observable_z", False)
                                 if isinstance(d.get("observable_z", False), bool)
                                 else (_ for _ in ()).throw(ValueError(
                                     "observable_z must be a JSON boolean"))),
                   figure_weight=float(d.get("figure_weight", 1.0)),
                   edge_flags=tuple((str(k), float(v)) for k, v in
                                    (d.get("edge_flags") or ())))


@dataclass(frozen=True)
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_READOUTS, "place_id": self.place_id,
                **{c.lower(): list(getattr(self, c.lower())) for c in CHANNELS}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out


@dataclass(frozen=True)
class GeometryEdge:
    """One typed continuity relation between two Places of the SAME view.

    All frame-to-frame quantities obey the Directed Frame Rule: ``bearing`` is
    the signed mod-2pi bearing of ``b`` measured in ``a``'s directed frame
    (canonical [0, 2*pi)), ``distance`` is a continuous normalized length
    (r/extent, never floored).  [M3] ``scale_ratio`` was removed (schema v2):
    within a single view's map it could only ever be the dead constant 0.0.
    """
    a: str
    b: str
    kind: str                      # channel-specific typed relation (see ChannelGeometry)
    weight: float                  # graded, continuous in [0, 1]
    bearing: float                 # signed mod-2pi bearing of b in a's frame
    distance: float                # continuous normalized distance, >= 0
    extra: Tuple[Tuple[str, float], ...] = ()   # kind-specific scalars

    def __post_init__(self) -> None:
        for name in ("a", "b", "kind"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        w = _finite(self.weight, "weight")
        if not (0.0 <= w <= 1.0):
            raise ValueError("weight must be in [0, 1], got %r" % (w,))
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "bearing", _mod2pi(self.bearing, "bearing"))
        d = _finite(self.distance, "distance")
        if d < 0.0:
            raise ValueError("distance must be >= 0, got %r" % (d,))
        object.__setattr__(self, "distance", d)
        extra = tuple(self.extra or ())
        for pair in extra:
            if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
                raise ValueError("extra entries must be (name, float): %r" % (pair,))
        object.__setattr__(self, "extra",
                           tuple((str(k), _finite(v, "extra.%s" % k))
                                 for k, v in extra))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EDGE, "a": self.a, "b": self.b, "kind": self.kind,
                "weight": self.weight, "bearing": self.bearing,
                "distance": self.distance,
                "extra": [list(p) for p in self.extra]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GeometryEdge":
        _schema(d, SCHEMA_EDGE)
        return cls(a=d["a"], b=d["b"], kind=d["kind"], weight=d["weight"],
                   bearing=d["bearing"], distance=d["distance"],
                   extra=tuple(tuple(p) for p in d.get("extra", ())))


@dataclass(frozen=True)
class ChannelGeometry:
    """One channel's continuity graph over a view's shared Place IDs.

    The four graphs built for a view MUST carry byte-identical ``place_ids``
    sets (the Item-3 gate -- see :func:`assert_shared_place_ids`) while keeping
    distinct typed edges.
    """
    channel: str
    view_id: str
    place_ids: Tuple[str, ...]      # canonical: sorted, unique
    edges: Tuple[GeometryEdge, ...]

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        if not isinstance(self.view_id, str) or not self.view_id:
            raise ValueError("view_id must be a non-empty string")
        ids = tuple(sorted(set(self.place_ids)))
        if not ids:
            raise ValueError("place_ids must be non-empty")
        object.__setattr__(self, "place_ids", ids)
        edges = tuple(self.edges)
        known = set(ids)
        for e in edges:
            if not isinstance(e, GeometryEdge):
                raise ValueError("edges must be GeometryEdge instances: %r" % (e,))
            if e.a not in known or e.b not in known:
                raise ValueError(
                    "edge %s->%s references a Place outside place_ids (%s)"
                    % (e.a, e.b, self.channel))
        object.__setattr__(self, "edges", edges)

    @property
    def edge_types(self) -> Tuple[str, ...]:
        return tuple(sorted({e.kind for e in self.edges}))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_GEOMETRY, "channel": self.channel,
                "view_id": self.view_id, "place_ids": list(self.place_ids),
                "edges": [e.to_dict() for e in self.edges]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ChannelGeometry":
        _schema(d, SCHEMA_GEOMETRY)
        return cls(channel=d["channel"], view_id=d["view_id"],
                   place_ids=tuple(d["place_ids"]),
                   edges=tuple(GeometryEdge.from_dict(e) for e in d.get("edges", ())))


def assert_shared_place_ids(geoms: Mapping[str, ChannelGeometry]) -> None:
    """The Item-3 gate: four channel graphs over one identical Place-ID set."""
    if set(geoms) != set(CHANNELS):
        raise ValueError("expected geometries for exactly %r, got %r"
                         % (CHANNELS, sorted(geoms)))
    ref = None
    ref_ch = None
    for ch in CHANNELS:
        g = geoms[ch]
        if g.channel != ch:
            raise ValueError("geometry %r filed under key %r" % (g.channel, ch))
        if ref is None:
            ref, ref_ch = g.place_ids, ch
        elif g.place_ids != ref:
            only_here = set(g.place_ids) - set(ref)
            only_ref = set(ref) - set(g.place_ids)
            raise ValueError(
                "Place-ID sets differ: %s vs %s (only in %s: %s; only in %s: %s)"
                % (ref_ch, ch, ch, sorted(only_here), ref_ch, sorted(only_ref)))


@dataclass(frozen=True)
class SharedAlignment:
    """THE one shared Place A -> Place B correspondence for a view pair.

    Pose carries anisotropic x/y scale and bounded tilt so 45-90 degree
    out-of-plane ETH-80 views are representable without a rigid-2D rejection.
    ``channel_scores`` are evaluated at THIS SAME pair (per channel, no
    per-channel re-alignment).
    """
    query_view: str
    stored_view: str
    pairs: Tuple[Tuple[str, str], ...]      # (place_a, place_b), sorted by a, one-to-one
    rotation: float                         # canonical [0, 2*pi)
    scale_x: float                          # > 0
    scale_y: float                          # > 0
    translation: Tuple[float, float]
    tilt_deg: float                         # out-of-plane tilt, [-90, 90]
    combined_score: float                   # shared-reference score, finite
    channel_scores: Tuple[Tuple[str, float], ...]   # sorted by channel, finite

    def __post_init__(self) -> None:
        for name in ("query_view", "stored_view"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        pairs = tuple(tuple(p) for p in self.pairs)
        seen = set()
        seen_b = set()
        last = None
        for p in pairs:
            if len(p) != 2 or not all(isinstance(s, str) and s for s in p):
                raise ValueError("pairs entries must be (place_id, place_id): %r" % (p,))
            if p[0] in seen:
                raise ValueError("duplicate query place in shared pairs: %r" % (p[0],))
            #: [Finding A] one-to-one means BOTH sides: a duplicate stored
            #: place would silently alias two query Places onto one target.
            if p[1] in seen_b:
                raise ValueError("duplicate stored place in shared pairs: %r" % (p[1],))
            seen.add(p[0])
            seen_b.add(p[1])
            if last is not None and p[0] < last:
                raise ValueError("pairs must be sorted by query place")
            last = p[0]
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "rotation", _mod2pi(self.rotation, "rotation"))
        for name in ("scale_x", "scale_y"):
            s = _finite(getattr(self, name), name)
            if s <= 0.0:
                raise ValueError("%s must be > 0, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, s)
        object.__setattr__(self, "translation", _f2(self.translation, "translation"))
        tilt = _finite(self.tilt_deg, "tilt_deg")
        if not (-90.0 <= tilt <= 90.0):
            raise ValueError("tilt_deg must be in [-90, 90], got %r" % (tilt,))
        object.__setattr__(self, "tilt_deg", tilt)
        object.__setattr__(self, "combined_score", _finite(self.combined_score,
                                                           "combined_score"))
        scores = tuple((str(c), _finite(s, "channel_score")) for c, s in
                       tuple(self.channel_scores or ()))
        got = [c for c, _ in scores]
        if len(set(got)) != len(got) or any(c not in CHANNELS for c in got):
            raise ValueError("channel_scores must be unique M70 channels: %r" % (got,))
        object.__setattr__(self, "channel_scores", tuple(sorted(scores)))

    @property
    def place_pairs(self) -> Tuple[Tuple[str, str], ...]:
        return self.pairs

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_ALIGNMENT, "query_view": self.query_view,
                "stored_view": self.stored_view,
                "pairs": [list(p) for p in self.pairs],
                "rotation": self.rotation, "scale_x": self.scale_x,
                "scale_y": self.scale_y, "translation": list(self.translation),
                "tilt_deg": self.tilt_deg, "combined_score": self.combined_score,
                "channel_scores": [list(s) for s in self.channel_scores]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SharedAlignment":
        _schema(d, SCHEMA_ALIGNMENT)
        return cls(query_view=d["query_view"], stored_view=d["stored_view"],
                   pairs=tuple(tuple(p) for p in d["pairs"]),
                   rotation=d["rotation"], scale_x=d["scale_x"], scale_y=d["scale_y"],
                   translation=tuple(d["translation"]), tilt_deg=d["tilt_deg"],
                   combined_score=d["combined_score"],
                   channel_scores=tuple(tuple(s) for s in d.get("channel_scores", ())))


@dataclass(frozen=True)
class Evidence:
    """One calibrated per-(channel, class, relation) log-likelihood-ratio entry.

    ``support`` is the count of DISTINCT FIT objects backing the curve (the
    >= 4 gate); ``chance`` is the res16-calibrated zero-signal LLR (== 0.0 at
    chance) that divisive normalization and weak-channel protection read.
    """
    channel: str
    class_: str                       # broad lens/node class the curve covers
    relation: str                     # "" for pure readout/node relations
    log_lr: float                     # calibrated LLR, finite
    chance: float                     # res16 zero-signal LLR, == 0.0 at chance
    support: int                      # distinct FIT objects backing this entry, >= 0
    curve_digest: str                 # digest of the calibration curve of origin

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        for name in ("class_", "relation", "curve_digest"):
            v = getattr(self, name)
            if not isinstance(v, str):
                raise ValueError("%s must be a string" % name)
        if not self.class_:
            raise ValueError("class_ must be non-empty")
        object.__setattr__(self, "log_lr", _finite(self.log_lr, "log_lr"))
        chance = _finite(self.chance, "chance")
        if chance != 0.0:
            raise ValueError("chance must be exactly 0.0 (res16 zero-signal), got %r"
                             % (chance,))
        object.__setattr__(self, "chance", chance)
        support = int(self.support)
        if support < 0:
            raise ValueError("support must be >= 0, got %r" % (self.support,))
        object.__setattr__(self, "support", support)

    @property
    def calibrated(self) -> bool:
        """The >= 4 distinct-FIT-objects floor before departing neutral."""
        return self.support >= 4

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EVIDENCE, "channel": self.channel,
                "class_": self.class_, "relation": self.relation,
                "log_lr": self.log_lr, "chance": self.chance,
                "support": self.support, "curve_digest": self.curve_digest}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Evidence":
        _schema(d, SCHEMA_EVIDENCE)
        return cls(channel=d["channel"], class_=d["class_"], relation=d.get("relation", ""),
                   log_lr=d["log_lr"], chance=d["chance"], support=int(d["support"]),
                   curve_digest=d["curve_digest"])


@dataclass(frozen=True)
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"))

```

### `matching/m70/digests.py:1-50`

```python
"""Source and settings provenance for M70 maps, geometries, and profiles."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from core.digests import settings_digest, source_digest
from graph.cache import ROOT, frontend_source_digest
from graph.recipe import ensure_recipe

_PACKAGE = Path(__file__).resolve().parent
_MAP_SOURCES = ("__init__.py", "contracts.py", "digests.py", "frontend.py", "placemap.py")
_GEOMS_SOURCES = _MAP_SOURCES + ("continuity.py", "graph_keys.py")


def m70_code_digest(root: Path | None = None) -> str:
    base = _PACKAGE if root is None else Path(root)
    return source_digest(base, (p.name for p in base.glob("*.py")))


def map_code_digest(root: Path | None = None) -> str:
    return source_digest(_PACKAGE if root is None else Path(root), _MAP_SOURCES)


def geoms_code_digest(root: Path | None = None) -> str:
    return source_digest(_PACKAGE if root is None else Path(root), _GEOMS_SOURCES)


def provenance(pkg_root: Path | None = None, kind: str = "code", *,
               repo_root: Path | None = None) -> dict[str, str]:
    """Stamp the graph input, live settings, and only the requested artifact kind."""
    key, digest = {
        "map": ("map_code_digest", map_code_digest),
        "geoms": ("geoms_code_digest", geoms_code_digest),
        "code": ("m70_code_digest", m70_code_digest),
    }[kind]
    ensure_recipe()
    return {"settings_digest": settings_digest(),
            "frontend_digest": frontend_source_digest(ROOT if repo_root is None else Path(repo_root)),
            key: digest(pkg_root)}


def verify(stored: Mapping[str, str], pkg_root: Path | None = None,
           kind: str = "code", *, repo_root: Path | None = None) -> None:
    """Reject missing, stale, or wrong-kind provenance."""
    expected = provenance(pkg_root, kind, repo_root=repo_root)
    if stored != expected:
        changed = sorted(key for key in stored.keys() | expected.keys()
                         if stored.get(key) != expected.get(key))
        raise ValueError(f"stale M70 {kind} provenance: {', '.join(changed)}")

```

### `matching/m70/geometry_ops.py:1-44`

```python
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

```

### `matching/m70/graph_keys.py:1-174`

```python
"""Deterministic key and kNN helpers salvaged from orchestration/binder.py.

Pure stateless implementations: no ConceptGraph cache mutation, no Binder
state, explicit ``None`` when a distance is unmeasured, and deterministic
tie-breaking by node id.  Large point sets should use a spatial index; the
notes on each function say when the implementation is an exact small-N
reference.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "canonical_node_key",
    "canonical_pair_key",
    "content_key_index",
    "median_nn_distance",
    "effective_degree_radius",
    "symmetric_knn_filter",
]


def _pattern_table(source: Any) -> Mapping[Any, int]:
    if hasattr(source, "items"):
        return source
    table = getattr(source, "_pattern_node_id_by_key", None)
    return table or {}


def canonical_node_key(source: Any, nid: int) -> Tuple[Any, ...]:
    """Order-independent content key of a node (no build-order dependence).

    ``source`` is either a ``{(lens, sig_hash): nid}`` mapping or an object
    exposing ``_pattern_node_id_by_key``.  Pure and stateless: no cache is
    written onto the graph.  The inverse lookup is a linear scan of the table
    (O(pattern count)); precompute :func:`content_key_index` when keying many
    nodes in a loop.  Falls back to the numeric id when no pattern exists.
    """
    table = _pattern_table(source)
    target = int(nid)
    for key, got in table.items():
        if int(got) == target:
            return (str(key[0]), bytes(key[1]))
    return ("", b"", target)


def content_key_index(source: Any) -> Dict[int, Tuple[Any, ...]]:
    """Precompute ``nid -> canonical content key`` once (deterministic)."""
    table = _pattern_table(source)
    out: Dict[int, Tuple[Any, ...]] = {}
    for key in sorted(table, key=lambda k: (str(k[0]), bytes(k[1]))):
        nid = int(table[key])
        out.setdefault(nid, (str(key[0]), bytes(key[1])))
    return out


def canonical_pair_key(source: Any, u: int, v: int) -> Tuple[Any, ...]:
    """Order-independent content key of an unordered node pair."""
    a = canonical_node_key(source, u)
    b = canonical_node_key(source, v)
    return (a, b) if a <= b else (b, a)


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    k = min(len(a), len(b))
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(k)))


def median_nn_distance(points: Iterable[Optional[Sequence[float]]]
                       ) -> Optional[float]:
    """Median nearest-neighbour Euclidean distance among positioned points.

    Returns ``None`` for fewer than two finite points (no fake zero).  This is
    the exact small-N reference implementation: it is O(N^2) over points, so
    for large N use a spatial index / kNN structure or bound the candidate
    set first.  Coordinates may be any dimension (common dimensions used).
    """
    pts: List[Tuple[float, ...]] = []
    for p in points:
        if p is None:
            continue
        try:
            q = tuple(float(x) for x in p)
        except (TypeError, ValueError):
            continue
        if q and all(math.isfinite(x) for x in q):
            pts.append(q)
    if len(pts) < 2:
        return None
    nn_dists: List[float] = []
    for i, pi in enumerate(pts):
        best = math.inf
        for j, pj in enumerate(pts):
            if i == j:
                continue
            d = _dist(pi, pj)
            if d < best:
                best = d
        if math.isfinite(best):
            nn_dists.append(best)
    if not nn_dists:
        return None
    nn_dists.sort()
    mid = len(nn_dists) // 2
    if len(nn_dists) % 2 == 1:
        return nn_dists[mid]
    return 0.5 * (nn_dists[mid - 1] + nn_dists[mid])


def effective_degree_radius(l_med: Optional[float], *,
                            kappa: float = 1.5,
                            floor: float = 1e-6) -> float:
    """Scale-adaptive radius ``max(kappa * l_med, floor)``.

    ``l_med`` is the scene median nearest-neighbour distance; ``None`` or a
    non-positive value returns the explicit floor.  Pure stateless replacement
    for the Binder method that read ``self._step_l_med`` and P constants.
    """
    if l_med is None or not math.isfinite(float(l_med)) or float(l_med) <= 0.0:
        return float(floor)
    return max(float(kappa) * float(l_med), float(floor))


def symmetric_knn_filter(candidates: List[Tuple],
                         k: int,
                         node_positions: Optional[Mapping[int, Sequence[float]]] = None
                         ) -> List[Tuple]:
    """Keep the symmetric UNION of both endpoints' k nearest candidates.

    Candidates are tuples whose first two entries are endpoint ids and whose
    third (optional) entry is a salience.  Neighbours are ranked by Euclidean
    distance when both endpoints have valid positions (dimension-agnostic),
    else by salience descending; node id is the final deterministic tie-break.
    An edge survives when EITHER endpoint names the other among its own k
    nearest, making the result independent of candidate order.  ``k <= 0``
    returns the input list object unchanged.

    Complexity: one pass over candidates plus a per-node ranking of its
    incident edges (O(E + sum_v deg(v) log deg(v))); no all-pairs candidate
    scan and no spatial-index requirement because the candidate graph is
    supplied.  For large coordinate clouds build positions via a spatial hash
    first if many non-candidate pairs must be excluded.
    """
    if k is None or int(k) <= 0 or len(candidates) <= 1:
        return candidates
    k = int(k)
    nbrs: Dict[int, Dict[int, Tuple]] = {}
    for c in candidates:
        a, b = int(c[0]), int(c[1])
        if a == b:
            continue
        sal = float(c[2]) if len(c) > 2 else 0.0
        dist: Optional[float] = None
        if node_positions is not None:
            pa, pb = node_positions.get(a), node_positions.get(b)
            if (pa is not None and pb is not None
                    and len(pa) >= 2 and len(pb) >= 2):
                dist = _dist(pa, pb)
        rank_a = (0, dist, -sal, b) if dist is not None else (1, -sal, b)
        rank_b = (0, dist, -sal, a) if dist is not None else (1, -sal, a)
        prev_a = nbrs.setdefault(a, {}).get(b)
        if prev_a is None or rank_a < prev_a:
            nbrs[a][b] = rank_a
        prev_b = nbrs.setdefault(b, {}).get(a)
        if prev_b is None or rank_b < prev_b:
            nbrs[b][a] = rank_b
    kept_pairs = set()
    for node, rels in nbrs.items():
        for other, _rk in sorted(rels.items(), key=lambda kv: kv[1])[:k]:
            kept_pairs.add((min(node, other), max(node, other)))
    return [c for c in candidates
            if (min(int(c[0]), int(c[1])), max(int(c[0]), int(c[1])))
            in kept_pairs]

```
