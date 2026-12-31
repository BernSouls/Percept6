### `contracts/slots.py:1-363`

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

from contracts.registries import CIRCULAR_CYCLE_LENGTHS, CONSTITUTIONAL_RANGES, GABOR_NSF, GABOR_NT, POPULATION_AXES, b1_slot_layout, b4_slot_layout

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

### `contracts/spatial.py:1-107`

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

from contracts.hashing import clamp, serialize_value

import contracts._text as P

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

### `contracts/types.py:1-903`

```python
"""Signatures, detections, and edge types shared across layers."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import contracts._text as P
from contracts.registries import ABSENT, CIRCULAR_CYCLE_LENGTHS, get_population_axes, get_similarity_ranges, get_slot_weights
from contracts.population import aligned_population_similarity, population_similarity
from contracts.slots import class_slot_distance
from contracts._text import EPSILON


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
    import contracts._text as _P
    if bool(getattr(_P, "KP_POPULATION_PAYLOAD_STRICT", False)):
        raise PopulationPayloadMissing(
            "class %r has registered population axes and the population arm is on, but "
            "this signature carries no population payload: the graph it came from was "
            "built with KP_GRADED_POPULATION off (that flag is in the front-end digest, "
            "so this is a graph built outside the cache path, or a signature made by "
            "hand).  Reading it would score on the plain kernel and call itself the "
            "population arm." % (class_,))

from contracts.hashing import hash_64, hash_64_signed, serialize_bytes, serialize_float, serialize_int, serialize_set, serialize_tuple, serialize_value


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
        from contracts.graded_features import feature_similarity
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
    from contracts.slots import slot_names
    from contracts.population import axis_similarity_measured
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
            import contracts._text as _P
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
            import contracts._text as _P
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

### `fixed_features/cache.py:17-17` — const `ROOT`

```python
ROOT = Path(__file__).resolve().parents[1]
```

### `fixed_features/cache.py:23-28` — def `frontend_source_digest`

```python
def frontend_source_digest(root: Path = ROOT) -> str:
    """Identify the entire graph writer, independent of matcher source."""
    sources = list(_SOURCE_FILES)
    for folder in _SOURCE_DIRS:
        sources.extend(p.relative_to(root).as_posix() for p in (root / folder).glob("*.py"))
    return source_digest(root, sources)
```

### `fixed_features/recipe.py:30-33` — def `ensure_recipe`

```python
def ensure_recipe() -> None:
    """Initialize once; do not overwrite a harness's subsequent overrides."""
    if not _RECIPE_COOKED:
        apply_recipe()
```

### caller `orchestrator/runner.py:1-17` (references `Evidence`)

```python
"""Build Q Stage 1: opt-in sequential runner wiring p6ext to the live
M70 contracts (L0 ego guard, L1 tracked-frame placemap, L2 Phase A/B
tracking, L4<->L5 glue via adapters + KeyframeController + Evidence).

OPT-IN ONLY: nothing in live code imports this module and every live
default is unchanged.  Stage 2 (``p6ext.rigidity``) is wired behind
``enable_stage2``; Stage 3 (``p6ext.partgraph``) behind
``enable_stage3`` [Build S] with scores kept in a separate
``partgraph_*`` namespace (never stacked into L5 evidence).
``p6ext.stage0b`` remains unwired.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
```

### caller `orchestrator/runner.py:20-48` (references `Evidence`)

```python

import fixed_features.frontend as frontend
import similarity_scoring.query_weighting as QW
from geometry_3d.camera_adapter import validate_rotation
import geometry_3d.bundle3d as _bundle3d
import motion_ego_rigidity.dorsal as _dorsal
from channels_placemap.continuity import build_channel_geometries, extract_form_cues
from contracts.contracts import CHANNELS, PlaceMap
from similarity_scoring.correspondence import NoCorrespondence, match_pair
from similarity_scoring.correspondence_score import _unified_channel_sum
from channels_placemap.placemap import build_place_map
from geometry_3d.verify3d import cloud_depth_order_edges, depth_order_agreement, planar_twin, verify_cloud
from fixed_features.local_difference import DenseField

from motion_ego_rigidity.accumulate import Evidence
from attention_memory.adapters import require_frame, verify_anchor
from motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime, estimate_ego
from motion_ego_rigidity.keyframe import AnchorResult, KeyframeController, PartObs, Ports, Status, TopDownBelief
from motion_ego_rigidity.projectors import Ortho, Pinhole, fit_pose
from motion_ego_rigidity.rigidity import Persist, reference_cov, rigidity_2d_test, rigidity_test, seam_test, perspective_relief_px
import attention_memory.partgraph as _partgraph
from attention_memory.memory_attention import AttentionConfig, AttentionVerdict, MemoryAttention, try_snapshot
from attention_memory.attention_cfg import get_attn
from motion_ego_rigidity.ego_cohort import _ego_similarity_2d, _epoch_order, _founding_cohort
from attention_memory.freeze_witnesses import freeze_enc_contrast, freeze_fg_motion_frac
from attention_memory.provisional_seeds import provisional_seed_points
from motion_ego_rigidity.tracking_view import tracked_view_input

```

### caller `orchestrator/runner.py:77-105` (references `Place`)

```python
            pairs = [(by[k], tuple(map(float, v)))
                     for k, v in corr.items() if k in by]
        if not pairs:
            return by, np.zeros((0, 3)), np.zeros((0, 2))
        return (by, np.array([a for a, _b in pairs], float),
                np.array([b for _a, b in pairs], float))
    except Exception:
        return None, None, None


# --------------------------------------------------------------- track map
class TrackIDMap:
    """Persistent ``track_id <-> place_id`` for one sequence.

    Live `Place.place_id` is re-minted per rebuild
    (`placemap.py:1221`), so cross-frame identity lives HERE, assigned
    by correspondence propagation (`inherit`), never on the frozen
    PlaceMap.  Place ids embed their view_id, so they are unique
    across frames of one runner; a place with no predecessor mints a
    fresh track id, and a track whose place vanishes simply stops
    being observed (the controller's Lifecycle ages it out).
    """

    def __init__(self) -> None:
        self._by_pid: Dict[str, str] = {}
        self._by_track: Dict[str, str] = {}
        self._n = 0

    def _mint(self) -> str:
```

### caller `scripts/inspect_channels.py:28-56` (references `CHANNELS`)

```python
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
CH_ATTR = {"BOUNDARY": "boundary", "COLOUR": "colour",
           "SURFACE": "surface", "STRUCTURE": "structure"}
import contracts.contracts as _CT
from channels_placemap.placemap_v2_precompute import (
    RING_RADII, SECTOR_CENTERS)
DIMS = {ch: int(_CT.READOUT_DIMS[ch]) for ch in CHANNELS}
TARGETS = {"cat1": [15, 19, 22, 26, 38, 54, 81],
           "cat5": [51, 238, 239], "cat3": [25, 100, 200],
           "white": [10, 30, 50]}
#: [Phase D] clip file per tag (white's file is a content hash).
CLIP_FILES = {"white": "zds_32c2f85789855cc883a8483279c75f99.mp4"}
EDGE_COLORS = {
    "contour_collinear": "#2ca02c", "contour_cocircular": "#17becf",
    "corner_turn": "#d62728", "parallel_edge": "#9467bd",
```

### caller `scripts/inspect_channels.py:105-133` (references `CHANNELS`)

```python
    cap.release()
    return frames


# --------------------------------------------------------------- captures
def readout_matrices(pm, surface_lum_only=True):
    """pm -> per-channel (n, dim) float arrays + place metadata.

    ``surface_lum_only`` must match the mode the map was BUILT with
    (production default True: build_place_map/build_tracked_map);
    panel_surface labels SURFACE[26]/[27] from it (Commit A)."""
    rods = {r.place_id: r for r in pm.readouts}
    n = len(pm.places)
    mats = {}
    for ch in CHANNELS:
        attr = CH_ATTR[ch]
        m = np.zeros((n, DIMS[ch]), dtype=np.float64)
        for i, p in enumerate(pm.places):
            v = np.asarray(getattr(rods[p.place_id], attr, ()), float)
            k = min(DIMS[ch], len(v))
            if k:
                m[i, :k] = v[:k]
        mats[ch] = m
    flag_names = sorted({k for p in pm.places for k, _ in p.edge_flags})
    flags = {name: np.array(
        [dict(p.edge_flags).get(name, 0.0) for p in pm.places], float)
        for name in flag_names}
    return {
        "mats": mats,
```

### caller `scripts/inspect_channels.py:138-166` (references `CHANNELS`)

```python
        "fw": np.array([p.figure_weight for p in pm.places], float),
        "flags": flags,
        "centroid": tuple(map(float, pm.centroid)),
        "extent": float(pm.extent),
        "support": float(pm.support_radius),
        "view_id": str(pm.view_id),
        "surface_lum_only": bool(surface_lum_only),
    }


def geom_edges(geoms, idx_of):
    out, counts = {}, {}
    if not geoms:
        return out, counts
    for ch in CHANNELS:
        g = geoms.get(ch)
        if g is None:
            continue
        counts[ch] = dict(Counter(e.kind for e in g.edges))
        lst = []
        for e in g.edges:
            if e.a in idx_of and e.b in idx_of:
                lst.append((idx_of[e.a], idx_of[e.b], e.kind, float(e.weight)))
        out[ch] = lst
    return out, counts


def run_capture(tag, frames, targets, tmp_root, z5=False):
    """Z4 closed-loop run; lightweight capture every frame, rich at targets."""
```

### caller `scripts/make_xray_z8b.py:293-321` (references `Place`)

```python
            'frames_with_par_report': sum(1 for t in range(lo,hi+1) if 'par_hard_px' in (figs.get(t,{}).get('seed_info') or {}))}}
    print(f'  clip {tag} t{lo}-{hi}: popped {pop}/{hi-lo+1} {dict(src_c)}')
    return stats

def render_parallax_strip():
    """[Build Z8a.1 #1] synthetic parallax honesty strip:
    (a) lateral two-plane pan + VERIFIED EgoObs -> parallel flow
    ABSTAINS yaw_translation_ambiguity, 0 edges (the Z8a shortcut
    is closed: ego fit alone cannot witness no-rotation);
    (b) same flow + independent gyro witness -> observable,
    near>far sign-correct (raster shown);
    (c) convergent radial two-plane flow -> observable sign-
    correct WITHOUT any gyro witness (FOE branch);
    (d) pure yaw -> ego PLANAR_2D, dorsal abstains (0 false edges)."""
    from contracts.contracts import Place, PlaceMap, PlaceReadouts
    from motion_ego_rigidity.dorsal import MotionField, Flow, GlobalMotion, motion_parallax_order, tracked
    from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime
    from figure.figure import build_figure, rasterize_depth_order, seeds_from_points
    rng = np.random.default_rng(7)
    near = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    far = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    prev = np.vstack([near, far]); cur = prev.copy()
    cur[:30] += [12., 0.]; cur[30:] += [4., 0.]
    cur += rng.normal(0, 0.08, cur.shape)
    obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool), (640, 480), noise_px=0.35)
    ids = [f"p{i}" for i in range(60)]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)), (320., 240.), 200., 0., 0., 0., 0., 3, 8) for i, a in zip(ids, prev))
    ro = tuple(PlaceReadouts(i, (0.,)*17, (0.,)*8, (0.,)*10, (0.,)*24) for i in ids)
    pm = PlaceMap("v", "o", (320., 240.), 200., 30., places, ro)
```

### caller `scripts/make_xray_z8b.py:337-365` (references `PlaceMap`)

```python
    cur_r = prev.copy()
    cur_r[:30] = cen + 1.05 * (prev[:30] - cen)
    cur_r[30:] = cen + 1.015 * (prev[30:] - cen)
    cur_r += rng.normal(0, 0.08, cur_r.shape)
    field_r = tracked(pm, {ids[i]: tuple(cur_r[i]-prev[i]) for i in range(60)})
    cue_rad = motion_parallax_order(pm, field_r, GlobalMotion((320., 240.)), obs, fg_weights=fw0)
    ok_r, tot_r = _sign(cue_rad)
    dord_r = rasterize_depth_order(cue_rad, pm.places, (480, 640), support_radius=30.) if cue_rad.observable else None
    # (d) pure yaw
    th = 0.02; Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    prev_y = prev[:40].copy()
    cur_y = (prev_y-cen)@Rm.T + cen + np.array([2., 0.]) + rng.normal(0, 0.08, prev_y.shape)
    obs_y = classify_ego_regime(prev_y, cur_y, np.ones(40, bool), (640, 480), noise_px=0.35)
    ids_y = [f"p{i}" for i in range(40)]
    pm_y = PlaceMap("v", "o", (320., 240.), 200., 30., places[:40], ro[:40])
    field_y = tracked(pm_y, {ids_y[i]: tuple(cur_y[i]-prev_y[i]) for i in range(40)})
    cue_y = motion_parallax_order(pm_y, field_y, GlobalMotion((320., 240.)), obs_y, fg_weights={p: 0.0 for p in ids_y})
    fig, axs = plt.subplots(1, 4, figsize=(19, 5))
    axs[0].set_facecolor("black")
    for i, a in enumerate(prev):
        c = "red" if i < 30 else "cyan"
        axs[0].plot(a[0], a[1], "o", color=c, ms=4)
        axs[0].arrow(a[0], a[1], (cur[i,0]-prev[i,0])/3, 0, color=c, head_width=3)
    axs[0].set_xlim(0, 640); axs[0].set_ylim(480, 0); axs[0].axis("off")
    axs[0].set_title(f"(a) lateral pan flow\nverified EgoObs: {cue_verified.abstain_reason} edges={len(cue_verified.ordinal_edges)}\nbare label: {cue_bare.abstain_reason}", fontsize=9)
    axs[1].imshow(dord, cmap="RdBu_r", vmin=-1, vmax=1) if dord is not None else axs[1].imshow(np.zeros((480,640)))
    axs[1].axis("off"); axs[1].set_title(f"(b) + gyro witness: observable={cue_gyro.observable}\nedges={len(cue_gyro.ordinal_edges)} sign={ok_g}/{tot_g}", fontsize=9)
    axs[2].imshow(dord_r, cmap="RdBu_r", vmin=-1, vmax=1) if dord_r is not None else axs[2].imshow(np.zeros((480,640)))
    axs[2].axis("off"); axs[2].set_title(f"(c) convergent radial, no gyro: {cue_rad.abstain_reason}\nobs={cue_rad.observable} edges={len(cue_rad.ordinal_edges)} sign={ok_r}/{tot_r}", fontsize=9)
```

### caller `scripts/pc_eval_build_f.py:1-23` (references `READOUT_SCALES`)

```python
#!/usr/bin/env python3
"""Build F2 PC handoff runner: one atomic FIT-only v2 calibration + 2 fast
diagnostics + compact same-category smoke check.

This script is intentionally compact and disk-cached.  It does NOT run
multi-axis sweeps.  A non-time-limited PC run does exactly:

1. ONE atomic v2 FIT-only calibration on ``eth_1_1..eth_8_1`` (strictly
   disjoint from CONFIRM): fits ``READOUT_SCALES`` and
   ``READOUT_TEMPERATURE``, then fits weighted-PAVA ``LLR(coverage)`` and
   ``LLR(dustbin)`` at ``c_out = 0`` from same-category + cross-category FIT
   pairs and writes ``fit.json``.
2. Phase 3 Diagnostic #1 -- Motif ``|LLR|`` distribution fitted on FIT;
   recommends parking motifs if ``|LLR| ~ 0``.
3. Phase 3 Diagnostic #2 -- post-affine residual distribution on confirm
   same-object 000-000 -> 090-022 turns: quantifies plane vs smooth depth vs
   occlusion discontinuity residuals to size ``dorsal.orbit_depth`` / bounded
   local warp follow-up.
4. Compact same-category smoke check (``--per-category 3``): per-channel +
   combined correlation matrix (COLOUR<->SURFACE and BOUNDARY<->STRUCTURE
   decorrelation) and ``vote_conflict`` rate.

Example (from the repository root):
```

### caller `scripts/pc_eval_build_f.py:35-63` (references `CHANNELS`)

```python
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import diagnostics_eval.diagnostics as DIAG
import diagnostics_eval.evaluation as EV
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import contracts.m70_digests as DG
import channels_placemap.placemap as PM
from channels_placemap.placemap_v2_precompute import PLACE_MIN
from similarity_scoring.recognition import ViewGraph

FIT_FOLDER = "1"
```

### caller `scripts/pc_eval_build_f.py:163-191` (references `provenance`)

```python
            with Image.open(rot_path) as im:
                img = np.asarray(im.convert("RGB").resize((size, size)))
        else:
            img = np.ascontiguousarray(np.rot90(base, 1))
    elif variant == "warm":
        img = np.clip(base.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                      0, 255).astype(np.uint8)
    else:
        raise ValueError("unknown variant %r" % (variant,))
    Image.fromarray(img).save(path)
    return path, label


def _code_digests() -> Dict[str, str]:
    """[Build F3 / #9] live code provenance digests for cache keys.

    ``digests.provenance`` stamps settings + frontend + the artifact-kind
    code digest.  Cache entries keyed WITHOUT these (the old behaviour)
    were silently reused after perception/placemap/continuity edits --
    the exact stale-cache failure mode that makes a PC run lie.
    """
    try:
        return dict(DG.provenance(kind="code"))
    except Exception:
        return {"m70_code_digest": DG.m70_code_digest()}


def _places_cache_key(label: str, variant: str, size: int,
                      colour_constancy: Optional[str],
```

### caller `scripts/pc_eval_build_h.py:32-60` (references `CHANNELS`)

```python
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import diagnostics_eval.diagnostics as DIAG
import diagnostics_eval.evaluation as EV
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import contracts.m70_digests as DG
import channels_placemap.placemap as PM
from channels_placemap.placemap_v2_precompute import PLACE_MIN
from similarity_scoring.recognition import ViewGraph

# [Build G] strictly disjoint multi-object split: FIT objects 1-3,
```

### caller `scripts/pc_eval_build_h.py:180-208` (references `provenance`)

```python
        else:
            img = np.ascontiguousarray(np.rot90(base, 1))
    elif variant == "inplane":
        img = np.ascontiguousarray(np.rot90(base, 1))
    elif variant == "warm":
        img = np.clip(base.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                      0, 255).astype(np.uint8)
    else:
        raise ValueError("unknown variant %r" % (variant,))
    Image.fromarray(img).save(path)
    return path, label


def _code_digests() -> Dict[str, str]:
    """[Build F3 / #9] live code provenance digests for cache keys.

    ``digests.provenance`` stamps settings + frontend + the artifact-kind
    code digest.  Cache entries keyed WITHOUT these (the old behaviour)
    were silently reused after perception/placemap/continuity edits --
    the exact stale-cache failure mode that makes a PC run lie.
    """
    try:
        return dict(DG.provenance(kind="code"))
    except Exception:
        return {"m70_code_digest": DG.m70_code_digest()}


def _places_cache_key(label: str, variant: str, size: int,
                      colour_constancy: Optional[str],
```

### caller `scripts/pc_eval_build_h.py:219-247` (references `PlaceMap`)

```python
                            else _code_digests()))
    if load_size is not None:
        #: [Build P] resized pixels are different evidence: the key
        #: must distinguish them (omitted when None so historical
        #: cache keys -- and ETH-80 behaviour -- are untouched).
        _d["load_size"] = int(load_size)
    return _sha1(_d)


def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: Optional[str] = None,
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1",
                         load_size: Optional[int] = None) -> PM.PlaceMap:
    #: [Build P] `load_size` (opt-in): resize pixels at load_view
    #: time.  Default None = historical native-res path, so ETH-80
    #: eval callers stay bit-identical; the CO3D adapter passes
    #: load_size=size to bound native-res memory.
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version,
                            load_size=load_size)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path), size=load_size)
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
```

### caller `attention_memory/attention_wiring.py:5-33` (references `CHANNELS`)

```python
the repo functions; callers enable it only in a test process if needed.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from math import hypot, isfinite
import numpy as np

import similarity_scoring.bounded_knobs as bounded_knobs
import geometry_3d.bundle3d as bundle3d
import similarity_scoring.query_weighting as query_weighting
import diagnostics_eval.diagnostics as m70_diagnostics

from contracts.contracts import CHANNELS
import contracts.contracts as contracts
import similarity_scoring.correspondence as correspondence
import similarity_scoring.retrieval as retrieval
import similarity_scoring.variable_similarity as vsim


def circle_region(circle):
    """AttentionCircle.region -> validated (cx, cy, extent) for repo ROI APIs."""
    region = tuple(float(v) for v in circle.region)
    if len(region) != 3 or not all(map(isfinite, region)) or region[2] <= 0:
        raise ValueError('invalid attention region')
    return region


```

### caller `attention_memory/attention_wiring.py:53-81` (references `SharedAlignment`)

```python
    top, scores = (retrieval.pre_gate(q_sum, c_sum, top_m=n) if n else
                   (np.zeros(0, dtype=int), np.zeros(0, dtype=float)))
    labels = tuple(cand_objects) if cand_objects is not None else \
        tuple(p.object_id for p in cand_pms)
    report = m70_diagnostics.stage1_recall_report(
        q_sum.reshape(1, -1), c_sum, (query_pm.object_id,), labels,
        ks=ks, metric=metric)
    return {'top': top, 'scores': scores, 'report': report}


def match_with_residual(pm_a, pm_b, *, circle=None, region=None, **match_kwargs):
    """Wrap correspondence.match_pair + post_affine_residual_report.

    Uses raw ``a_matrix`` / ``translation`` from the match result when the
    repo later exposes them; otherwise falls back to SharedAlignment (with
    ``reconstructed_without_shear=True``).
    """
    if region is None and circle is not None:
        region = circle_region(circle)
    if region is None and "region" in match_kwargs:
        region = match_kwargs.pop("region")
    #: [Build P] the circle region lives in map-A (query) pixel
    #: coordinates: scope it to side A only.  The candidate map may
    #: live in a centered/different frame (smoke fixtures warp B
    #: into centered coords), where a both-sides gate keeps 0
    #: places and relied on the degenerate-region fallback.
    match_kwargs.setdefault("region_a", region)
    result = correspondence.match_pair(pm_a, pm_b, **match_kwargs)
    alignment = result['alignment']
```

### caller `attention_memory/attention_wiring.py:98-126` (references `CHANNELS`)

```python
    return {'result': result, 'alignment': alignment, 'residual': residual}


def query_weights_with_auc(llrs, *, loo_aucs=None, reliabilities=None, **kwargs):
    """variable_similarity.reliability_from_auc + query_weighting.query_weights."""
    if reliabilities is None:
        if loo_aucs is None:
            raise ValueError('supply reliabilities or loo_aucs')
        reliabilities = vsim.reliability_from_auc(loo_aucs)
    return query_weighting.query_weights(llrs, reliabilities, **kwargs)


def _channel_mask(value):
    if isinstance(value, Mapping):
        return tuple(bool(value.get(ch, False)) for ch in CHANNELS)
    flags = tuple(bool(v) for v in value)
    if len(flags) != len(CHANNELS):
        raise ValueError('channel mask must follow CHANNELS')
    return flags


def place_bundles(pm, depths=None, *, provenance=(), source_views=None,
                  channel_valid=None):
    """PlaceMap + readouts (+ optional dorsal/orbit depths) -> PlaceBundle3D tuple.

    ``channel_valid`` supplies per-place channel validity: a mapping keyed by
    place_id, or a callable(place) -> bool sequence / channel mapping.  Only
    when channel_valid is None (no validity info supplied) does this default
    to ``(True,) * len(CHANNELS)`` for every Place.
```

### caller `channels_placemap/continuity.py:1-15` (references `Place`)

```python
"""[M70 / Item 3] Four channel continuity graphs over identical Place IDs.

Replaces placement_join's uniform 12-NN channel graphs (and their mod-pi /
floor(distance) frame bugs) with four TYPED, channel-specific continuity
geometries built over one view's shared Place map:

  BOUNDARY  contour_collinear / contour_cocircular / corner_turn /
            junction_link / parallel_edge -- weights decay continuously
            with gap length and implied turning angle.
  COLOUR    colour_smooth / colour_continues (which opponent chromaticity
            continues along the chord) / contrast_step (signed a*, b* jump).
  SURFACE   texture_consistent / shading_continuity (axial normal agreement)
            / fold_step / texture_boundary (graded roughness/activity steps).
  STRUCTURE part_offset (long-range normalized offsets) / radial_layout /
            bilateral_symmetry.
```

### caller `channels_placemap/continuity.py:20-48` (references `CHANNELS`)

```python
field was REMOVED: within one map every Place shares the support, so the
"cross-map" formula could only ever emit a dead 0.0 -- a real cross-map
scale term belongs to a future cross-map matcher, not here.  The four kind
vocabularies are pairwise disjoint (the distinct-typed-edges gate), and every
graph carries exactly the map's Place IDs (``contracts.assert_shared_place_ids``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
from contracts.contracts import CHANNELS, KERNEL_MODE, KERNEL_MODES, READOUT_TEMPERATURE, ChannelGeometry, GeometryEdge, PlaceMap, PlaceReadouts

TWO_PI = 2.0 * math.pi

#: [v2.1] absolute physical minimums for step decisions (Lab units and
#: activity/roughness units).  The view-internal 75th percentile is kept
#: only as an adaptive upper part; these floors stop a uniform object from
#: turning sensor noise into a full-strength step kind.
COLOUR_STEP_MIN_LAB: float = 8.0
SURFACE_ROUGH_STEP_MIN: float = 0.10
SURFACE_ACT_STEP_MIN: float = 0.05
#: [Build O audit] v2 step floors are the PURE absolute thresholds (no
#: p75 replacement -- see the v2 branch below), so they must sit inside
#: the measured v2 log-DoG difference distribution.  Measured on cached
#: ETH-80 v2 maps: |dRough| med 0.052 / p75 0.099 (the shared 0.10 sits
```

### caller `channels_placemap/continuity.py:144-172` (references `TWO_PI`)

```python
#: designation + sampling for the cross-view discrimination gate.
DISC_SAMPLES: int = 40
DISC_RANDOMS: int = 10
#: [AUDIT 5] STRUCTURE (r_norm, theta) is EXCLUDED from the discrimination
#: verdict: the positives are designated by exactly those object-centered
#: coordinates, so scoring with STRUCTURE would be circular.  The other three
#: separable channels carry the test.
EVAL_CHANNELS: Tuple[str, ...] = ("BOUNDARY", "COLOUR", "SURFACE")
#: step-branch thresholds are the pairwise 75th percentile of the view
#: (deterministic, view-internal -- not a tuned constant).
STEP_PERCENTILE: float = 75.0


def _wrap(a: float) -> float:
    return a % TWO_PI


def _axial_diff(a: float, b: float) -> float:
    """Axial (mod pi) distance between two orientations, in [0, pi/2]."""
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _wrap_signed_pi(a: float, b: float) -> float:
    """Signed (b - a) folded to (-pi, pi]."""
    return (b - a + math.pi) % TWO_PI - math.pi



```

### caller `channels_placemap/placemap.py:1-15` (references `Place`)

```python
"""[M70 / Item 2] The master Place map: one shared map per view.

Salient landmarks (corners / junctions / blobs / peaks) plus non-redundant
sampling over the view's ACTIVE perception and dense-contrast structure --
``frontend.load_view`` graph anchors and ``dense_field`` nodes, never a
background-only scan and never an external mask.  Local patch support is
``SUPPORT_FRAC`` (12.5%, spec 10-15%) of the perception-derived active object
extent, pooled as polar rings x angular sectors in each Place's DIRECTED frame.

Frame provenance (Directed Frame Rule): ``frame_angle`` and ``theta`` are the
outward radial vector from the perception-derived centroid -- a directed axis
by construction, canonical [0, 2*pi).  Two frame modes are selectable:
``frame_mode="radial"`` (default, shipped behaviour) and
``frame_mode="polarity_gated"`` (opt-in ablation: gradient polarity wins at
EVERY radius when the local structure coherence clears the floor).
```

### caller `channels_placemap/placemap.py:16-44` (references `Place`)

```python

Fovea hook (M70 v2 / section 7): ``region=(cx, cy, extent)`` restricts the
active anchor population (and therefore ``object_frame``) to a disk of
radius ``extent / 2`` around ``(cx, cy)``. ``region=None`` uses the full view.

Readout layout (fixed; ``contracts.READOUT_DIMS`` pins the four separable
vectors and ``contracts.READOUT_SCALES`` the fixed physical cross-image scales):
  BOUNDARY  24 sector gradient densities + corner presence + junction
            presence + SIGNED figure-side border ownership + scale-
            normalized signed isophote curvature + T-junction (occlusion)
            presence + 3D-vertex (Y/L/ARROW) presence + contour termination
            presence + 8 axial oriented-energy bins                       = 39
  COLOUR    48 sector (a*, b*) pairs + circular chroma-EDGE orientation
            (cos 2theta, sin 2theta, coh; double-angle, rotated into the
            Place canonical frame) + anchor Lab (L, a*, b*) + coarse
            low-frequency colour (L* mean, L* contrast, coarse chroma mean)
                                                                        = 57
  SURFACE   24 sector dense-activity + roughness + isotropy + mean
            activity + mean coh + cos2phi/sin2phi (fold/chroma-edge
            orientation double-angle, also canonical-frame relative) +
            smooth-shading gradient (magnitude, frame-relative dir cos,
            dir sin)                                                    = 33
  STRUCTURE radius + axial canonical cos/sin + local landmark density +
            elongation + directional dispersion + radial alignment      = 7

[M70 v2] BOUNDARY slot 26 is now the SIGNED figure-side ownership in [-1, 1]
(mean decoded signed ownership of nearby BORDER_OWNERSHIP detections; +1 =
figure on the directed side, -1 = the named neighbour/ground side, 0.0 =
absent).  This changes slot semantics, so readout schema is v2 and every
```

### caller `channels_placemap/placemap.py:51-79` (references `TWO_PI`)

```python
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, Place, PlaceMap, PlaceReadouts


# --- Stage 2 Step 3: implementation split behind this facade. ---
# Constants + v2 precompute live in placemap_v2_precompute (lowest
# sibling); frame/anchor selection in placemap_frame; per-place
# readouts in placemap_readouts.  All names re-exported here so
# every existing `matching.m70.placemap.<name>` path is unchanged.
from channels_placemap.placemap_v2_precompute import TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SMOOTH_SIGMA_FRAC, POLARITY_COHERENCE_MIN, _FAMILY_PRIORITY
from channels_placemap.placemap_v2_precompute import _snr_valid_mask, _rgb_to_lab, colour_fields, _view_precompute
from channels_placemap.placemap_frame import figure_weight_map, _pixel_figure_frame, _moment_seed, _weighted_object_frame, _place_figure_weight, _in_region, object_frame, coverage
from channels_placemap.placemap_readouts import _sig_family, isophote_curvature, smoothed_grey_grad, _polarity_and_coherence, _directed_frame, _sample, surface_activity_map, _readouts_for, _near_mask, _sidecar_positions, _graph_flags
from channels_placemap.placemap_v2_precompute import GRID_MAX_NODES, GRID_SCALE_INDEX, GRID_SITE_FACTOR
from channels_placemap.placemap_v2_precompute import V2_LOG_EPS, V2_SHADOW_MIN, V2_CLIP_MAX, CURVATURE_GRAD_MIN


def build_place_map(path: str, *, view_id: str, object_id: str,
                    target: int = PLACE_TARGET,
                    region: Optional[Sequence[float]] = None,
                    pool_mode: str = "point",
                    frame_mode: str = "radial",
                    boundary_orient_mode: str = "hist8",
                    boundary_flag_mode: str = "soft",
```

### caller `channels_placemap/placemap_frame.py:3-31` (references `COLOUR_CONSTANCY_MODES`)

```python
Verbatim move from matching/m70/placemap.py: object frame,
figure-weight frame, ``active_anchors`` and coverage/gate helpers.
(The b2_proposers frame-exclusion lives in build_place_map, which
stays in the placemap.py facade.)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES, Place, PlaceMap, PlaceReadouts
from channels_placemap.placemap_v2_precompute import TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, COUNT_VARIATION_MAX, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SECTOR_CENTERS, RING_RADII, BOUNDARY_DIM, COLOUR_DIM, SURFACE_DIM, STRUCTURE_DIM, SMOOTH_SIGMA_FRAC, RADIAL_R_NORM_MAX, POLARITY_COHERENCE_MIN, RADIAL_BLEND_LO, RADIAL_BLEND_HI, CURVATURE_COHERENCE_MIN, CURVATURE_GRAD_MIN, RGH_FLOOR, ISOTROPY_SHRINK, ORIENT_BINS, _FAMILY_BY_CLASS, _FAMILY_PRIORITY
from channels_placemap.placemap_v2_precompute import FIGURE_BORDER_DELTA_E, FIGURE_BORDER_FRAC, FIGURE_BORDER_INLIER_FRAC, FIGURE_PIXEL_EPS, FIGURE_PIXEL_MIN_COUNT, FIGURE_RAMP_LO, FIGURE_RAMP_MIN_HI, GRID_MAX_NODES, GRID_SCALE_INDEX, GRID_SITE_FACTOR, _rgb_to_lab, _uniform_border_stats, _border_inlier_frac, _border_mask
from channels_placemap.placemap_readouts import _sample


def figure_weight_map(img: np.ndarray, prev_uniform: bool = None
                      ) -> Tuple[np.ndarray, bool]:
    """Return ``(weight_map, uniform_border)`` for one RGB view.

    The backdrop colour is the per-channel Lab median of the frame border.
    The border must be UNIFORM (>= 90% of its pixels within 16 delta-E of that
    median) before any background colour is trusted.  On a uniform border the
    map is a soft ramp in [0, 1] on Lab distance from the backdrop: 0 = the
    backdrop itself, 1 = clearly different (figure/interior).  On a cluttered
```

### caller `channels_placemap/placemap_frame.py:143-171` (references `Place`)

```python
    r = np.linalg.norm(pts - c, axis=1)
    order = np.argsort(r, kind="mergesort")
    cum = np.cumsum(wts[order]) / tot
    p90_i = int(np.searchsorted(cum, 0.90))
    p90 = float(r[order[min(p90_i, len(order) - 1)]])
    extent = max(2.0 * p90, 8.0)
    return c, extent, p90 * OBJECT_CORE_FRAC


def _place_figure_weight(fig_map: np.ndarray, uniform_border: bool,
                         x: float, y: float, support_r: float,
                         border_own: float = 0.0,
                         interior_map: Optional[np.ndarray] = None,
                         border_own_vec=None, centroid=None) -> float:
    """Soft mean figure map in the Place support disk.

    When the frame backdrop is uniform, the map's disk mean is combined with
    signed border ownership (when a nearby BORDER_OWNERSHIP measurement
    exists) as an interior cue.  A non-uniform border previously abstained
    -> 1.0; [Part 4] the enclosure interior field now unconditionally
    replaces that abstention (verified non-saturating; see
    runner._l8_interior_map): ``enc_disk`` is the interior-map disk mean; a
    strong border-ownership signal (|own| > 0.125) blends it
    70/30 with the ownership term.  [Commit B/F13] missing /
    mismatched / non-finite interior maps now abstain to 0.5 (maximum
    uncertainty) instead of the legacy 1.0 -- 1.0 read as CERTAIN
    figure membership fabricated from no evidence at all.  This touches ONLY
    the returned figure_weight -- never BOUNDARY/SURFACE/STRUCTURE
    descriptors or edge weights.
```

### caller `channels_placemap/placemap_frame.py:378-406` (references `PlaceMap`)

```python
        centroid, _extent, core_r = object_frame(frame_pts2)
    graph_pts = graph_pts[np.linalg.norm(graph_pts - centroid, axis=1)
                          <= core_r]
    dense_pts = np.asarray([(float(n.x), float(n.y))
                            for n in getattr(field, "nodes", ())],
                           dtype=np.float64).reshape(-1, 2)
    if len(dense_pts):
        if region is not None:
            dense_pts = dense_pts[_in_region(dense_pts, region)]
        dense_pts = dense_pts[np.linalg.norm(dense_pts - centroid, axis=1)
                              <= core_r]
    return (np.vstack([graph_pts, dense_pts]) if len(dense_pts) else graph_pts)


def coverage(pm: PlaceMap, anchors: np.ndarray) -> float:
    """Fraction of active anchors within a Place's support disk."""
    if not len(anchors):
        return 1.0
    covered = _covered_mask([(float(p.anchor[0]), float(p.anchor[1]))
                             for p in pm.places], anchors, pm.support_radius)
    return float(covered.mean())


def count_variation(counts: Sequence[int]) -> float:
    """Max deviation from the mean Place count, as a fraction (gate <= 0.20)."""
    if not len(counts):
        raise ValueError("no view counts")
    arr = np.asarray(counts, dtype=np.float64)
    mean = float(arr.mean())
```

### caller `channels_placemap/placemap_readouts.py:2-30` (references `COLOUR_CONSTANCY_MODES`)

```python

Verbatim move from matching/m70/placemap.py: ``_readouts_for``,
``_boundary_extended``, ``_structure_extended`` and the
colour/surface readout helpers.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES, Place, PlaceMap, PlaceReadouts
from channels_placemap.placemap_v2_precompute import TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, COUNT_VARIATION_MAX, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SECTOR_CENTERS, RING_RADII, BOUNDARY_DIM, COLOUR_DIM, SURFACE_DIM, STRUCTURE_DIM, SMOOTH_SIGMA_FRAC, RADIAL_R_NORM_MAX, POLARITY_COHERENCE_MIN, RADIAL_BLEND_LO, RADIAL_BLEND_HI, CURVATURE_COHERENCE_MIN, CURVATURE_GRAD_MIN, RGH_FLOOR, ISOTROPY_SHRINK, ORIENT_BINS, _FAMILY_BY_CLASS, _FAMILY_PRIORITY
from channels_placemap.placemap_v2_precompute import V2_LOG_EPS, V2_SHADOW_MIN, _snr_valid_mask

def _family(class_name: str) -> str:
    return _FAMILY_BY_CLASS.get(str(class_name).upper(), "sample")


_JUNCTION_RAW = frozenset({"T", "TJUNCTION", "T-JUNCTION", "Y", "L",
                           "ARROW", "YJUNCTION", "LJUNCTION"})

def _sig_family(sig) -> str:
    """Family from a graph signature ``(Detection.k, TypedSignature)``.

    [Build A3] Junction/vertex detections carry their subtype in ``k`` (T,
```

### caller `channels_placemap/placemap_readouts.py:143-171` (references `TWO_PI`)

```python
    if not len(wx):
        return None, 0.0
    mx = float(wx.mean())
    my = float(wy.mean())
    l11 = float((wx * wx).mean())
    l22 = float((wy * wy).mean())
    l12 = float((wx * wy).mean())
    tr = l11 + l22
    if tr <= 1e-12:
        return None, 0.0
    disc = math.sqrt(max((l11 - l22) ** 2 + 4.0 * l12 * l12, 0.0))
    coherence = float(min(max(disc / tr, 0.0), 1.0))
    if mx == 0.0 and my == 0.0:
        return None, coherence
    return math.atan2(my, mx) % TWO_PI, coherence


def _directed_frame(ax: float, ay: float, cx: float, cy: float, *,
                    r_norm: float = 1.0, polarity: Any = None,
                    coherence: Any = None) -> float:
    """The Place's DIRECTED frame axis, canonical [0, 2*pi).

    [AUDIT 3] Near the object centroid (r_norm < RADIAL_R_NORM_MAX) the
    outward radial is a short lever -- atan2(dy, dx) flips under sub-support
    translation.  There gradient POLARITY wins when the local structure
    coherence clears POLARITY_COHERENCE_MIN; low coherence falls back to the
    radial axis; a degenerate radial falls back to polarity, else 0.  Any
    replacement must still return a directed [0, 2*pi) angle -- never mod pi.

```

### caller `channels_placemap/placemap_readouts.py:175-203` (references `TWO_PI`)

```python
    between polarity and radial -- a >45deg jump from noise).  Now
    ``w_pol = coh_w * rad_w`` with smoothstep weights (coherence
    0.15->0.50 ramp; r_norm RADIAL_BLEND_LO->HI ramp, semantics kept),
    so the frame moves continuously with both.  [Remediation R1] the
    blend is a SHORTEST-ARC rotation (slerp) from radial toward
    polarity, NOT a unit-vector sum: the vector sum passes through
    zero for antipodal polarity at w_pol=0.5, and the old <0.05
    deadband only hid that single point -- sweeping w_pol across
    0.52->0.53 snapped the frame 180deg.  Slerp is continuous in
    w_pol for every fixed (polarity, radial) pair (the antipodal
    midpoint frames perpendicular, the continuous path).
    """
    dx, dy = float(ax) - float(cx), float(ay) - float(cy)
    if dx == 0.0 and dy == 0.0:
        return (float(polarity) % TWO_PI) if polarity is not None else 0.0
    radial = math.atan2(dy, dx) % TWO_PI
    if polarity is None:
        return radial
    try:
        _coh = float(coherence) if coherence is not None else 0.0
    except (TypeError, ValueError):
        _coh = 0.0
    if not math.isfinite(_coh):
        _coh = 0.0
    _coh = min(max(_coh, 0.0), 1.0)

    def _smooth01(u: float) -> float:
        u = min(max(float(u), 0.0), 1.0)
        return u * u * (3.0 - 2.0 * u)
```

### caller `channels_placemap/placemap_v2_precompute.py:3-31` (references `COLOUR_CONSTANCY_MODES`)

```python
Verbatim move from matching/m70/placemap.py.  Hosts the module
constants block (lowest sibling in the dependency order) and the
colour/precompute stack feeding placemap_frame/placemap_readouts.
``_view_precompute`` here is the golden-v2 bit-identity surface.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES, Place, PlaceMap, PlaceReadouts

TWO_PI = 2.0 * math.pi

#: map-size contract (~100-200 Places per view; greedy fills to the target).
PLACE_TARGET: int = 150
PLACE_MIN: int = 100
PLACE_MAX: int = 200
#: patch disk as a fraction of the active object extent (spec: 10-15%).
SUPPORT_FRAC: float = 0.125
N_RINGS: int = 3
N_SECTORS: int = 8
#: Item-2 gates.
COVERAGE_GATE: float = 0.90
COUNT_VARIATION_MAX: float = 0.20
```

### caller `channels_placemap/placemap_v2_precompute.py:34-62` (references `READOUT_DIMS`)

```python
#: non-redundant sampling: minimum separation between Place anchors, as a
#: fraction of the patch radius.  DETERMINISTIC relaxation ladder: a full pass
#: at the current level that cannot reach the target drops to the next level and
#: re-scans (accepted Places are never evicted), so a packed object still fills
#: the ~100-200 contract without ever merging duplicates at one level.
MIN_SEP_LADDER: Tuple[float, ...] = (0.75, 0.55, 0.40, 0.30)
#: coverage repair uses the ladder's last level.
MIN_SEP_RELAXED_FRAC: float = MIN_SEP_LADDER[-1]

SECTOR_CENTERS: Tuple[float, ...] = tuple(
    (j + 0.5) * TWO_PI / N_SECTORS for j in range(N_SECTORS))       # (j+0.5)*45deg
RING_RADII: Tuple[float, ...] = tuple(
    (i + 0.5) / N_RINGS for i in range(N_RINGS))                    # ring centers, /R

#: aliases of the contract layout -- contracts.READOUT_DIMS is the source of
#: truth (COLOUR includes the circular chroma triplet; SURFACE the two
#: circular fold slots).
BOUNDARY_DIM: int = READOUT_DIMS["BOUNDARY"]                          # 58
COLOUR_DIM: int = READOUT_DIMS["COLOUR"]                              # 61
SURFACE_DIM: int = READOUT_DIMS["SURFACE"]                            # 33
STRUCTURE_DIM: int = READOUT_DIMS["STRUCTURE"]                        # 29

#: [AUDIT 3] scale-proportional smoothing + polarity framing.
#: gaussian sigma for the grey used by gradients/Hessians, as a fraction of
#: the patch support (1/8 -> true contour curvature, not 1-px noise).
SMOOTH_SIGMA_FRAC: float = 1.0 / 8.0
#: directed-frame upgrade: below this object-centered radius the radial axis
#: is a short lever (unstable across views); use gradient polarity when the
#: local structure-tensor coherence clears this floor, else fall back.
```

### caller `channels_placemap/placemap_v2_precompute.py:66-94` (references `Place`)

```python
#: r_norm band, so moving a Place across 0.12 never flips its patch 180 deg.
RADIAL_BLEND_LO: float = 0.06
RADIAL_BLEND_HI: float = 0.24
#: [v2.1] signed isophote curvature floor: below this structure-tensor
#: coherence (or with a zero gradient) the curvature is 0.0 (no claim).
CURVATURE_COHERENCE_MIN: float = 0.15
#: [v2.2] gradient-magnitude floor (grey units / px on the smoothed grey):
#: a weak gradient cannot support a reliable curvature claim either.
#: [Build F2] `smoothed_grey_grad` now returns log(linear_grey + eps)
#: gradients (exposure invariant); gradients are d/dpx of log luminance.
#: [v2.2 BUG FIX] historical linear-light grey gradient units were in [0, 1]
#: (gradients 1e-4 .. 1e-1 per px), NOT
#: on a 0..255 scale -- the 0.5 floor was above the whole distribution
#: (max ~0.10), so `isophote_curvature` returned 0.0 at EVERY real anchor
#: and BOUNDARY[27] / Place.curvature_norm were identically zero.  0.5 on a
#: 0..255 grey is 0.5/255 = 0.00196 in these units.
CURVATURE_GRAD_MIN: float = 0.5 / 255.0
#: [v2.1] roughness denominator floor: flat zero-activity patches report
#: ~0, never 50.0 from dividing by 1e-6.
RGH_FLOOR: float = 0.05
#: [v2.1] axial-vector shrinkage pseudo-count: a single noisy dense node
#: cannot force isotropy to 0.0.
ISOTROPY_SHRINK: float = 3.0
#: [v2.2] BOUNDARY oriented-energy histogram: 8 axial (mod pi) bins over
#: the Place support, weighted by gradient magnitude.
ORIENT_BINS: int = 8

#: sig class -> landmark family (uppercased).  Everything else samples.
#: [AUDIT 3] T/Y/L/Arrow/RegionShape are junction/region structure, not
```

### caller `consensus/consensus.py:257-285` (references `DENSE_NORMALISER`)

```python
    arr = np.asarray(flow, dtype=np.float64)
    if arr.shape != (shape[0], shape[1], 2):
        raise ValueError(
            f"flow must have shape (H,W,2)={shape + (2,)}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("flow contains non-finite values")
    return arr


def _normaliser() -> str:
    """Mirror of local_difference._normaliser (the parameter if
    declared, else the module default "local")."""
    try:
        import contracts._text as P
        v = str(getattr(P, "DENSE_NORMALISER", "") or "local")
    except ImportError:
        v = "local"
    return v if v in ("local", "local_none", "global", "none") else "local"


def _denominator(surround: np.ndarray, mode: str) -> np.ndarray:
    """Local-Weber denominator, exactly as dense_field builds it."""
    if mode == "global":
        return np.full_like(surround, max(float(np.median(surround)),
                                          _WEBER_EPS))
    if mode == "none":
        return np.ones_like(surround)
    if mode == "local_none":
        return np.maximum(surround, _WEBER_EPS)
```

### caller `contours_ownership/chain_formation.py:542-570` (references `ENDSTOP_ENERGY_K`)

```python
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
        )
    return (
        np.asarray(keep_a, dtype=np.int64),
        np.asarray(keep_b, dtype=np.int64),
        np.asarray(keep_d2, dtype=np.float64),
    )


_TIE_EPS = 1e-9


def _raw_floor(plane: np.ndarray) -> Tuple[float, float, float]:
    """(med, rawMAD, med + ENDSTOP_ENERGY_K*rawMAD) of one channel slice.

    Raw MAD (no 1.4826 sigma-consistent scale): the statistic is a gate,
    not a sigma estimator.  Local import keeps this module standalone.
    """
    import contracts._text as P
    a = np.asarray(plane, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0, 0.0, 0.0
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    return med, mad, med + float(P.ENDSTOP_ENERGY_K) * mad


```

### caller `contours_ownership/chain_formation.py:580-608` (references `ENDSTOP_FLANK_KAPPA`)

```python
    Mirrors EndStoppedLens.step exactly:
      mx  = max over channels of ( Eg >= ENDSTOP_ENERGY_FRAC * gmax
                                   ? rel_best : -inf )  (energy-gated)
      size = max(3, round(ENDSTOP_NMS_MULT * L_px)), L_px = max(1, kappa*3)
      rim  = round(ENDSTOP_RIM_FRAC * L_px)  (suppressed border)
    When `eg` is None (the synthetic-fixture bundle) the energy gate is
    skipped and every NMS maximum is a claim.

    A claim must also clear the R-D3 floor on its OWN channel (the
    A5 / witness-floor convention); weaker samples are not claims.
    """
    import contracts._text as P
    from scipy import ndimage
    nt, nsf, H, W = rel_best.shape
    L_px = max(1.0, P.ENDSTOP_FLANK_KAPPA * 3.0)
    size = max(3, int(round(P.ENDSTOP_NMS_MULT * L_px)))
    rim = int(round(P.ENDSTOP_RIM_FRAC * L_px))
    # [Audit] the per-pixel channel pick must honour the same energy
    # mask as the peak map: EndStoppedLens argmaxes over
    # energy-qualified channels only, so an unqualified channel with a
    # higher ratio must not win the claim here either.
    energy_ok_flat = None
    if eg is not None:
        Eg = np.asarray(eg, dtype=np.float32)
        gmax = float(Eg.max()) if Eg.size else 0.0
        if gmax > 1e-6:
            energy_ok = Eg >= P.ENDSTOP_ENERGY_FRAC * gmax
            energy_ok_flat = energy_ok.reshape(nt * nsf, H, W)
            mx = np.where(energy_ok, rel_best, -np.inf).max(axis=(0, 1))
```

### caller `contours_ownership/chain_formation.py:693-721` (references `ENDSTOP_EPS_Q`)

```python
        eg = None
    if rel_best.ndim != 4:
        raise ValueError(
            "endstopped_map rel_best must be (n_theta, n_sf, H, W), "
            "got shape %r" % (rel_best.shape,))
    n_theta, nsf, H, W = rel_best.shape
    if thetas is None:
        thetas = np.array([float(it) * math.pi / float(n_theta)
                           for it in range(n_theta)], dtype=np.float64)
    # floors: med + k*MAD_raw per channel slice, eps_q backstop
    floors = np.empty((n_theta, nsf), dtype=np.float64)
    for it in range(n_theta):
        for isf in range(nsf):
            _m, _mad, _fl = _raw_floor(rel_best[it, isf])
            floors[it, isf] = max(_fl, float(P.ENDSTOP_EPS_Q))
    sp = float(spacing)
    frac = (np.arange(_N_SAMPLES, dtype=np.float64) + 0.5) / _N_SAMPLES
    # [R-D3 A5] the evidence is the LENS' OWN detections on the map: an
    # (H, W) claim map, channel_flat+1 per floored NMS peak, floored on the
    # claim's own channel; never an argmax over the raw plane, never the
    # envelope of a straight edge.
    claim_ch = None
    if sides is not None:
        claim_ch = _endstopped_claims(rel_best, eg, floors)
    flat_rel = rel_best.reshape(n_theta * nsf, H, W)
    flat_side = (sides.reshape(n_theta * nsf, H, W)
                 if sides is not None else None)
    flat_floors = floors.ravel()
    ch_theta = np.repeat(np.asarray(thetas, dtype=np.float64), nsf)
```

### caller `contours_ownership/chain_polylines.py:28-56` (references `CHAIN_MIN_POLYLINE`)

```python
curvature-tuned description of that trace.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import contracts._text as P

# [Commit G] single source in contracts._text (was a drifted local
# literal shadowing an unread _text value of 8; live value unchanged):
# a chain polyline with fewer points than this cannot carry a shape --
# 3 is the minimum for a non-degenerate turn angle at the middle vertex.
CHAIN_MIN_POLYLINE = int(P.CHAIN_MIN_POLYLINE)

# curvature of a 3-point arc is 2*sin(turn/2)/|chord|; a straight run has
# turn == 0. Bins span [0, CURV_CLIP] as a graded, unsigned quantity.
CURV_CLIP = 0.35
N_CURV_BINS = 8

# [SPEED] Memo of the ring traversal, keyed by the exact (points, indices,
# link_order) triple [Build L / #13]. The traversal is a pure function of
# that triple, and the four
# callers ask for the same ring several times per closed chain. The cache
# is bounded; the oldest entry is evicted first.
_RING_ORDER_CACHE: Dict[Any, Optional[List[int]]] = {}
_RING_ORDER_CACHE_MAX = 256
_RING_ORDER_MISS = object()
```

### caller `contours_ownership/chain_polylines.py:176-204` (references `PEAK_ANCHOR_BASE`)

```python
    if not closed or len(pts) < 3:
        return (cx, cy, 0.0)
    acc = 0.0
    for i in range(len(pts) - 1):
        acc += pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1]
    return (cx, cy, abs(acc) / 2.0)


def member_entries(det: Any,
                   anchor_positions: Optional[Dict[Any, Any]]
                   ) -> List[Tuple[int, Tuple[float, float]]]:
    """(peak_index, (x, y)) per member, in the chain's own rho order.

    `peak_index` is the peak's index in the FIELD's peak list, recovered
    from the anchor as `anchor - PEAK_ANCHOR_BASE`. That distinction
    matters: the chain's rho order can arrive permuted, so positional index
    in this list is arbitrary and must not be used for any tie-break. The
    field peak index is the stable identity.
    """
    if det is None or anchor_positions is None:
        return []
    out: List[Tuple[int, Tuple[float, float]]] = []
    base = int(P.PEAK_ANCHOR_BASE)
    for role in getattr(det, "rho", ()) or ():
        if len(role) < 2 or role[0] != "member":
            continue
        pos = anchor_positions.get(role[1])
        if pos is None:
            continue
```

### caller `contours_ownership/chain_polylines.py:489-517` (references `CHAIN_MIN_POLYLINE`)

```python
        a = pts[order[(i - 1) % n]]
        b = pts[order[i]]
        c = pts[order[(i + 1) % n]]
        v1x, v1y = b[0] - a[0], b[1] - a[1]
        v2x, v2y = c[0] - b[0], c[1] - b[1]
        total += math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)
    if abs(abs(total) - 2.0 * math.pi) > 0.5 * math.pi:
        return None
    return order


def chain_polyline_for_detection(
    det: Any,
    anchor_positions: Optional[Dict[Any, Any]],
    min_points: int = CHAIN_MIN_POLYLINE,
) -> Optional[Dict[str, Any]]:
    """Everything the Shape lenses need, computed once per chain.

    Returns a dict (or None when the chain is unusable) with:
      points      ordered polyline
      closed      ring flag (closure_bin on the PEAK_CHAIN signature)
      curvatures  signed curvature sequence
      curvature_hist  2*n_bins graded histogram
      turns       raw turn angles
      area        shoelace area (0 when open)
      centroid    (cx, cy)
      length      total Euclidean path length

    Computing this once keeps the five Shape lenses from recomputing the
```

### caller `contours_ownership/contour_field.py:8-36` (references `FFT_KERNEL_THRESHOLD`)

```python

This module is standalone. It returns numpy arrays and a list of peak
dicts. It does not emit Detection objects, does not touch the graph,
does not import from binder / mapper / cores / distributor / the old
contours module. Peak-to-Detection conversion is Stage 2.

Determinism
-----------
- float32 throughout; Python floats are cast to np.float32 before any
  array arithmetic.
- integer-pixel shifts only; `int(round(k * cos(theta)))` is IEEE-754
  deterministic on the same input.
- sorted iteration for every tie-break.
- direct convolution (scipy.ndimage.convolve, mode="reflect") for
  kernels at or below FFT_KERNEL_THRESHOLD; fftconvolve otherwise. BLAS
  threading is capped at the project's standard single-worker setting
  (enforced at the top of perception.filters, inherited here).

Runtime note
------------
The beam integration is a shift-and-sum over integer offsets along
each orientation. O(n_theta * n_sf * K) numpy slice operations, K =
int(3 * wavelength). No dense O(N^2) pair loop. Measured runtime is
reported by the diagnostics block at the bottom of this file.

Documented approximations
-------------------------
1. AF angular tolerance (|theta_p - theta_q| < 0.35 rad) is applied
   by treating each orientation channel independently. A fractional
```
