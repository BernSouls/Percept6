"""Assignment candidate indexing + pose decomposition (extracted Step 4).

Verbatim move: typed-edge index builders used to construct
assignment candidate structures, plus _decompose/_pose_ratio.
The Hungarian dustbin solve itself is the final stage inside
_refine (correspondence_refine.py). Zero behaviour change."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)
from .correspondence_proposals import (TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND)
def _decompose(A: np.ndarray) -> Tuple[float, float, float]:
    """(rotation, sx, sy) from a 2x2 affine via the polar decomposition.

    [audit 1C] the axis scales come from ``sqrt(A^T A)`` (the symmetric
    polar factor), whose diagonal is the scale along A's OWN x/y axes --
    no SVD-descending-order swap and NO 90-degree rotation jump when the
    y-scale exceeds the x-scale (the old swap block misreported upright
    tall objects as ``rot = 90 degrees``).
    """
    U, S, Vt = np.linalg.svd(A)
    D = np.diag([1.0, 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0])
    R = U @ D @ Vt
    rot = math.atan2(R[1, 0], R[0, 0]) % TWO_PI
    P = Vt.T @ (S[:, None] * Vt)               # sqrt(A^T A), symmetric
    sx, sy = float(P[0, 0]), float(P[1, 1])
    if sx <= 0.0 or sy <= 0.0:                 # pragma: no cover
        sx, sy = max(sx, 1e-3), max(sy, 1e-3)
    return rot, max(sx, 1e-3), max(sy, 1e-3)


def _pose_ratio(a_matrix: np.ndarray, pm_a: PlaceMap,
                pm_b: PlaceMap) -> Tuple[float, float]:
    """(rot, ratio): global rotation + expected normalized distance ratio
    dist_b/dist_a under the anisotropic pose (g * extent_a / extent_b)."""
    rot = _decompose(a_matrix)[0]
    sv = np.linalg.svd(a_matrix, compute_uv=False)
    g = float(0.5 * (sv[0] + sv[1]))
    ratio = max(g * pm_a.extent, 1e-9) / max(pm_b.extent, 1e-9)
    return rot, ratio


def _typed_indexes(geoms: Optional[Dict[str, ChannelGeometry]]):
    """channel -> (source place-id -> out-edges); endpoints are the string
    place IDs the contract pins (None-safe)."""
    if geoms is None:
        return None
    out: Dict[str, Dict[str, List[GeometryEdge]]] = {}
    for ch in CHANNELS:
        m: Dict[str, List[GeometryEdge]] = defaultdict(list)
        for e in geoms[ch].edges:
            m[e.a].append(e)
        out[ch] = m
    return out


def _typed_target_indexes(geoms: Optional[Dict[str, ChannelGeometry]]):
    """channel -> ((source, target) -> ordered B edges), so matching a
    typed A edge never scans every B edge leaving the same source."""
    if geoms is None:
        return None
    out: Dict[str, Dict[Tuple[str, str], List[GeometryEdge]]] = {}
    for ch in CHANNELS:
        m: Dict[Tuple[str, str], List[GeometryEdge]] = defaultdict(list)
        for e in geoms[ch].edges:
            m[(e.a, e.b)].append(e)
        out[ch] = m
    return out


