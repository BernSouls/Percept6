### caller `contours_ownership/chain_formation.py:612-640` (references `CONTOUR_INTERIOR_PERCENTILE`)

```python
        if Eg.ndim == 4 and Eg.size:
            try:
                from contours_ownership.contour_field import \
                    front_end_scale as _fes
                _fe = float(_fes(int(Eg.shape[-2]), int(Eg.shape[-1])))
            except (ImportError, AttributeError, TypeError, ValueError):  # [C2/FF-21]
                _fe = 1.0
            _sf_min = P.GABOR_SF_MIN / max(_fe, 1e-6)
            _sigma_min = P.GABOR_SIGMA_X_FRAC / max(_sf_min, 1e-6)
            _marg = int(max(1, math.ceil(3.0 * _sigma_min)))
            _marg = min(_marg, max(1, (min(H, W) - 1) // 2))
            _interior = Eg[:, :, _marg:H - _marg, _marg:W - _marg]
            if _interior.size:
                _s_ref = float(np.percentile(
                    _interior, P.CONTOUR_INTERIOR_PERCENTILE))
                if _s_ref >= 1e-9:
                    gmax = _s_ref
        if gmax > 1e-6:
            energy_ok = Eg >= P.ENDSTOP_ENERGY_FRAC * gmax
            energy_ok_flat = energy_ok.reshape(nt * nsf, H, W)
            mx = np.where(energy_ok, rel_best, -np.inf).max(axis=(0, 1))
            mxf = ndimage.maximum_filter(mx, size=size)
            pk = (mx >= mxf) & energy_ok.any(axis=(0, 1))
        else:
            pk = np.zeros((H, W), dtype=bool)
    else:
        mx = rel_best.max(axis=(0, 1))
        mxf = ndimage.maximum_filter(mx, size=size)
        pk = mx >= mxf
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

# curvature of a 3-point arc is the Menger curvature 2*sin(turn)/|chord|
# (turn = exterior angle at the middle vertex; equals 1/R on a circle);
# a straight run has turn == 0. Bins span [0, CURV_CLIP] as a graded,
# unsigned quantity.
CURV_CLIP = 0.35
N_CURV_BINS = 8

# [SPEED] Memo of the ring traversal, keyed by the exact (points, indices,
# link_order) triple [Build L / #13]. The traversal is a pure function of
# that triple, and the four
# callers ask for the same ring several times per closed chain. The cache
# is bounded; the oldest entry is evicted first.
_RING_ORDER_CACHE: Dict[Any, Optional[List[int]]] = {}
```

### caller `contours_ownership/chain_polylines.py:210-238` (references `PEAK_ANCHOR_BASE`)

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

### caller `contours_ownership/chain_polylines.py:529-557` (references `CHAIN_MIN_POLYLINE`)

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
  (enforced at the top of fixed_features.filters, inherited here).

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

### caller `contours_ownership/contour_field.py:39-67` (references `PEAK_MIN_INTEGRATION_ABS`)

```python
   blend at neighbouring channels would over-count collinear support.
2. Cocircular support (plan: circle through two orientations with
   radius in [5, 200], tangent error < 0.15) is approximated here by a
   single wide isotropic Gaussian of the summed complex field. The
   full pair computation is O(N^2) over orientation pairs and is not
   implemented.
3. V4 curvature in this module is the directional derivative of the
   dominant-orientation field along its perpendicular. Menger
   curvature on the ridge polyline (A1) is the definitive measure and
   is computed at peak positions after ridge extraction.
4. Peak descriptor `phase_bin` is 4-bin (plan: 4 bins). Ridge peak
   spacing is 1.0 * median_wavelength (plan: 1.0).
5. Peak gating is relative-AND-absolute. The relative term keeps the
   top of the field on real images; the absolute term
   (PEAK_MIN_INTEGRATION_ABS) exists because a relative threshold
   alone normalises noise against itself and lets a structure-free
   frame through.
"""

from __future__ import annotations

import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import convolve as nd_convolve
from scipy.ndimage import maximum_filter
```

### caller `contours_ownership/contour_field.py:68-96` (references `FRONT_END_REF_DIAGONAL_PX`)

```python
from scipy.signal import fftconvolve

import contracts._text as P
from fixed_features.filters import GaborBank


# =============================================================================
# Parameters
# =============================================================================

def _p(name: str, default):
    return getattr(P, name, default)


_FRONT_END_REF_DIAGONAL_PX = _p("FRONT_END_REF_DIAGONAL_PX",
                                362.0386719678744)

# [A5#6] The bank parameters are captured ONCE, here, and used by both the
# field fingerprint and the bank check. Reading four of them live through
# `getattr(P, ...)` in the fingerprint while building the sfs ladder from
# import-time constants made the fingerprint internally inconsistent.
_GABOR_SIGMA_X_FRAC = float(_p("GABOR_SIGMA_X_FRAC", 0.0))
_GABOR_ASPECT = float(_p("GABOR_ASPECT", 0.0))
_GABOR_KERNEL_SIZE_FROM_MAX_SIGMA = bool(
    _p("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", False))
_GABOR_KERNEL_MAX = int(_p("GABOR_KERNEL_MAX", 0))
_GABOR_N_THETA = int(_p("GABOR_N_THETA", 12))
_GABOR_N_SF = int(_p("GABOR_N_SF", 5))
_GABOR_SF_MIN = float(_p("GABOR_SF_MIN", 0.06))
```

### caller `contours_ownership/contour_peak.py:1-21` (references `Detection`)

```python
"""perception/contour_peak.py -- CONTOUR_PEAK detections from field peaks.

Stage A2 of the front-end replacement. Stage A0/A1 built
`perception.contour_field` and validated it (deterministic, blank-safe,
persistence-passing). This module turns that field's peak list — peaks of the
continuous V1/V2 integration field, NOT discrete shock segments — into
`Detection` objects that downstream consumers will eventually read.

Additive: nothing here mutates the old front end, the old lenses, or the
pipeline, and nothing consumes CONTOUR_PEAK yet. A4 migrates consumers; this
stage only makes the detections exist.

WHAT THIS DOES NOT PROVE
------------------------
* That downstream lenses can read CONTOUR_PEAK. That is A4 work.
* That these signatures are discriminative. That is A3 (the bake-off).
* That the anchor scheme is final. It is caller-supplied; A4 reconciles it.

The anchor interface is deliberately pass-through: the caller owns the allocator
and the anchor_positions dict, because anchor identity is a pipeline-wide
decision (Position detections, border ownership and the spatial binders must
```

### caller `contours_ownership/contour_peak.py:27-55` (references `CONTOUR_PEAK_STRENGTH_CLIP`)

```python

import math
from typing import Any, Callable, Dict, List, Tuple

import contracts._text as P
from contracts.registries import CONTOUR_PEAK_STRENGTH_Z_SCALE
from contracts.types import Detection, TypedSignature

K_PEAK = "CONTOUR_PEAK"
CLASS_PEAK = "CONTOUR_PEAK"
RELATION_PEAK = "CONTOUR_PROFILE"

# --- slot bin definitions (fixed, documented, tunable) --------------------
# The spans are MEASURED, not tuned: see the constants and their provenance
# in src/parameters/_text.py (CONTOUR_PEAK_STRENGTH_CLIP /
# CONTOUR_PEAK_COHERENCE_CLIP) and the measurement script
# diagnostics/_p0_peak_distributions.py (4200 field peaks over 16 real
# ETH-80 frames, canon 256, the production luminance).
#
# The old numbers (STRENGTH_CLIP = 20 with a claimed p50 of 17.0, and
# COHERENCE_CLIP = 0.15 with a claimed max of 0.147) came from a stale
# measurement (5 images, an older field formula). The measured COHERENCE
# distribution has p50 = 0.1527, so the old clip put 72 % of the peaks in
# the TOP bin: the slot carried one level for most of the population and
# the graded population bump sat on the axis' edge.
#
# The measured distributions (16 frames, 4200 peaks):
#   signed_curvature      min -0.523  p50 -0.001  max 0.521   (2643 distinct)
#   bend_angle            min  0.000  p50  0.189  max 7.218
```

### caller `contours_ownership/contour_peak.py:57-85` (references `CONTOUR_PEAK_COHERENCE_CLIP`)

```python
#   coherence             min  0.096  p50  0.153  max  0.492
# Bin edges are chosen from these observed ranges; anything outside the range
# is clipped to the nearest edge, which keeps the signature total.
N_CURV_BINS = 8
CURV_CLIP = 0.6          # |signed_curvature| observed max 0.521; clip at 0.6
N_BEND_BINS = 8
BEND_CLIP = 1.5          # observed p99 1.182; clip at 1.5 rather than the
                         # outlier max 7.2, so a single wild bend does not
                         # collapse the top bin's meaning
N_STRENGTH_BINS = 8
# [P1-6] the MEASURED span of the strength slot (see _text.py).
STRENGTH_CLIP = float(P.CONTOUR_PEAK_STRENGTH_CLIP)
N_COHERENCE_BINS = 8
# [P1-6] the MEASURED span of the coherence slot (see _text.py).
COHERENCE_CLIP = float(P.CONTOUR_PEAK_COHERENCE_CLIP)

Z_CLAMP_LO, Z_CLAMP_HI = 0.0, 1.0


def _clip_bin(value, clip, n_bins):
    """Map a float to a bin index in [0, n_bins-1] by clipping to a range."""
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return 0
    v = float(value)
    if v < 0.0:
        v = 0.0
    if v > clip:
        v = clip
    q = int(math.floor(v / (clip / float(n_bins))))
```

### caller `contours_ownership/contour_structure.py:4-32` (references `clamp`)

```python
shim so every existing import path keeps working. Importers per
diagnostics/_item4_symbol_audit.md.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy.ndimage import maximum_filter

import contracts._text as P
from contracts.hashing import (  # noqa: F401
    clamp,
)
from contours_ownership.polar import (  # noqa: F401
    _angle_diff,
    _axial_angle_diff,
    _axial_wrap_sf,
    signed_menger,
)


def _local_edge_at(lum, cy, cx):
    """(contrast, polarity, sharpness, orientation) at one pixel."""
    h, w = lum.shape

    def at(y, x):
```

### caller `contours_ownership/contour_structure.py:72-100` (references `T_JUNCTION_MAX_GAP`)

```python

def _detect_t_junctions(
    regions: List[Dict[str, Any]], *, scale: float = 1.0
) -> List[Tuple[int, int, Tuple[float, float], float]]:
    """[v9] Geometric T-junction detection. Returns
    [(stem_region_idx, top_region_idx, contact_point, confidence)].

    [FIX-6/CO-19] pixel-denominated thresholds (max gap, min foreign arc)
    scale with the front-end scale -- at 512px the old unscaled 6px gap /
    10px arc demanded a far tighter contact than the same physical
    junction at 256px.  Closed stems are skipped: a closed polyline has
    no endpoint, so it cannot terminate on a bar (its "ends" are the
    same point twice)."""
    sc = max(float(scale), 1e-3)
    max_gap = P.T_JUNCTION_MAX_GAP * sc
    min_arc = P.T_JUNCTION_MIN_FOREIGN_ARC * sc
    tjs: List[Tuple[int, int, Tuple[float, float], float]] = []
    for i, r_stem in enumerate(regions):
        poly_stem = r_stem.get("boundary_polyline", [])
        if not poly_stem or len(poly_stem) < 2:
            continue
        if bool(r_stem.get("is_closed", False)) or (
                len(poly_stem) >= 2
                and math.hypot(float(poly_stem[0][0]) - float(poly_stem[-1][0]),
                               float(poly_stem[0][1]) - float(poly_stem[-1][1])) <= 1e-6):
            continue        # closed stem: no endpoint to terminate on a bar
        for is_start in (True, False):
            pt = poly_stem[0] if is_start else poly_stem[-1]
            tan_stem_in = _tangent_at(poly_stem, at_start=is_start)
```

### caller `contours_ownership/contour_structure.py:119-147` (references `T_JUNCTION_MAX_PERP_DEV`)

```python
                        best_idx = k
                if best_d > max_gap:
                    continue
                lo = max(0, best_idx - 3)
                hi = min(len(poly_top) - 1, best_idx + 3)
                if hi - lo < 1:
                    continue
                p_lo, p_hi = poly_top[lo], poly_top[hi]
                tan_top = math.atan2(
                    p_hi[1] - p_lo[1], p_hi[0] - p_lo[0]
                )
                ang = abs(_angle_diff(tan_stem_out, tan_top))
                ang = min(ang, math.pi - ang)
                perp_dev = abs(ang - math.pi / 2.0)
                if perp_dev > P.T_JUNCTION_MAX_PERP_DEV:
                    continue
                gap_conf = 1.0 - best_d / max_gap
                perp_conf = 1.0 - perp_dev / P.T_JUNCTION_MAX_PERP_DEV
                len_conf = min(
                    1.0, top_arc / (2.0 * min_arc)
                )
                confidence = gap_conf * perp_conf * len_conf
                if confidence < P.OCCLUSION_MIN_CONFIDENCE:
                    continue
                contact_pt = (
                    (pt[0] + poly_top[best_idx][0]) / 2.0,
                    (pt[1] + poly_top[best_idx][1]) / 2.0,
                )
                tjs.append((i, j, contact_pt, confidence))
```

### caller `contours_ownership/depth.py:1-27` (references `serialize_value`)

```python
"""perception/depth.py -- depth DAG helpers (Tarjan, constraint
resolution, spatial clustering).

MOVE ONLY from higher_lens_helpers.py (whole file, one concern).
"""
from __future__ import annotations

import math
from collections import defaultdict
import heapq
from typing import Any, Dict, List, Optional, Set, Tuple
from contracts.hashing import (  # noqa: F401
    serialize_value,
)
from contracts.types import (  # noqa: F401
    Detection,
)


# The Binder and higher lenses share one interpretation of Detection.rho.
# Ignore malformed roles and use explicit ordinals, with canonical bytes as
# a tie-break, so results do not depend on extraction or set iteration order.
def _extract_member_anchors(det: Detection) -> List[Any]:
    """Observation anchors of a higher-tier detection's members, in rho
    ordinal order."""
    pairs: List[Tuple[int, bytes, Any]] = []
    for role in det.rho:
```

### caller `contours_ownership/depth.py:63-91` (references `Detection`)

```python
def _pos_dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    """Euclidean distance over at most 3 dims (workspace is 2D/3D)."""
    dims = min(len(a), len(b), 3)
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(dims)))

def _anchor_pos(
    anchor: Any,
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
) -> Optional[Tuple[float, ...]]:
    if not anchor_positions:
        return None
    return anchor_positions.get(anchor)

def spatial_clustering(
    dets: List[Detection],
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
    radius: float,
    unpositioned: str = "drop",
) -> List[List[Detection]]:
    """Connected components by spatial proximity.

    A detection whose anchor has no position cannot be placed in any
    component.  ``unpositioned="drop"`` (the historical behaviour) omits it
    from the output; ``"singleton"`` returns it as its own one-member
    component so the caller can see it was not clustered.  Either way the
    choice is now explicit instead of an unlogged ``continue``.
    """
    if unpositioned not in ("drop", "singleton"):
        raise ValueError("unpositioned must be 'drop' or 'singleton'")
```

### caller `contours_ownership/depth.py:94-122` (references `Detection`)

```python
    if not anchor_positions:
        # [U30 D6] An empty position table cannot place ANY detection:
        # "singleton" yields one one-member component per detection;
        # "drop" yields nothing.  Never fall back to "all dets as one
        # component" — that binds mutually unplaceable detections.
        if unpositioned == "singleton":
            return [[d] for d in dets]
        return []
    # [C1] uniform-grid neighbour search (exact-value-preserving): a
    # detection within `radius` of a query point lies in the query
    # point's cell or an adjacent one (cell = radius).  Component
    # MEMBERSHIP is identical to the full scan; the member ORDER is
    # re-sorted to the original `dets` order before returning, so the
    # output lists are byte-identical to the full-scan version.
    components: List[List[Detection]] = []
    assigned: Set[Detection] = set()
    _grid: Dict[Tuple[int, int], List[Detection]] = {}
    if radius > 0.0:
        for d in dets:
            _p = anchor_positions.get(d.alpha)
            if _p is None or len(_p) < 2:
                continue
            _grid.setdefault(
                (int(math.floor(_p[0] / radius)),
                 int(math.floor(_p[1] / radius))), []).append(d)
    _order = {id(d): k for k, d in enumerate(dets)}
    for d in dets:
        if d in assigned:
            continue
```

### caller `contours_ownership/fragment_ownership.py:55-83` (references `_detection_sort_key`)

```python

All geometry is read from positions the lenses already maintain, so this module
is testable without an image and deterministic: chains are visited in
detection-sort order and every tie-break is explicit.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import contracts._text as P

from contracts.hashing import serialize_value, _detection_sort_key
from contours_ownership.chain_flanks import ChannelSampler, PERPENDICULAR_SCALE
from contours_ownership.chain_polylines import chain_is_closed, order_ring_positions
from contours_ownership.ownership import combine_ownership_logodds, ownership_logodds, ownership_probability

__all__ = [
    "fragment_ownership_records",
    "DEFAULT_WEIGHTS",
]

#: Fallback log-odds weights, used when `P.BO_LOGODDS_WEIGHTS` is absent.
#: These are the seed values; the fitted values are produced by
#: diagnostics/_round10_C_fit.py on the synthetic ground-truth corpus.
DEFAULT_WEIGHTS: Dict[str, float] = {
    "convexity": 1.0,
```

### caller `contours_ownership/fragment_ownership.py:87-115` (references `BO_LOGODDS_WEIGHTS`)

```python

#: |ownership| below this is treated as ambiguous: no side, and no edge step.
_AMBIGUOUS = 0.02


_WEIGHTS_CACHE: Optional[Dict[str, float]] = None
_CALIBRATION_CACHE: Optional[Dict[str, float]] = None


def _weights() -> Dict[str, float]:
    """The log-odds cue weights, in precedence order.

    1. the FITTED file (`parameters/_ownership_weights.json`), written by
       diagnostics/_round10_C_fit.py -- logistic fit on the synthetic corpus;
    2. the `P.BO_LOGODDS_WEIGHTS` override;
    3. `DEFAULT_WEIGHTS` (the seeds, identical to the shipped parameter).
    """
    global _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is not None:
        return dict(_WEIGHTS_CACHE)
    fitted = None
    try:
        import json
        import os
        path = os.path.join(os.path.dirname(getattr(P, "__file__", "")),
                            "_ownership_weights.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
```

### caller `contours_ownership/fragment_ownership.py:144-172` (references `BO_CALIBRATION_SLOPE`)

```python
        import json
        import os
        path = os.path.join(os.path.dirname(getattr(P, "__file__", "")),
                            "_ownership_calibration.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            got = data.get("logistic") if isinstance(data, dict) else None
            if isinstance(got, dict):
                fitted = {"slope": float(got.get("slope", 1.0)),
                          "intercept": float(got.get("intercept", 0.0))}
    except (ImportError, OSError, ValueError, TypeError, AttributeError):  # [C2/FF-21] JSON calibration load
        fitted = None
    if fitted is None:
        fitted = {"slope": float(getattr(P, "BO_CALIBRATION_SLOPE", 1.0)),
                  "intercept": float(getattr(P, "BO_CALIBRATION_INTERCEPT",
                                              0.0))}
    _CALIBRATION_CACHE = dict(fitted)
    return dict(_CALIBRATION_CACHE)


# -- geometry ---------------------------------------------------------------

def _travel_members(det: Any, anchor_positions: Dict[Any, Any]):
    """(anchors, positions, peak_indices, closed) in TRAVEL order.

    Members are taken from the chain's rho roles in the order the emitter wrote
    them. For a closed chain that order is index order, which is not a walk, so
    the ring is reordered along the contour when a simple cycle is found; if it
```

### caller `diagnostics_eval/evaluation.py:13-41` (references `CHANNELS`)

```python
from __future__ import annotations

import argparse
import json
import os
from time import perf_counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import channels_placemap.placemap as PM
import similarity_scoring.retrieval as RT
import similarity_scoring.variable_similarity as VS
from channels_placemap.placemap_v2_precompute import PLACE_MIN

SIZE = 128
FIT_OBJECTS = ("fit_ellipse", "fit_oval", "fit_square", "fit_triangle",
               "fit_cross", "fit_tall")
CONFIRM_OBJECTS = ("confirm_triangle", "confirm_cross")
```

### caller `diagnostics_eval/evaluation.py:167-195` (references `PlaceMap`)

```python
            masks[split][oid] = {}
            views[split][oid] = {}
            variants = (("base", "base", False), ("rot90", "rot90", False),
                        ("warm", "warm", False), ("clutter", "clutter", True))
            for vname, kind, clutter in variants:
                if split == "fit" and vname == "clutter":
                    continue
                img, mask = render_scene(spec, kind, size, clutter=clutter)
                views[split][oid][vname] = _build_vg(root, oid, vname, img)
                masks[split][oid][vname] = mask
    return {"views": views, "masks": masks, "size": int(size)}


# ------------------------------------------------------------ BAG & helpers
def bag_score(query_pm: PM.PlaceMap, cand_pm: PM.PlaceMap,
              keep_channels: Optional[Sequence[str]] = None) -> float:
    """Plain patch-matching baseline: bag-of-Places chamfer similarity."""
    version = CT.descriptor_version_of_readouts(query_pm.readouts)
    if CT.descriptor_version_of_readouts(cand_pm.readouts) != version:
        raise ValueError("descriptor version mismatch in bag_score")
    fa = RT.place_features(query_pm)
    fb = RT.place_features(cand_pm)
    kq = RT.PRE_GATE_KQ
    q = fa[:int(kq)] if kq is not None and len(fa) > int(kq) else fa
    c = fb
    dims = CT.readout_dims_for(version)
    slices = []
    off = 0
    for ch in CHANNELS:
```

### caller `diagnostics_eval/evaluation.py:213-241` (references `descriptor_version_for_dims`)

```python
        m = np.where(fin, part, 0.0).sum(axis=2) / np.maximum(cnt, 1)
        ok = cnt > 0
        sim_sum += np.where(ok, m, 0.0)
        sim_cnt += ok
    sim = sim_sum / np.maximum(sim_cnt, 1.0)
    return float(sim.max(axis=1).mean())


def _feature_row(scores: dict) -> np.ndarray:
    fm = scores.get("feature_mse")
    if fm is None:
        raise ValueError("diagnostics missing feature_mse")
    parts = []
    try:
        version = CT.descriptor_version_for_dims(
            {ch: len(fm[ch]) for ch in CHANNELS})
        temps = CT.readout_temperature_for(version)
    except (ValueError, KeyError):
        temps = CT.READOUT_TEMPERATURE
    for ch in CHANNELS:
        m = np.asarray(fm[ch], dtype=np.float64)
        T = float(temps[ch])
        parts.append(np.exp(-m / max(T, 1e-9)))
    return np.concatenate(parts)


def _edge_row(scores: dict) -> np.ndarray:
    et = scores.get("edge_terms")
    if isinstance(et, dict):
```

### caller `docs/tensor_frame_eval_harness.py:33-61` (references `READOUT_SCALES`)

```python
        v = -np.sin(th)*(xx-cx) + np.cos(th)*(yy-cy)
        img[(u/rx)**2 + (v/ry)**2 <= 1.0] = rng.integers(30, 200, 3)
    for _ in range(10):
        x0, y0 = rng.integers(10, 220, 2)
        img[y0:y0+3, x0:x0+rng.integers(8, 40)] = rng.integers(0, 255)
    return img

def wrap(d): return (d + math.pi) % (2*math.pi) - math.pi

def scaled_vec(r):
    out = []
    for ch, attr in (("BOUNDARY","boundary"), ("COLOUR","colour"),
                     ("SURFACE","surface"), ("STRUCTURE","structure")):
        v = np.asarray(getattr(r, attr), float)
        s = np.array(CT.READOUT_SCALES[ch][:len(v)])
        out.append(v / np.maximum(s, 1e-9))
    return np.concatenate(out)

def evaluate(pa, pb, tf_xy, dphi, tol):
    B = np.array([p.anchor for p in pb.places])
    VB = np.array([scaled_vec(r) for r in pb.readouts])
    devs, hits, tot = [], 0, 0
    for i, p in enumerate(pa.places):
        q = np.array(tf_xy(*p.anchor))
        d = np.hypot(B[:,0]-q[0], B[:,1]-q[1])
        k = int(np.argmin(d))
        if d[k] > tol: continue
        tot += 1
        devs.append(abs(wrap(pb.places[k].frame_angle - p.frame_angle - dphi)))
```

### caller `enclosure/enclosure.py:19-47` (references `INTERIOR_EDGE_PENALTY`)

```python
from scipy.ndimage import maximum_filter
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from contours_ownership.chain_flanks import planes_from_rgb
import contracts._text as P
from enclosure.interior_field import _downsample, _edge_magnitude, _normalise_magnitude, _upsample

if TYPE_CHECKING:
    from consensus.consensus import BoundaryLayers


# [Build Z7h] screened-Poisson enclosure constants, dedicated to
# this solver -- deliberately NOT perception.interior_field's
# INTERIOR_EDGE_PENALTY / INTERIOR_ENCLOSURE_SCALE, whose chamfer
# cost/scale semantics they do not share (interior_field itself is
# untouched).  Calibration (synthetics only, probe table in
# docs/verification/xray_z7h/findings.md): at kappa=60, k_lam=36 --
# empty max 0; single-bar behind-region p95 0.000; closed rings
# r6/r15/r28 interior means 0.69/0.83/0.86 with p95-p5 plateau
# spread <= 0.01 and outside max 0.000; off-centre ring flat with
# out mean 0.004 / out p95 0.021; open-C clearly below closed;
# soft rings (e=0.5/0.25) contrasts 0.67/0.49; 3px-gap and
# border-touch rings honest with no cliff; speckle clutter
# (e=0.15-0.30) mean 0.018 / p95 0.060 (background not inflated).
# Work size 128 vs 96 benchmarked at 720x1280: 128 steady-state
# ~50-70 ms/frame (free solve cached) with clutter out-mean 0.053
# vs 96 at ~32-44 ms but out-mean 0.085 -- 128 keeps the Z7f
# resolution floor at chamfer-parity cost (Z7g 4-wall chamfer
```

### caller `enclosure/enclosure.py:133-161` (references `INTERIOR_WORK_SIZE`)

```python
    steady state).  The output ``clip(1 - v_edge/max(v_free,1e-9),
    0, 1)`` divides out the border-distance decay; by the maximum
    principle ``v_edge <= v_free`` pointwise, so the field is
    bounded and smooth -- no Voronoi switch, no box shadow, no
    wake behind a bar beyond the screening length.

    [Build Z7d, retained] F drives the diffusion directly from a
    barrier composed through the module's noise-floor
    normalisation (luminance + chroma only), never via
    ``interior_field(edge=...)``, which unconditionally maxes in
    the raw texture-orientation barrier that floods textured
    frames (see :func:`_enclosure_map`).  Down/upsampling reuses
    ``perception.interior_field``'s block-MAX ``_downsample`` and
    bilinear ``_upsample`` verbatim; the work floor is local
    (``_SP_WORK``), not ``INTERIOR_WORK_SIZE``.
    """
    h, w = int(shape[0]), int(shape[1])
    if h < 3 or w < 3:
        return np.zeros((h, w), np.float32)
    e, ycen, xcen, _f = _downsample(np.asarray(edge, np.float64),
                                    _SP_WORK)
    hw, ww = e.shape
    if min(hw, ww) < 3:
        return np.zeros((h, w), np.float32)
    lam = _SP_K_LAM / float(min(hw, ww)) ** 2
    cond = 1.0 / (1.0 + _SP_KAPPA * np.clip(e, 0.0, 1.0))
    cond[0, :] = cond[-1, :] = cond[:, 0] = cond[:, -1] = 1.0
    A, rhs = _sp_assemble(cond, lam)
    with warnings.catch_warnings():
```

### caller `enclosure/interior_field.py:1-29` (references `INTERIOR_EDGE_PENALTY`)

```python
"""perception/interior_field.py -- bounded-diffusion interior/exterior field.

THE GAP THIS FILLS. The representation had no per-pixel figure-ground signal:
regions carried a single hard `interior=(x,y)` point from polygon containment
(`perception/chain_regions.py`), and `BO_WEIGHTS` in `parameters/_text.py`
(reserved keys `enclosure`, `convexity`, `symmetry`, ...) was DEFINED but never
consumed by any lens. Enclosure -- "which side of this boundary is the object we
own" -- therefore had no source.

WHAT IT COMPUTES. A SOFT, signed interior(+)/exterior(-) scalar field. For every
pixel we ask how much EXTRA path cost the edges impose on getting to the image
frame, against the same trip through an edge-FREE image:

    geo_barrier = geodesic distance from the frame where crossing an edge costs
                  (1 + INTERIOR_EDGE_PENALTY * edge) per pixel entered,
    geo_free    = the same geodesic distance when every pixel costs 1,
    interior    = clip((geo_barrier - geo_free) / INTERIOR_ENCLOSURE_SCALE, 0, 1)
    signed      = 2*interior - 1                     (+ inside, - outside)

This is why it fills: any point sealed inside a closed high-edge boundary must
pay the extra edge cost to escape, so its interiorness is > 0 across the WHOLE
enclosed area. It is why a blank image reads 0 EVERYWHERE (the two trips are
identical -- enclosure must be EARNED by edges, and a finite-A artifact of a
naive bounded diffusion is impossible). And it is why the field is SOFT: the
geodesic is computed on a coarse working grid and bilinearly upsampled, so the
boundary transition is graded rather than a hard mask.

WHY A BOUNDED DIFFUSION, NOT A HARMONIC SOLVE. The enclosure signal lives in the
FINITE-TIME spread of the frame value; the steady state of `div(g grad u)=0` with
```

### caller `enclosure/interior_field.py:44-72` (references `INTERIOR_EDGE_PENALTY`)

```python

import hashlib
import math
import zlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
import contracts._text as P

_INF = 1.0e18


def _params() -> Tuple[float, float, int, int, float]:
    return (
        float(P.INTERIOR_EDGE_PENALTY),
        float(P.INTERIOR_ENCLOSURE_SCALE),
        int(P.INTERIOR_WORK_SIZE),
        int(P.INTERIOR_FIELD_CACHE_SIZE),
        float(P.INTERIOR_EDGE_FLOOR_PCT),
    )


def interior_fingerprint() -> str:
    """Stable digest of everything that changes the field, so a cache keyed on
    content hash can never hand back a field built under other parameters."""
    extra = (getattr(P, "INTERIOR_EDGE_NOISE_K", 2.0),
             getattr(P, "INTERIOR_EDGE_SCALE_PCT", 90.0),
             #: [M38 / F8] the absolute floor and the chromatic barrier are part of the field's
             #: identity: a cached field built without them must never be served under them.
```

### caller `enclosure/interior_field.py:136-164` (references `INTERIOR_EDGE_NOISE_K`)

```python
    floor_b = np.maximum(med + k * 1.4826 * mad, abs_min)
    ys0 = np.arange(bh) * block
    xs0 = np.arange(bw) * block
    ycen = ys0 + (np.minimum(block, h - ys0) - 1) / 2.0
    xcen = xs0 + (np.minimum(block, w - xs0) - 1) / 2.0
    up = _upsample(floor_b, ycen, xcen, h, w)
    return gaussian_filter(up, sigma=max(block / 4.0, 1.0), mode="nearest")


def _normalise_magnitude(mag: np.ndarray) -> np.ndarray:
    """A raw gradient magnitude -> [0, 1], against the FRAME'S OWN noise floor and edge scale."""
    mag = np.asarray(mag, dtype=np.float64)
    if mag.size == 0:
        return np.zeros_like(mag)
    k = float(getattr(P, "INTERIOR_EDGE_NOISE_K", 2.0))
    top = float(getattr(P, "INTERIOR_EDGE_SCALE_PCT", 90.0))
    med = float(np.median(mag))
    mad = float(np.median(np.abs(mag - med)))
    #: [M38 / F8] THE FLOOR HAS AN ABSOLUTE ANCHOR.  `median + k*1.4826*MAD` is RELATIVE: on a
    #: plane with no gradient at all (an isoluminant frame, luminance span 1.5e-8) it still ranks
    #: the float rounding errors and normalises the largest of them to a FULL-STRENGTH barrier --
    #: measured: `edge.max() = 1.000` and 10 % of the frame above half scale on an image whose
    #: luminance is constant.  Half a grey level is the smallest gradient this data can express,
    #: so nothing below it is an edge, whatever the frame's own spread says.
    abs_min = float(getattr(P, "INTERIOR_EDGE_ABS_MIN", 0.5 / 255.0))
    floor = max(med + k * 1.4826 * mad, abs_min)
    #: [F2.1] local/global floor blend (INTERIOR_FLOOR_LOCAL: 1.0 =
    #: trust the locally-quiet floor where it is lower, 0.0 = the
    #: legacy frame-global floor bit-for-bit).  The scale stays the
```

### caller `fixed_features/_anchors.py:1-25` (references `PEAK_ANCHOR_BASE`)

```python
"""[M36/AUDIT-C2] ONE ANCHOR NAMESPACE PER LOOKUP.

An anchor is only meaningful INSIDE the band of the layer that minted it, and the
bands are disjoint by construction:

===========================  =========================================
producer                     alpha
===========================  =========================================
field-tiling (Color,         ``u``, the region id (0 .. a few hundred)
Texture, Orientation)
CONTOUR_PEAK                 ``PEAK_ANCHOR_BASE + i``                  (1e9 + i)
BorderOwnership              the fragment's CONTOUR_PEAK anchor        (1e9 + i)
PEAK_CHAIN                   ``PEAK_ANCHOR_BASE + CHAIN_ANCHOR_OFFSET + k``
Corner                       ``PEAK_ANCHOR_BASE + CORNER_ANCHOR_OFFSET + k``
===========================  =========================================

`PEAK_ANCHOR_BASE` is 1e9, `CHAIN_ANCHOR_OFFSET` is 1e5 and a frame has < 100
peaks, so a chain anchor (1e9 + 100000 + k) can NEVER equal a peak anchor
(1e9 + i < 1e9 + 100) or a region id.  Two consumers looked up across the bands:

* `SurfaceLens` used the PEAK_CHAIN anchor for `bo_by`, `color_by` and `tex_by`
  -- three different namespaces, and all three lookups miss on every row
  (measured: 0 hits in 21 chain rows; `bo_field` empty, `c_det`/`t_det` None, so
  every Surface fell through to the fallback material and the shape bin).
* `ContourLens` used an ORIENTATION anchor (a region id) for `bo_by_anchor`,
```

### caller `fixed_features/_anchors.py:33-61` (references `PEAK_ANCHOR_BASE`)

```python
silent.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import contracts._text as P

#: hits/misses per consumer, for a test or a report to read.
ANCHOR_RESOLUTION: Dict[str, Dict[str, int]] = defaultdict(
    lambda: {"hit": 0, "miss": 0})

_PEAK_BASE = int(getattr(P, "PEAK_ANCHOR_BASE", 1000000000))
_CHAIN_OFF = int(getattr(P, "CHAIN_ANCHOR_OFFSET", 100000))
_CORNER_OFF = int(getattr(P, "CORNER_ANCHOR_OFFSET", 200000))


def _count(name: str, hit: bool) -> None:
    ANCHOR_RESOLUTION[name]["hit" if hit else "miss"] += 1


def peak_band(anchor: Any) -> bool:
    """True when `anchor` is a CONTOUR_PEAK / BorderOwnership anchor."""
    return (isinstance(anchor, int) and not isinstance(anchor, bool)
            and _PEAK_BASE <= anchor < _PEAK_BASE + _CHAIN_OFF)


```

### caller `fixed_features/base.py:1-23` (references `clamp`)

```python
"""Image lens execution, homeostasis, and polarity measurements."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from contracts.hashing import clamp, hash_64, hash_64_signed, serialize_bytes, serialize_float, serialize_int, serialize_set, serialize_tuple, serialize_value
from contracts.registries import ABSENT, CONSTITUTIONAL_RANGES, population_from_values, population_values_in_span
from contracts.slots import slot_value
from contracts.slots import slot_names, slot_slice, slot_value
from contracts.schema import UNKNOWN
from contracts.quantize import _MAX_BINS, _q_linear_safe, _q_signed, _q_unsigned, q_linear
import numpy as np
import contracts._text as P

from contracts.types import TypedSignature, Detection
from contours_ownership.polar import polar_boundary_fragments
from scipy.ndimage import gaussian_filter


EPSILON = P.EPSILON
```

## Pin tests (index only — bodies live in tests/)

- `tests/conftest.py`: (helpers)
- `tests/dense_harness.py`: (helpers)
- `tests/test_atoms_eval_smoke.py`: `test_bg_context_fraction`, `test_bootstrap_and_ari_helpers`, `test_heldout_precheck_enforcement`, `test_smoke_eval_end_to_end`
- `tests/test_atoms_part1.py`: `test_axial_contrast_independent_of_polarity`, `test_boundary_aligned_to_patch_ang0_invariance`, `test_boundary_chroma_share_isoluminant`, `test_boundary_collapsed_raw_mag_nonconstant`, `test_colour_centre_surround_dims`, `test_empty_disk_no_fabrication`, `test_flat_colour_valid`, `test_form_contracts_and_radii`, `test_golden_precompute_bit_identity`, `test_isoluminant_boundary_valid`, `test_layout_ax_sector_centered_on_ridge`, `test_layout_logcontrast_and_polarity_dims`, `test_layout_separates_junctions`, `test_polar_smooth_cached_per_precompute`, `test_surface_band_ratios_present_and_gated`, `test_tier_agreement_blocks`, `test_two_sided_form_selection`, `test_valid_mask_partial_clipping`, `test_zero_cv2_in_atoms_package`
- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_atoms_part2_5a.py`: `test_artifact_roundtrip_and_guards`, `test_blob_layout_abstains_low_coherence`, `test_boundary_collapsed_survives_partial_occlusion`, `test_compute_globals_mean_spread_and_floor`, `test_fit_form_curve_gate_and_neutral_abstain`, `test_fit_kernel_temperature_bisection`, `test_fit_temperature_bisection`, `test_flat_patch_colour_pair_level_abstain`, `test_invariance_gate_exposure_and_rotation`, `test_old_artifact_schema_raises`, `test_raw_distance_mask_overlap_and_value`, `test_split_isolation_and_unlabelled_guards`, `test_textured_patch_layout_valid_small_radius`
- `tests/test_atoms_part2_5b.py`: `test_endpoint_cache_equivalence`, `test_full_mode_hygiene_fail_closed`, `test_full_mode_report_structure`, `test_variant_transforms_monotone_and_bounded`
- `tests/test_atoms_part3.py`: `test_1_continuity_at_threshold`, `test_2_mask_and_abstention_invariants`, `test_3_low_self_disc_wide_atom`, `test_4_coarse_parent_fallback`, `test_5_wide_atom_typical_member`, `test_6_monotonicity_and_nan_safety`, `test_crossfit_two_groups_and_c0_underpowered_label`, `test_instance_group_oof_isolation`, `test_mask_kwargs_rejected_and_basis_hard_reject`, `test_two_sided_form_selection`, `test_vocab_and_fit_roundtrip`, `test_vocab_fit_constraints_and_carried_exclusion`, `test_zero_cv2_in_atoms_package`
- `tests/test_atoms_part4.py`: `test_basis_mismatch_only_hard_reject`, `test_combo_weights_oof_excludes_starved_channels`, `test_model_scoring_and_3d_gate`, `test_part_assignments_and_carried_semantics`, `test_record_roundtrip_and_migration`, `test_rel_c_normalization_and_nms`, `test_shortlist_gates_fine_candidates`, `test_zero_cv2_in_package`
- `tests/test_atoms_part5.py`: `test_arm_d_combiner_fit`, `test_arm_d_non_stacking_replacement`, `test_constellation_attachment_and_coverage`, `test_constellation_collinear_turn_gated_zero`, `test_constellation_matching_and_isosceles_order`, `test_kind_dev_split_and_commit_bars`, `test_kind_merge_optimistic_with_exact_rollback`, `test_kind_retire_lowest_use_then_self_disc`, `test_kind_strict_gate_and_roundtrip`, `test_link_requires_five_matches_and_undo_exact`, `test_link_roundtrip`, `test_link_undo_lifo_and_roles`, `test_zero_cv2_in_package`
- `tests/test_atoms_stage0_live.py`: `test_basis_version_live_v7`, `test_form_dims_live`, `test_min_dims_live`, `test_no_cv2_in_package`, `test_package_disabled_by_default`, `test_radii_live`, `test_structure_deliberately_absent`, `test_tier_agreement_exists_report_only`
- `tests/test_audit_fixes_i.py`: `test_f2_normalise_no_denominator_collapse`, `test_resolve_store_mask_policy`, `test_s6_eval_stamp_clip_real_layers`, `test_s6_runner_source_uses_cause_and_clipped_seeds`, `test_texture_ridge_chroma_dither_immune`
- `tests/test_audit_fixes_ii.py`: `test_adjusted_rand_index_basics`, `test_build_constellations_topk_shapes_coarse_key`, `test_carr_lookup_stem_keyed_and_flat`, `test_constellation_llr_missing_vertex_abstains`, `test_fit_blend_curve_length_mismatch_raises_valueerror`, `test_inner_oof_self_disc_populates_fold_vocab`, `test_kind_ari_entry_is_computed_not_hardcoded`, `test_linkstore_dedup_repeated_pairs`, `test_linkstore_membership_filter`, `test_match_constellations_requires_same_form`, `test_propose_merge_scores_validation_records_only`, `test_sigma_no_overlap_no_shrink_under_override`
- `tests/test_build_a1_contracts.py`: `test_absent_is_not_clamped_to_zero_in_texture_contrast`, `test_build_graph_mints_nodes_without_binder_edges`, `test_carrier_to_tangent_matches_gabor_bar_axis`, `test_contour_peak_slot_order_and_endpoint_clamping`, `test_curve_complex_template_hits_skip_absent_sequence_slots`, `test_junction_lens_absent_gaps_are_sentinel_and_none`, `test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize`, `test_population_distance_soft_bumps_are_not_uniform_for_small_axes`, `test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius`, `test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys`, `test_wrapped_bin_distance_wraps_before_min`
- `tests/test_build_a2_place.py`: `test_a2_canonical_frame_surface_and_colour_invariant_to_90deg`, `test_a2_cluttered_border_abstains_with_weight_one`, `test_a2_place_stability_under_rotation_and_brightness`, `test_a2_real_pipeline_place_stability`, `test_a2_uniform_border_soft_figure_weight_prefers_object`
- `tests/test_build_a3_edges_correspondence.py`: `test_a3_amodal_link_surface_fold_border_ownership_symmetry`, `test_a3_arc_with_20deg_tangents_emits_cocircular`, `test_a3_border_ownership_does_not_swallow_vertex_or_amodal_cues`, `test_a3_collinear_corner_junction_and_graded_single_flag`, `test_a3_default_is_hungarian_dustbin_occlusion`, `test_a3_figure_weight_modulates_edges_and_pair_score`, `test_a3_fit_block_sign_contract`, `test_a3_geometry_only_conf_is_rotation_tolerant_and_feature_independent`, `test_a3_local_consistency_beats_single_global_affine_on_piecewise_depth`, `test_a3_parallel_lines_emit_parallel_not_cocircular`, `test_a3_r_geom_drops_on_noisy_alignment_and_conf_is_independent`, `test_a3_sparse_long_range_edges_and_decoupled_geom_photo_fields`, `test_a3_structure_survives_90_degree_rotation`, `test_a3_t_junction_and_vertex_reach_place_flags_and_family`, `test_a3_termination_is_capped_and_part_offset_has_no_agr_gate`
- `tests/test_build_atoms_fit_smoke.py`: `test_build_atoms_fit_two_clip_smoke`, `test_make_negatives_restored_assignment`
- `tests/test_build_b1_variable_similarity.py`: `test_b1_conf_and_r_geom_do_not_depend_on_readout_weights`, `test_b1_fit_feature_and_edge_kind_sign_and_bounds`, `test_b1_structure_modulation_both_directions_and_support_shrink`
- `tests/test_build_b2_repetition_motifs_query.py`: `test_b2_motif_blend_raises_score_without_overwriting_raw_evidence`, `test_b2_query_weighting_uses_only_query_self_evidence`, `test_b2_repetition_sharing_does_not_inflate_ten_duplicates`, `test_b2_three_place_motif_recurrence_cross_channel_and_perturbation`
- `tests/test_build_b3_wiring_eval.py`: `test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts`, `test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline`, `test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills`, `test_eth80_builder_split_and_view_cache`
- `tests/test_build_c1_real_stability.py`: `test_graph_flags_reads_junction_sidecar_within_support`, `test_real_128_place_stability_and_scale_normalized_drift`, `test_real_scene_t_and_vertex_junction_signals`, `test_vertex_detector_emits_y_l_and_arrow_subtypes`
- `tests/test_build_c2_structure.py`: `test_canonical_readout_quarter_turn`, `test_explicit_query_weights_change_fusion_not_channel_scores`, `test_motif_score_counts_distinct_query_centers`, `test_structure_relations_coexist_and_cover_middle_gap`
- `tests/test_build_d_matching.py`: `test_evaluation_reports_abstentions_without_inventing_scores`, `test_motifs_require_the_correct_shared_pair`, `test_proposals_trim_one_channel_without_changing_evidence`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_f_channel_independence.py`: `test_active_channels_gates_proposals_and_feature`, `test_build_place_map_v1_dims_and_gates`, `test_channel_independence_for_readouts_edges_and_repetition`, `test_collapsed_channel_does_not_collapse_default_proposals`, `test_colour_constancy_is_clutter_gated`, `test_descriptor_no_nan_on_flat_empty_and_tiny_patches`, `test_isoluminant_colour_stripes_do_not_change_non_colour_readouts`, `test_linear_fusion_keeps_dissenting_channel`, `test_match_pair_smoke_v1`, `test_retrieval_and_bag_work_for_v1`, `test_struct_floor_does_not_damp_other_channels_by_default`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_h.py`: `test_border_illuminant_applies_no_post_gain_clip`, `test_junction_grid_matches_bruteforce_including_borders`, `test_pose_known_invalid_views_fail_loudly_and_off_by_default`, `test_pose_known_orbit_still_abstains_on_degenerate_views`, `test_pose_known_restricts_candidates_upstream`, `test_query_weighting_prevents_corrupted_channel_dilution`
- `tests/test_build_i.py`: `test_bag_score_anchor_permutation_purity`, `test_canonical_frame_fusion_no_mixed_frames_overlap_inflation`, `test_chained_covariance_rotation_and_offdiagonals`, `test_depth_sign_resolved_by_depth_order_not_point_count`, `test_image_level_patch_permutation_bag_high_3d_rejects`, `test_orthographic_pose_det_plus_one_and_floors`, `test_place_bundle3d_separate_slots_and_summary`, `test_pose_known_llr_profile_no_out_of_band_leak`, `test_query_weights_agreement_scaled_all_collapse_abstains`, `test_query_weights_agreement_scaled_suppresses_babbling_channel`, `test_rigidity_split_hinged_two_part_splits`, `test_rigidity_split_rigid_object_no_split`, `test_verifier_rejects_descriptor_scrambled_correspondences`, `test_visibility_conditioned_dustbin_both_modes`
- `tests/test_build_j.py`: `test_channel_llr_curves_fit_dead_channel_flat`, `test_cloud_depth_order_edges_live_and_pose_transported`, `test_combo_weights_do_not_double_count_correlated_duplicate`, `test_condition_confidence_signed_llr_suppression`, `test_decide_channel_scales_all_channels_and_guard`, `test_llr_profile_roundtrip_and_legacy_backcompat`, `test_lm_refine_never_increases_robust_cost`, `test_part1a_coverage_cliff_flip_and_ablation`, `test_pipeline_unified_wiring_bypasses_knob`, `test_pose_floors_unchanged`, `test_ransac_recovers_at_matcher_noise_floor`, `test_ransac_recovers_pose_with_gross_outliers`, `test_stored_object_weights_enrollment_only_and_shrunk`, `test_unified_sum_formula_and_nonstacking`, `test_verify_accepts_correspondences_from_nonref_view`, `test_vsim_bad_dims_fail_loud`, `test_vsim_v1_bit_identical_and_roundtrip`, `test_vsim_v1_fit_and_eval`
- `tests/test_build_k.py`: `test_l3_mean_one_normalization_and_differentiation`, `test_l3_saturation_guard_and_counts_audit`, `test_l4_nonstacking_invariant_k3_modes`, `test_l4_reliability_only_and_smoothed_agreement`, `test_multiview_pool_parity_constants`, `test_smoothed_llr_monotone_bounded_and_ramped`, `test_smoothed_llr_zero_signal_neutral_and_legacy_default`
- `tests/test_build_l.py`: `test_chain_formation_type_hints_resolve`, `test_condition_confidence_finite_guards`, `test_decide_channel_scales_finite_filter`, `test_fit_channel_weights_default_mean_normalized`, `test_fit_combo_weights_bounded_lbfgsb`, `test_pose_known_diag_out_finite_and_efficient`, `test_query_self_weights_colour_view_guard`, `test_ring_order_cache_keys_link_order`, `test_run_query_single_pass_unified`, `test_unified_skips_coverage_multiply_and_modifiers`, `test_verify3d_planar_z0_recovers_and_depth_disambiguates`, `test_verify3d_rejects_nonfinite_cloud`, `test_verify3d_tilted_arbitrary_plane_recovers`
- `tests/test_build_m.py`: `test_camera_pose_validation`, `test_co3d_loader_dicts_and_gz`, `test_colmap_loader`, `test_end_to_end_synthetic_scene`, `test_filter_candidates_equivalence`, `test_frame_graph_band_and_determinism`, `test_fusion_gated_ranking_direction`, `test_fusion_helper_contract`, `test_hygiene_invariants`, `test_match_pair_pose_known_camera_pose_gate`, `test_normalize_scale_invariance`, `test_orbit_depth_equivalence_and_arbitrary_pose`, `test_resolve_camera_rejects_bad_inputs`, `test_tag_pose_equivalence_bundle3d`
- `tests/test_build_n.py`: `test_binder_module_deleted`, `test_cli_help_shows_build_n_defaults`, `test_cli_nochain_px_thresholds_scale_with_size`, `test_cli_nochain_summary_defaults_and_counters`, `test_co3d_focal_pair_and_principal_point`, `test_co3d_ndarray_R_T_records`, `test_co3d_pytorch3d_convention_exact`, `test_co3d_rejects_bad_focal_length`, `test_co3d_rejects_bad_principal_point`, `test_co3d_scalar_focal_expands_to_pair`, `test_co3d_unknown_convention_rejected`, `test_frame_graph_dot_clause_isolated_at_90deg`, `test_frame_graph_keeps_20_and_35deg_neighbors`, `test_frame_graph_rejects_150deg_flip`, `test_frame_graph_rejects_duplicate_and_keys_every_view`, `test_frame_graph_rejects_opposite_hemisphere_axes`, `test_frame_graph_rejects_roll_only_pair`, `test_lift_edge_obs_asserts_parent_frame`, `test_lift_edge_obs_parent_frame_exact_pins`, `test_member_anchor_three_view_overlapping_place_ids`, `test_structure_temperature_pinned`, `test_verify3d_is_tag_free`
- `tests/test_build_o.py`: `test_adapter_fit_view_pose_rotated_target`, `test_adapter_load_places_wires_geoms`, `test_chromatic_edge_opponent_signal_present`, `test_cohort_matrix_none_becomes_nan_rows_kept`, `test_colmap_txt_comments_blanks_nonmonotonic`, `test_colmap_txt_malformed_raises`, `test_fuse_chained_points_fallbacks`, `test_fuse_chained_points_information_form`, `test_mutual_feat_displacement_cap_rejects_far_identical`, `test_near_coherence_windowed_luminance`, `test_pooled_tensor_not_gated_by_flat_anchor_pixel`, `test_region_degenerate_fallback_keeps_matching_alive`, `test_region_mask_keeps_all_pairs_inside_disk`, `test_shading_continuity_abstains_on_zero_coherence`, `test_surface_edges_never_abstain`, `test_surface_step_floors_pinned_v1_only`, `test_tanh_enrollment_bounds_ordering_mean_one`, `test_tanh_enrollment_extreme_negative_gap_floored`, `test_verify3d_affine_tilt_candidates`, `test_verify3d_correct_and_empty_edges_never_reject`, `test_verify3d_gross_depth_inversion_rejected`, `test_view_precompute_surface_maps_masked_at_clipped_pixels`
- `tests/test_build_p.py`: `test_fit_view_pose_hint_beyond_30deg`, `test_load_view_resize_contract`, `test_match_pair_region_side_scoping`, `test_mutcap_refine_unit_affine_residual`, `test_mutcap_system_pan_survival`, `test_pipeline_no_correspondence_abstains_not_crashes`, `test_radial_relief_null_on_noise_and_shuffle`, `test_radial_relief_recovers_inverse_depth`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_r.py`: `test_abstention_observable_z_false`, `test_abstention_ortho_relief_exceeds_sigma`, `test_drop_part_observable_exactly_once`, `test_hinge_split_clean`, `test_part_hull_mask_lowers_structure_drift`, `test_residual_table_dense_vs_coarse`, `test_rigid_orbit_zero_false_splits`
- `tests/test_build_s.py`: `test_affine_scale_none_tilted_plane`, `test_drift_uses_anchor_predicted_residuals`, `test_estimator_recovers_twin_depth_order`, `test_fuse_chained_points_drops_sentinel_and_validates`, `test_global_scale_regions_independent`, `test_keyframe_track_id_snapshot`, `test_partgraph_calibrate_permutation_null`, `test_partgraph_dustbin_4_vs_6`, `test_partgraph_legs_vs_spokes`, `test_partgraph_polarity_abstains_isotropic_top`, `test_planar_twin_proper_and_involution`, `test_ptp_per_axis_ortho_scale`, `test_reference_cov_frozen_baseline_and_z_guard`, `test_reinit_clears_all_stage2_state`, `test_require_frame_rejects_stale_despite_consistency`, `test_reslice_child_prunes_and_fallback`, `test_score_uses_child_place_map`, `test_seam_band_margin_classification`, `test_stage3_non_stacking_and_abstention`, `test_stage3_top_unambiguous_only`, `test_verify_staged_recovers_proper_pose`, `test_verify_staged_twin_branch_never_mirror`
- `tests/test_build_t.py`: `test_lk_fb_filter_keeps_tracks_despite_patch_ssd`, `test_repeated_rejection_triggers_reinit`, `test_split_bg_moving_consensus_fallback`, `test_split_bg_static_consensus_preferred`, `test_stage3_scores_never_stack_into_evidence`, `test_track_gray_gain_invariance`, `test_verified_pose_det_positive`, `test_zero_crash_all_abstained_frames`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_v.py`: `test_articulated_hinge_stage3_end_to_end`, `test_causal_pair_selection`, `test_child_live_pose_and_per_part_parallax`, `test_deformgraph_metric_units_pairing`, `test_depth_order_dropped_past_80deg_nonplanar`, `test_enroll_stores_per_pin_covariance`, `test_epipolar_band_scale`, `test_grandchild_routing`, `test_meas_depth_uses_head_pid_vintage`, `test_mixed_baseline_pins_stay_rigid`, `test_perspective_relief_outlier_safe`, `test_phaseb_obs_lock_1to1`, `test_reslice_observable_places_nonempty`, `test_rotation_validation`, `test_score_never_stale_child_map`, `test_stage3_world_frame_unification`, `test_staged_accept_capped_with_outlier_pin`, `test_stale_map_guard_abstains`, `test_synth_map_b_centroid_unbiased`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_build_y.py`: `test_build_inputs_weak_perspective_feed`, `test_drift_abstention_honoured_in_assemble`
- `tests/test_closed_loop_z3.py`: `test_ablate_top_down_ego_only`, `test_internal_video_depth_build`, `test_ref2d_grace_hysteresis`, `test_split_2d_registers_parts_and_stage3`, `test_top_down_decay_within_3_frames`, `test_top_down_suppression_restores_ego`
- `tests/test_commit3_support_decoupling.py`: `test_gate_support_count_recorded`, `test_gate_support_union_widens_region_past_mover`, `test_provisional_fg_minority_unions_enclosure_strong_rows`, `test_provisional_fg_sufficient_stays_fg_only`
- `tests/test_commitA_audit_fixes.py`: `test_all_step_frame_drivers_wire_bg_tracked_ids`, `test_map_gates_tracked_cropped_shifted_region`, `test_panel_surface_labels_follow_surface_lum_only_mode`, `test_provisional_ranking_once_and_union_deduped`
- `tests/test_commitB_selection_masks_scale.py`: `test_F10F23_form_cues_from_readout_slot_with_dedup`, `test_F13_fold_step_normal_agree_only_when_coherent`, `test_F14_per_place_scale_not_view_extent`, `test_F16_curvature_soft_saturation_and_floor`, `test_F1_ranked_selection_prefers_landmarks_and_dead_block_gone`, `test_F20_surface_activity_masked_background`, `test_F22_amodal_requires_tangent_chord_alignment`, `test_F2F3_masked_smoothing_no_shadow_bleed_clip_keeps_gradients`, `test_F4_emit_colour_valid_col_guard_and_abstain`, `test_F5_mirror_candidates_radius_filter_before_truncation`, `test_F6_single_border_gate_verdict`, `test_F7_parallel_both_endpoints_and_cocircular_chord_required`, `test_F8_guards_rgb_push_sample`
- `tests/test_commitC_slot_definitions.py`: `test_F11_lum_path_surface26_is_mean_activity_not_trace`, `test_F11_surface_meta_dims_retired_from_features`, `test_F12_pooled_chroma_both_paths_and_estimator_deleted`
- `tests/test_commitD_tracked_frames.py`: `test_F15_antipodal_midpoint_perpendicular_slerp`, `test_F15_directed_frame_continuous_in_coherence`, `test_F17_frame_prior_blends_and_provenance_reported`, `test_F17_objectness_excludes_dense_samples_on_cluttered_border`, `test_F24_border_gate_hysteresis_band`, `test_drift_cap_stales_teleporting_tracks`
- `tests/test_commitE_ownership_vectors.py`: `test_F21_chord_test_classifies_canonical_geometry`, `test_F21_figure_weight_vector_projection`, `test_F21_graph_flags_aggregates_owner_vector`, `test_F21_place_vec_roundtrip_and_legacy_fallback`, `test_F21_v2_emit_appends_owner_direction_slots`
- `tests/test_commitF_calibration.py`: `test_F_scale_table_invariants`, `test_F_scales_refit_values`, `test_F_temperatures_refit_values`, `test_F_uniform_view_emits_zero_step_edges`
- `tests/test_commitG_single_source.py`: `test_G_chain_min_polyline_single_source`, `test_G_live_default_behaviour_unchanged`
- `tests/test_dorsal_seam_cut.py`: `test_hinge_link_overrides_seam_cut_for_that_pair_only`, `test_legacy_none_parity`, `test_seam_cut_stops_blind_merge_and_tags_provenance`, `test_seam_cut_validation`, `test_seam_keep_vote_cannot_create_or_remove_links`, `test_singleton_fragment_preserved_only_when_opted_in`, `test_spatial_singleton_fragment_tagged_under_preserve`
- `tests/test_extended_representations.py`: `test_append_only_old_slots_bit_identical`, `test_boundary_extended_coverage_abstention`, `test_boundary_extended_gabor_tied_to_support`, `test_boundary_extended_log_ratio_scale_invariant`, `test_boundary_extended_valid_col_gates_chroma_slots`, `test_boundary_log_ratio_matched_logopp_units`, `test_chroma_only_vs_lum_only_edge`, `test_chroma_share_material_vs_shadow`, `test_colour_axial_triple_fires_zero_gabor`, `test_colour_centre_surround_gated_by_valid_col`, `test_colour_dab_is_vector_norm_hue_rotation_counts`, `test_colour_edge_sided_contrast_slot60`, `test_colour_slot60_isoluminant_edge_fires`, `test_colour_slot60_lab_fallback_scaled`, `test_curvature_circle_vs_straight_edge`, `test_extended_slot_scale_floors`, `test_gabor_wavelengths_scale_below_r10`, `test_pooled_chroma_orientation_gates_invalid_sites`, `test_structure_annulus_valid_fraction_through_readouts_for`, `test_structure_extended_annulus_valid_fraction_counts_valid`, `test_structure_extended_histograms_sum_to_one`, `test_structure_extended_ring_landmark_floor`, `test_structure_extended_valid_col_gates_chroma_hists`, `test_structure_lum_hist_gates_by_valid`, `test_texture_phase_stripes_vs_ramp`
- `tests/test_f2_enclosure.py`: `test_f21_local_floor_clean_frame_unchanged`, `test_f21_local_floor_quiet_contour_earns_barrier`, `test_f22_downsample_speckle_vs_contour`, `test_f22_ring_interior_survives_pooling`, `test_f23_texture_ridge_flat_guard`, `test_f23_texture_ridge_isoluminant`, `test_f23_texture_ridge_luminance_no_regression`
- `tests/test_f3_growth.py`: `test_f3_s1_border_witness_depth_cap`, `test_f3_s4_proto_from_eroded_core`, `test_f3_s5a_depth_4conn_diagonal_chain`, `test_f3_s5b_grounded_reset_only`, `test_f3_wall_gate_disputed_only`
- `tests/test_graph_cache.py`: `test_graph_cache_normalizes_strided_pixels`, `test_graph_cache_reuses_identical_pixels_and_invalidates_inputs`, `test_graph_source_identity_ignores_matching_code`
- `tests/test_h1_actcol_parity.py`: `test_achromatic_ripple_wall_quiet_both`, `test_dark_shadow_chromatic_ripple_contained`, `test_denominator_parity_all_modes`, `test_isoluminant_hue_step_fires_both`, `test_linear_grey_equals_opponent_lum_all_dtypes`, `test_normaliser_modes_agree`, `test_shadow_seam_invariant_in_both`
- `tests/test_h6_shade_floor.py`: `test_cancelling_texture_disk_floor_below_box`, `test_constant_and_blank_fields`, `test_floor_form_med_plus_1p25_mad`, `test_sparse_smooth_shading_disk_floor_above_box`
- `tests/test_i3_enclosure_barrier.py`: `test_clean_control_encloses`, `test_gap_arc_degrades_enclosure`, `test_gap_sector_barrier_is_weak`, `test_striped_closed_annulus_encloses`
- `tests/test_inspect_channels_truth.py`: `test_boundary_panel_draws_all_rings_at_sector_centers`, `test_panels_render_on_synthetic_pm`, `test_production_geometry_is_3_rings_8_sectors_at_centers`, `test_surface_panel_labels_actual_v1_slots`, `test_surface_readout_slot_mapping_anchor`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m36_audit_fixes.py`: `test_anchor_bands_are_disjoint_and_the_lookups_missed`, `test_anchor_bytes_numpy_scalar_is_the_same_bytes`, `test_chain_and_region_anchors_resolve_through_their_producer`, `test_circularity_moves_with_shape`, `test_endstopped_claims_mask_low_energy_channels`, `test_filters_handle_grayscale_and_rgba_shapes`, `test_identical_population_scores_one`, `test_image_area_comes_from_the_frame_shape`, `test_keypoint_variances_are_the_two_axes`, `test_observation_and_dense_field_accept_grayscale`, `test_regularity_is_periodicity_not_brightness_or_smoothness`, `test_roughness_is_normalised_entropy_not_var_times_100`, `test_texture_contrast_is_not_a_two_valued_slot`, `test_texture_richness_guards_absent_and_nonfinite_slots`
- `tests/test_m36_dense.py`: `test_b4_content_driven_on_fixtures`, `test_d3_class_is_registered_everywhere`, `test_d5_determinism_at_1_2_4_workers`, `test_textured_region_beats_smooth_in_one_image`
- `tests/test_m37_mission.py`: `test_b7b_colour_activity_sees_an_isoluminant_edge`, `test_d6_no_shipped_module_imports_the_harness`
- `tests/test_m37_populations.py`: `test_each_emitted_payload_satisfies_the_contract`, `test_each_layout_pairs_a_slot_with_an_axis_of_the_same_name`, `test_the_log_slot_names_the_emitters_own_bin`, `test_the_orientation_axis_is_the_registered_cycle`
- `tests/test_m38_b_fixes.py`: `test_an_isoluminant_boundary_is_a_wall`, `test_an_unmeasured_hue_is_a_flat_axis_not_bin_zero`, `test_the_field_reads_the_observation_colour`, `test_the_grey_is_bt709_on_linear_light`
- `tests/test_m39b_fixes.py`: `test_2_a_self_comparison_is_one_whenever_one_axis_is_informative`, `test_2_an_all_flat_population_is_undefined_not_zero_and_not_one`, `test_2_every_caller_handles_undefined`, `test_6a_the_blob_scale_is_the_detection_scale`, `test_6c_the_grey_switch_defaults_to_linear_and_is_not_run`
- `tests/test_m40_fixes.py`: `test_6_axial_features_keeps_coherence`
- `tests/test_m42_node_rule.py`: `test_the_rule_charges_the_candidate_through_its_weak_side`
- `tests/test_m47_dense_vector.py`: `test_bin_index_average_would_have_said_the_opposite`
- `tests/test_m47_pooling.py`: `test_place_pool_is_registered_in_all_four_tables`, `test_population_builds_and_is_round_trippable`, `test_unregistered_class_is_not_compared`
- `tests/test_m49_schema.py`: `test_every_registered_class_is_reachable_through_the_single_entry_point`, `test_no_new_drift_appears`, `test_place_pool_is_coherent`, `test_the_range_relation_is_information_not_drift`, `test_the_schema_is_derived_from_the_tables_for_every_class`
- `tests/test_m53_part_a.py`: `test_a2_isoluminant_probe_chroma_vs_no_chroma`, `test_a4_surface_population_abstains_when_unmeasured`, `test_c3_texture_barrier_separates_orthogonal_gratings`
- `tests/test_m57_content_windows.py`: `test_the_dense_tier_emits_nothing_where_there_is_no_content`, `test_the_nodes_carry_their_own_windows_and_kinds`, `test_the_observation_has_no_lattice_nodes_and_no_unmeasured_boundary`, `test_the_texture_population_is_weighted_to_the_node`, `test_the_window_is_measured_from_the_content`
- `tests/test_m57_divisive_selective.py`: `test_an_orthogonal_orientation_barely_suppresses_an_isotropic_pool_suppresses_it_fully`, `test_the_divisor_at_a_channel_depends_on_where_the_activity_sits`, `test_the_scaling_of_the_response_depends_on_the_pool`, `test_the_two_arms_are_different_fields`, `test_the_two_arms_respond_differently_to_a_contrast_range`
- `tests/test_m57_endstop_strength.py`: `test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin`, `test_the_strength_the_lens_reports_is_continuous`, `test_two_sharpnesses_give_different_endstopped_signatures`
- `tests/test_m57_no_lattice.py`: `test_no_node_sits_on_the_lattice_at_any_frame_size`, `test_the_content_nodes_still_carry_colour_texture_and_boundary`, `test_the_lattice_and_its_constants_are_gone`, `test_the_node_count_follows_the_content_not_the_frame`
- `tests/test_m57_polarity_split.py`: `test_the_on_and_off_halves_are_separated_and_reach_the_class`, `test_the_reading_is_taken_at_the_subpixel_position`, `test_the_two_sides_of_a_stripe_have_opposite_polarity`
- `tests/test_m57_scale_invariance.py`: `test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size`, `test_the_endstopped_flank_length_scales_with_the_frame`, `test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size`
- `tests/test_m57_surface_hue.py`: `test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues`, `test_the_flank_reports_its_own_hue_and_the_hue_step`, `test_the_surface_hue_population_follows_the_measured_hue`
- `tests/test_m57_texture_colour_roles.py`: `test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role`, `test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role`, `test_the_two_roles_carry_their_own_class_and_unit_table`
- `tests/test_m58_chromatic_field.py`: `test_chroma_class_is_registered_separately`, `test_dense_field_arity_is_unchanged`
- `tests/test_m58_dead_slots.py`: `test_dlogsf_slot_is_signed_on_paper`, `test_dtheta_is_written_in_its_registered_span`, `test_the_emitter_writes_the_sign_the_slot_admits`, `test_the_slot_helper_can_produce_a_negative_value`
- `tests/test_m58_no_lattice.py`: `test_a_constant_frame_emits_no_dense_nodes`, `test_no_grid_arange_is_used_for_seeding`, `test_the_lattice_parameter_has_no_live_consumer`
- `tests/test_m60_p7_chroma.py`: `test_the_class_is_registered_with_the_kernel_it_will_be_compared_by`
- `tests/test_m60_part2b_orientation_family.py`: `test_a_lens_that_runs_and_emits_nothing_is_not_silently_healthy`, `test_a_segment_detection_yields_a_representative`, `test_representatives_are_one_per_anchor_and_prefer_the_polarised_family`, `test_segment_admission_is_not_a_blanket_acceptance`, `test_the_orientation_family_admits_every_class_the_lens_emits`, `test_the_ran_empty_record_names_the_kind_and_the_input_counts`
- `tests/test_m60c_c3_edges.py`: `test_a_bearing_is_axial_and_bounded`, `test_the_bearing_is_measured_in_the_source_tangent_frame`, `test_the_successor_switch_ships_on`
- `tests/test_m60c_c4_abstain.py`: `test_a_real_turn_is_still_measured`, `test_an_empty_turn_is_absent_not_the_median_level`, `test_the_slot_count_is_unchanged`
- `tests/test_m60c_c5_curvecomplex.py`: `test_the_anchor_is_unwrapped_from_the_role_tuple`
- `tests/test_m60c_contour_units.py`: `test_a_half_cycle_jump_is_not_a_corner`, `test_a_sharp_corner_is_counted`, `test_a_straight_chain_records_no_corner`, `test_the_corner_count_varies_with_shape`, `test_the_threshold_is_a_fraction_of_pi_not_a_fraction_of_a_count`
- `tests/test_m62_absent.py`: `test_canonical_curvature_allzero_splats_absent`, `test_canonical_curvature_empty_returns_absent`, `test_canonical_curvature_measured_slot_is_not_absent`, `test_null_reader_skips_absent_slots`
- `tests/test_m62_r1g_reader.py`: `test_absent_slots_are_skipped`, `test_circular_wrap_reduces_distance`, `test_pair_null_handles_different_node_counts`, `test_range_normalisation_widens_tolerance`, `test_reader_matches_kernel_formula`
- `tests/test_m63_audit_defects.py`: `test_m4_paired_ci_sign_convention`
- `tests/test_m63_d14_elongation_arm.py`: `test_unmeasured_elongation_preserves_peak_with_absent_slot`
- `tests/test_m63_d15_curve_edge_strength.py`: `test_fresh_edge_with_pending_signal_links_the_chain`
- `tests/test_m63_d16_illusory_class.py`: `test_endstopped_and_illusory_theta_share_slot_index_today`, `test_illusory_pairing_reads_endstopped_class_for_input_theta`
- `tests/test_m63_d17_polarity.py`: `test_mixed_type_anchor_keys_do_not_raise`, `test_no_duplicate_anchor_polarity_call`
- `tests/test_m63_d19_texture_absent.py`: `test_edge_params_carries_absent_slot`, `test_unmeasured_texture_diff_is_unknown_not_zero`
- `tests/test_m63_d21_chromatic_winner.py`: `test_symmetric_mask_selects_correct_winner`
- `tests/test_m63_p0_chroma_wiring.py`: `test_chroma_credit_combined_with_luminance`
- `tests/test_m64_phase2_2_chroma_polarity.py`: `test_polarity_uses_rich_summary_before_field`
- `tests/test_m64_phase2_3_edge_slots_curve.py`: `test_curvature_chord_none_when_same_point`, `test_curve_complex_absent_members_excluded`, `test_curve_complex_all_absent_position_abstains`, `test_curve_complex_source_excludes_absent_in_max`, `test_derived_circular_radian_range_keeps_radians`, `test_derived_circular_slot_bin_count_metadata`, `test_derived_slots_quantise_correctly`, `test_derived_slots_registered_from_constitutional_ranges`, `test_orientation_texture_rich_left_unregistered`
- `tests/test_m64c_c5_mask_isolation.py`: `test_no_production_module_reads_masks`
- `tests/test_m70_audit_fixes.py`: `test_aniso_params_rejects_bool_components`, `test_batch3_bag_channel_weights`, `test_batch3_boundary_upgrades`, `test_batch3_build_place_map_hooks`, `test_batch3_continuity_and_correspondence_hooks`, `test_batch3_continuity_knn_and_missing_edges`, `test_batch3_retrieval_and_pooling`, `test_border_ownership_edge_emits_opposite_signs_only`, `test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance`, `test_dense_field_cache_invalidates_same_path_rewrite`, `test_depth_frame_roundtrip_and_mixed_frame_rejection`, `test_epipolar_band_width_scales_to_map_b_pixels`, `test_estimate_orthographic_pose_tilted_planar_regression`, `test_estimate_orthographic_pose_vertical_plane_regression`, `test_extra_agreement_dtheta_wrap_and_signed_border_own`, `test_extract_motifs_frame_aligned_bearings`, `test_fit_evidence_drops_nonfinite_rows`, `test_item2_hungarian_c_out_validation_and_no_drop`, `test_item2_rel_holdout_guard`, `test_item4_continuity_knn_duplicate_anchors_zero_self_loops`, `test_item6_surface_lum_only_dark_background_guard`, `test_modulation_rejects_nonfinite_confidence`, `test_parallax_parallel_flow_admits_near_zero_negative_rho`, `test_place_bool_and_observable_depth_contract`, `test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts`, `test_place_channel_scores_and_discrimination_run`, `test_refine_stable_ties_and_edge_denominators`, `test_reliability_rejects_nonfinite_auc`, `test_reliability_requires_every_channel`, `test_score_colour_query_weights_sliced_to_features`, `test_score_zero_agreement_edge_counts_evaluated`, `test_structure_mirror_sector_reflection_mapping`, `test_veto_weights_preserve_mean_and_all_veto_abstains`
- `tests/test_m70_calibration.py`: `test_loo_fit_excludes_held_out_pairs`, `test_loo_over_all_21_produces_curves_for_each`, `test_nonzero_chance_is_rejected_at_construction`, `test_pure_tail_bins_keep_smoothed_log_odds`, `test_score_is_non_decreasing_on_dense_grid`, `test_signal_fit_keeps_chance_exactly_zero`, `test_stale_code_digest_refuses_load`, `test_support_is_audit_only_and_score_never_floors`, `test_support_is_recorded_per_bin_and_curve_has_signal`, `test_zero_signal_same_only_is_exact_neutral`
- `tests/test_m70_continuity.py`: `test_kind_vocabularies_are_pairwise_disjoint`
- `tests/test_m70_contracts.py`: `test_channel_geometry_rejects_foreign_place_ids_and_channels`, `test_contract_round_trips_through_dict_and_json`, `test_contracts_are_frozen`, `test_evidence_contract_and_calibration_floor`, `test_geometry_edge_applies_the_directed_frame_rule_to_bearing`, `test_m70_code_digest_moves_with_package_bytes`, `test_map_provenance_is_narrow_and_kind_checked`, `test_place_normalizes_angles_without_folding_to_undirected_pi`, `test_provenance_carries_source_and_settings_digests_and_verify_refuses_stale`, `test_readouts_keep_four_separable_slots`, `test_schema_mismatch_is_refused`, `test_shared_alignment_contract`, `test_shared_place_ids_gate_accepts_identical_sets_and_names_the_diff`
- `tests/test_m70_correspondence.py`: `test_absolute_colour_shift_preserves_ranking`, `test_bearing_agreement_wraps_at_the_2pi_seam`, `test_coverage_penalty_caps_lucky_pairs`, `test_struct_floor_damps_the_collapse_but_not_a_mid_value`, `test_typed_edge_agreement_rules`
- `tests/test_m70_frontend_isolation.py`: `test_constancy_is_stored_and_used_by_colour_edges`, `test_dense_cache_keys_only_dense_settings`, `test_dense_frontend_uses_linear_opponents_and_reflected_borders`, `test_grey_world_keeps_linear_channel_ratios_at_highlights`, `test_image_to_segregated_structural_match_in_clean_process`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_m70_pack1.py`: `test_abstentions`, `test_affine_report_roundtrip_edge`, `test_affine_shear`, `test_affine_twist`, `test_bundle`, `test_capped_weights`, `test_contours`, `test_contracts`, `test_depths`, `test_distinct_objects`, `test_dorsal_fixes`, `test_ior_firewall_and_local_geometry`, `test_knob`, `test_projection`, `test_proposals_and_fallback`, `test_small_gallery`, `test_socket`, `test_stage1_metric`
- `tests/test_m70_pack1_upgrades.py`: `test_conf_bit_identical_under_recomputed_readout_weights`, `test_conf_independent_of_edge_weight_mode`, `test_conf_neutral_without_edges`, `test_lift_sets_observable_z_only_when_measured`, `test_match_pair_conf_geometry_is_readout_independent_on_fixed_correspondence`, `test_match_pair_exports_raw_affine_and_uniqueness_margin`, `test_match_pair_rejects_bad_rel_knob_values`, `test_orbit_depth_alignment_scale_is_informational_only`, `test_orbit_depth_planar_foreshortening_adds_no_false_error`, `test_orbit_depth_rigidity_drift_widens_sigma_z`, `test_orbit_depth_sigma_z_uses_hypot_over_s_not_s_squared`, `test_place_observable_z_default_and_backward_roundtrip`, `test_query_weights_same_scheme_reliabilities_accepted`, `test_query_weights_uniform_reliability_isolates_spread`, `test_query_weights_veto_below_chance_is_experimental`, `test_relational_term_default_uses_full_pair_set`, `test_relational_term_pools_mean_trimmed_median`, `test_relational_term_use_warp_toggle`, `test_struct_floor_toggle`
- `tests/test_m70_part2c.py`: `test_agreement_matrices_metadata_never_enters_distance`, `test_bearing_tol_tightened`, `test_pair_topology_per_channel_averaging`, `test_place_channel_scores_and_place_feature_ignore_metadata`, `test_pooled_tensor_coherent_field`, `test_pooled_tensor_isotropic_noise_low_coherence`, `test_pooled_tensor_zero_field_and_edge_window`, `test_query_self_edge_weights_use_breadth_not_count`, `test_query_self_feat_weights_stop_rewarding_jitter_dims`, `test_query_self_weights_coherence_gate`, `test_slice_feature_rows_widths`, `test_typed_structure_is_continuity_only`, `test_vs_channel_similarity_ignores_metadata_slots`
- `tests/test_m70_placemap.py`: `test_bilinear_sample_is_exact_on_ramps_and_constants`, `test_border_illuminant_mask_excludes_saturated_dark`, `test_chroma_and_fold_slots_are_circularly_encoded`, `test_constancy_unified_m70_v3_clipped_border_robust`, `test_coverage_and_count_variation_math`, `test_directed_frame_is_radial_and_never_mod_pi`, `test_directed_frame_prefers_coherent_polarity_near_the_centroid`, `test_object_frame_is_median_based_and_robust`, `test_polar_offsets_are_rings_by_sectors_in_the_directed_frame`, `test_readout_dims_and_scales_are_pinned`, `test_rgb_to_lab_known_values`
- `tests/test_m70_stress_clutter.py`: `test_bundle_fixed_summary_and_frames`, `test_bundle_freshness_and_views`, `test_centroid_shift_miss_rate`, `test_common_fate_socket_cases`, `test_diagnostics_affine_differential`, `test_diagnostics_pre_gate_differential`, `test_extreme_aspect_ratio`, `test_heavy_clutter_centroid`, `test_illumination_gradient_and_occlusion`, `test_ior_distractor_loop_and_firewall`, `test_knob_adversarial_and_stack_guard`, `test_metrics_summary`, `test_outlier_depth_sensitivity_and_guard`, `test_query_cohort_scaling`, `test_query_view_imbalance_and_extremes`, `test_query_weight_fuzz_1000`, `test_robustness_determinism_and_speed`, `test_salience_targeted_fixes`, `test_speckle_does_not_steal_slots`
- `tests/test_m70_v23_synthetic.py`: `test_block_a_fitted_scale_literals_survive_floor_application`, `test_block_d_displaced_counterpart_found_by_union_best_not_local`, `test_block_d_match_pair_exposes_assignment_diagnostics`, `test_block_e_coverage_aware_stats_and_relational_without_edges`, `test_block_f_adjacent_pose_bins_agree_and_disjoint_conflict`, `test_block_f_unpruned_proposals_reach_per_channel_diagnostic`
- `tests/test_m70_v2_e2e_synthetic.py`: `test_e2e_synthetic_image_chain`
- `tests/test_m70_v2_synthetic.py`: `test_border_ownership_opposite_detections_cancel_to_zero`, `test_channel_similarity_and_modulation_are_bounded_and_monotone`, `test_coarse_gate_region_restricts_query_places`, `test_coarse_gate_ties_are_deterministic`, `test_continuity_emit_mode_validates_and_hard_is_default`, `test_edge_similarity_weights_and_co_present_signal`, `test_edge_terms_are_real_four_component_dict_not_composite_label`, `test_every_m70_module_is_covered_by_the_code_digest`, `test_explicit_vsim_mode_overrides_learned_static_profile_mode`, `test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object`, `test_fit_edge_parameters_prefers_discriminative_term`, `test_fit_edge_parameters_zero_signal_and_low_support_uniform`, `test_fovea_region_isolates_frame_scale_and_summary`, `test_geometry_only_edge_weights_and_co_presence_are_selectable`, `test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts`, `test_independent_per_channel_vote_unaffected_by_vetoing_channels`, `test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic`, `test_missing_edge_rows_do_not_poison_geometric_edge_terms`, `test_per_channel_voting_converges_to_one_shared_alignment`, `test_readouts_for_rejects_mismatched_nodes_and_dense_pts`, `test_refine_rollback_keeps_pairs_and_affine_in_sync`, `test_robust_affine_downweights_outliers_and_bounds_reject`, `test_signed_border_ownership_flips_with_figure_side`, `test_soft_edge_kind_compat_and_modes`, `test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact`, `test_variable_similarity_is_bounded_and_shrinks_toward_uniform`, `test_variable_similarity_low_support_and_zero_signal_return_uniform`, `test_vote_conflict_metric_behaves_sensibly`, `test_vsim_outputs_exposed_separately_and_raw_node_untouched`
- `tests/test_m70_v2_v21_synthetic.py`: `test_bilateral_symmetry_fires_on_mirrored_points`, `test_chamfer_distance_per_dim_kernel_and_legacy_selectable`, `test_cocircular_curvature_sign_separates_c_and_s_curves`, `test_collinear_requires_both_endpoints_aligned`, `test_flat_patch_emits_no_spurious_boundary_edges`, `test_geometry_only_weight_corner_turn_keeps_half_weight_at_90deg`, `test_isophote_curvature_distinguishes_curved_contour_and_flat_ramp`, `test_opponent_deadband_and_part_offset_survival`, `test_roughness_floor_and_count_one_isotropy_shrink`, `test_single_outlier_dim_does_not_collapse_channel`, `test_uniform_tiny_noise_emits_zero_step_kinds`
- `tests/test_m70_v2_v21_upgrades_synthetic.py`: `test_bend_sign_zero_is_neutral_not_c_curve`, `test_coarse_colour_dims_are_written_for_low_frequency_stability`, `test_colour_anchor_lab_slice_excludes_coarse_dims`, `test_comb_geometric_mean_vetoes_one_collapsed_channel`, `test_edge_reciprocity_cue_is_soft_in_extra_agreement`, `test_frame_angle_blend_has_no_180_degree_jump_at_r_norm_012`, `test_junction_type_split_distinguishes_T_from_3d_vertices`
- `tests/test_m70_v2_v22_synthetic.py`: `test_bilateral_symmetry_accepts_mirror_and_rejects_point_reflection`, `test_channel_distinct_selection_priorities_and_jaccard_diagnostic`, `test_collinear_emitter_weight_matches_geometry_only_weight`, `test_curvature_is_gated_by_gradient_magnitude_floor`, `test_estimate_mirror_axis_prefers_vertical_on_wide_bilateral_shape`, `test_estimated_mirror_axis_reflects_principal_orientation`, `test_flags_use_saturated_presence_not_fraction_of_all_nodes`, `test_long_range_part_offset_survives_weight_floor_and_structure_bands`, `test_oriented_energy_histogram_bins_and_slots`, `test_sidecar_detections_feed_flags_in_readouts`, `test_sidecar_positions_are_read_without_touching_anchor_of_node`, `test_stale_sidecar_ids_without_signature_are_skipped`, `test_step_weights_use_strength_and_gap_not_endpoint_agreement`, `test_structure_slot3_is_local_landmark_density_not_local_extent`, `test_surface_shading_gradient_magnitude_and_directed_frame`, `test_termination_kind_is_in_disjoint_vocabulary_and_weight`, `test_v_shape_is_rejected_by_mutual_tangent_alignment`
- `tests/test_m70_wiring_smoke.py`: `test_adapter_foveated_center_and_channel_mask`, `test_dorsal_geometry_edge_schema_matches_repo`, `test_pack1_end_to_end_smoke`
- `tests/test_new_cues.py`: `test_build_2d`, `test_common_fate_pause_holds`, `test_ego_gate_unblocks_parallax_map_build`, `test_ego_regimes`, `test_form_cues_segregated`, `test_fusion_conflict_and_ablation`, `test_looming`, `test_occlusion_and_accretion`, `test_ordinal_pairs_populated_and_ablated`, `test_parallax_order_and_yaw_ambiguity`, `test_ref2d_refresh_on_overlap_drop`, `test_rigidity_2d`, `test_track_mask_and_split`
- `tests/test_p6ext.py`: `test_ego_static`, `test_lifecycle_and_liveness`, `test_polarity_separates_legs_from_spokes`, `test_pose_fit_recovers_rotation`, `test_rigid_vs_hinge`, `test_sparse_deformation_follows_translation`, `test_stage0b_recovers_known_slope`, `test_static_camera_moving_lid_reaches_l5`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_phaseE_bootstrap.py`: `test_bc_option_a_ratio_separates_shape_over_scale`, `test_bc_option_b_floor_abstains_dim_pairs`, `test_bc_ratio_basics`, `test_exact_budget_large_n_matches_quantile_approx`, `test_exact_budget_small_n_reconciles_test_boundary`, `test_option_b_at_least_as_wide_as_a`, `test_stem_prefixed_rec_keys_distinct`
- `tests/test_postH_fixup.py`: `test_adjacency_scale_relative_threshold`, `test_boundary_reserves_contours_not_termination`, `test_cocircular_chord_guard_rejects_parallel_tangents`, `test_cocircular_mutual_arc_with_cues_present`, `test_cocircular_sameside_arc_needs_curvature_corroboration`, `test_flat_solid_colour_step_fires_flat_noise_silent`, `test_pipeline_containment_candidates_below_045`, `test_pipeline_solid_flat_colour_halves_step`, `test_reserve_loop_respects_used_neighbours`, `test_structure_enclosure_below_045_emits_containment`, `test_structure_typed_reserves_skip_used_neighbour`
- `tests/test_remediationF9_validity.py`: `test_agr_all_invalid_rows_abstain_gap2`, `test_all_invalid_pair_no_photo_agreement_gap2`, `test_dim_agreement_below_coverage_floor_abstains`, `test_dim_agreement_disjoint_masks_abstain`, `test_dim_agreement_joint_dims_only`, `test_dim_agreement_legacy_bit_identical_without_masks`, `test_flat_noise_slots_abstain_e2e`, `test_readout_valid_masks_roundtrip_and_legacy`, `test_textured_slots_stay_alive_e2e`
- `tests/test_remediationR1_readouts.py`: `test_R1_F15_sweep_continuous_antipodal_and_generic`, `test_R1_F16_den_floor_rejects_flat_noise`, `test_R1_F16_slot51_sign_matches_slot27_both_contrasts`, `test_R1_F23_graph_flags_dedup_signature_sidecar`
- `tests/test_remediationR2_f21_serial.py`: `test_R2_chord_test_symmetric_no_orthogonal_false_fire`, `test_R2_continuity_dist_extent_gapn_support`, `test_R2_graph_flags_vec_denominator_vec_only`, `test_R2_place_figure_weight_uniform_clip_and_abstain`, `test_R2_placemap_serialization_roundtrip`, `test_R2_v2_zero_signed_emits_zero_vector`
- `tests/test_remediationR3_validity_flags.py`: `test_f10_dorsal_occlusion_reads_readout_slots`, `test_f10_inspect_flags_from_readout_slots`, `test_f20_coarse_chroma_masked`, `test_f20_shade_gradient_abstains_deep_invalid`, `test_f6_border_inlier_abstains_without_valid_pixels`, `test_f6_figure_weight_map_valid_only_border`
- `tests/test_remediationR4_polish.py`: `test_boundary27_validity_gated_on_coherence`, `test_extended_slot12_invalid_when_meanabs_zero`, `test_soft_centres_align_with_hard_bins`, `test_structure_sym_requires_jointly_valid_slots`, `test_surface30_validity_gated_on_shade_presence`, `test_surface_lum_block_cleared_without_tensor`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_speed_cache.py`: `test_cache_roundtrips_and_code_tag_invalidation`, `test_layers_cache_hit_identical`, `test_layers_cache_miss_on_cfg_change`, `test_layers_cache_miss_on_input_change`, `test_small_frames_bypass_cache`
- `tests/test_speed_gabor.py`: `test_compute_responses_parity`, `test_conv2d_odd_even_and_dtypes`, `test_sliced_bank_lazy_prep`
- `tests/test_speed_step3.py`: `test_agr_row_slicing`, `test_dim_agreement_fast_path`, `test_downsample_pct50_variant`, `test_downsample_vectorized_percentile`, `test_extra_agreement_parity`, `test_greedy_place_assignment_parity`, `test_sample_area_parity`
- `tests/test_stage1_fixes.py`: `test_n1_par_strip_connected_removes_ridge_px`, `test_n2_completion_wall_includes_texture_only`, `test_n2_strong_typed_wall_reads_raw_typing`, `test_n4_trim_prototype_fallback`, `test_n7_strength_norm_is_parameterised`
- `tests/test_stage2_fixes.py`: `test_f21_local_floor_lowers_numerator_only`, `test_f23_ridge_exact_position_step_edge`, `test_f23_smooth_floor_no_cliff`, `test_n3_downsample_edge_speckle_not_self_coroborated`, `test_n3_local_floor_partial_block_valid_only`
- `tests/test_stage6_fixes.py`: `test_apply_arm_d_fallback_on_fitted_scale`, `test_boot_universe_is_union_of_arms`, `test_build_constellations_dedupes_records`, `test_constellation_llr_any_missing_vertex_abstains`, `test_d_blend_never_negative_tight_atoms`, `test_fit_arm_d_ignores_uncovered_rows`, `test_gather_entries_ident_or_across_records`, `test_linking_rejected_proposal_leaves_no_trace`, `test_provisional_few_strong_falls_to_motion_last_resort`, `test_provisional_strong_subset_replaces_motion_set`, `test_rank_cost_penalty_clipped_at_documented_ratio`, `test_summary_excludes_categorical_defining_sig`
- `tests/test_stageA_fixes.py`: `test_m1_corner_block_valid_only_when_rows_exact`, `test_m1_quiet_frame_floor_parity`, `test_m2res_cast_shadow_stamp_clipped`, `test_m2res_shadow_edge_is_typed_wall_for_stamp_clip`, `test_m3_stamp_wall_union_parallax_and_typed`, `test_m6_resolve_store_mask_returns_trim_itself`, `test_stats_metadata_fallback_and_recorded_keys`
- `tests/test_stageC_fixes.py`: `test_stageC_ds50_cuts_clutter_mass_vs_ds75`, `test_stageC_ds75_default_declared_after_revert`, `test_stageC_ds_toggle_not_stale_cached`
- `tests/test_stageE_contracts.py`: `test_e1_rank_cost_orders_by_gaussian_nll_not_proximity`, `test_e2_kernel_distance_bounded`, `test_e2_sigma_band_and_logdet_band`
- `tests/test_tracking_identity_commit2.py`: `test_bg_identity_kd_fallback_degrades_with_drift`, `test_bg_identity_persistent_ids_exact`, `test_lktracks_cap_raised_to_enrollment`, `test_runner_bg_ids_contract_and_glue`
- `tests/test_tracking_view_stale_wipe.py`: `test_explicit_keep_ids_still_wins`, `test_stale_prune_keeps_new_nodes_dataclass_graph`, `test_stale_prune_keeps_new_nodes_namespace_graph`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z4_flags.py`: `test_cf_smoothing_pulls_isolated_mover`, `test_local_ordinal_locality_gate`, `test_motion_gate_off_is_legacy_passthrough`, `test_motion_gate_region_and_disjoint_rejection`, `test_ref2d_population_admits_new_tracks_without_refresh`, `test_ref2d_population_retires_stale_tracks`, `test_robust_fg_keep_dominant_cluster`, `test_robust_fg_keep_small_or_connected`, `test_z4_flags_default_off`, `test_z4_flags_opt_in`
- `tests/test_z5_fixes.py`: `test_amodal_swallowed_legacy_fires_additive`, `test_bilateral_typed_suppresses_part_offset`, `test_colour_local_threshold_emits_steps`, `test_colour_local_threshold_uniform_view_stays_silent`, `test_colour_step_mode_validated`, `test_containment_typed_suppresses_part_offset`, `test_coverage_fill_reaches_low_texture_region`, `test_mem_coast_holds_when_memory_matches`, `test_mem_coast_relaxes_on_false_lock`, `test_mem_occlusion_relaxes_and_empty_abstains`, `test_mem_off_and_no_ref_abstain`, `test_mem_proposal_rejected_on_false_lock`, `test_mem_small_object_synthetic`, `test_structure_selection_reserves_typed_kinds`, `test_support_radius_pin_honored_and_validated`, `test_z5_flag_removed`
- `tests/test_z6_attention.py`: `test_common_fate_border_outlier_cluster_split`, `test_config_carries_all_thresholds`, `test_false_lock_rejection_margin_and_antipoison`, `test_noncat_synthetic_object`, `test_occlusion_and_departure_honest`, `test_pause_hold_multicue_with_one_cue_abstention`, `test_pose_keyframe_admitted_then_holds`, `test_runner_memory_expansion_widens_seed_region`, `test_single_cue_corruption_cannot_flip_decision`
- `tests/test_z7a_consensus.py`: `test_consensus_bitwise_deterministic`, `test_eval_script_pins_cv2_single_thread`, `test_flat_frame_is_honest_zero`, `test_greyscale_abstains_on_colour`, `test_interior_reflectance_stripe_preserved_in_B`, `test_isoluminant_colour_only_preserved`, `test_motion_only_observable_and_honest_abstention`, `test_multi_cue_stronger_than_single_cue`, `test_shadow_not_upgraded_at_centreline`, `test_texture_only_at_matched_mean_and_hue`, `test_typed_errors_only`, `test_unscorable_anchor_weak_keyframe_abstains_not_relaxes`, `test_unseen_object_typed_ring_empty_interior`
- `tests/test_z7b_figure.py`: `test_abstain_band_borderline_and_default_off`, `test_activity_col_isoluminant_centreline`, `test_brown_on_blue_silhouette_typed_at_centreline`, `test_figure_unites_moving_head_still_torso`, `test_flat_empty_honest_abstention_and_typed_errors`, `test_flat_field_all_none_and_motion_abstains`, `test_greyscale_figure_seals_step`, `test_interior_stripe_filled_in_f_preserved_in_b`, `test_parallax_seals_and_abstains_honestly`, `test_place_capture_and_bbox`, `test_same_colour_different_texture_separates`, `test_shadow_centreline_is_luminance_only`
- `tests/test_z7c_reconcile.py`: `test_abstain_band_borderline_z7c`, `test_act_col_brown_on_blue_and_isoluminant`, `test_depth_order_near_is_not_figure`, `test_interior_field_dense_act_col_barrier`, `test_moving_head_still_torso_united_stripe_in_f_not_b`, `test_noncat_object_and_empty_scene_abstention`, `test_parallax_unobservable_and_invalid_inputs_abstain`, `test_shadow_hue_change_fails_part1`, `test_shadow_pure_cast_shadow_passes_both_parts`, `test_shadow_specular_highlight_and_flat`, `test_shadow_textured_dark_material_fails_part2`
- `tests/test_z7d_enclosure_seeding.py`: `test_filter_seed_points_appearance_gate_and_abstentions`, `test_filter_seed_points_enclosure_gate_stops_poisoned_belief`, `test_filter_seed_points_rejects_off_object_distractors`, `test_fuse_gain_no_flood_when_consistency_negative`, `test_fuse_gain_vectorised_matches_scalar_reference`, `test_near_not_figure_regression`, `test_shadow_two_part_regressions`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z8a1_fixes.py`: `test_z8a1_1_gyro_witness_recovers_correct_edges`, `test_z8a1_1_parallel_flow_abstains_without_gyro_witness`, `test_z8a1_1_translate_plus_yaw_centred_near_never_inverts`, `test_z8a1_2_common_fate_not_gated_on_drift_valid`, `test_z8a1_3_place_matching_uses_cur_xy`, `test_z8a1_4_visibility_nan_clamps_zero_and_stays_finite`, `test_z8a1_4_visibility_never_reduces_positive_llr`, `test_z8a1_6_border_app_absent_without_modes`, `test_z8a1_6_border_app_abstains_subject_fills_frame`, `test_z8a1_6_border_app_applies_at_plurality_share`, `test_z8a1_6_border_app_fallback_keeps_all_matching_subject`, `test_z8a1_6_border_app_rejects_dominant_border_seeds`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint1.py`: `test_f11_abstained_colour_rows_do_not_inflate_richness`, `test_f11_all_abstained_colour_term_zero`, `test_f14_cf_weights_keyed_by_track_id_bounded`, `test_f1_collision_nearest_wins_loser_unassigned`, `test_f1_far_tracks_never_claim_cat_places`, `test_f2_no_live_ids_legacy_update_only`, `test_f2_prune_floored_at_place_min`, `test_f2_replenished_added_dead_pruned`, `test_f4_hold_still_expands`, `test_f4_veto_relax_abstain_never_expand`, `test_f7_2d_only_valid_map_is_liveness`, `test_f7_reinit_clears_session_state`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
- `tests/test_z95_checkpoint4.py`: `test_f15_winsorize_bounds_gross_outliers`, `test_f15_winsorize_preserves_hinge_power`, `test_founding_cohort_restriction`, `test_stage2_enroll_records_epoch`, `test_stage2_test_part_uses_founding_cohort_and_sigma_floor`
- `tests/test_z95_phaseA_cohort.py`: `test_founding_cohort_fold_cap`, `test_founding_cohort_numeric_epoch_order`, `test_full_coverage_cohort_not_extended`, `test_one_sided_founding_cohort_expands_for_coverage`
- `tests/test_z95_phaseA_sigma.py`: `test_reference_cov_uses_frozen_floor_not_live_sigma`, `test_sigma_floor_constant_value`
- `tests/test_z95_phaseA_widths.py`: `test_boundary17_legacy_weighting_unchanged`, `test_boundary58_flat_noise_jitter_suppressed`, `test_boundary58_structured_stays_rich`, `test_colour_pair_valid_v1_width_passes_all`, `test_colour_pair_valid_v2_stub_still_filters`, `test_colour_stripped_and_prototype_v1_identity`
- `tests/test_z9_phase2.py`: `test_ambiguous_split_abstains_empty_fg`, `test_featureless_border_refuses_promotion_new_module`, `test_reexport_identity`, `test_shaken_camera_twelve_still_points_dominant_wins`, `test_still_camera_keeps_strict_witnesses`, `test_z95_age1_pan_tracks_classified_bg_under_dominant`, `test_z95_age1_static_tracks_classified_bg`, `test_z95_ambiguous_abstains_empty_bg_contract`, `test_z95_fourteen_still_hundred_pan_dominant_bg`
- `tests/test_z9_phase3.py`: `test_fg_mask_from_box_clips_and_half_open`, `test_gate_caller_mask_gates_and_arms_seed`, `test_gate_caller_mask_gates_even_without_motion_flag`, `test_gate_no_mask_flag_off_legacy`, `test_prompted_box_converts_at_enrollment`, `test_prompted_mask_gates_build_and_freezes_inside_mask`, `test_unprompted_freeze_waits_for_fg_witness`
