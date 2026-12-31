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


def _second_peak(e: np.ndarray, min_sep: int = 2) -> Tuple[int, int, float]:
    """[AUDIT #13 FIX] Second LOCAL MAXIMUM at least `min_sep` bins away.
    Returns (i1, i2, e2); e2 == 0.0 when no such peak exists.
    """
    n = len(e)
    i1 = int(np.argmax(e))
    best, j2 = 0.0, i1
    for j in range(n):
        if min(abs(j - i1), n - abs(j - i1)) < min_sep:
            continue
        if e[j] >= e[(j - 1) % n] and e[j] >= e[(j + 1) % n] and e[j] > best:
            best, j2 = float(e[j]), j
    return i1, j2, best


def motion_energy_maps(
    Ix: np.ndarray,
    Iy: np.ndarray,
    It: np.ndarray,
    dirs: Sequence[float],
    rf_sigma: float,
) -> np.ndarray:
    """[AUDIT #13 FIX] Direction-energy POPULATION accumulated over the RF."""
    return np.stack([
        gaussian_filter(
            np.maximum(0.0, -(Ix * math.cos(a) + Iy * math.sin(a)) * It),
            rf_sigma,
        )
        for a in dirs
    ])


EPSILON = P.EPSILON

_LENS_NAMES: Tuple[str, ...] = (
    "Boundary",
    "Color",
    "Texture",
    "Position",
    "Onset",
    "Orientation",
    "Polarity",
    "OrientationPol",
)

# [Fix 1 â€” V1 field tiling]
# The 64-default is a global emission cap with no neural analog. V1
# populations tile the visual field densely; selection is by local
# content, not by a fixed population budget. At GRID_N=32 (1024 regions)
# the 64-cap silently windowed 94% of the field to the byte-order-first
# 64 anchors (all presence-EMA responses tied â†’ `_emit`'s top-K
# tie-break fell through to `serialize_tuple([serialize_int(N),
# serialize_value(a)])`, a fixed image-independent subset).
#
# Caps are raised to cover a 64x64 region grid (4096) with headroom for
# every field-tiling V1 lens. `_emit` already reads
# `_LENS_DETECTION_CAPS.get(lens_name, _DEFAULT_LENS_DETECTION_CAP)`
# (lenses.py, _emit), so adding entries here is the entire change.
#
# Self-audit: Position, Motion, Boundary, and Orientation are the same
# class of field-tiling channel. Position feeds DEGREE/TOPOLOGY/CONTACT;
# Motion feeds CO_MOTION; Boundary feeds Rule-2 family resolution;
# Orientation is cap-bound on every raw image (investigation آ§2). All
# four are included here.
_DEFAULT_LENS_DETECTION_CAP = 64  # unchanged; retains legacy semantics
                                  # for event-based lenses (Onset).
_FIELD_TILING_LENS_CAP = 4096     # 64x64 regions

_LENS_DETECTION_CAPS: Dict[str, int] = {
    "Orientation": _FIELD_TILING_LENS_CAP,  # [v9] raised from 128; the
                                            # 128 cap dropped 80-90% of
                                            # gradient-gate survivors on
                                            # GRID_N=32.
    "Color": _FIELD_TILING_LENS_CAP,
    "Texture": _FIELD_TILING_LENS_CAP,
    "Position": _FIELD_TILING_LENS_CAP,
    "Boundary": _FIELD_TILING_LENS_CAP,
    "Polarity": _FIELD_TILING_LENS_CAP,  # [B.30] per-anchor field lens
    "OrientationPol": _FIELD_TILING_LENS_CAP,  # [option (b)] per-anchor
}
_ONSET_WINDOW = 10  # Steps over which onset response decays
# Presence EMA decay now lives in parameters.py as PRESENCE_EMA_BETA
# (single source of truth with sensory_floor's خ²_T).


# =============================================================================
# LENS STATE
# =============================================================================


def _init_lens_state() -> Dict[str, Any]:
    """Per-lens homeostatic state. Structurally identical to the binder
    threshold mechanism of آ§2.7 (خ¸_channel_base, r_bar, C, F, M_prev)."""
    return {
        "theta": P.THETA_CHANNEL_BASE_INIT,
        "r_bar": 0.0,
        "C": 0.0,
        "F": 0.0,
        "M_prev": {},
    }


# =============================================================================
# QUANTIZERS
# =============================================================================










def _q_log_unsigned(value: float, max_bins: int = 10) -> int:
    """Quantize a non-negative scalar in log space (fixed Step 4 quantizer).

    Closed form (blueprint آ§4):
      val_log  = ln(clamp(v, 0.0, 1.0) + 1e-4)
      norm     = (val_log - ln(1e-4)) / (ln(1.0 + 1e-4) - ln(1e-4))
      bin      = min(n_bins - 1, max(0, floor(norm * n_bins)))

    Equal-log-spacings across bins 0..n_bins-1: low-magnitude gradient
    variance is no longer floored into bin 0 (old step=0.1 collapsed
    ~98.6% of regions to bin 0).
    """
    if max_bins <= 0:
        raise ValueError(f"max_bins must be positive, got {max_bins}")
    v = max(0.0, min(1.0, float(value)))
    log_lo = math.log(1e-4)
    log_hi = math.log(1.0 + 1e-4)
    norm = (math.log(v + 1e-4) - log_lo) / (log_hi - log_lo)
    return min(max_bins - 1, max(0, int(math.floor(norm * max_bins))))


def _rgb_lab(r: float, g: float, b: float) -> Tuple[float, float, float]:
    """[M37 / 2b] sRGB in [0, 1] -> CIE L*a*b* (D65), the opponent triple.

    The SAME constants as `matching/placement_content.lab` (the M32 content channel): one colour
    standard in the tree, so a node's graded colour and the matcher's colour content cannot
    disagree about what a colour is.  Written out here rather than imported because a lens may not
    import from `matching`; a test pins the two to each other.
    """
    def _lin(c: float) -> float:
        c = min(max(float(c), 0.0), 1.0)
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    _r, _g, _b = _lin(r), _lin(g), _lin(b)
    x = (0.4124564 * _r + 0.3575761 * _g + 0.1804375 * _b) / 0.95047
    y = (0.2126729 * _r + 0.7151522 * _g + 0.0721750 * _b) / 1.0
    z = (0.0193339 * _r + 0.1191920 * _g + 0.9503041 * _b) / 1.08883
    _d = 6.0 / 29.0

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > _d ** 3 else t / (3.0 * _d * _d) + 4.0 / 29.0

    fx, fy, fz = _f(x), _f(y), _f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _anchor_class_bin(obs: Any, anchor: Any) -> float:
    """Coarse position class for an anchor, in [0, 15].

    Used in canonical signatures whose slot-2 value must agree across
    images for the same spatial region.

    Design:
      - 4 x-bins x 4 y-bins = 16 classes. Coarser than the prior 8x8
        because position normalization in the observation is
        aspect-ratio-dependent (portrait and landscape images map the
        same physical grid to different cells of a finer lattice). A
        4x4 lattice tolerates ~25% position shift without class change;
        8x8 tolerates ~12%.
      - Positions must be normalized to [-1, 1] for the coarse bin to
        be meaningful. If the observation returns coordinates outside
        that range, the
        class is ABSENT: there is no position class for that anchor.

    [O1] THE FALLBACK MUST NOT HASH.  It used to return
    `hash_64(anchor) & 0xFFFFFFFF` -- a value of order 1e9 written into a
    slot whose registered range is 0.0 (so its sigma is the 5.0 fallback).
    Any comparison against it therefore differed by ~1e9 and drove the
    similarity to exactly 0.0: for an observation that reports world
    coordinates, EVERY BOUNDARY and ORIENTATION comparison against
    another anchor collapsed to zero, silently.  A missing position class
    is now marked ABSENT, which the kernel reads as "no information"
    (core/types.py), and the shape slots still decide.

    Same physical region across images -> same class -> same slot-2 value
    -> cross-image matching is possible. Different regions -> different
    classes -> the diff saturates similarity to 0 only when the diff is
    >= 16, which is the full range of the 4x4 lattice.
    """
    getter = getattr(obs, "get_position", None)
    if callable(getter):
        try:
            pos = getter(anchor)
        except (KeyError, IndexError, TypeError):
            pos = None
        if pos is not None and len(pos) >= 2:
            try:
                x = float(pos[0])
                y = float(pos[1])
            except (TypeError, ValueError):
                x = y = float("nan")
            if (
                math.isfinite(x)
                and math.isfinite(y)
                and -1.0 <= x <= 1.0
                and -1.0 <= y <= 1.0
            ):
                x_bin = _q_signed(x, max_bins=4)   # in [0, 3]
                y_bin = _q_signed(y, max_bins=4)   # in [0, 3]
                return float(x_bin * 4 + y_bin)    # in [0, 15]
    # [O1] No position class for this anchor: ABSENT, not a hash.
    return float(ABSENT)


def _segment_polyline(
    polyline: List[Tuple[int, int]],
) -> List[Tuple[float, float, Tuple[float, float]]]:
    """[v9/v10.2] Split a boundary polyline into equal-arc segments.

    Returns [(angle_rad, arc_len_px, midpoint), ...].

    angle: chord direction, undirected, in [0, د€).
    arc_len: segment arc length in pixels.
    midpoint: point EXACTLY on the polyline at the segment's half-arc
      position (via _point_at_arc interpolation), not the chord midpoint.

    Does NOT call sensory_floor._polyline_arc_length: builds the
    cumulative-arc array locally and derives total = cum[-1].
    """
    n = len(polyline)
    if n < 2:
        return []

    cum = [0.0] * n
    for i in range(1, n):
        dr = polyline[i][0] - polyline[i - 1][0]
        dc = polyline[i][1] - polyline[i - 1][1]
        cum[i] = cum[i - 1] + math.sqrt(dr * dr + dc * dc)
    total = cum[-1]

    if total < P.ORIENTATION_SEGMENT_MIN_ARC:
        return []
    arc_per_seg = max(
        P.ORIENTATION_SEGMENT_MIN_ARC,
        total / P.ORIENTATION_SEGMENT_TARGET_N,
    )
    num_segs = int(math.floor(total / arc_per_seg))
    if num_segs < 1:
        num_segs = 1
    if num_segs > P.ORIENTATION_SEGMENT_MAX_PER_REGION:
        num_segs = P.ORIENTATION_SEGMENT_MAX_PER_REGION
    seg_len = total / num_segs

    def _point_at_arc(target_arc: float) -> Tuple[float, float]:
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] < target_arc:
                lo = mid + 1
            else:
                hi = mid
        i = max(1, lo)
        arc0, arc1 = cum[i - 1], cum[i]
        if arc1 <= arc0:
            return float(polyline[i][0]), float(polyline[i][1])
        t = (target_arc - arc0) / (arc1 - arc0)
        r = polyline[i - 1][0] + t * (
            polyline[i][0] - polyline[i - 1][0]
        )
        c = polyline[i - 1][1] + t * (
            polyline[i][1] - polyline[i - 1][1]
        )
        return float(r), float(c)

    segments: List[Tuple[float, float, Tuple[float, float]]] = []
    for k in range(num_segs):
        a_start = k * seg_len
        a_end = (k + 1) * seg_len if k < num_segs - 1 else total
        p_start = _point_at_arc(a_start)
        p_end = _point_at_arc(a_end)
        dr = p_end[0] - p_start[0]
        dc = p_end[1] - p_start[1]
        if abs(dr) < 1e-9 and abs(dc) < 1e-9:
            continue
        # Polyline points are (x, y) = (column, row); the bar angle is
        # atan2(dy, dx), not atan2(dx, dy) (which reflected it across 45 deg).
        angle = math.atan2(dc, dr) % math.pi
        mid = _point_at_arc((a_start + a_end) / 2.0)
        segments.append((angle, a_end - a_start, mid))
    return segments




def _find_local_peaks(x: Any, min_val: float) -> List[Tuple[int, int, float]]:
    """[V9 Phase 4c / draft B.7] Local maxima over a (theta, sf) grid.

    Theta axis is circular; the sf axis is not.
    """
    nt, nsf = x.shape
    peaks = []
    for it in range(nt):
        for isf in range(nsf):
            v = x[it, isf]
            if v < min_val:
                continue
            is_peak = True
            for dit in (-1, 0, 1):
                nit = (it + dit) % nt
                for disf in (-1, 0, 1):
                    if dit == 0 and disf == 0:
                        continue
                    nisf = isf + disf
                    if 0 <= nisf < nsf and x[nit, nisf] > v:
                        is_peak = False
                        break
                if not is_peak:
                    break
            if is_peak:
                peaks.append((it, isf, float(v)))
    return peaks


def _log_contrast_bin(value: float, n_bins: int) -> int:
    """[V9 Phase 4c / draft B.7] Log-compressed contrast bin index."""
    v = max(0.0, value)
    lv = math.log1p(v * 10.0)
    lmax = math.log1p(10.0)
    q = int(math.floor((lv / lmax) * n_bins))
    return min(n_bins - 1, max(0, q))

def _q_arc_len(arc_px: float) -> int:
    """Quantize arc length into [0, ORIENTATION_SEGMENT_N_ARC - 1]."""
    step = P.ORIENTATION_SEGMENT_ARC_MAX / P.ORIENTATION_SEGMENT_N_ARC
    q = int(math.floor(arc_px / step))
    return min(P.ORIENTATION_SEGMENT_N_ARC - 1, max(0, q))


# =============================================================================
# [P6-11] THE ACROSS-ANCHOR DIVISIVE-NORMALISATION POOL (SPATIALLY BUCKETED)
# =============================================================================
#
# WHAT IT IS. The Gabor Orientation path normalises each candidate by the
# energy of the OTHER candidates around it: candidate i's pool is the
# orientation- and frequency-weighted mean of the raw responses of the
# candidates whose positions lie within 2 * DIVISIVE_ANISO_POOL_RADIUS of
# i's own position. The straight implementation is O(n^2) over all pairs and
# was 12.3 s/frame -- 48 % of the frame -- because every pair recomputed
# three exponentials.
#
# THE PAIR-SET IDENTITY (the property the rewrite must preserve). The pool of
# candidate i is defined by the SET
#
#     P(i) = { j : j != i, positions[j] is known, |p_i - p_j| <= 2 r }
#
# with r = DIVISIVE_ANISO_POOL_RADIUS. The rewrite changes only HOW that set
# is ENUMERATED, never WHICH set it is:
#
#   * the candidates are cut into CONTIGUOUS RUNS of equal position (all the
#     candidates of one anchor share its position, and they are appended
#     anchor by anchor, so a run is one anchor's block);
#   * the runs are bucketed on a spatial grid whose cell is r/2, and only the
#     cells within the reach of the run's cell are visited;
#   * the SAME test `d2 > 4 r2 -> skip` is applied to every candidate pair
#     the buckets offer, so a pair the buckets over-offer is discarded
#     exactly as the O(n^2) scan discarded it;
#   * the runs are visited in INDEX order and the candidates inside a run in
#     index order, so the accumulation order of `p_sum`/`w_total` is the
#     original increasing-j order -- the sums are therefore BIT-IDENTICAL,
#     not merely close.
#
# The grid's cell is r/2 and the visited cell range is
# floor(reach / cell) + 1 = 5 cells either side, where reach = 2 r. Two
# points in cells k apart are at least (k - 1) * cell apart, so every pair
# inside the reach is inside the visited range (no valid pair is missed).
#
# The orientation and spatial-frequency weights no longer depend on the
# candidate pair but on the two BANK INDICES, so they are tabulated once
# (12 x 12 and 5 x 5) with the very expressions the pair loop used -- the
# table entries are bit-identical to the per-pair exponentials.
#
# The equivalence is proved by diagnostics/_p0_pool_identity.py, which runs
# the old O(n^2) pool and this one over the SAME real frames and reports the
# pair-set identity and the maximum absolute difference.

_POOL_THETA_TABLE: Dict[int, List[List[float]]] = {}
_POOL_SF_TABLE: Dict[int, List[List[float]]] = {}


def _pool_theta_table() -> List[List[float]]:
    """w_theta(it_i, it_j) for every pair of the bank's orientation indices.

    The table is built with the SAME expressions the pair loop used
    (theta = it * pi / GABOR_N_THETA, wrapped difference, one exponential),
    so every entry is the bit-identical value the pair loop computed.
    """
    n_theta = int(P.GABOR_N_THETA)
    tbl = _POOL_THETA_TABLE.get(n_theta)
    if tbl is not None:
        return tbl
    tbl = []
    for i in range(n_theta):
        ti = i * math.pi / P.GABOR_N_THETA
        row = []
        for j in range(n_theta):
            tj = j * math.pi / P.GABOR_N_THETA
            d = abs(ti - tj)
            d = min(d, math.pi - d)
            row.append(math.exp(
                -0.5 * ((d / P.DIVISIVE_SIGMA_THETA) ** 2)))
        tbl.append(row)
    _POOL_THETA_TABLE[n_theta] = tbl
    return tbl


def _pool_sf_table() -> List[List[float]]:
    """w_sf(isf_i, isf_j) for every pair of the bank's frequency indices."""
    n_sf = int(P.GABOR_N_SF)
    tbl = _POOL_SF_TABLE.get(n_sf)
    if tbl is not None:
        return tbl
    denom = max(1, P.GABOR_N_SF - 1)
    tbl = []
    for i in range(n_sf):
        si = i / denom
        row = []
        for j in range(n_sf):
            sj = j / denom
            d = math.log2((si + EPSILON) / (sj + EPSILON))
            row.append(math.exp(-((d / P.DIVISIVE_SIGMA_SF) ** 2)))
        tbl.append(row)
    _POOL_SF_TABLE[n_sf] = tbl
    return tbl


def _across_anchor_pool(
    positions: List[Optional[Tuple[float, float]]],
    theta_idx: List[int],
    sf_idx: List[int],
    raws: List[float],
    r2: float,
    theta_table: Optional[List[List[float]]] = None,
    sf_table: Optional[List[List[float]]] = None,
) -> List[float]:
    """The across-anchor pool, spatially bucketed (see the block comment).

    Returns one pooled value per candidate, in the candidates' own order.
    `theta_idx`/`sf_idx` are the candidates' BANK INDICES: the pool's
    orientation and frequency weights depend on the difference of those
    indices alone (the angle and the frequency are fixed multiples of them),
    so the weight is a function of the index pair and is tabulated exactly.
    """
    n = len(positions)
    pooled: List[float] = [0.0] * n
    if n == 0:
        return pooled
    if theta_table is None:
        theta_table = _pool_theta_table()
    if sf_table is None:
        sf_table = _pool_sf_table()

    # --- the runs: maximal CONTIGUOUS blocks of equal position ------------
    run_pos: List[Optional[Tuple[float, float]]] = []
    run_members: List[List[int]] = []
    for i in range(n):
        p = positions[i]
        if run_members and run_pos[-1] == p:
            run_members[-1].append(i)
            continue
        run_pos.append(p)
        run_members.append([i])

    # --- the spatial grid over the run positions -------------------------
    radius = math.sqrt(r2)
    cell = radius / 2.0 if radius > 0.0 else 1.0
    reach = 2.0 * radius
    span = int(math.floor(reach / cell)) + 1
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    run_cell: List[Optional[Tuple[int, int]]] = []
    for r, p in enumerate(run_pos):
        if p is None:
            run_cell.append(None)
            continue
        key = (int(math.floor(p[0] / cell)),
               int(math.floor(p[1] / cell)))
        run_cell.append(key)
        grid[key].append(r)

    normalize = bool(getattr(P, "LENS_POOL_NORMALIZE", True))
    prior = float(getattr(P, "LENS_POOL_PRIOR_MASS", 1.0))

    # --- the neighbour runs of every run, in INDEX order ------------------
    neighbours: List[List[Tuple[int, float]]] = []
    for r, p in enumerate(run_pos):
        key = run_cell[r]
        if p is None or key is None:
            neighbours.append([])
            continue
        cx, cy = key
        found: List[Tuple[int, float]] = []
        for ox in range(-span, span + 1):
            for oy in range(-span, span + 1):
                for r2i in grid.get((cx + ox, cy + oy), ()):
                    q = run_pos[r2i]
                    d2 = ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)
                    if d2 > 4.0 * r2:
                        # the SAME test the O(n^2) scan applied
                        continue
                    # the spatial weight is a property of the RUN PAIR, so
                    # it is computed once and reused by every candidate of
                    # the run (the O(n^2) scan recomputed it per pair).
                    found.append((r2i, math.exp(-d2 / (r2 + EPSILON))))
        found.sort(key=lambda t: t[0])
        neighbours.append(found)

    # --- the pool itself --------------------------------------------------
    for r, members in enumerate(run_members):
        p = run_pos[r]
        if p is None:
            continue
        nb = neighbours[r]
        for i in members:
            p_sum = 0.0
            w_total = 0.0
            it_i = theta_idx[i]
            isf_i = sf_idx[i]
            for (r2i, w_spatial) in nb:
                for j in run_members[r2i]:
                    if j == i:
                        continue
                    w = (theta_table[it_i][theta_idx[j]]
                         * sf_table[isf_i][sf_idx[j]] * w_spatial)
                    p_sum += w * raws[j]
                    w_total += w
            if normalize:
                pooled[i] = p_sum / (w_total + prior)
            else:
                pooled[i] = p_sum
    return pooled



# =============================================================================
# LENS EXECUTOR
# =============================================================================


def _gabor_pixel_anchor(obs: Any, u: int, it: int, isf: int
                        ) -> Optional[Tuple[float, float]]:
    """[U25 LEAD 6 / PATH A] Pixel position of a GABOR anchor.

    The anchor `(u, it, isf, kind)` says "region u carries a peak at orientation
    index `it` and spatial-frequency index `isf`".  Its spatial position is the
    maximum of channel `(it, isf)` of the pixel-level Gabor field inside the
    region's OWN footprint -- the polyline bounding box when the region has a
    boundary trace, else the region's Voronoi tile, centroid +-
    ORIENTATION_ANCHOR_WINDOW_FRAC x radius_px (0.625 = 1/overlap_factor).

    [U26] The tile is a clipped maximum, so the receptive-field maximum (centroid +- ORIENTATION_ANCHOR_RF_FRAC x radius_px) is followed instead
    when the tile still sees at least ORIENTATION_ANCHOR_FOLLOW_RF_RATIO of
    it -- the same peak just outside the tile.  A much stronger RF peak (a
    different structure, e.g. a neighbouring object's silhouette) is not
    followed.
    [U27 LEAD 3] The same-connected-component alternative (follow RF iff it
    shares a component of {response >= tile max} with the tile argmax) was
    implemented and measured: S1:L0 P 0.716, S1:L1 P 0.755, but S2:L0 C 0.481,
    under the 0.50 bar, because a monotone shading ramp is one component.
    Rejected; the ratio rule ships.  See diagnostics/_u27_final_report.md.

    Returns None when the observation exposes no pixel field, when the indices
    are out of range, or when the window holds no finite energy; the caller
    then falls back to the region centroid.

    Precedent: `lenses/derived_base.EndStoppedLens` reads the same
    `observation._gabor_complex` field spatially; this is the same read at the
    anchor's own (orientation, sf) channel.
    """
    gx = getattr(obs, "_gabor_complex", None)
    if gx is None:
        return None
    try:
        if it < 0 or isf < 0 or it >= gx.shape[0] or isf >= gx.shape[1]:
            return None
    except Exception:
        return None
    chan = np.asarray(gx[it, isf], dtype=np.float32)
    if chan.ndim != 2:
        return None
    H, W = chan.shape

    def _argmax(y0: int, y1: int, x0: int, x1: int):
        if y1 < y0 or x1 < x0:
            return None
        sub = chan[y0:y1 + 1, x0:x1 + 1]
        if sub.size == 0:
            return None
        k = int(np.argmax(sub))
        dy, dx = np.unravel_index(k, sub.shape)
        v = float(sub[dy, dx])
        if not np.isfinite(v) or v <= 0.0:
            return None
        fx, fy = float(x0 + dx), float(y0 + dy)
        # [MISSION 5 / STAGE 2] SUB-PIXEL ANCHOR.
        #
        # The anchor used to BE the argmax pixel, so its position error
        # could never fall below the half-pixel quantisation floor however
        # good the detector was.  Measured node-to-node: 1.08-1.48 px median
        # against a 0.50 px gate.  A separable parabola through the 3x3
        # response window recovers the true peak of a smooth response and
        # costs one 3x3 read.  Clamped to +-0.5: beyond that the
        # neighbourhood no longer supports the parabola (the peak is not in
        # this cell), and the fallback is the argmax pixel, never a guess.
        if getattr(P, "FE_SUBPIXEL_GABOR_ANCHOR", False):
            yc, xc = int(fy), int(fx)
            if 0 < yc < H - 1 and 0 < xc < W - 1:
                c0 = float(chan[yc, xc])
                cx1 = float(chan[yc, xc - 1])
                cx2 = float(chan[yc, xc + 1])
                cy1 = float(chan[yc - 1, xc])
                cy2 = float(chan[yc + 1, xc])
                denx = cx1 + cx2 - 2.0 * c0
                deny = cy1 + cy2 - 2.0 * c0
                if denx < -1e-12:
                    fx += max(-0.5, min(0.5, 0.5 * (cx1 - cx2) / denx))
                if deny < -1e-12:
                    fy += max(-0.5, min(0.5, 0.5 * (cy1 - cy2) / deny))
        return (fx, fy, v)

    poly = None
    try:
        poly = obs.get_boundary_polyline(u)
    except Exception:
        poly = None
    if poly:
        ys = [p[1] for p in poly]
        xs = [p[0] for p in poly]
        p = _argmax(max(0, min(ys) - 2), min(H - 1, max(ys) + 2),
                    max(0, min(xs) - 2), min(W - 1, max(xs) + 2))
        return p[:2] if p else None

    c = None
    try:
        c = obs.get_region_centroid_by_anchor(u)
    except Exception:
        c = None
    if c is None or len(c) < 2:
        return None
    rp = 0.0
    try:
        rp = float(getattr(obs, "_regions", [{}] * (u + 1))[u]
                   .get("radius_px", 0.0) or 0.0)
    except Exception:
        rp = 0.0
    # [U26] The anchor must lie inside the region's OWN Voronoi tile.
    # `radius_px` is the (overlapping) receptive-field radius; the tile
    # half-width is radius_px / overlap_factor, exposed as
    # ORIENTATION_ANCHOR_WINDOW_FRAC (0.625 = 1/1.6).  The U25 1.5x value
    # is 2.4 tiles and lets a neighbour's stronger edge capture the
    # argmax; see the parameter's note and diagnostics/_u26_sweep2.json.
    tile = max(4.0, P.ORIENTATION_ANCHOR_WINDOW_FRAC * rp)
    tile_p = _argmax(max(0, int(float(c[1]) - tile)),
                     min(H - 1, int(float(c[1]) + tile)),
                     max(0, int(float(c[0]) - tile)),
                     min(W - 1, int(float(c[0]) + tile)))
    if tile_p is None:
        return None
    # [U26] A clipped maximum is only followed out of the tile when the tile
    # still sees a comparable response (the same peak, just outside); a much
    # stronger receptive-field peak belongs to a different structure.
    # [U27 LEAD 3] The same-connected-component alternative was implemented and
    # measured (diagnostics/_u27_lead3_comp.py): it recovers S1's sphere-boundary
    # precision fully (S1:L0 P 0.716, S1:L1 P 0.755) but cannot preserve S2:L0's
    # occlusion-edge coverage (0.481 against the 0.50 bar), because a monotone
    # shading ramp is one connected component.  The ratio rule that ships keeps
    # both bars; see diagnostics/_u27_final_report.md.
    rf = max(4.0, P.ORIENTATION_ANCHOR_RF_FRAC * rp)
    rf_p = _argmax(max(0, int(float(c[1]) - rf)),
                   min(H - 1, int(float(c[1]) + rf)),
                   max(0, int(float(c[0]) - rf)),
                   min(W - 1, int(float(c[0]) + rf)))
    if rf_p is not None and tile_p[2] >= (
            P.ORIENTATION_ANCHOR_FOLLOW_RF_RATIO * rf_p[2]):
        return rf_p[:2]
    return tile_p[:2]


def gabor_place_positions(obs: Any,
                         positions: Dict[Any, Tuple[float, ...]]
                         ) -> Dict[int, Tuple[float, ...]]:
    """[MISSION 6] The Gabor place of every region that has a centroid.

    THIS IS THE WRITER.  `Pipeline._derive_anchor_positions` builds the map the
    binder reads from `observation.positions`, which is keyed by REGION and
    holds the region CENTROID.  Every tiling lens therefore bound its nodes to
    a centroid, whatever its own cell had measured -- which is why two
    missions of sub-pixel work moved exactly zero nodes.

    For each region: take the strongest (theta, sf) cell AT the centroid
    (one lookup, no scan), then the sub-pixel position of that cell via
    `_gabor_pixel_anchor` (which applies the U26 tile/RF rule and, under
    FE_SUBPIXEL_GABOR_ANCHOR, the quadratic refinement).  The z of the
    original entry is preserved so downstream consumers see the same shape.

    Returns only regions it could place; the caller merges, so a region with
    no Gabor field keeps its centroid exactly.
    """
    gx = getattr(obs, "_gabor_complex", None)
    if gx is None:
        return {}
    try:
        chan0 = np.asarray(gx[0, 0])
    except Exception:
        return {}
    if chan0.ndim != 2:
        return {}
    H, W = chan0.shape
    out: Dict[int, Tuple[float, ...]] = {}
    for u in sorted(int(k) for k in positions if isinstance(k, int)):
        p = positions.get(u)
        if p is None or len(p) < 2:
            continue
        xi, yi = int(round(float(p[0]))), int(round(float(p[1])))
        if not (0 <= yi < H and 0 <= xi < W):
            continue
        best = None
        try:
            for it in range(gx.shape[0]):
                for isf in range(gx.shape[1]):
                    v = float(np.abs(gx[it, isf][yi, xi]))
                    if best is None or v > best[0]:
                        best = (v, it, isf)
        except Exception:
            continue
        if best is None or best[0] <= 0.0:
            continue
        q = _gabor_pixel_anchor(obs, u, int(best[1]), int(best[2]))
        if q is None:
            continue
        z = float(p[2]) if len(p) >= 3 else 0.0
        out[u] = (float(q[0]), float(q[1]), z)
    return out


class LensExecutor:
    """Runs all v31 lenses over a single step and returns the union of
    their detections.

    Stateful. Each lens maintains its own homeostatic state and the
    executor maintains per-anchor history used by Boundary, Texture,
    and Onset. Call run_all once per step in step order.
    """

    def __init__(self) -> None:
        self.state: Dict[str, Dict[str, Any]] = {
            name: _init_lens_state() for name in _LENS_NAMES
        }
        self.t: int = -1
        self._first_step: bool = True
        # [B4] the run-level homeostasis switch: `run_all` sets it from its
        # `update_homeostasis` argument and every emission / manual update
        # below consults it, so a settle/calibration pass that asks for no
        # homeostasis update cannot move theta/C/F/M_prev behind its back.
        self._homeostasis_enabled: bool = True

        # Per-anchor history
        self._presence_ema: Dict[Any, float] = defaultdict(float)
        self._presence_prev: Dict[Any, bool] = {}
        self._absence_duration: Dict[Any, int] = defaultdict(int)
        self._onset_step: Dict[Any, int] = {}
        self._onset_signature_bin: Dict[Any, int] = {}
        self._prev_planarity: Dict[Any, float] = {}
        self._planarity_delta_ema: Dict[Any, float] = defaultdict(float)

    # -------------------------------------------------------------------------
    # Public interface
    # -------------------------------------------------------------------------

    def run_all(
        self,
        S_t: Any,
        obs: Any,
        t: int,
        update_homeostasis: bool = True,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
    ) -> Set[Detection]:
        """Measure one presentation, optionally updating anchor presence."""
        self.t = t
        # [B4] propagate the switch to every emission/manual update below.
        # [FIX-3] try/finally restore: an exception mid-pass must not
        # leave homeostasis permanently disabled for later passes; the
        # previous flag value (the caller's steady state) is restored.
        _prev_homeo = bool(getattr(self, "_homeostasis_enabled", True))
        self._homeostasis_enabled = bool(update_homeostasis)
        try:
            if update_homeostasis:
                self._update_presence(S_t, t)

            detections: Set[Detection] = set()
            detections.update(self._run_boundary(S_t, obs))
            detections.update(self._run_contour_fragments(S_t, obs))
            detections.update(self._run_color(S_t, obs))
            detections.update(self._run_texture(S_t, obs))
            detections.update(self._run_position(S_t, obs))
            detections.update(self._run_onset(S_t))
            detections.update(self._run_orientation(S_t, obs, anchor_positions))
            detections.update(self._run_orientation_pol(S_t, obs))

            # [FIX-3] only a homeostasis-updating pass may consume the
            # first-step state; a coarse settle pass (False) must not
            # flip it (presence EMA init reads it on the next real pass).
            if update_homeostasis:
                self._first_step = False
            return detections
        finally:
            self._homeostasis_enabled = _prev_homeo

    # -------------------------------------------------------------------------
    def reset(self) -> None:
        self.__init__()

    def get_diagnostics(self) -> Dict[str, Any]:
        """Read-only snapshot of lens state for diagnostics."""
        snapshot = {
            name: {
                "theta": self.state[name]["theta"],
                "r_bar": self.state[name]["r_bar"],
                "C": self.state[name]["C"],
                "F": self.state[name]["F"],
                "M_prev_size": len(self.state[name]["M_prev"]),
            }
            for name in _LENS_NAMES
        }
        return snapshot

    # -------------------------------------------------------------------------
    # [P6-14] THE PER-TYPE THRESHOLDS (the homeostasis theta drift)
    # -------------------------------------------------------------------------
    #
    # The mission's F asked for the per-lens thresholds so the homeostasis
    # drift could be read. They were computed (the `theta` of every channel
    # state) and then kept PRIVATE: nothing outside the executor could read
    # them, so the drift was unmeasurable and the figure-ground tier's effect
    # on the channels could only be guessed at.
    #
    # This accessor is that read side. It is READ-ONLY: it never writes a
    # channel state and never gates anything.

    def get_channel_thresholds(self) -> Dict[str, float]:
        """The per-lens emission threshold (theta) of every channel.

        The value is the channel's own homeostasis threshold -- the level a
        candidate's normalised response must reach to be emitted. It drifts
        with the channel's emission rate (see `_emit`), so the DIFFERENCE
        between two snapshots is the drift.

        Keys are the lens names (the channel names). Read-only.
        """
        return {
            name: float(self.state[name].get("theta", 0.0))
            for name in _LENS_NAMES
            if name in self.state
        }

    @property
    def _thresholds(self) -> Dict[str, float]:
        """The same map under the name the graph-health probe reads.

        `diagnostics/_flank_ownership_graph_health.py` (which this mission
        does not edit) probes the executor for a dict of thresholds under
        one of ("_theta", "theta", "_channel_theta", "_thresholds"). This
        property answers that probe with the SAME numbers the accessor
        returns, so the probe's theta-drift report becomes readable.
        """
        return self.get_channel_thresholds()

    # -------------------------------------------------------------------------
    # History maintenance
    # -------------------------------------------------------------------------

    def _update_presence(self, S_t: Any, t: int) -> None:
        """Track which measured image anchors are present at this step."""
        current = set(S_t.entity_indices)

        # Update presence EMA for every anchor ever seen plus every anchor
        # currently visible. Absent anchors decay toward zero; present
        # anchors climb toward one.
        all_anchors = set(self._presence_prev.keys()) | current
        beta_presence = P.PRESENCE_EMA_BETA
        for u in all_anchors:
            if u in current:
                # [B4] a first-seen anchor at t=0 is FULLY present, not
                # (1-beta) present: the first frame is the scene by
                # definition, and ramping from ~0 made every first-frame
                # response ride on an accidentally tiny presence weight.
                if t == 0 and u not in self._presence_prev:
                    self._presence_ema[u] = 1.0
                    continue
                self._presence_ema[u] = (
                    beta_presence * self._presence_ema[u]
                    + (1.0 - beta_presence)
                )
            else:
                self._presence_ema[u] = (
                    beta_presence * self._presence_ema[u]
                )

        # Detect transitions and record onset signature.
        for u in current:
            prev_present = self._presence_prev.get(u, False)
            if not prev_present:
                self._onset_step[u] = t
                absence = self._absence_duration.get(u, 0)
                # On first observation there is no observed preceding
                # absence interval; zero would fabricate one.
                self._onset_signature_bin[u] = (
                    _q_unsigned(float(absence), P.Q_T, max_bins=_MAX_BINS - 1)
                    if u in self._presence_prev else ABSENT
                )
                self._absence_duration[u] = 0
            else:
                self._absence_duration[u] = 0
            self._presence_prev[u] = True

        # Increment absence duration for anchors that are now missing.
        for u in list(self._presence_prev.keys()):
            if u not in current:
                if self._presence_prev[u]:
                    self._absence_duration[u] = 1
                else:
                    self._absence_duration[u] = self._absence_duration.get(u, 0) + 1
                self._presence_prev[u] = False

        # Prune per-anchor state for anchors absent longer than the onset
        # window. Past _ONSET_WINDOW, an anchor cannot emit onset detections,
        # and its presence_ema has decayed below any lens threshold, so the
        # retained state is dead weight that would grow without bound.
        stale = [
            u for u in list(self._presence_prev.keys())
            if u not in current
            and self._absence_duration.get(u, 0) > _ONSET_WINDOW
        ]
        for u in stale:
            self._presence_ema.pop(u, None)
            self._presence_prev.pop(u, None)
            self._absence_duration.pop(u, None)
            self._onset_step.pop(u, None)
            self._onset_signature_bin.pop(u, None)

    # -------------------------------------------------------------------------
    # Shared emission mechanism
    # -------------------------------------------------------------------------

    def _emit(
        self,
        lens_name: str,
        responses: List[float],
        anchors: List[Any],
        signature_builder: Callable[[Any, int], Tuple[TypedSignature, Tuple]],
        tiebreaker_fn: Callable[[Any], bytes],
        normalize_by_max: bool = True,
        update_homeostasis: bool = True,
    ) -> List[Detection]:
        """Shared lens emission mechanism, structurally identical to the
        v30 lens emitter and to the binder channel mechanism of آ§2.7.

        Normalizes responses, applies homeostatic theta with hysteresis,
        emits up to D_MAX_DETECTIONS_PER_LENS detections, and updates
        the lens's homeostatic state.
        """
        state = self.state[lens_name]

        if len(anchors) != len(responses):
            raise ValueError(
                f"lens {lens_name}: len(anchors)={len(anchors)} != len(responses)={len(responses)}"
            )

        if not responses:
            return []

        max_resp = max(responses)
        if max_resp <= 0.0:
            return []

        if normalize_by_max:
            norm_resp = [r / max_resp for r in responses]
        else:
            norm_resp = list(responses)

        theta_eff = clamp(
            state["theta"] - P.ETA_CTX_CHANNEL * state["C"] + P.ETA_FAT_CHANNEL * state["F"],
            P.THETA_ACT_FLOOR,
            P.THETA_ACT_MAX,
        )

        identities: List[bytes] = [tiebreaker_fn(a) for a in anchors]

        M_prev: Dict[bytes, int] = state["M_prev"]
        M_hyst: List[int] = []
        for idx in range(len(anchors)):
            prev = M_prev.get(identities[idx], 0)
            threshold = (
                theta_eff if self._first_step
                else theta_eff + P.DELTA_CHANNEL_HYST * (1 - 2 * prev)
            )
            M_hyst.append(1 if norm_resp[idx] >= threshold else 0)

        z_list: List[float] = []
        for idx, m in enumerate(M_hyst):
            if m == 1:
                z = clamp(
                    (norm_resp[idx] - theta_eff) / (1.0 - theta_eff + EPSILON),
                    0.0,
                    1.0,
                )
            else:
                z = 0.0
            z_list.append(z)

        candidates = list(zip(z_list, identities, anchors, range(len(anchors))))
        candidates.sort(key=lambda x: (-x[0], x[1]))
        cap = _LENS_DETECTION_CAPS.get(lens_name, _DEFAULT_LENS_DETECTION_CAP)
        selected = candidates[:cap]

        detections: List[Detection] = []
        for z, _ident, anchor, orig_idx in selected:
            if z <= 0.0:
                continue
            sigma, rho = signature_builder(anchor, orig_idx)
            detections.append(
                Detection(
                    k=lens_name,
                    source_layer=0,
                    scale=0,
                    sigma=sigma,
                    alpha=anchor,
                    z=z,
                    t=self.t,
                    rho=rho,
                )
            )

        # [PASS 27 IN-PLACE MERGE FIX] Merge base candidate states without overwriting M_prev
        # [B4] M_prev maintenance is gated on the RUN-level switch, not on
        # this call's `update_homeostasis`: lenses that pass False here do
        # their own manual update below (Texture/Orientation) and still
        # need M_prev written, while a run_all(update_homeostasis=False)
        # pass (settle coarse/refinement iterations) must leave ALL lens
        # state untouched.
        if self._homeostasis_enabled:
            for idx, ident in enumerate(identities):
                state["M_prev"][ident] = M_hyst[idx]

            # Bound memory growth over long episodes via FIFO pruning
            # [Audit] this is insertion-order eviction, NOT LRU: M_prev is
            # a plain dict and overwriting an existing key does not move
            # it, so the oldest-INSERTED identities leave first regardless
            # of recent use.  (Comment corrected; behaviour unchanged.)
            max_m_prev = getattr(P, "MAX_M_PREV_SIZE", 50000)
            if len(state["M_prev"]) > max_m_prev:
                excess = len(state["M_prev"]) - (max_m_prev // 2)
                for k in list(state["M_prev"].keys())[:excess]:
                    del state["M_prev"][k]

        # Optional single-pass homeostatic update
        if update_homeostasis:
            N_active = len(anchors)
            emitted_count = len(detections)
            r = emitted_count / (N_active + EPSILON) if N_active > 0 else 0.0
            state["r_bar"] = (1.0 - P.KAPPA_R_CHANNEL) * state["r_bar"] + P.KAPPA_R_CHANNEL * r
            state["theta"] = clamp(
                state["theta"] + P.KAPPA_CHANNEL_THETA * (state["r_bar"] - P.RHO_CHANNEL_TARGET),
                P.THETA_CHANNEL_MIN,
                P.THETA_CHANNEL_MAX,
            )
            had_emission = 1.0 if emitted_count > 0 else 0.0
            state["C"] = (1.0 - P.KAPPA_C_CHANNEL) * state["C"] + P.KAPPA_C_CHANNEL * had_emission
            state["F"] = (
                P.BETA_F_CHANNEL * state["F"] + (1.0 - P.BETA_F_CHANNEL) * had_emission
            )

        return detections

    # -------------------------------------------------------------------------
    # Boundary lens â€” persistence of an enclosed region
    # -------------------------------------------------------------------------

    def _run_contour_fragments(self, S_t: Any, obs: Any = None) -> List[Detection]:
        """[Stage 3] Pasupathy & Connor object-centred polar boundary fragments.

        Stream-2 contour polylines are subdivided into arc fragments and each is
        encoded as (kappa, theta, r, tangent-vs-radial) relative to the object
        visual-mass centroid. Emitted directly (bypassing the homeostatic
        `_emit` path) as `CONTOUR_FRAGMENT`
        detections anchored on the owning contour region.
        """
        if obs is None or not hasattr(obs, "get_contours"):
            return []
        frs, meta = polar_boundary_fragments(
            obs.get_contours(),
            P.CONTOUR_FRAGMENT_LEN_FRAC,
            P.CONTOUR_FRAGMENT_KAPPA_CAP,
        )
        if not frs:
            return []
        anchor_of: Dict[Any, Any] = {}
        for u, r in enumerate(getattr(obs, "_regions", [])):  # TODO(agent): use a public accessor if one exists
            ci = r.get("_contour_idx")
            if ci is not None:
                anchor_of.setdefault(ci, u)
        out: List[Detection] = []
        for f in frs:
            a = anchor_of.get(f["contour"], f["contour"])
            # [GRADED POPULATION] built from the fragment's CONTINUOUS
            # measurements (the asinh-compressed signed curvature, the polar
            # angle, the normalised radius, the tangent-vs-radial angle).
            pop = population_from_values(
                "CONTOUR_FRAGMENT",
                (f.get("kappa_c", 0.0), f.get("theta_c", 0.0),
                 f.get("r_c", 0.0), f.get("tvr_c", 0.0)))
            sig = TypedSignature(kind="CANONICAL", class_="CONTOUR_FRAGMENT",
                                 relation="OBJECT_CENTERED_V4", quantized=f["bins"],
                                 population=pop)
            _fd = Detection(k="ContourFragment", source_layer=1, scale=0, sigma=sig, alpha=a,
                            z=min(1.0, f["arc"] / meta["R"]), t=S_t.t,
                            rho=(("entity", a, 0, "+"), ("fragment", f["frag"], 0, "+")))
            # [STAGE 6 / R1] The fragment's OWN place and tangent.  Its anchor
            # `a` is its parent contour's region, shared by every fragment of
            # that contour, and its signature keeps the tangent only as an
            # unsigned difference from the radial angle.  Both measurements
            # exist here; they ride on the detection (not in the signature, so
            # the node is the same node) for the attachment relation to read.
            object.__setattr__(_fd, "_frag_mid",
                               (float(f["mid"][0]), float(f["mid"][1])))
            # [B1] the fragment's own place for surround suppression:
            # without it every fragment of one contour resolves to the
            # shared parent anchor position and fragments suppress
            # each other at distance 0.
            object.__setattr__(_fd, "_place_pos",
                               (float(f["mid"][0]), float(f["mid"][1])))
            object.__setattr__(_fd, "_frag_host_arc",
                               (float(f["host_arc_start"]), float(f["host_arc_end"])))
            if f.get("tangent") is not None:
                object.__setattr__(_fd, "_frag_tangent", float(f["tangent"]))
            out.append(_fd)
        return out

    def _run_boundary(self, S_t: Any, obs: Any = None) -> List[Detection]:
        """Emit measured circularity and complexity at a coarse position class."""
        responses: List[float] = []
        anchors: List[Any] = []
        boundary_bins: List[Tuple[int, int]] = []
        step = 1.0 / 10.0

        _get_circ = getattr(obs, "get_circularity", None)
        _get_comp = getattr(obs, "get_complexity", None)
        for u in S_t.entity_indices:
            # [M60 / AUDIT A2] ABSTAIN WHEN NOT MEASURED.
            #
            # These used to fall back to 0.5/0.5, so every content region without a
            # real shape measurement still produced a Boundary node holding a
            # made-up shape bin (class BOUNDARY_ANCHORED, which the capability gate
            # then told the graph was trustworthy). No measurement, no node.
            circ = _get_circ(u) if callable(_get_circ) else None
            comp = _get_comp(u) if callable(_get_comp) else None
            if circ is None or comp is None:
                continue

            c_bin = _q_unsigned(clamp(float(circ), 0.0, 1.0), step, max_bins=9)
            comp_bin = _q_unsigned(clamp(float(comp), 0.0, 1.0), step, max_bins=9)

            p = max(self._presence_ema.get(u, 1.0), EPSILON)
            responses.append(p)
            anchors.append(u)
            boundary_bins.append((c_bin, comp_bin))

        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            c_b, comp_b = boundary_bins[idx]
            # [ANCHOR-IN-SIGNATURE FIX / Phase 2 item 1] Fold the entity
            # anchor into the signature so two different entities with
            # the same boundary shape no longer collapse to the same
            # pattern node under آ§1.11 identity
            # [ANCHOR-IN-SIGNATURE FIX / revised] The anchor occupies
            # slot 2 as a coarse position class in [0, 15] (4x4
            # lattice). Same physical region across images yields
            # the same class; aspect-ratio-induced position shifts
            # up to ~25% stay within the same cell. The slot's
            # registered range is 0.0 â€” any nonzero diff contributes
            # directly to the sum-form similarity numerator, so class
            # diff of 16 (full range) saturates to 0 while smaller
            # diffs are graded.
            anchor_bin = _anchor_class_bin(obs, anchor)
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="BOUNDARY_ANCHORED",
                relation="CONTOUR_PROFILE",
                quantized=(float(c_b), float(comp_b), float(anchor_bin)),
            )
            return sigma, (("entity", anchor, 0, "+"),)

        return self._emit("Boundary", responses, anchors, _sig, lambda a: serialize_tuple([serialize_int(1), serialize_value(a)]), update_homeostasis=self._homeostasis_enabled)

    def _run_color(self, S_t: Any, obs: Any) -> List[Detection]:
        # [AUDIT-B 4.2 FIX â€” WRONG ACCESSOR NAME MADE B8 DEAD.] This probed
        # `get_anchor_opponent`, but Observation2D exposes
        # `get_opponent_channels(u)`. Probe the name that actually exists,
        # and accept the old one as an alias.
        _get_opp = (getattr(obs, "get_opponent_channels", None)
                    or getattr(obs, "get_anchor_opponent", None))
        if _get_opp is None:
            return self._run_color_legacy_rgb(S_t, obs)

        has_opp = False
        for u in S_t.entity_indices:
            opp = _get_opp(u)
            if opp is not None and len(opp) >= 5:
                has_opp = True
                break
        if not has_opp:
            return self._run_color_legacy_rgb(S_t, obs)

        responses: List[float] = []
        anchors: List[Any] = []
        color_bins: List[Tuple[int, int, int, int, float]] = []
        color_cont: List[Tuple[float, float, float, float, Optional[float]]] = []
        # [B3] ACHROMATIC ABSTENTION: below the front end's own achromatic
        # threshold (COLOR_ACHROMATIC_EPS on the raw saturation, expressed
        # in sat_norm units) the hue angle measures noise, not colour.
        # The hue bin then carries ABSENT and the continuous hue is None
        # (the graded population reads a None axis as flat/uniform), so
        # an achromatic surface no longer fabricates a RED/noise hue.
        _hue_sat_floor = P.COLOR_ACHROMATIC_EPS / P.COLOR_SAT_SCALE

        for u in S_t.entity_indices:
            opp = _get_opp(u)
            if opp is None or len(opp) < 5:
                continue
            lum_comp, rg_comp, by_comp, sat_norm, hue = opp
            # [A7/FF-22a] per-anchor finite guards: a None/NaN opponent
            # value (e.g. abstained hue stored as None, or a NaN plane
            # pixel) must skip THIS anchor, not crash the lens or
            # saturate a bin via _q_linear_safe's NaN clamp.
            try:
                lum_comp = float(lum_comp); rg_comp = float(rg_comp)
                by_comp = float(by_comp); sat_norm = float(sat_norm)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(lum_comp) and math.isfinite(rg_comp)
                    and math.isfinite(by_comp) and math.isfinite(sat_norm)):
                continue
            try:
                _hue_f = float(hue) if hue is not None else None
            except (TypeError, ValueError):
                _hue_f = None
            if _hue_f is not None and not math.isfinite(_hue_f):
                _hue_f = None
            lum_bin = _q_linear_safe(float(lum_comp), P.COLOR_LUM_BINS, -1.0, 1.0)
            rg_bin = _q_linear_safe(float(rg_comp), P.COLOR_RG_BINS, -1.0, 1.0)
            by_bin = _q_linear_safe(float(by_comp), P.COLOR_BY_BINS, -1.0, 1.0)
            sat_bin = _q_linear_safe(float(sat_norm), P.COLOR_SAT_BINS, 0.0, 1.0)
            _achromatic = (_hue_f is None
                             or float(sat_norm) < _hue_sat_floor)
            hue_bin = (float(ABSENT) if _achromatic
                       else _q_linear_safe(float(_hue_f), P.COLOR_HUE_BINS, 0.0, 2 * math.pi))

            color_bins.append((lum_bin, rg_bin, by_bin, sat_bin, hue_bin))
            # Continuous values feed the graded colour population: sub-bin
            # centres, so the activity vector carries the pre-quantization hue
            # (circular), saturation and luminance/opponent levels.  An
            # achromatic hue abstains as None (see above).
            color_cont.append(
                (float(lum_comp), float(rg_comp), float(by_comp),
                 float(sat_norm), None if _achromatic else float(_hue_f))
            )
            presence = max(self._presence_ema.get(u, 0.0), EPSILON)
            responses.append(presence * (1.0 + float(sat_norm)))
            anchors.append(u)

        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            lum_b, rg_b, by_b, sat_b, hue_b = color_bins[idx]
            lc, rc, bc, sc, hc = color_cont[idx]
            # [U22] ONE name-based builder. The COLOR unit table supplies each
            # axis' span, bin count and circular wrap, so this reads the
            # registry exactly the way the bins path quantises it -- and it
            # can no longer pair a measurement with the axis that happens to
            # sit at the same POSITION (the previous `_color_axes[i]` form).
            population = population_from_values(
                "COLOR", (lc, rc, bc, sc, hc))
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="COLOR",
                relation="COLOR_REFLECTANCE",
                quantized=(float(lum_b), float(rg_b), float(by_b), float(sat_b), float(hue_b)),
                population=population,
            )
            rho = (("entity", anchor, 0, "+"),)
            return sigma, rho

        def _tb(anchor: Any) -> bytes:
            return serialize_tuple([serialize_int(2), serialize_value(anchor)])

        return self._emit("Color", responses, anchors, _sig, _tb, update_homeostasis=self._homeostasis_enabled)

    def _run_color_legacy_rgb(self, S_t: Any, obs: Any) -> List[Detection]:
        if not hasattr(obs, "get_anchor_rgb"):
            return []

        responses: List[float] = []
        anchors: List[Any] = []
        color_bins: List[Tuple[int, int, int]] = []
        legacy_bins = int(CONSTITUTIONAL_RANGES["COLOR_LEGACY"][0])
        legacy_rgb: List[Tuple[float, float, float]] = []   # [M37/2b] the measured triple
        bin_step = 1.0 / legacy_bins
        max_bin = legacy_bins - 1

        for u in S_t.entity_indices:
            rgb = obs.get_anchor_rgb(u)
            if rgb is None:
                continue
            r, g, b = rgb[0], rgb[1], rgb[2]
            if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b)):
                continue
            r_c = clamp(r, 0.0, 1.0)
            g_c = clamp(g, 0.0, 1.0)
            b_c = clamp(b, 0.0, 1.0)
            r_bin = _q_unsigned(r_c, bin_step, max_bins=max_bin)
            g_bin = _q_unsigned(g_c, bin_step, max_bins=max_bin)
            b_bin = _q_unsigned(b_c, bin_step, max_bins=max_bin)
            color_bins.append((r_bin, g_bin, b_bin))
            legacy_rgb.append((r_c, g_c, b_c))
            chroma = max(r_c, g_c, b_c) - min(r_c, g_c, b_c)
            presence = max(self._presence_ema.get(u, 0.0), EPSILON)
            responses.append(presence * (1.0 + chroma))
            anchors.append(u)

        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            r_bin, g_bin, b_bin = color_bins[idx]
            # [M37 / 2b] THE MEASUREMENT BEHIND THE RAW-RGB KEY.  The bins are the lookup
            # key; the retina's measurement is the opponent triple.  Without it this class
            # had no registered population, so every Color node on the joined graph could
            # only be compared through three raw rgb bins -- and the content kernel could
            # not rank it at all (M43/2c: 114 of 114 such nodes, none with a population).
            _lc, _ac, _bc = _rgb_lab(*legacy_rgb[idx])
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="COLOR_LEGACY",
                relation="COLOR_RAW_RGB",
                quantized=(float(r_bin), float(g_bin), float(b_bin)),
                population=((population_from_values("COLOR_LEGACY", (_lc, _ac, _bc)))),
            )
            rho = (("entity", anchor, 0, "+"),)
            return sigma, rho

        def _tb(anchor: Any) -> bytes:
            return serialize_tuple([serialize_int(2), serialize_value(anchor)])

        return self._emit("Color", responses, anchors, _sig, _tb, update_homeostasis=self._homeostasis_enabled)

    # -------------------------------------------------------------------------
    # Motion lens â€” velocity & spatiotemporal energy of a single entity
    # -------------------------------------------------------------------------


    # -------------------------------------------------------------------------
    # Size lens â€” spatial extent of a region
    # -------------------------------------------------------------------------


    def _run_texture(self, S_t: Any, obs: Any) -> List[Detection]:
        """Texture lens: gradient-magnitude roughness + magnitude-weighted
        directional isotropy (TEXTURE 2-channel), plus B4 TEXTURE_RICH
        (244-channel), with unified homeostatic accounting."""
        responses: List[float] = []
        anchors: List[Any] = []
        texture_bins: List[Tuple[int, int]] = []
        # [M37 / 2b] the CONTINUOUS roughness and isotropy, parallel to `texture_bins`.
        texture_vals: List[Tuple[float, float]] = []
        step = 1.0 / 10.0
        get_b4 = getattr(obs, "get_b4_sig", None)
        _get_rough = getattr(obs, "get_roughness", None)
        _get_iso = getattr(obs, "get_isotropy", None)

        for u in S_t.entity_indices:
            # [M60 / AUDIT A2] ABSTAIN WHEN NOTHING WAS MEASURED.
            #
            # These used to fall back to 0.0 roughness and 0.0 isotropy, so a
            # content region with no texture measurement still became a Texture
            # node whose bins (r_bin=0, i_bin=0) differ from every real Surface
            # node by construction. That is what made EDGE_TEXTURE_BOUNDARY fire
            # between almost all pairs (~7,600 edges per view). The B4 branch
            # below can still supply real values; if neither source has a
            # measurement, this anchor emits nothing.
            _raw_r = _get_rough(u) if callable(_get_rough) else None
            _raw_i = _get_iso(u) if callable(_get_iso) else None
            if _raw_r is None and _raw_i is None and not callable(get_b4):
                continue
            rough_c = clamp(float(_raw_r if _raw_r is not None else 0.0), 0.0, 1.0)
            iso_c = clamp(float(_raw_i if _raw_i is not None else 0.0), 0.0, 1.0)
            _had_source = not (_raw_r is None and _raw_i is None)

            # [O3] THE LIVE TEXTURE CLASS IS PROJECTED FROM TEXTURE_RICH.
            #
            # The two channels used to be `get_roughness` (the region
            # polyline's own roughness) and `get_isotropy` -- which, on the
            # boundary path, is literally a COPY of `elongation`
            # (contour_structure.py), so the class' "directional isotropy"
            # channel was a shape axis under a texture name.  When the B4
            # second-order signature is present and its texture gate fired,
            # the channels are the MEASURED second-order quantities:
            #
            #   roughness  the variance of the window's joint (theta, sf)
            #              distribution -- how spread the material's
            #              second-order content is;
            #   isotropy   1 - the orientation CONCENTRATION, rescaled so a
            #              uniform (fully isotropic) window reads 1.0 and a
            #              single-orientation window reads 0.0.  The raw
            #              concentration is bounded below by 1/nt, not 0.
            #
            # A b4 signature whose contrast energy is ABSENT (the gate found
            # fewer than two periodic cells) is NO texture measurement, so
            # the class keeps its old source instead of reading the absent
            # slot as "roughness zero".  That fallback is the pre-O3 path
            # byte-for-byte.
            b4_sig = get_b4(u) if callable(get_b4) else None
            if b4_sig is not None and len(getattr(b4_sig, "quantized", ())) >= 4:
                _c4 = getattr(b4_sig, "class_", "")
                _ce = clamp(float(slot_value(
                    b4_sig, _c4, "contrast_energy", default=0.0)), 0.0, 1.0)
                if _ce > 0.0:
                    _had_source = True
                    _nt = max(2, int(getattr(P, "GABOR_N_THETA", 12)))
                    _conc = clamp(float(slot_value(
                        b4_sig, _c4, "orient_conc", default=0.0)), 0.0, 1.0)
                    rough_c = clamp(float(slot_value(
                        b4_sig, _c4, "roughness", default=0.0)), 0.0, 1.0)
                    iso_c = clamp(
                        (1.0 - _conc) / max(1e-9, 1.0 - 1.0 / float(_nt)),
                        0.0, 1.0)

            # [M60 / AUDIT A2] Neither the region channel nor the B4 gate measured
            # this anchor: abstain rather than emit a fabricated material node.
            if not _had_source:
                continue

            r_bin = _q_log_unsigned(rough_c, max_bins=10)
            i_bin = _q_unsigned(iso_c, step, max_bins=9)

            texture_bins.append((r_bin, i_bin))
            texture_vals.append((float(rough_c), float(iso_c)))
            presence = max(self._presence_ema.get(u, 1.0), EPSILON)
            responses.append(presence * (1.0 + rough_c))
            anchors.append(u)

        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            r_b, i_b = texture_bins[idx]
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="TEXTURE",
                relation="SURFACE_ROUGHNESS_ISOTROPY",
                quantized=(float(r_b), float(i_b)),
                # [M37 / 2b] the graded reading of the same two measurements.  The
                # roughness axis is the emitter's own LOG quantiser (`log_floor`), so the
                # bump and the bin it is the bump of cannot name different levels.
                population=((population_from_values("TEXTURE", texture_vals[idx]))),
            )
            return sigma, (("entity", anchor, 0, "+"),)

        # Defer channel EMA update to end of method
        base_emitted = self._emit(
            "Texture", responses, anchors, _sig,
            lambda a: serialize_tuple([serialize_int(5), serialize_value(a)]),
            update_homeostasis=False,
        )

        rich_emitted: List[Detection] = []
        state = self.state["Texture"]
        theta_eff = clamp(
            state["theta"] - P.ETA_CTX_CHANNEL * state["C"] + P.ETA_FAT_CHANNEL * state["F"],
            P.THETA_ACT_FLOOR,
            P.THETA_ACT_MAX,
        )

        if callable(get_b4):
            cap = _LENS_DETECTION_CAPS.get("Texture", _DEFAULT_LENS_DETECTION_CAP)
            M_prev = state["M_prev"]
            rich_candidates = []

            for u in S_t.entity_indices:
                b4_sig = get_b4(u)
                if b4_sig is not None and len(b4_sig.quantized) >= 4:
                    presence = max(self._presence_ema.get(u, 1.0), EPSILON)
                    # [O2] The texture's CONTRAST ENERGY, by name.
                    contrast_energy = clamp(
                        slot_value(b4_sig, b4_sig.class_, "contrast_energy",
                                   default=0.0), 0.0, 1.0)
                    resp = presence * contrast_energy

                    ident = serialize_tuple([serialize_int(55), serialize_value(u)])
                    prev_state = M_prev.get(ident, 0)
                    threshold = (
                        theta_eff if self._first_step
                        else theta_eff + P.DELTA_CHANNEL_HYST * (1 - 2 * prev_state)
                    )

                    if resp >= threshold:
                        z_val = clamp((resp - theta_eff) / (1.0 - theta_eff + EPSILON), 0.0, 1.0)
                        rich_candidates.append((z_val, ident, u, b4_sig))
                    elif self._homeostasis_enabled:
                        # [B4] no state writes on a no-update pass
                        M_prev[ident] = 0

            rich_candidates.sort(key=lambda x: (-x[0], x[1]))
            selected_rich = rich_candidates[:cap]
            for z_val, ident, u, b4_sig in selected_rich:
                if self._homeostasis_enabled:
                    M_prev[ident] = 1
                rich_emitted.append(
                    Detection(
                        k="Texture",
                        source_layer=0,
                        scale=0,
                        sigma=b4_sig,
                        alpha=u,
                        z=z_val,
                        t=self.t,
                        rho=(("entity", u, 0, "+"),),
                    )
                )

        # [B4] Unified homeostatic update across all emissions for this
        # channel -- gated on the RUN-level switch, like every other
        # emission path: a settle pass that asked for no update must not
        # move theta/C/F through this manual block either.
        if self._homeostasis_enabled:
            total_emitted = len(base_emitted) + len(rich_emitted)
            n_active = max(len(anchors), 1)
            r_rate = total_emitted / float(n_active)
            state["r_bar"] = (1.0 - P.KAPPA_R_CHANNEL) * state["r_bar"] + P.KAPPA_R_CHANNEL * r_rate
            state["theta"] = clamp(
                state["theta"] + P.KAPPA_CHANNEL_THETA * (state["r_bar"] - P.RHO_CHANNEL_TARGET),
                P.THETA_CHANNEL_MIN,
                P.THETA_CHANNEL_MAX,
            )
            had_emission = 1.0 if total_emitted > 0 else 0.0
            state["C"] = (1.0 - P.KAPPA_C_CHANNEL) * state["C"] + P.KAPPA_C_CHANNEL * had_emission
            state["F"] = P.BETA_F_CHANNEL * state["F"] + (1.0 - P.BETA_F_CHANNEL) * had_emission

        return base_emitted + rich_emitted

    def _run_position(self, S_t: Any, obs: Any) -> List[Detection]:
        """Position lens: object-centric view coordinates."""
        responses: List[float] = []
        anchors: List[Any] = []
        pos_bins: List[Tuple[int, int, int]] = []
        positions = {u: obs.get_position(u) for u in S_t.entity_indices}
        # [FIX-2] drop non-finite positions BEFORE the centroid: one NaN
        # anchor would poison cx/cy and every dx/dy (clamp -> bin 0).
        positions = {u: p for u, p in positions.items()
                     if p is not None and len(p) >= 2
                     and math.isfinite(float(p[0]))
                     and math.isfinite(float(p[1]))}
        if not positions:
            return []
        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        wx, wy = max(xs) - min(xs), max(ys) - min(ys)
        for u, (x, y, _) in positions.items():
            dx = (x - cx) / (0.5 * max(wx, 1e-6))
            dy = (y - cy) / (0.5 * max(wy, 1e-6))
            # [FIX-2] a non-finite position is NOT a maximal-negative
            # offset: clamp(NaN, -1, 1) returns -1.0 (bin 0).  Skip the
            # anchor instead of fabricating an edge offset vote.
            if not (math.isfinite(dx) and math.isfinite(dy)):
                continue
            pos_bins.append((_q_signed(clamp(dx, -1.0, 1.0), max_bins=16),
                             _q_signed(clamp(dy, -1.0, 1.0), max_bins=16), ABSENT))
            responses.append(max(self._presence_ema.get(u, 1.0), EPSILON))
            anchors.append(u)

        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            x_b, y_b, z_b = pos_bins[idx]
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="POSITION",
                relation="OBJECT_CENTRIC_REL",
                quantized=(float(x_b), float(y_b), float(z_b)),
            )
            return sigma, (("entity", anchor, 0, "+"),)

        return self._emit("Position", responses, anchors, _sig, lambda a: serialize_tuple([serialize_int(6), serialize_value(a)]), update_homeostasis=self._homeostasis_enabled)

    # -------------------------------------------------------------------------
    # Orientation lens â€” major-axis angle of an elongated region
    # -------------------------------------------------------------------------

    def _run_orientation(self, S_t: Any, obs: Any,
                         anchor_positions: Optional[Dict[Any, Tuple]] = None,
                         ) -> List[Detection]:
        """[v8/v9] Orientation lens with a Gabor branch and two
        geometry emission modes.

        [V9 Phase 4c / draft B.7] When the observation carries Gabor
        responses (Observation2D.from_image), a V1 filter-response
        path runs instead: local peaks over the (theta, sf) grid,
        divisively normalised, emitted as GABOR_RESPONSE signatures.
        The capability test is the DATA, not `hasattr`: every
        Observation2D now has `get_gabor_responses` (4b), and
        region-built instances return None for every anchor.

        [v8/v9] Geometry modes (unchanged):

          - Multi-segment: when obs.get_boundary_polyline(u) returns a
            polyline â‰¥ ORIENTATION_SEGMENT_MIN_POLYLINE, split into
            equal-arc segments and emit one ORIENTATION_SEGMENT node per
            segment (arity 4: theta, arc_len, chain_id, chain_pos).

          - Single-region fallback: when no polyline is available, emit one
            ORIENTATION node on the region's inertia major axis.

        The two geometry modes never run on the same anchor in the
        same step.
        """
        gabor_probe = getattr(obs, "get_gabor_responses", None)
        if gabor_probe is not None:
            for _u in S_t.entity_indices:
                if gabor_probe(_u) is not None:
                    return self._run_orientation_gabor(
                        S_t, obs, anchor_positions)

        has_polyline = hasattr(obs, "get_boundary_polyline")
        n_theta = P.ORIENTATION_N_THETA
        responses: List[float] = []
        anchors: List[Any] = []
        orient_bins: List[Tuple[float, ...]] = []
        # [M37 / 2b] the CONTINUOUS single-region measurements, parallel to `orient_bins`:
        # (theta in [0, pi), 1 - elongation).  None on the segment branch, which is a
        # different class (ORIENTATION_SEGMENT) with its own layout.
        orient_vals: List[Any] = []
        emission_mode: List[str] = []
        # segment anchor -> its own midpoint on the polyline
        _seg_mid: Dict[Tuple[int, int], Tuple[float, float]] = {}
        closed_flags: List[bool] = []
        num_seg_per_region: List[int] = []

        # [Gradient gate] Only edge-energy patches may seed an orientation.
        # Flat (isotropic) patches pass ORIENTATION_ELONG_SKIP with a
        # near-arbitrary major axis; on a uniform grid they lattice into the
        # one-component ORIENTATION_BEND/JUNCTION blob that welds the whole
        # CurveComplex/Part tier into a single image-spanning component.
        # Modalities without a roughness accessor keep legacy behaviour
        # (no gradient information -> no gradient gate).
        get_roughness = getattr(obs, "get_roughness", None)

        for u in S_t.entity_indices:
            # [M60 / AUDIT A2] A None roughness is NOT zero roughness.
            #
            # With the placeholder constants gone, `get_roughness` returns None for
            # a region that carries no real measurement. The old arithmetic
            # (`float(None)`) would raise; treating None as 0.0 would silently skip
            # the anchor. The honest reading: with no gradient information there is
            # no gradient gate to apply, so fall through to the polyline path -- the
            # same rule the comment above states for modalities without the
            # accessor.
            _r = get_roughness(u) if get_roughness is not None else None
            if _r is not None and float(_r) < P.ORIENTATION_GRADIENT_MIN:
                continue
            polyline = obs.get_boundary_polyline(u) if has_polyline else None
            if polyline is not None:
                is_closed = (
                    len(polyline) >= 2 and polyline[0] == polyline[-1]
                )
                segments = _segment_polyline(polyline)
                if segments:
                    chain_id = (
                        obs.get_chain_id(u)
                        if hasattr(obs, "get_chain_id")
                        else None
                    )
                    chain_pos_start, chain_pos_end = (
                        obs.get_chain_bounds(u)
                        if hasattr(obs, "get_chain_bounds")
                        else (0.0, 1.0)
                    )
                    chain_id_bin = (
                        hash_64(serialize_int(chain_id)) & ((1 << 32) - 1)
                        if chain_id is not None
                        else hash_64(serialize_value(u)) & ((1 << 32) - 1)
                    )
                    n_seg = len(segments)
                    for seg_idx, (angle, arc_len, _mid) in enumerate(segments):
                        # [MISSION 8 / STEP 1] THE SEGMENT'S OWN POSITION.
                        # `_segment_polyline` returns the point exactly on the
                        # polyline at the segment's half-arc and this loop used
                        # to discard it, so every segment of a region took the
                        # REGION CENTROID -- which is why 15 of 45 Orientation
                        # places shared a position.  Kept and handed over below.
                        _seg_mid[(int(u), int(seg_idx))] = (
                            float(_mid[0]), float(_mid[1]))
                        theta_bin = (
                            int(math.floor((angle % math.pi) * n_theta / math.pi))
                            % n_theta
                        )
                        arc_bin = _q_arc_len(arc_len)
                        local_frac = (seg_idx + 0.5) / n_seg
                        global_frac = (
                            chain_pos_start
                            + local_frac * (chain_pos_end - chain_pos_start)
                        )
                        chain_pos_bin = min(
                            P.ORIENTATION_SEGMENT_N_POS - 1,
                            int(
                                math.floor(
                                    global_frac * P.ORIENTATION_SEGMENT_N_POS
                                )
                            ),
                        )
                        resp = min(
                            1.0, arc_len / P.ORIENTATION_SEGMENT_ARC_MAX
                        )
                        if resp < EPSILON:
                            resp = EPSILON
                        responses.append(resp)
                        anchors.append((u, seg_idx))
                        orient_bins.append(
                            (
                                float(theta_bin),
                                float(arc_bin),
                                float(chain_id_bin),
                                float(chain_pos_bin),
                            )
                        )
                        emission_mode.append("segment")
                        orient_vals.append(None)
                        closed_flags.append(is_closed)
                        num_seg_per_region.append(n_seg)
                    continue

            # Fallback: single-region emission (v8).
            pair = obs.get_orientation(u)
            if pair is None:
                continue
            angle = float(pair[0])
            elongation = float(pair[1])
            if not (math.isfinite(angle) and math.isfinite(elongation)):
                continue
            if elongation >= P.ORIENTATION_ELONG_SKIP:
                continue
            theta_bin = (
                int(math.floor((angle % math.pi) * n_theta / math.pi))
                % n_theta
            )
            elong_norm = clamp(1.0 - elongation, 0.0, 1.0)
            e_bin = int(math.floor(elong_norm * P.ORIENTATION_N_ELONG))
            if e_bin >= P.ORIENTATION_N_ELONG:
                e_bin = P.ORIENTATION_N_ELONG - 1
            responses.append(max(1.0 - elongation, EPSILON))
            anchors.append(u)
            orient_bins.append((float(theta_bin), float(e_bin)))
            orient_vals.append((float(angle % math.pi), float(elong_norm)))
            emission_mode.append("single")
            closed_flags.append(False)
            num_seg_per_region.append(1)

        if not responses:
            return []

        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            if emission_mode[idx] == "segment":
                u, seg_idx = anchor
                theta_b, arc_b, chain_b, pos_b = orient_bins[idx]
                sigma = TypedSignature(
                    kind="CANONICAL",
                    class_="ORIENTATION_SEGMENT",
                    relation="BOUNDARY_SEGMENT",
                    quantized=(theta_b, arc_b, chain_b, pos_b),
                )
                rho = (
                    ("entity", u, 0, "+"),
                    ("segment", seg_idx, 0, "+"),
                    ("num_segments", num_seg_per_region[idx], 0, "+"),
                    ("closed", 1 if closed_flags[idx] else 0, 0, "+"),
                )
                return sigma, rho
            else:
                theta_b, e_b = orient_bins[idx]
                anchor_bin = _anchor_class_bin(obs, anchor)
                _ov = orient_vals[idx]
                sigma = TypedSignature(
                    kind="CANONICAL",
                    class_="ORIENTATION",
                    relation="MAJOR_AXIS",
                    quantized=(float(theta_b), float(e_b), float(anchor_bin)),
                    # [M37 / 2b] the graded reading of the SAME three measurements:
                    # the axial angle on its 24-bin pi-cycle, the elongation on its five
                    # levels, the position class.  The bins stay the lookup key.
                    population=(population_from_values(
                        "ORIENTATION", (float(_ov[0]), float(_ov[1]), float(anchor_bin)))
                        if (((_ov is not None))) else ()),
                )
                return sigma, (("entity", anchor, 0, "+"),)

        def _tb(anchor: Any) -> bytes:
            if isinstance(anchor, tuple):
                u, seg_idx = anchor
                return serialize_tuple(
                    [
                        serialize_int(8),
                        serialize_value(u),
                        serialize_int(seg_idx),
                    ]
                )
            return serialize_tuple([serialize_int(8), serialize_value(anchor)])

        # [MISSION 7] THE SAME PLACE HAND-OFF AS THE GABOR PATH.
        #
        # This path emits tuple anchors, which the step map does not hold
        # (it is keyed by region), so without this its nodes reached the
        # graph POSITION-LESS -- measured: 45 Orientation place nodes, 27
        # with a position.  A place without a position is not a place.
        _out7 = self._emit("Orientation", responses, anchors, _sig, _tb,
                                  update_homeostasis=self._homeostasis_enabled)
        if bool(getattr(P, "FE_PLACE_LAYER", False)):
            _gp = getattr(obs, "get_region_centroid_by_anchor", None)
            for _d7 in _out7:
                if getattr(_d7, "_place_pos", None) is not None:
                    continue
                _a7 = getattr(_d7, "alpha", None)
                _u7 = int(_a7[0]) if isinstance(_a7, tuple) and _a7 else None
                if _u7 is None:
                    continue
                # [MISSION 8 / STEP 1] a segment has its OWN place
                _m8 = _seg_mid.get((_u7, int(_a7[1]))) \
                    if isinstance(_a7, tuple) and len(_a7) >= 2 else None
                if _m8 is not None:
                    object.__setattr__(_d7, "_place_pos", _m8)
                    continue
                if not callable(_gp):
                    continue
                _p7 = _gp(_u7)
                if _p7 is not None and len(_p7) >= 2:
                    object.__setattr__(_d7, "_place_pos",
                                       (float(_p7[0]), float(_p7[1])))
        return _out7


    def _run_orientation_gabor(self, S_t: Any, obs: Any,
                               anchor_positions: Optional[Dict[Any, Tuple]] = None,
                               ) -> List[Detection]:
        """[V9 Phase 4c / draft B.7] Gabor-response Orientation path.

        Runs only when the observation carries Gabor data. Peaks over the
        (theta, sf) grid are divided by the spatial+cross-channel pool
        (Heeger-style divisive normalisation, draft B.7 form), binned, and
        emitted with `serialize_value`-stable anchors.

        Declared adaptation: the live `_emit` takes five parameters -- no
        `neighbor_fn` / `anchor_region_key` -- so the draft's
        neighbor-based suppression is not applied here (register 33).
        """
        responses: List[float] = []
        anchors: List[Any] = []
        bins: List[Tuple[float, ...]] = []
        # [B.45] Raw magnitudes and the within-anchor denominator per
        # candidate; the across-anchor pool needs both after the loop.
        raws: List[float] = []
        pools: List[float] = []

        for u in S_t.entity_indices:
            g = obs.get_gabor_responses(u)
            if g is None:
                continue
            complex_ = g["complex"]
            pooled = g["complex_pooled"]
            simple = g["simple"]
            nt, nsf = complex_.shape

            peaks = _find_local_peaks(complex_, P.ORIENTATION_MIN_RESPONSE)
            for (it, isf, v) in peaks:
                spatial_pool = float(pooled[it, isf])
                # [A5] orientation axis is circular (period pi): wrap
                # the theta neighbours so it=0 pools {nt-1, 0, 1}
                # instead of 2 bins (the sf axis keeps clipped edges).
                cross_channel_pool = float(
                    pooled[[(it - 1) % nt, it, (it + 1) % nt],
                           max(0, isf - 1):isf + 2].mean())
                total_pool = (P.DIVISIVE_W_SPATIAL * spatial_pool
                              + P.DIVISIVE_W_CROSS * cross_channel_pool)
                v_norm = v / (P.DIVISIVE_SIGMA + total_pool)

                contrast_bin = _log_contrast_bin(
                    v_norm, P.ORIENTATION_N_CONTRAST)
                # [M60 / AUDIT A2] a None elongation is not 1.0: abstain from the
                # elongation bin rather than read an unmeasured axis as isotropy.
                _el = (obs.get_elongation(u)
                       if hasattr(obs, "get_elongation") else None)
                if _el is None:
                    # No elongation measurement: abstain on that slot (ABSENT),
                    # never silently drop the candidate or invent isotropy.
                    elong_bin = float(ABSENT)
                else:
                    elong = float(_el)
                    elong_bin = _q_unsigned(
                        clamp(1.0 - elong, 0.0, 1.0),
                        1.0 / P.ORIENTATION_N_ELONG,
                        max_bins=P.ORIENTATION_N_ELONG - 1)

                ev = float(simple[it, isf, 0])
                od = float(simple[it, isf, 1])
                phase_rad = math.atan2(od, ev)

                # [B3b] Polarity asymmetry: complex path
                on_l = float(g["complex_on"][it, isf]) if "complex_on" in g else max(0.0, ev)
                off_l = float(g["complex_off"][it, isf]) if "complex_off" in g else max(0.0, -ev)
                asym = (on_l - off_l) / (on_l + off_l + 1e-6)
                # [FIX-2] NaN asym ABSENTs; clamp(NaN,-1,1) would emit
                # bin 0 (maximal negative asymmetry) from no evidence.
                asym_bin = (float(ABSENT) if not math.isfinite(asym)
                            else float(min(7, max(0, int(math.floor(((clamp(asym, -1.0, 1.0) + 1.0) / 2.0) * 8.0))))))

                responses.append(v_norm)
                raws.append(v)
                pools.append(total_pool)
                anchors.append((u, it, isf, "complex"))
                bins.append((float(it), float(isf), 0.0,
                             float(contrast_bin), float(elong_bin), 1.0,
                             asym_bin))

                # Simple cell emission
                amp = math.hypot(ev, od) + 1e-9
                if amp / P.SIMPLE_SNR_FLOOR < P.SIMPLE_PHASE_SNR_MIN:
                    continue
                # [B10] Quadrature phase circularly quantized
                phase_bin = float(int((((phase_rad + math.pi) / (2.0 * math.pi)) * P.ORIENTATION_PHASE_BINS)) % P.ORIENTATION_PHASE_BINS)

                # [B10] Contrast via Naka-Rushton at fixed semisaturation C50
                c50 = P.ORIENTATION_C50
                simple_c = (amp * amp) / (amp * amp + c50 * c50 + 1e-12)
                simple_contrast_bin = float(min(7, max(0, int(math.floor(simple_c * float(P.ORIENTATION_CONTRAST_BINS))))))

                # [B3b] Simple path asymmetry is cos(phase)
                simple_asym = math.cos(phase_rad)
                # [FIX-2] same guard: NaN phase -> ABSENT bin, not bin 0.
                simple_asym_bin = (float(ABSENT) if not math.isfinite(simple_asym)
                                   else float(min(7, max(0, int(math.floor(((clamp(simple_asym, -1.0, 1.0) + 1.0) / 2.0) * 8.0))))))

                simple_v_norm = amp / (P.DIVISIVE_SIGMA + total_pool)
                responses.append(simple_v_norm * P.SIMPLE_CELL_GAIN)
                raws.append(amp * P.SIMPLE_CELL_GAIN)
                pools.append(total_pool)
                anchors.append((u, it, isf, "simple"))
                bins.append((float(it), float(isf), float(phase_bin),
                             float(simple_contrast_bin),
                             float(elong_bin), 0.0,
                             simple_asym_bin))

        if not responses:
            return []

        # [B.45] Anisotropic divisive normalization (Heeger 1992): the
        # across-anchor pool. Candidate i's pool is weighted by a
        # circularly-wrapped Gaussian on orientation difference, a Gaussian
        # on the log2 spatial-frequency difference and an isotropic
        # Gaussian on spatial distance; the last is in PIXELS (the px
        # centroid accessor, not the normalized-address get_position, whose
        # -1..1 range would make a px radius cover the whole image).
        # Declared integration (register section 40): the term ADDS to the
        # within-anchor denominator above rather than dividing a second
        # time, so the stage stays the canonical x / (sigma + pool).
        get_pos = (getattr(obs, "get_region_centroid_by_anchor", None)
                   or getattr(obs, "get_position", None))
        if responses and get_pos is not None:
            n = len(responses)
            theta_idx: List[int] = [0] * n
            sf_idx: List[int] = [0] * n
            positions: List[Optional[Tuple[float, float]]] = [None] * n
            # [MISSION 6] Every anchor cell of a region measures its OWN
            # sub-pixel position, but the graph binds nodes to the REGION,
            # so one position has to stand for the place.  The strongest
            # cell sets it -- a deterministic rule, not "the first one".
            region_best_pos: Dict[int, Tuple[float, Tuple[float, float]]] = {}
            for idx, a in enumerate(anchors):
                u = a[0] if isinstance(a, tuple) else a
                # [B.45 declared fix] Both axes are indexed by the GABOR
                # bank's grid, so the angular step is pi / GABOR_N_THETA.
                # The draft used the geometry-branch constants
                # (ORIENTATION_N_THETA = 24 vs the bank's 12) which halved
                # every orientation difference -- measured in the read-back
                # as a 90-degree pair scoring 45 degrees and suppressing.
                # [P6-11] The pool's weights are tabulated by those bank
                # indices (the angle and the frequency are fixed multiples
                # of them), so the indices are what the pool consumes.
                theta_idx[idx] = int(bins[idx][0])
                sf_idx[idx] = int(bins[idx][1])
                # [U25 LEAD 6 / PATH A] A GABOR anchor's position.  When
                # the observation carries the pixel-level Gabor field
                # (`_gabor_complex`, shape (n_theta, n_sf, H, W)) the
                # position of anchor (u, it, isf) is the spatial maximum of
                # its OWN channel inside the region's footprint -- the
                # EndStoppedLens precedent, one level down.  The U25 pixel
                # probe measured that reading at a median 1.0 px from the
                # nearest truth boundary (82.7 / 88.1 % within tau on
                # S1/S2 L0) against a median 7.6 / 8.6 px for the region
                # centroid, so the centroid is kept only as the fallback
                # (no pixel field, no channel, empty window).
                p = None
                if P.ORIENTATION_PIXEL_ANCHORS:
                    _a = anchors[idx] if isinstance(anchors[idx], tuple) else None
                    if _a is not None and len(_a) >= 3:
                        p = _gabor_pixel_anchor(
                            obs, int(_a[0]), int(_a[1]), int(_a[2]))
                if p is None:
                    p = get_pos(u)
                if p is not None and len(p) >= 2:
                    positions[idx] = (float(p[0]), float(p[1]))
                    # [U23 LEAD 1] THE SPATIAL MESH RULE.  A GABOR
                    # anchor is the tuple (region u, theta index, sf
                    # index, cell kind); its spatial position is the
                    # position of the REGION u.  The binder's
                    # continuity/bend/junction channels look a node up
                    # by `d.alpha`, which for these nodes IS the tuple,
                    # so without this write every GABOR node is
                    # position-less and the spine cannot form an edge.
                    # Writing here (rather than to a lens-local) is the
                    # caller's map: the pipeline merges it into the
                    # BINDER's positions only, never into the map the
                    # higher lens tier iterates, so no lens can start
                    # emitting for a tuple key.
                    if anchor_positions is not None:
                        anchor_positions[a] = (
                            float(p[0]), float(p[1]))
                    _a6 = anchors[idx] if isinstance(anchors[idx],
                                                tuple) else None
                    if _a6 is not None and len(_a6) >= 3:
                        _u6 = int(_a6[0])
                        _r6 = float(raws[idx]) if idx < len(raws) else 0.0
                        _c6 = region_best_pos.get(_u6)
                        if _c6 is None or _r6 > _c6[0]:
                            region_best_pos[_u6] = (
                                _r6, (float(p[0]), float(p[1])))

            r2 = (P.DIVISIVE_ANISO_POOL_RADIUS
                  * P.DIVISIVE_ANISO_POOL_RADIUS)
            pooled_across = _across_anchor_pool(
                positions, theta_idx, sf_idx, raws, r2,
                theta_table=_pool_theta_table(),
                sf_table=_pool_sf_table(),
            )

            for i in range(n):
                final = raws[i] / (P.DIVISIVE_SIGMA
                                   + pools[i] + pooled_across[i])
                responses[i] = final
                b = list(bins[i])
                if b[5] == 1.0:  # complex cell
                    b[3] = float(
                        _log_contrast_bin(final, P.ORIENTATION_N_CONTRAST))
                bins[i] = tuple(b)


        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            b = bins[idx]
            sigma = TypedSignature(
                kind="CANONICAL", class_="ORIENTATION_GABOR",
                relation="GABOR_RESPONSE",
                quantized=(float(b[0]), float(b[1]), float(b[2]),
                           float(b[3]), float(b[4]), float(b[5]),
                           float(b[6])))
            u, it, isf, kind = anchor
            return sigma, (("entity", u, 0, "+"),
                           ("theta", it, 0, "+"),
                           ("sf", isf, 0, "+"),
                           ("cell", kind, 0, "+"))

        def _tb(anchor: Any) -> bytes:
            u, it, isf, kind = anchor
            return serialize_tuple([serialize_int(8), serialize_value(u),
                                    serialize_int(it), serialize_int(isf),
                                    serialize_bytes(kind.encode())])

        # [B.45] This branch is already divisively normalized: keeping
        # max-norm here would map the strongest response to 1.0 and hide
        # cross-candidate suppression (the draft's own verification).
        # Defer channel EMA update to end of method
        base_emitted = self._emit("Orientation", responses, anchors, _sig, _tb,
                                  normalize_by_max=False,
                                  update_homeostasis=False)

        rich_emitted: List[Detection] = []
        get_b1 = getattr(obs, "get_b1_sig", None)
        state = self.state["Orientation"]
        theta_eff = clamp(
            state["theta"] - P.ETA_CTX_CHANNEL * state["C"] + P.ETA_FAT_CHANNEL * state["F"],
            P.THETA_ACT_FLOOR,
            P.THETA_ACT_MAX,
        )

        if callable(get_b1):
            cap = _LENS_DETECTION_CAPS.get("Orientation", _DEFAULT_LENS_DETECTION_CAP)
            n_marginals = getattr(P, "ORIENTATION_RICH_MARGINAL_BINS", 60)
            M_prev = state["M_prev"]
            rich_candidates = []

            for u in S_t.entity_indices:
                b1_sig = get_b1(u)
                if b1_sig is not None and len(b1_sig.quantized) >= n_marginals:
                    presence = max(self._presence_ema.get(u, 1.0), EPSILON)
                    # [O2] The MARGINAL slots, by name.  An ABSENT
                    # slot (one the writer could not measure) is
                    # skipped: it is not a measurement, so it
                    # must not enter the gate.
                    _b1_cls = getattr(b1_sig, "class_", "")
                    _marg = slot_slice(b1_sig, _b1_cls,
                                      slot_names(_b1_cls)[:n_marginals])
                    valid_margs = [float(x) for x in _marg if x != ABSENT]
                    peak_energy = clamp(max(valid_margs), 0.0, 1.0) if valid_margs else 0.0
                    resp = presence * peak_energy

                    ident = serialize_tuple([serialize_int(88), serialize_value(u)])
                    prev_state = M_prev.get(ident, 0)
                    threshold = (
                        theta_eff if self._first_step
                        else theta_eff + P.DELTA_CHANNEL_HYST * (1 - 2 * prev_state)
                    )

                    if resp >= threshold:
                        z_val = clamp((resp - theta_eff) / (1.0 - theta_eff + EPSILON), 0.0, 1.0)
                        rich_candidates.append((z_val, ident, u, b1_sig))
                    elif self._homeostasis_enabled:
                        # [B4] no state writes on a no-update pass
                        M_prev[ident] = 0

            rich_candidates.sort(key=lambda x: (-x[0], x[1]))
            selected_rich = rich_candidates[:cap]
            for z_val, ident, u, b1_sig in selected_rich:
                if self._homeostasis_enabled:
                    M_prev[ident] = 1
                rich_emitted.append(
                    Detection(
                        k="Orientation",
                        source_layer=0,
                        scale=0,
                        sigma=b1_sig,
                        alpha=u,
                        z=z_val,
                        t=self.t,
                        rho=(("entity", u, 0, "+"),),
                    )
                )

        # Clean up stale identities whose anchors are absent from the current frame
        active_idents = {
            serialize_tuple([serialize_int(88), serialize_value(u)])
            for u in S_t.entity_indices
        }
        for _a in anchors:
            if isinstance(_a, tuple) and len(_a) == 4:
                _u, _it, _isf, _kind = _a
                active_idents.add(serialize_tuple([
                    serialize_int(8), serialize_value(_u),
                    serialize_int(int(_it)), serialize_int(int(_isf)),
                    serialize_bytes(str(_kind).encode()),
                ]))
        # [B4] gated like every other state write: on a no-update pass
        # this cleanup would delete the FINE pass's hysteresis memory.
        if self._homeostasis_enabled:
            state["M_prev"] = {k: v for k, v in state["M_prev"].items() if k in active_idents}

        # [B4] Unified homeostatic update across all emissions for this
        # channel -- gated on the RUN-level switch, like every other
        # emission path: a settle pass that asked for no update must not
        # move theta/C/F through this manual block either.
        if self._homeostasis_enabled:
            total_emitted = len(base_emitted) + len(rich_emitted)
            n_active = max(len(anchors), 1)
            r_rate = total_emitted / float(n_active)
            state["r_bar"] = (1.0 - P.KAPPA_R_CHANNEL) * state["r_bar"] + P.KAPPA_R_CHANNEL * r_rate
            state["theta"] = clamp(
                state["theta"] + P.KAPPA_CHANNEL_THETA * (state["r_bar"] - P.RHO_CHANNEL_TARGET),
                P.THETA_CHANNEL_MIN,
                P.THETA_CHANNEL_MAX,
            )
            had_emission = 1.0 if total_emitted > 0 else 0.0
            state["C"] = (1.0 - P.KAPPA_C_CHANNEL) * state["C"] + P.KAPPA_C_CHANNEL * had_emission
            state["F"] = P.BETA_F_CHANNEL * state["F"] + (1.0 - P.BETA_F_CHANNEL) * had_emission

        # [MISSION 6] THE WRITER FIX, under the same dark flag.
        #
        # A tiling lens binds its node to the REGION, so the step map the
        # binder reads is keyed by the region index and always returns the
        # CENTROID.  The sub-pixel anchor this lens measures was written
        # under the 4-tuple cell key and never read by anything.  Each
        # detection now carries the position its own lens measured, and
        # the binder prefers it.  Flag off: every `_place_pos` stays None
        # and the graph is bit-identical by construction.
        _out6 = base_emitted + rich_emitted
        if bool(getattr(P, "FE_SUBPIXEL_GABOR_ANCHOR", False)):
            for _d6 in _out6:
                if getattr(_d6, "_place_pos", None) is not None:
                    continue
                _a6 = getattr(_d6, "alpha", None)
                _pp6 = None
                if isinstance(_a6, tuple) and len(_a6) >= 3:
                    # [MISSION 7] A CELL IS A PLACE.  The region fallback
                    # gave every cell of one region the same position
                    # (measured: 45 nodes, 30 distinct).  The pooling map
                    # holds this cell's OWN sub-pixel position under its
                    # anchor key, so use it and fall back only if absent.
                    _pp6 = (anchor_positions.get(_a6)
                            if anchor_positions is not None else None)
                    if _pp6 is not None:
                        _pp6 = (float(_pp6[0]), float(_pp6[1]))
                    else:
                        _c6 = region_best_pos.get(int(_a6[0]))
                        _pp6 = _c6[1] if _c6 is not None else None
                else:
                    # The anchor index is a NUMPY integer on this path;
                    # `isinstance(x, int)` is False for it and the first
                    # version of this fix silently set nothing (measured:
                    # 0 detections carried a place).  Duck-type it.
                    try:
                        _u6 = int(_a6)
                    except (TypeError, ValueError):
                        _u6 = None
                    if _u6 is not None:
                        _c6 = region_best_pos.get(_u6)
                        _pp6 = _c6[1] if _c6 is not None else None
                if _pp6 is not None:
                    object.__setattr__(_d6, "_place_pos", _pp6)
        return _out6

    # -------------------------------------------------------------------------
    # OrientationPol lens -- polarized major-axis orientation (option (b)).
    #
    # Companion to Orientation: the same theta/elongation/anchor-class
    # slots plus the 3-class luminance-polarity slot. The ORIENTATION
    # class is NOT modified and its nodes are untouched; this lens exists
    # so polarity-selective cells have their own pattern nodes instead of
    # collapsing onto the polarity-invariant population (rho is not
    # hashed, so a rho-carried polarity label would be destroyed).
    #
    # Data gate: polarity comes from the observation's Gabor responses.
    # Region observations carry none, so every anchor is skipped, _emit is
    # never called, and the region path is byte-identical by construction.
    # -------------------------------------------------------------------------

    def _run_orientation_pol(self, S_t: Any, obs: Any) -> List[Detection]:
        """Polarized single-region orientation.

        Emits class "ORIENTATION_POL", relation "POLARIZED_MAJOR_AXIS",
        arity 4: (theta bin, elongation bin, coarse position class,
        polarity bin). Mirrors the single-region eligibility of
        `_run_orientation` exactly -- the gradient gate, the
        `get_orientation` capability and ORIENTATION_ELONG_SKIP. Anchors
        whose polarity cannot be derived are SKIPPED, never defaulted to
        balanced (1): a fabricated polarity is worse than a missing one.
        """
        if not hasattr(obs, "get_orientation"):
            return []
        get_roughness = getattr(obs, "get_roughness", None)
        n_theta = P.ORIENTATION_N_THETA
        n_elong = P.ORIENTATION_N_ELONG

        responses: List[float] = []
        anchors: List[Any] = []
        pol_bins: List[Tuple[int, int, int, int]] = []
        pol_cont: List[Tuple[float, float, Optional[float], float]] = []

        for u in S_t.entity_indices:
            # [Gradient gate] Same gate, same anchors as _run_orientation.
            # [M60 / AUDIT A2] None roughness means "not measured", not zero.
            _r = get_roughness(u) if get_roughness is not None else None
            if _r is not None and float(_r) < P.ORIENTATION_GRADIENT_MIN:
                continue
            pair = obs.get_orientation(u)
            if pair is None:
                continue
            angle = float(pair[0])
            elongation = float(pair[1])
            if not (math.isfinite(angle) and math.isfinite(elongation)):
                continue
            if elongation >= P.ORIENTATION_ELONG_SKIP:
                continue
            # compute_polarity_bin returns (class, signed): the class is
            # the LOOKUP KEY, the signed value is the MEASUREMENT. The
            # caller used to cast the tuple to int, which only ever worked
            # because this lens never ran on an observation that carried
            # Gabor responses -- i.e. it was dead in production.
            polarity = compute_polarity_bin(obs, u)
            if polarity is None:
                continue  # no fabrication
            polarity_class, polarity_signed = polarity
            theta_bin = (
                int(math.floor((angle % math.pi) * n_theta / math.pi))
                % n_theta
            )
            elong_norm = clamp(1.0 - elongation, 0.0, 1.0)
            e_bin = int(math.floor(elong_norm * n_elong))
            if e_bin >= n_elong:
                e_bin = n_elong - 1
            anchor_bin_raw = _anchor_class_bin(obs, u)
            anchor_bin = (
                int(anchor_bin_raw)
                if math.isfinite(anchor_bin_raw) and anchor_bin_raw != ABSENT
                else ABSENT
            )
            responses.append(max(1.0 - elongation, EPSILON))
            anchors.append(u)
            pol_bins.append((theta_bin, e_bin, anchor_bin,
                             int(polarity_class)))
            # [GRADED POPULATION] The CONTINUOUS measurements behind the
            # four slots: the axial orientation in radians, the elongation
            # level, the position class and the SIGNED polarity (the
            # 3-class categorical stays the lookup key).
            # [B6d] an ABSTAINED anchor class passes None here, not
            # float(ABSENT): -1e9 clamped into the slot span fabricated
            # an edge-peaked population; None abstains flat (the bins
            # path above still carries the ABSENT sentinel).
            pol_cont.append((float(angle % math.pi), float(elong_norm),
                             None if anchor_bin == ABSENT
                             else float(anchor_bin),
                             float(polarity_signed)))

        if not responses:
            return []

        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            tb, eb, ab, pb = pol_bins[idx]
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="ORIENTATION_POL",
                relation="POLARIZED_MAJOR_AXIS",
                quantized=(float(tb), float(eb), float(ab), float(pb)),
                # [GRADED POPULATION] Built from the CONTINUOUS
                # measurements (core.registries.POPULATION_SLOTS
                # ["ORIENTATION_POL"]): the axial orientation, the
                # elongation, the position class and the signed polarity.
                population=population_from_values(
                    "ORIENTATION_POL",
                    population_values_in_span("ORIENTATION_POL", pol_cont[idx]),
                ),
            )
            return sigma, (("entity", anchor, 0, "+"),)

        # Tiebreaker integer 9 is unused in this module (Orientation's
        # geometry and Gabor paths both use 8); M_prev is per-lens-name,
        # so the value only has to be stable within this lens.
        return self._emit(
            "OrientationPol", responses, anchors, _sig,
            lambda a: serialize_tuple([serialize_int(9), serialize_value(a)]),
            update_homeostasis=self._homeostasis_enabled,
        )


    def _run_onset(self, S_t: Any) -> List[Detection]:
        # [M60 / AUDIT A2] AN ONSET AT t == 0 IS NOT AN EVENT.
        #
        # On a static frame every entity is "new" at the first step, so the lens
        # emitted exactly one vacuous appearance node per image -- the 8 nodes
        # PART 2a counted, one per view -- and that node is uncalibrated, so it
        # earned no credit while still occupying a row. There is no earlier state
        # for anything to have appeared FROM, so abstain.
        if self.t <= 0:
            return []
        responses: List[float] = []
        anchors: List[Any] = []
        onset_bins: List[int] = []

        for u in sorted(S_t.entity_indices, key=serialize_value):
            onset_step = self._onset_step.get(u)
            if onset_step is None:
                continue
            age = self.t - onset_step
            if age < 0 or age > _ONSET_WINDOW:
                continue
            decay = math.exp(-age * 3.0 / max(_ONSET_WINDOW, 1))
            responses.append(decay)
            anchors.append(u)
            onset_bins.append(self._onset_signature_bin.get(u, 0))

        def _sig(anchor: Any, idx: int) -> Tuple[TypedSignature, Tuple]:
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="ONSET",
                relation="APPEARANCE_TRANSITION",
                quantized=(float(onset_bins[idx]),),
            )
            rho = (("entity", anchor, 0, "+"),)
            return sigma, rho

        def _tb(anchor: Any) -> bytes:
            return serialize_tuple([serialize_int(7), serialize_value(anchor)])

        return self._emit("Onset", responses, anchors, _sig, _tb, update_homeostasis=self._homeostasis_enabled)



# =============================================================================
# [B.30] POLARITY LENS (merged from polarity_lens.py)
# =============================================================================

class PolarityLens:
    """Emits one Polarity detection per anchor."""

    def __init__(self):
        self._emitted_total = 0

    def step(self, t, concept_graph, sig_provider, anchor_positions,
             anchor_velocities, current_detections, extraction_scale=0.0,
             envelope_mask=None, observation=None):
        if observation is None:
            return []
        if not anchor_positions:
            return []

        # The field the PeakLens already computed is cached ON the
        # observation, so the polarity reads it rather than asking for
        # another field (which would cost a full field pass per step).
        _field_simple = None
        _f = getattr(observation, "_contour_field_cache", None)
        if not isinstance(_f, dict):
            try:
                from fixed_features.peak_lens import field_for_observation
                _f = field_for_observation(observation, None)
            except Exception:
                _f = None
        if isinstance(_f, dict):
            _field_simple = _f.get("simple")

        emitted = []
        #: [D17] a type-consistent key: the old `(a if isinstance(a, int) else str(a))` mixed int
        #: and str in one sort key and raises TypeError when anchors carry mixed key types. Keep ints
        #: ordered by value (first group) and non-ints by string (second group), always comparable.
        for anchor in sorted(anchor_positions.keys(),
                             key=lambda a: (0, a, "") if isinstance(a, int) else (1, 0, str(a))):
            # Prefer the region Gabor summary; use the field for lean observations.
            try:
                g = observation.get_gabor_responses(anchor)
            except Exception:
                g = None
            if g is None:
                # [D] The per-region Gabor summary is only on the RICH observation; the
                # production observation is rich=False, so this lens used to emit NOTHING.
                # The FIELD already computes the V1 simple response: its EVEN channel at the
                # anchor is the local ON/OFF evidence this slot is about.
                #
                # [M57 / 3.9] AT THE ANCHOR'S SUB-PIXEL POSITION, AND WITH THE ON/OFF SPLIT.
                # The polarity is a property of the LOCAL QUADRATURE PHASE, so it is read
                # bilinearly at the sub-pixel anchor (the same convention every other sub-pixel
                # field reader uses -- `PLACEMENT_FRAME_SUBPIXEL`), and the ON and OFF evidence
                # are separated before they are combined: ON is the summed positive part of the
                # even channel over (theta, sf), OFF its summed negative part, and the signed
                # value is (ON - OFF) / (ON + OFF) -- the split the registry's `POLARITY` slot
                # names (0 = OFF-dominant, 1 = balanced, 2 = ON-dominant), computed from the
                # two halves rather than from one mean.
                g = self._field_quadrature_at(_field_simple, anchor_positions, anchor)
            if g is None:
                continue
            #: [D17] single call -- the old code called _anchor_polarity(g) twice (dead second call)
            polarity_class, signed_polarity = self._anchor_polarity(g)
            _pol_slots = (float(polarity_class),)
            # [GRADED POPULATION] The polarity's SIGNED continuous value (the
            # magnitude-weighted mean of the even Gabor channel over its rms)
            # is the measurement; the 3-class categorical stays the LOOKUP
            # KEY. The population carries the signed value, so two
            # polarities that fall in the same class but at different
            # strengths are no longer identical.
            pop = population_from_values("POLARITY", (signed_polarity,))
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="POLARITY",
                relation="LUMINANCE_POLARITY",
                quantized=_pol_slots,
                population=pop,
            )
            emitted.append(Detection(
                k="Polarity",
                source_layer=1,
                scale=0,
                sigma=sigma,
                alpha=anchor,
                z=1.0,
                t=t,
                rho=(("entity", anchor, 0, "+"),)))

        self._emitted_total += len(emitted)
        return emitted

    @staticmethod
    def _field_quadrature_at(simple, anchor_positions, anchor):
        """[M57 / 3.9] The field's even channel at the anchor's SUB-PIXEL position, ON/OFF split.

        `simple` is (n_theta, n_sf, n_phase, H, W) with phase 0 the EVEN (cosine) channel.
        The value returned per channel is the bilinear sample at the anchor's exact (x, y) --
        not the nearest pixel: an anchor whose position is 10.6 is read at 10.6, so a node that
        slides across a pixel boundary does not change its polarity.

        The ON and OFF halves are the positive and negative parts of that sample, summed over
        (theta, sf): `{"simple": even, "on": ..., "off": ...}`.  `_anchor_polarity` uses the
        split when it is present and falls back to the signed mean when it is not, so a caller
        that hands it a bare `simple` array (the older entry shape) still works.
        """
        if simple is None:
            return None
        pos = (anchor_positions or {}).get(anchor)
        if pos is None or len(pos) < 2:
            return None
        try:
            arr = simple if getattr(simple, "ndim", 0) == 5 else np.asarray(simple)
            if arr.ndim != 5 or arr.shape[2] < 1:
                return None
            h, w = arr.shape[-2], arr.shape[-1]
            fx, fy = float(pos[0]), float(pos[1])
            if not (np.isfinite(fx) and np.isfinite(fy)):
                return None
            x0 = int(math.floor(fx))
            y0 = int(math.floor(fy))
            if not (0 <= x0 < w and 0 <= y0 < h):
                return None
            x1 = min(w - 1, x0 + 1)
            y1 = min(h - 1, y0 + 1)
            ax = fx - x0
            ay = fy - y0
            # [A6/FF-13] slice the 4 neighbour pixels BEFORE the
            # float64 cast -- casting the whole (n_theta, n_sf, H, W)
            # even plane per anchor allocated tens of MB for 4 pixels
            # of actual use.  float32->float64 conversion is exact,
            # so the bilinear result is bit-identical.
            _ev = arr[:, :, 0]
            v = (np.asarray(_ev[:, :, y0, x0], dtype=np.float64) * (1.0 - ax) * (1.0 - ay)
                 + np.asarray(_ev[:, :, y0, x1], dtype=np.float64) * ax * (1.0 - ay)
                 + np.asarray(_ev[:, :, y1, x0], dtype=np.float64) * (1.0 - ax) * ay
                 + np.asarray(_ev[:, :, y1, x1], dtype=np.float64) * ax * ay)
            on = float(np.maximum(v, 0.0).sum())
            off = float(np.maximum(-v, 0.0).sum())
            return {"simple": v.reshape(1, v.size, 1), "on": on, "off": off,
                    "polarity_split": ((on - off) / (on + off)) if (on + off) > 1e-12 else 0.0}
        except Exception:
            return None

    @staticmethod
    def _anchor_polarity(g):
        """[TIER-1 Fix A] The polarity of an anchor: the 3-class LOOKUP KEY
        plus the SIGNED continuous value behind it.

        Returns (class, signed): class 0 = OFF-dominant, 1 = balanced,
        2 = ON-dominant; signed is the magnitude-weighted mean of the even
        Gabor channel over its rms, in [-1, 1]. The class is the index; the
        signed value is the MEASUREMENT, and it is what the population code
        carries -- two polarities in the same class but of different
        strength are no longer identical.
        """
        simple = g.get("simple")
        if simple is None or simple.size == 0:
            return 1, 0.0
        # [V9.3 CORRECTION] The array is (n_theta, n_sf, n_phase) with
        # n_phase == 2 (phases 0 and pi/2), NOT (n_theta, n_sf, 2) as
        # the original fix text claimed. Both happen to index the same
        # way -- `simple[:, :, 0]` is the even (cosine) channel -- but
        # the shape claim was wrong and would mislead anyone writing a
        # guard. See B.6 (`r["gabor_simple"] = simple[:, :, :, cy, cx]`
        # over a 5-D `simple`) and B.3 (`phases = (0.0, pi/2)`).
        even = np.asarray(simple[:, :, 0], dtype=np.float32).ravel()
        weights = np.abs(even)
        total_w = float(weights.sum())
        if total_w < 1e-9:
            return 1, 0.0
        mean_signed = float((even * weights).sum() / total_w)
        rms = float(np.sqrt((even ** 2).mean())) + 1e-9
        normalized = mean_signed / rms
        # [M57 / 3.9] WHEN THE CALLER HANDS BOTH HALVES, THE SIGNED VALUE IS THE SPLIT.
        # `_field_quadrature_at` separates the ON and OFF evidence before combining it:
        #   (ON - OFF) / (ON + OFF),
        # which is the quantity the `POLARITY` slot declares (0 OFF-dominant, 1 balanced,
        # 2 ON-dominant).  The mean-over-rms above stays as the fallback for a caller that
        # hands a bare `simple` array, and the two agree in sign by construction (the split is
        # the same sum with its two halves kept apart).
        _split = g.get("polarity_split") if isinstance(g, dict) else None
        if _split is not None:
            # [Audit-2] a bool or non-finite split is NO measurement,
            # never a verdict: min/max clamping would silently turn
            # NaN into -1.0 (strong OFF-dominant) and +inf into +1.0.
            if isinstance(_split, bool):
                return 1, 0.0
            try:
                _split_f = float(_split)
            except (TypeError, ValueError):
                return 1, 0.0
            if not math.isfinite(_split_f):
                return 1, 0.0
            normalized = _split_f
        # [Audit-2] the fallback ratio can also be non-finite (a NaN/inf
        # sample in `simple`): abstain-balanced, never a clamped verdict.
        if not math.isfinite(normalized):
            return 1, 0.0
        # [Audit] the POLARITY axis is declared [-1, 1]: the
        # |even|-weighted mean over the unweighted rms can exceed it
        # on spiky arrays (one dominant sample), and a hand-built
        # polarity_split need not be in range either -- clamp both
        # branches onto the declared span before classifying.
        normalized = min(1.0, max(-1.0, float(normalized)))
        if normalized > P.POLARITY_ON_THRESHOLD:
            return 2, float(normalized)
        if normalized < -P.POLARITY_ON_THRESHOLD:
            return 0, float(normalized)
        return 1, float(normalized)



def compute_polarity_bin(observation, u):
    """[Option (b) directive] Polarity class for one anchor, or None.

    The classification itself is `PolarityLens._anchor_polarity` -- this
    wrapper exists so a second lens reuses it verbatim (one implementation,
    two entry shapes: per-anchor accessor here; the lens's own
    per-detection path there). Returns None when the anchor carries no
    Gabor response, which is the "not derivable -> skip" case: callers
    must NOT default to balanced (1).
    """
    getter = getattr(observation, "get_gabor_responses", None)
    if getter is None:
        return None
    g = getter(u)
    if g is None:
        return None
    return PolarityLens._anchor_polarity(g)

