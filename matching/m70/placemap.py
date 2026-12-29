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
cached PlaceMap, READOUT_SCALES-dependent artifact and the LLR profile are
intentionally stale until re-built/re-fit on fit32 (see M70_V2_DESIGN.md).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import contracts as CT
from matching.m70.contracts import (COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES,  # noqa: F401
                                    Place, PlaceMap, PlaceReadouts)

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
#: candidates stay inside the perception-derived core (p90 radius x this).
OBJECT_CORE_FRAC: float = 1.15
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
BOUNDARY_DIM: int = READOUT_DIMS["BOUNDARY"]                          # 39
COLOUR_DIM: int = READOUT_DIMS["COLOUR"]                              # 57
SURFACE_DIM: int = READOUT_DIMS["SURFACE"]                            # 33
STRUCTURE_DIM: int = READOUT_DIMS["STRUCTURE"]                        # 7

#: [AUDIT 3] scale-proportional smoothing + polarity framing.
#: gaussian sigma for the grey used by gradients/Hessians, as a fraction of
#: the patch support (1/8 -> true contour curvature, not 1-px noise).
SMOOTH_SIGMA_FRAC: float = 1.0 / 8.0
#: directed-frame upgrade: below this object-centered radius the radial axis
#: is a short lever (unstable across views); use gradient polarity when the
#: local structure-tensor coherence clears this floor, else fall back.
RADIAL_R_NORM_MAX: float = 0.12
POLARITY_COHERENCE_MIN: float = 0.30
#: [v2.1] smooth frame-angle blend between polarity and radial over this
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
#: "sample" filler -- they used to fall through the map.
_FAMILY_BY_CLASS: Dict[str, str] = {
    "CORNER": "corner", "CORNERPOINT": "corner",
    "JUNCTION": "junction", "T": "junction", "Y": "junction",
    "L": "junction", "ARROW": "junction",
    "BLOB": "blob", "COLOR": "blob", "REGION_SHAPE": "blob",
    "REGIONSHAPE": "blob",
    "CONTOUR_PEAK": "peak", "PEAK_CHAIN": "peak",
    "ENDSTOPPED": "peak", "POLARITY": "peak",
}
_FAMILY_PRIORITY: Dict[str, float] = {
    "corner": 5.0, "junction": 5.0, "peak": 4.0, "blob": 3.0, "sample": 1.0,
}


def _family(class_name: str) -> str:
    return _FAMILY_BY_CLASS.get(str(class_name).upper(), "sample")


_JUNCTION_RAW = frozenset({"T", "TJUNCTION", "T-JUNCTION", "Y", "L",
                           "ARROW", "YJUNCTION", "LJUNCTION"})


def _sig_family(sig) -> str:
    """Family from a graph signature ``(Detection.k, TypedSignature)``.

    [Build A3] Junction/vertex detections carry their subtype in ``k`` (T,
    Y, L, Arrow) while ``class_`` may stay generic JUNCTION; read both so
    T-junctions and 3D vertices reliably reach Place candidates.
    """
    raw = ""
    cls = ""
    if sig is not None:
        try:
            raw = str(sig[0]).upper() if sig[0] is not None else ""
            cls = str(getattr(sig[1], "class_", "")).upper() if len(sig) > 1 else ""
        except (TypeError, IndexError):
            pass
    if cls:
        fam = _family(cls)
        if fam != "sample":
            return fam
    if raw in _JUNCTION_RAW:
        return "junction"
    return _family(raw)


# ------------------------------------------------------------------ figure
#: [Build A2] Soft figure-ground weight from the UNIFORM-BORDER-GATED
#: backdrop colour.  No mask is ever read.  If the frame border is cluttered
#: or non-uniform, the gate ABSTAINS: every Place gets weight 1.0.
FIGURE_BORDER_FRAC: float = 0.06
#: Allow modest studio backdrop variation before the figure cue abstains.
FIGURE_BORDER_DELTA_E: float = 16.0
FIGURE_BORDER_INLIER_FRAC: float = 0.90
FIGURE_RAMP_LO: float = 4.0
FIGURE_RAMP_MIN_HI: float = 12.0


def _uniform_border_stats(L: np.ndarray, A: np.ndarray, B: np.ndarray
                          ) -> Tuple[bool, float, float, float]:
    """Shared CIELAB uniform-border gate (one rule for figure and colour).

    Returns ``(uniform_border, median_L, median_A, median_B)``.  The same
    border strip, CIELAB median and delta-E <= FIGURE_BORDER_DELTA_E rule
    must be used by figure_weight_map and border_illuminant.
    """
    h, w = int(L.shape[0]), int(L.shape[1])
    if h < 4 or w < 4:
        return False, 0.0, 0.0, 0.0
    bw = max(1, int(round(min(h, w) * FIGURE_BORDER_FRAC)))
    border = np.zeros((h, w), dtype=bool)
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    bL, bA, bB = L[border], A[border], B[border]
    mL, mA, mB = float(np.median(bL)), float(np.median(bA)), float(np.median(bB))
    bd = np.sqrt((bL - mL) ** 2 + (bA - mA) ** 2 + (bB - mB) ** 2)
    inlier = float(np.mean(bd <= FIGURE_BORDER_DELTA_E))
    return bool(inlier >= FIGURE_BORDER_INLIER_FRAC), mL, mA, mB


def figure_weight_map(img: np.ndarray
                      ) -> Tuple[np.ndarray, bool]:
    """Return ``(weight_map, uniform_border)`` for one RGB view.

    The backdrop colour is the per-channel Lab median of the frame border.
    The border must be UNIFORM (>= 90% of its pixels within 10 delta-E of that
    median) before any background colour is trusted.  On a uniform border the
    map is a soft ramp in [0, 1] on Lab distance from the backdrop: 0 = the
    backdrop itself, 1 = clearly different (figure/interior).  On a cluttered
    or non-uniform border the map is all ones (abstain, weight == 1.0).
    """
    rgb = np.asarray(img)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h < 4 or w < 4:
        return np.ones((h, w), dtype=np.float64), False
    L, A, B = _rgb_to_lab(rgb)
    uniform, mL, mA, mB = _uniform_border_stats(L, A, B)
    if not uniform:
        return np.ones((h, w), dtype=np.float64), False
    d = np.sqrt((L - mL) ** 2 + (A - mA) ** 2 + (B - mB) ** 2)
    p995 = float(np.percentile(d, 99.5)) if d.size else 0.0
    hi = max(FIGURE_RAMP_MIN_HI, 0.6 * p995)
    ramp = np.clip((d - FIGURE_RAMP_LO) / max(hi - FIGURE_RAMP_LO, 1e-6),
                   0.0, 1.0)
    return ramp, True


#: [Build C1] pixel-level figure frame: minimum weight for a pixel to count
#: as figure mass, and minimum number of non-backdrop pixels required before
#: the pixel frame is trusted over the anchor-cloud fallback.
FIGURE_PIXEL_EPS: float = 1e-12
FIGURE_PIXEL_MIN_COUNT: int = 3
#: [Build C1] deterministic rotated-lattice site count slack for the scale-4
#: Place selector (a finite lattice inside a disk needs a few percent more
#: sites than the continuous area ratio to fill ``want`` Places).
GRID_SITE_FACTOR: float = 1.08
GRID_SCALE_INDEX: int = 4
GRID_MAX_NODES: int = 300


def _pixel_figure_frame(img: np.ndarray, fig_map: np.ndarray,
                        uniform_border: bool,
                        region: Optional[Sequence[float]] = None
                        ) -> Optional[Tuple[np.ndarray, float, float, float]]:
    """[Build C1] Rotation- and brightness-stable frame from figure pixels.

    On a uniform-border view the soft figure map is defined over PIXELS, not
    over the (view-dependent) graph anchor cloud: a 90 deg turn or a 0.7x
    dim maps the pixel population exactly, so the weighted centroid, weighted
    p90 radius and weighted moment principal axis are invariant.  Returns
    ``(centroid, extent, core_radius, seed_orientation)`` or ``None`` when the
    border abstains, the figure mass is empty, or too few pixels carry mass
    (callers then fall back to the anchor-cloud frame).
    """
    if not uniform_border:
        return None
    fw = np.asarray(fig_map, dtype=np.float64)
    if fw.ndim != 2 or fw.size == 0:
        return None
    ys, xs = np.nonzero(fw > FIGURE_PIXEL_EPS)
    if len(xs) == 0:
        return None
    if region is not None:
        cx, cy, ext = float(region[0]), float(region[1]), float(region[2])
        keep = np.hypot(xs - cx, ys - cy) <= 0.5 * ext
        xs, ys = xs[keep], ys[keep]
        if len(xs) == 0:
            return None
    if len(xs) < FIGURE_PIXEL_MIN_COUNT:
        return None
    ww = fw[ys, xs]
    tot = float(ww.sum())
    if not math.isfinite(tot) or tot <= 1e-12:
        return None
    centroid = np.array([
        float((xs.astype(np.float64) * ww).sum() / tot),
        float((ys.astype(np.float64) * ww).sum() / tot),
    ], dtype=np.float64)
    r = np.hypot(xs - centroid[0], ys - centroid[1])
    order = np.argsort(r, kind="mergesort")
    cum = np.cumsum(ww[order]) / tot
    p90_i = int(np.searchsorted(cum, 0.90))
    p90 = float(r[order[min(p90_i, len(order) - 1)]])
    if not math.isfinite(p90) or p90 <= 0.0:
        return None
    dx = xs.astype(np.float64) - centroid[0]
    dy = ys.astype(np.float64) - centroid[1]
    mu20 = float((ww * dx * dx).sum() / tot)
    mu02 = float((ww * dy * dy).sum() / tot)
    mu11 = float((ww * dx * dy).sum() / tot)
    seed = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02) % math.pi
    extent = max(2.0 * p90, 8.0)
    core_r = p90 * OBJECT_CORE_FRAC
    return centroid, float(extent), float(core_r), float(seed)


def _moment_seed(points: np.ndarray, centroid: np.ndarray) -> float:
    """Moment principal axis (mod pi) of ``points`` around ``centroid``."""
    diffs = np.asarray(points, dtype=np.float64).reshape(-1, 2) - centroid
    mu20 = float(np.mean(diffs[:, 0] ** 2)) if len(diffs) else 0.0
    mu02 = float(np.mean(diffs[:, 1] ** 2)) if len(diffs) else 0.0
    mu11 = float(np.mean(diffs[:, 0] * diffs[:, 1])) if len(diffs) else 0.0
    return 0.5 * math.atan2(2.0 * mu11, mu20 - mu02) % math.pi


def _weighted_object_frame(points: np.ndarray, weights: np.ndarray
                           ) -> Tuple[np.ndarray, float, float]:
    """Weighted analogue of object_frame used for the soft figure frame."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    wts = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(pts) == 0:
        raise ValueError("object_frame needs at least one active anchor")
    wts = np.clip(wts, 0.0, 1.0)
    tot = float(wts.sum())
    if tot <= 1e-9:
        return object_frame(pts)
    c = np.sum(pts * wts[:, None], axis=0) / tot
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
                         enable_l8_cluttered_figure_weight: bool = False) -> float:
    """Soft mean figure map in the Place support disk.

    When the frame backdrop is uniform, the map's disk mean is combined with
    signed border ownership (when a nearby BORDER_OWNERSHIP measurement
    exists) as an interior cue.  A non-uniform border abstains -> 1.0.

    [L8 opt-in] with ``enable_l8_cluttered_figure_weight`` and a
    non-uniform border, the enclosure interior field replaces the
    abstention: ``enc_disk`` is the interior-map disk mean; a
    strong border-ownership signal (|own| > 0.125) blends it
    70/30 with the ownership term.  Missing/mismatched interior
    maps abstain to 1.0 exactly like legacy.  This touches ONLY
    the returned figure_weight -- never BOUNDARY/SURFACE/STRUCTURE
    descriptors or edge weights.
    """
    if not uniform_border:
        if not enable_l8_cluttered_figure_weight:
            return 1.0
        try:
            _imap = (None if interior_map is None
                     else np.asarray(interior_map, float))
        except (TypeError, ValueError):
            _imap = None
        if _imap is None or _imap.shape != np.asarray(fig_map).shape[:2]:
            return 1.0
        h, w = _imap.shape[:2]
        r = max(1, int(math.ceil(float(support_r))))
        ix = int(round(np.clip(float(x), 0.0, w - 1.0)))
        iy = int(round(np.clip(float(y), 0.0, h - 1.0)))
        x0, x1 = max(0, ix - r), min(w, ix + r + 1)
        y0, y1 = max(0, iy - r), min(h, iy + r + 1)
        if x1 <= x0 or y1 <= y0:
            enc_disk = 1.0
        else:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            disk = np.hypot(xx - float(x), yy - float(y)) \
                <= max(float(support_r), 1.0)
            vals = _imap[y0:y1, x0:x1][disk]
            enc_disk = float(vals.mean()) if vals.size else 1.0
        # [Audit] a non-finite interior mean (NaN-poisoned map)
        # abstains to the legacy 1.0 instead of propagating NaN
        # into figure_weight; a non-finite ownership reads as 0.
        if not math.isfinite(enc_disk):
            return 1.0
        try:
            own = float(np.clip(border_own, -1.0, 1.0))
        except (TypeError, ValueError):
            own = 0.0
        if not math.isfinite(own):
            own = 0.0
        if abs(own) > 0.125:
            return float(np.clip(
                0.7 * enc_disk + 0.3 * (0.5 + 0.5 * own), 0.0, 1.0))
        return float(np.clip(enc_disk, 0.0, 1.0))
    h, w = fig_map.shape[:2]
    r = max(1, int(math.ceil(float(support_r))))
    ix = int(round(np.clip(float(x), 0.0, w - 1.0)))
    iy = int(round(np.clip(float(y), 0.0, h - 1.0)))
    x0, x1 = max(0, ix - r), min(w, ix + r + 1)
    y0, y1 = max(0, iy - r), min(h, iy + r + 1)
    if x1 <= x0 or y1 <= y0:
        base = 1.0
    else:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = np.hypot(xx - float(x), yy - float(y)) <= max(float(support_r), 1.0)
        vals = fig_map[y0:y1, x0:x1][disk]
        base = float(vals.mean()) if vals.size else 1.0
    own = float(np.clip(border_own, -1.0, 1.0))
    if abs(own) > 1e-9:
        own_w = 0.5 + 0.5 * own
        base = 0.75 * base + 0.25 * own_w
    return float(np.clip(base, 0.0, 1.0))


# --------------------------------------------------------------------- frames

def _in_region(pts: np.ndarray, region: Optional[Sequence[float]]) -> np.ndarray:
    """Boolean mask of points inside ``region=(cx, cy, extent)``.

    The fovea region is the disk of radius ``extent / 2`` around (cx, cy);
    ``None`` keeps every point.  Works for an (N, 2) array or an empty one.
    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if region is None:
        return np.ones(len(arr), dtype=bool)
    if len(region) != 3:
        raise ValueError("region must be (cx, cy, extent), got %r" % (region,))
    cx, cy, ext = float(region[0]), float(region[1]), float(region[2])
    if not (math.isfinite(cx) and math.isfinite(cy)
            and math.isfinite(ext) and ext > 0.0):
        raise ValueError("region must be finite with extent > 0")
    if not len(arr):
        return np.zeros(0, dtype=bool)
    return np.hypot(arr[:, 0] - cx, arr[:, 1] - cy) <= 0.5 * ext


def object_frame(points: np.ndarray,
                 region: Optional[Sequence[float]] = None
                 ) -> Tuple[np.ndarray, float, float]:
    """(centroid, extent, core_radius) from the ACTIVE anchor cloud.

    Robust and perception-derived: median centre, extent = 2 x p90 radius
    (floor 8 px so a degenerate cloud still has a scale), candidate core =
    p90 radius x OBJECT_CORE_FRAC.  ``region`` (fovea) filters the cloud to
    the ROI BEFORE any statistic -- anchors outside never move the frame.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if region is not None:
        pts = pts[_in_region(pts, region)]
    if len(pts) == 0:
        raise ValueError("object_frame needs at least one active anchor")
    c = np.median(pts, axis=0)
    r = np.linalg.norm(pts - c, axis=1)
    p90 = float(np.percentile(r, 90))
    extent = max(2.0 * p90, 8.0)
    return c, extent, p90 * OBJECT_CORE_FRAC


def isophote_curvature(gx: float, gy: float, gxx: float, gxy: float,
                       gyy: float, coherence: float, extent: float,
                       *, coherence_min: float = CURVATURE_COHERENCE_MIN,
                       grad_min: float = CURVATURE_GRAD_MIN
                       ) -> float:
    """[v2.1] Signed isophote curvature, scale-normalized and bounded.

    kappa = -(gy^2*gxx - 2*gx*gy*gxy + gx^2*gyy) / (gx^2 + gy^2)^(3/2)
    scaled by ``extent`` and clipped to [-5, 5].  Returns 0.0 when the
    gradient magnitude or local coherence is below the floor (no claim on
    flat patches).  Concave and convex bends get opposite signs; a C-curve
    has the same sign at both ends, an S-curve opposite signs.
    """
    g2 = float(gx) * float(gx) + float(gy) * float(gy)
    if coherence < coherence_min or g2 <= max(float(grad_min), 0.0) ** 2:
        return 0.0
    num = -((float(gy) ** 2) * float(gxx)
            - 2.0 * float(gx) * float(gy) * float(gxy)
            + (float(gx) ** 2) * float(gyy))
    kappa = num / (g2 ** 1.5 + 1e-12)
    return float(np.clip(kappa * float(extent), -5.0, 5.0))


#: [Build F2] log-luminance and SNR constants shared by v2 descriptors.
V2_LOG_EPS = 1e-4
V2_SHADOW_MIN = 0.004          # linear luminance floor (ultra-dark abstains)
V2_CLIP_MAX = 0.985            # linear value near 1.0 = clipped highlight
V2_SHADOW_CONF = 0.01          # SNR confidence half-saturation luminance
V2_SNR_ABSTAIN = 0.20          # confidence below this abstains chroma
V2_VALID_FRAC_MIN = 0.50       # usable-pixel fraction below this abstains


def _snr_valid_mask(grey, rgb=None):
    """Pixel validity from shadow/clip SNR: valid dark texture ok, pure
    black / clipped highlights / noisy ultra-dark pixels abstain."""
    g = np.asarray(grey, dtype=np.float64)
    if rgb is not None:
        from perception.filters import srgb_to_linear
        arr = np.asarray(rgb, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] >= 3:
            a = arr[..., :3]
            if a.size and float(np.max(a)) > 1.5:
                a = a / 255.0
            lin = srgb_to_linear(np.clip(a, 0.0, 1.0))
            max_ch = lin.max(axis=-1)
            valid = (g > V2_SHADOW_MIN) & (max_ch < V2_CLIP_MAX)
            return valid, lin
    valid = (g > V2_SHADOW_MIN) & (g < V2_CLIP_MAX)
    lin = np.stack([g, g, g], axis=-1)
    return valid, lin


def _luminance_snr_conf(grey, valid):
    g = np.maximum(np.asarray(grey, dtype=np.float64), 0.0)
    return np.where(valid, g / (g + V2_SHADOW_CONF), 0.0)


def smoothed_grey_grad(img, support_r):
    """[Build F2] log-luminance Gaussian-smoothed at sigma = support_r/8.

    Computes log(linear_grey + eps) so multiplicative dimming/exposure
    changes become additive constants and gradients are exposure invariant.
    A shadow/clip SNR mask zeros gradients in ultra-dark or clipped pixels
    (no explosion of dark noise, no fake edges from clipped highlights).
    Returns ``(grey, log_sm, gx, gy, grad_mag)``.
    """
    from scipy.ndimage import gaussian_filter
    from perception.filters import linear_grey
    grey = np.asarray(linear_grey(np.asarray(img)), dtype=np.float64)
    sigma = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
    log_g = np.log(np.maximum(grey, 0.0) + V2_LOG_EPS)
    sm = gaussian_filter(log_g, sigma=sigma)
    valid, _lin = _snr_valid_mask(grey, img)
    gy, gx = np.gradient(sm)
    gx = np.where(valid, gx, 0.0)
    gy = np.where(valid, gy, 0.0)
    return grey, sm, gx, gy, np.hypot(gx, gy)


def _polarity_and_coherence(gx, gy, x, y, half_win):
    """[AUDIT 3] directed mean-gradient polarity + structure-tensor coherence
    in a box around (x, y).  Returns (angle in [0, 2pi) or None, coherence).
    The MEAN gradient is a signed vector -- never a mod-pi axis."""
    h, w = gx.shape
    ix0 = max(0, int(math.floor(x - half_win)))
    ix1 = min(w, int(math.ceil(x + half_win)) + 1)
    iy0 = max(0, int(math.floor(y - half_win)))
    iy1 = min(h, int(math.ceil(y + half_win)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None, 0.0
    wx = gx[iy0:iy1, ix0:ix1].ravel()
    wy = gy[iy0:iy1, ix0:ix1].ravel()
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
    """
    dx, dy = float(ax) - float(cx), float(ay) - float(cy)
    if dx == 0.0 and dy == 0.0:
        return (float(polarity) % TWO_PI) if polarity is not None else 0.0
    radial = math.atan2(dy, dx) % TWO_PI
    if (polarity is not None and coherence is not None
            and coherence >= POLARITY_COHERENCE_MIN):
        r = float(r_norm)
        if r <= RADIAL_BLEND_LO:
            return float(polarity) % TWO_PI
        if r < RADIAL_BLEND_HI:
            #: [v2.1] smooth circular blend (atan2 of weighted cos/sin):
            #: weight_polarity goes 1 -> 0 across [0.06, 0.24].
            u = (r - RADIAL_BLEND_LO) / (RADIAL_BLEND_HI - RADIAL_BLEND_LO)
            u = u * u * (3.0 - 2.0 * u)             # smoothstep
            w = 1.0 - u
            pol = float(polarity) % TWO_PI
            vx = w * math.cos(pol) + (1.0 - w) * math.cos(radial)
            vy = w * math.sin(pol) + (1.0 - w) * math.sin(radial)
            if math.hypot(vx, vy) > 1e-12:
                return math.atan2(vy, vx) % TWO_PI
    return radial


# ------------------------------------------------------------------ sampling

def _box_mean(arr: np.ndarray, ix: int, iy: int) -> float:
    """Mean of the 3x3 box centred on (ix, iy), edge-clamped -- the light
    local smoothing [audit 1D] for anchor-point Lab reads."""
    h, w = arr.shape[:2]
    x0, x1 = max(int(ix) - 1, 0), min(int(ix) + 2, w)
    y0, y1 = max(int(iy) - 1, 0), min(int(iy) + 2, h)
    return float(arr[y0:y1, x0:x1].mean())


def _sample(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear sample of a 2-D array at (xs, ys), edge-clamped."""
    h, w = arr.shape[:2]
    x = np.clip(np.asarray(xs, dtype=np.float64), 0.0, w - 1.0)
    y = np.clip(np.asarray(ys, dtype=np.float64), 0.0, h - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    v = (arr[y0, x0] * (1 - fx) * (1 - fy) + arr[y0, x1] * fx * (1 - fy)
         + arr[y1, x0] * (1 - fx) * fy + arr[y1, x1] * fx * fy)
    return np.asarray(v, dtype=np.float64)


def _rgb01(rgb: np.ndarray) -> np.ndarray:
    """[Build F3 / #3] ONE input-scale normalisation to float sRGB [0, 1].

    Integer dtypes (uint8 frames from PIL/frontend) are divided by 255;
    float arrays with ``max > 1.5`` are on a 0..255 scale and divided the
    same way; float arrays already in [0, 1] pass through untouched.
    ``_rgb_to_lab`` used to divide by 255 unconditionally, so a float
    [0, 1] caller (and ``figure_weight_map`` on one) was double-scaled
    into near-black.  Every Lab entry point now goes through here.
    """
    arr = np.asarray(rgb)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64) / 255.0
    arr = arr.astype(np.float64)
    if arr.size and float(np.max(arr)) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _border_illuminant_gains(lin: np.ndarray) -> np.ndarray:
    """Estimate illuminant gains from the image border only (no object bias).

    [Build F3 / #3] A (near-)black uniform border ABSTAINS (unit gains):
    its channel means are ~0, so ``target / means`` would be ~0/0 -- the
    old code floored the denominator at 1e-4 with target = 0.0, yielding
    gains [0, 0, 0] and turning the entire image black.  Abstention when
    the target (or any single border channel mean) is at/below
    ``V2_SHADOW_MIN`` returns raw Lab instead.
    """
    h, w = lin.shape[:2]
    b = max(1, int(round(0.06 * min(h, w))))
    border = np.concatenate([
        lin[:b, :, :].reshape(-1, 3), lin[-b:, :, :].reshape(-1, 3),
        lin[:, :b, :].reshape(-1, 3), lin[:, -b:, :].reshape(-1, 3)], axis=0)
    means = border.mean(axis=0)
    target = float(np.mean(means))
    if target <= V2_SHADOW_MIN or float(np.min(means)) <= V2_SHADOW_MIN:
        return np.ones(3, dtype=np.float64)
    return target / np.maximum(means, 1e-4)


def surface_activity_map(grey_sm: np.ndarray, support_r: float,
                         gaussian=None) -> np.ndarray:
    """[Build F3 / #1] v1 luminance-only activity: PURE log-difference.

    ``grey_sm`` is log-luminance (``<= ~0`` everywhere, ~-9.21 in shadow),
    so the old Weber form ``|grey_sm - bg| / max(bg, max(0.05, 0.05*max))``
    divided by the 0.05 floor almost everywhere and multiplied every
    log-contrast by ~20x.  The fixed map subtracts a Gaussian background
    in log space with NO division: multiplicative exposure changes are
    additive constants and cancel, and the result is a genuine
    log-contrast in [0, ~2] rather than a floor-amplified ratio.
    """
    if gaussian is None:
        from scipy.ndimage import gaussian_filter as gaussian
    sm = np.asarray(grey_sm, dtype=np.float64)
    bg = gaussian(sm, sigma=max(1.0, float(support_r)))
    return np.abs(sm - bg)


def _rgb_to_lab(rgb: np.ndarray, *, grey_world: bool = False,
                border_illuminant: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sRGB (uint8 / float 0-255 / float 0-1) -> CIELAB (D65), vectorized.

    [Build F3 / #3] Input scale is normalised by the single ``_rgb01``
    helper (integer or float-max>1.5 -> /255; float [0, 1] untouched), so
    a uint8 frame and its float [0, 1] twin produce identical Lab.
    After illuminant gains, linear values above 1.0 (possible where a
    gain > 1 amplifies a bright sample) are kept as-is on the
    ``border_illuminant`` path [Build H]: clipping them saturates a
    gain-dependent (hence view-dependent) pixel set and distorts a*, b*
    asymmetrically between views of one object.  This is deliberately
    NOT a global ``lin /= lin.max()`` rescale either, which would
    multiply every (including unsaturated) pixel by 1/max and shift
    a*, b* exposure-dependently.  [Build F3b doc check] The
    ``grey_world`` branch below keeps its per-pixel ``np.clip(lin, 0, 1)``
    saturation handling -- no peak rescale anywhere.
    [Build L / #14 audit] the asymmetry is intentional and pinned by
    tests/test_m70_frontend_isolation.py: keep both behaviours as-is.
    """
    a = _rgb01(rgb)
    from perception.filters import M_srgb_to_xyz, srgb_to_linear

    lin = srgb_to_linear(a)
    if grey_world:
        # Illuminant gains act on linear light, not gamma-coded samples.
        means = lin.mean(axis=(0, 1))
        lin = lin * (float(means.mean()) / np.maximum(means, 1e-4))
        lin = np.clip(lin, 0.0, 1.0)
    elif border_illuminant:
        # No global peak rescale: forcing highlights below 1.0 would
        # multiply every channel by k and shift a*, b* by ~k^(1/3).
        # [Build H] NO per-pixel saturation clip after gains: gains are
        # view-dependent (e.g. R x2.8 on a dark blue backdrop), so clipping
        # at 1.0 saturates DIFFERENT pixel sets in different views of the
        # same object -- a view-dependent a*/b* distortion measured on
        # ETH-80 warm pairs.  Linear light > 1 is legitimate radiance
        # (scene-referred); the cube-root Lab branch handles t > 1.
        # Sensor saturation belongs to the image itself, upstream.
        lin = lin * _border_illuminant_gains(lin)
    xyz = lin @ M_srgb_to_xyz.T
    wp = np.array([0.95047, 1.0, 1.08883])
    t = xyz / wp
    delta = 6.0 / 29.0
    f = np.where(t > delta ** 3, np.cbrt(np.clip(t, 1e-12, None)),
                 t / (3 * delta ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    A = 500.0 * (f[..., 0] - f[..., 1])
    B = 200.0 * (f[..., 1] - f[..., 2])
    return L, A, B


def colour_fields(rgb: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared colour planes for node readouts and continuity along a chord."""
    if mode == "border_illuminant":
        #: [Build F2] direct mode uses the SAME CIELAB uniform-border gate
        #: as figure_weight_map: a non-uniform border abstains to "none".
        #: [Build F3 / #3] scale normalisation lives in `_rgb_to_lab`
        #: (`_rgb01`); the old manual *255 here double-handled float
        #: [0, 1] inputs against `_rgb_to_lab`'s own /255.
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[-1] < 3:
            return _rgb_to_lab(rgb, grey_world=False)
        L0, A0, B0 = _rgb_to_lab(arr, grey_world=False)
        uniform, _mL, _mA, _mB = _uniform_border_stats(L0, A0, B0)
        if not uniform:
            return L0, A0, B0
        return _rgb_to_lab(arr, grey_world=False, border_illuminant=True)
    if mode in ("none", "grey_world"):
        return _rgb_to_lab(rgb, grey_world=(mode == "grey_world"))
    if mode == "retinex":
        from perception.filters import compute_opponent_retinex

        ret = compute_opponent_retinex(rgb)
        return ((np.asarray(ret["lum_comp"], dtype=np.float64) + 1.0) * 50.0,
                np.asarray(ret["rg_comp"], dtype=np.float64) * 100.0,
                np.asarray(ret["by_comp"], dtype=np.float64) * 100.0)
    raise ValueError(f"unknown colour_constancy {mode!r}")


def _polar_offsets(angle0: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ring_idx, sector_idx, (dx, dy)) sample offsets in the directed frame.

    Ring i sits at ((i + 0.5) / N_RINGS) * R along sector j's centre ray
    ``angle0 + (j + 0.5) * 2*pi/N_SECTORS`` -- the rings x sectors layout every
    readout is indexed by (i * N_SECTORS + j).
    """
    ring: List[int] = []
    sect: List[int] = []
    dx: List[float] = []
    dy: List[float] = []
    for i, rr in enumerate(RING_RADII):
        for j, th0 in enumerate(SECTOR_CENTERS):
            th = angle0 + th0
            ring.append(i)
            sect.append(j)
            dx.append(rr * math.cos(th))
            dy.append(rr * math.sin(th))
    return (np.asarray(ring), np.asarray(sect),
            (np.asarray(dx), np.asarray(dy)))


# ------------------------------------------------------------------ builder

class FgMaskAbstain(ValueError):
    """Foreground too small for a place map (gated candidate count <
    PLACE_MIN).  Raised only when build_place_map is called with
    gate_candidates_by_fg_mask=True; abstaining (not cropping/
    upsampling) because upsampling would move places out of the
    tracker's coordinate frame.  Subclasses ValueError so existing
    PLACE_MIN handlers still catch it.  [Build Z hook]"""


def build_place_map(path: str, *, view_id: str, object_id: str,
                    target: int = PLACE_TARGET,
                    region: Optional[Sequence[float]] = None,
                    pool_mode: str = "point",
                    frame_mode: str = "radial",
                    boundary_orient_mode: str = "hist8",
                    boundary_flag_mode: str = "soft",
                    separate_border_own: bool = False,
                    colour_constancy: Optional[str] = None,
                    surface_lum_only: bool = True,
                    frame_source: str = "anchors",
                    structure_mode: str = "canonical_moments",
                    descriptor_version: str = CT.DEFAULT_DESCRIPTOR_VERSION,
                    view_input: Optional[frontend.ViewInput] = None,
                    fg_mask: Optional[np.ndarray] = None,
                    gate_candidates_by_fg_mask: bool = False,
                    support_radius: Optional[float] = None,
                    coverage_fill: bool = False,
                    interior_map: Optional[np.ndarray] = None,
                    enable_l8_cluttered_figure_weight: bool = False,
                    typed_structure: bool = False) -> PlaceMap:
    """One view image -> its shared Place map + four-slot readouts.

    Sources are strictly
    ``frontend.load_view``: graph anchors, signatures and dense measurements,
    with no masks. A caller may supply that snapshot as ``view_input``.

    Readout and region options:
    * ``region`` -- fovea ROI ``(cx, cy, extent)``; only anchors inside it
      enter candidates and ``object_frame``.
    * ``pool_mode`` -- "point" (bilinear at the 24 polar sites, default) or
      "area" (true small box/disk area mean at each site, M5).
    * ``frame_mode`` -- "radial" (default) or "polarity_gated" (gradient
      polarity wins at every radius when local coherence clears the floor).
    * ``boundary_orient_mode`` -- "hist8" (default) or "fourier" (Fourier magnitudes).
    * ``boundary_flag_mode`` -- "soft" (default, graded presence scaling
      matching FLAG_PRESENT_MIN=0.20) or "kernel" (saturated 1-exp(-count)).
    * ``separate_border_own`` -- False (default) or True (separate presence vs sign).
    * ``colour_constancy`` -- None (v1 -> "none", v2 -> clutter-gated
      "border_illuminant"), "none", "grey_world", "retinex", or
      "border_illuminant" (direct border-pixel illuminant estimate).
      [Build F] Illuminant correction is applied ONLY on a uniform border;
      on a cluttered / non-uniform border it abstains (raw Lab is used).
    * ``surface_lum_only`` -- True (default; SURFACE never reads chromatic
      activity) or False for the old coupling ablation.
    * ``frame_source`` -- "anchors" (default) or "objectness".
    * ``structure_mode`` -- "image_polar" or "canonical_moments" (default, axial).
    * ``descriptor_version`` -- "v1" (default 39/57/33/7) or "v2"
      (17/8/10/24 compact descriptors, see contracts.READOUT_DIMS_V2).
    * ``typed_structure`` -- [Part 2C-STR] when True (v2 only), the
      STRUCTURE annulus is additionally gated by the frame foreground
      mask derived from the view's own validity (valid_grad): the
      non-local contour layout then votes only on measured pixels.
      Default False keeps the historical ungated annulus.
    * ``fg_mask`` -- [Build Q opt-in] optional full-frame boolean
      foreground mask consumed ONLY by the v2 STRUCTURE non-local
      annulus (pixels outside the mask never vote); ``None`` (default)
      is bit-identical to the historical build.  Passing a mask with
      ``descriptor_version="v1"`` raises (fail-closed, no silent drop).
    * ``support_radius`` -- [Build Z5 opt-in] explicit pooling support
      (px) overriding ``SUPPORT_FRAC * extent``; ``None`` (default) is
      bit-identical.  The tracked lane pins this to the enrollment
      scale so region-gated rebuilds pool descriptors at the same
      scale as enrollment instead of the region-shrunk extent scale.
    * ``coverage_fill`` -- [Build Z5 opt-in] when True, the grid-site
      phase may pick from ALL candidates (not only the top-activity
      ``GRID_MAX_NODES`` pool), so low-texture interior regions get
      their nearest candidates instead of only high-contrast peaks.
    """
    if pool_mode not in ("point", "area"):
        raise ValueError("unknown pool_mode %r" % (pool_mode,))
    if frame_mode not in ("radial", "polarity_gated"):
        raise ValueError("unknown frame_mode %r" % (frame_mode,))
    if boundary_orient_mode not in ("hist8", "fourier"):
        raise ValueError("unknown boundary_orient_mode %r" % (boundary_orient_mode,))
    if boundary_flag_mode not in ("kernel", "soft"):
        raise ValueError("unknown boundary_flag_mode %r" % (boundary_flag_mode,))
    if (colour_constancy is not None
            and colour_constancy not in COLOUR_CONSTANCY_MODES):
        raise ValueError("unknown colour_constancy %r" % (colour_constancy,))
    if frame_source not in ("anchors", "objectness"):
        raise ValueError("unknown frame_source %r" % (frame_source,))
    if structure_mode not in ("image_polar", "canonical_moments"):
        raise ValueError("unknown structure_mode %r" % (structure_mode,))
    if descriptor_version not in CT.DESCRIPTOR_VERSIONS:
        raise ValueError("unknown descriptor_version %r" % (descriptor_version,))
    if fg_mask is not None and descriptor_version != "v2":
        raise ValueError("fg_mask is only consumed by descriptor_version='v2'")
    if typed_structure and descriptor_version != "v2":
        raise ValueError("typed_structure is only consumed by descriptor_version='v2'")
    #: [Build F2] v2 defaults to clutter-gated border_illuminant constancy;
    #: v1 keeps the historical explicit default "none".
    if colour_constancy is None:
        colour_constancy = ("border_illuminant" if descriptor_version == "v2"
                            else "none")
    if colour_constancy not in COLOUR_CONSTANCY_MODES:
        raise ValueError("unknown colour_constancy %r" % (colour_constancy,))
    view = frontend.load_view(path) if view_input is None else view_input
    img, field, g = view.fields.image, view.fields.dense, view.graph
    if fg_mask is not None:
        _fm = np.asarray(fg_mask)
        if _fm.shape != np.asarray(img).shape[:2]:
            raise ValueError("fg_mask shape %r does not match image %r"
                             % (_fm.shape, np.asarray(img).shape[:2]))
        fg_mask = _fm.astype(bool)
    nodes = getattr(field, "nodes", ())
    maps = dict(getattr(field, "maps", {}) or {})

    # --- active structure (the ONLY populations anchors/coverage read) -------
    anchors_u = getattr(g.subgraph, "anchor_of_node", {}) or {}
    gids = sorted(int(u) for u in anchors_u)
    graph_pts = np.asarray([(float(anchors_u[u][0]), float(anchors_u[u][1]))
                            for u in gids], dtype=np.float64)
    #: [v2.2] READ-ONLY side-car: positions of higher-tier detections that
    #: are present in the graph/node_positions but have no anchor_of_node entry
    #: (border ownership, contour peaks, corners, junctions, end-stopped,
    #: colour/texture boundaries, region shape).  anchor_of_node is untouched.
    _sc_ids, _sc_pts = _sidecar_positions(g)
    _anchor_set = set(gids)
    _keep_sc = [k for k, u in enumerate(_sc_ids) if u not in _anchor_set]
    side_ids = [_sc_ids[k] for k in _keep_sc]
    side_pts = (_sc_pts[_keep_sc] if _keep_sc
                else np.zeros((0, 2), dtype=np.float64))
    dense_pts = np.asarray([(float(n.x), float(n.y)) for n in nodes],
                           dtype=np.float64).reshape(-1, 2)
    if len(graph_pts) == 0:
        raise ValueError("view %r has no perception anchors" % (view_id,))
    #: [v2 fovea] filter the active populations to the ROI before the frame
    nodes = list(nodes)
    if region is not None:
        keep_g = _in_region(graph_pts, region)
        gids = [u for u, k in zip(gids, keep_g) if k]
        graph_pts = graph_pts[keep_g]
        if len(dense_pts):
            keep_d = _in_region(dense_pts, region)
            dense_pts = dense_pts[keep_d]
            nodes = [n for n, k in zip(nodes, keep_d) if k]
        if len(side_pts):
            keep_s = _in_region(side_pts, region)
            side_ids = [u for u, k in zip(side_ids, keep_s) if k]
            side_pts = side_pts[keep_s]
        if len(graph_pts) == 0:
            raise ValueError("view %r region has no perception anchors"
                             % (view_id,))
    #: [Build A2] mask-free soft figure map (uniform-border gated).
    fig_map, uniform_border = figure_weight_map(img)

    def _fig_vals(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if not len(pts):
            return np.zeros(0, dtype=np.float64)
        return np.clip(_sample(fig_map, pts[:, 0], pts[:, 1]), 0.0, 1.0)

    pixel_frame = None
    if frame_source == "objectness":
        if len(dense_pts):
            all_pts = np.vstack([graph_pts, dense_pts])
            d_acts = np.asarray([max(float(n.activity), 0.0) for n in nodes], dtype=np.float64)
            g_acts = np.ones(len(graph_pts), dtype=np.float64) * (float(d_acts.mean()) if len(d_acts) else 1.0)
            w_obj = np.concatenate([g_acts, d_acts])
        else:
            all_pts = graph_pts
            w_obj = np.ones(len(graph_pts), dtype=np.float64)
        if uniform_border:
            w_obj = w_obj * _fig_vals(all_pts)
        w_sum = float(w_obj.sum())
        if w_sum > 1e-12:
            centroid = np.sum(all_pts * w_obj[:, None], axis=0) / w_sum
            r_all = np.linalg.norm(all_pts - centroid, axis=1)
            sort_idx = np.argsort(r_all)
            cum_w = np.cumsum(w_obj[sort_idx]) / w_sum
            p90_idx = np.searchsorted(cum_w, 0.90)
            p90 = float(r_all[sort_idx[min(p90_idx, len(sort_idx) - 1)]])
            extent = max(2.0 * p90, 8.0)
            core_r = p90 * OBJECT_CORE_FRAC
        else:
            centroid, extent, core_r = object_frame(graph_pts)
        seed_orientation = _moment_seed(graph_pts, centroid)
    else:
        #: [Build C1] prefer the pixel-level figure frame when the border gate
        #: produced real figure mass: it is invariant under a 90 deg turn and
        #: a 0.7x dim instead of riding the anchor-cloud sampling.
        pixel_frame = _pixel_figure_frame(
            img, fig_map, uniform_border, region=region)
        if pixel_frame is not None:
            centroid, extent, core_r, seed_orientation = pixel_frame
        else:
            if uniform_border:
                centroid, extent, core_r = _weighted_object_frame(
                    graph_pts, _fig_vals(graph_pts))
            else:
                centroid, extent, core_r = object_frame(graph_pts)
            seed_orientation = _moment_seed(graph_pts, centroid)
    support_r = SUPPORT_FRAC * extent
    if support_radius is not None:
        #: [Build Z5] pinned pooling support (enrollment scale); every
        #: downstream consumer reads ``support_r``, so this single
        #: assignment rescales pooling without touching selection.
        _sr_pin = float(support_radius)
        if not (math.isfinite(_sr_pin) and _sr_pin > 0.0):
            raise ValueError("support_radius must be finite and > 0, "
                             "got %r" % (support_radius,))
        support_r = _sr_pin

    #: [Build C1] rotation-covariant seed orientation (already pixel-moment
    #: when the pixel frame is active, graph-moment otherwise).
    if structure_mode == "canonical_moments":
        canonical_orientation = seed_orientation
    else:
        canonical_orientation = 0.0

    core_graph = graph_pts[np.linalg.norm(graph_pts - centroid, axis=1) <= core_r]
    if len(dense_pts):
        dense_core_mask = np.linalg.norm(dense_pts - centroid, axis=1) <= core_r
    else:
        dense_core_mask = np.zeros(0, dtype=bool)
    dense_core = dense_pts[dense_core_mask] if len(dense_pts) else dense_pts
    #: the coverage population: active perception + dense-field anchors in core
    active = (np.vstack([core_graph, dense_core]) if len(dense_core)
              else core_graph)

    # --- per-view measurement fields ---------------------------------------
    #: [Build F] Illuminant correction is only trusted on a uniform border;
    #: cluttered borders make the estimate unreliable, so it abstains.
    effective_constancy = (colour_constancy if (colour_constancy == "none"
                                                or uniform_border) else "none")
    raw_L, raw_A, raw_B = _rgb_to_lab(img)
    L_map, A_map, B_map = ((raw_L, raw_A, raw_B)
                           if effective_constancy == "none"
                           else colour_fields(img, effective_constancy))
    #: [AUDIT 3] scale-proportional smoothing: gradients/Hessians over
    #: sigma = support_r/8 grey, not raw 1-px noise.
    # Illuminant correction is for colour evidence only. Geometry and
    # shading measure the original scene luminance, without chromatic gains.
    grey, grey_sm, gx, gy, grad_mag = smoothed_grey_grad(img, support_r)
    gxx_map = np.gradient(gx, axis=1)               # d(gx)/dx on smoothed grey
    gyy_map = np.gradient(gy, axis=0)               # d(gy)/dy
    gxy_map = 0.5 * (np.gradient(gx, axis=0) + np.gradient(gy, axis=1))
    #: [v2.1] coarse low-frequency colour pass (sigma = support_r / 2) for
    #: stable L* identity / contrast and coarse chroma (fast gaussian_filter).
    from scipy.ndimage import gaussian_filter as _gfilter
    if surface_lum_only:
        #: [Build F3 / #1] PURE log-difference (see `surface_activity_map`):
        #: `grey_sm` is log-luminance (<= ~0), so the old Weber division by
        #: max(grey_bg, 0.05-floor) was ~1/0.05 = 20x almost everywhere.
        act_map = surface_activity_map(grey_sm, support_r, gaussian=_gfilter)
    coarse_sigma = max(1.0, 0.5 * float(support_r))
    coarse_L = _gfilter(L_map, sigma=coarse_sigma)
    coarse_chroma = _gfilter(np.hypot(A_map, B_map), sigma=coarse_sigma)
    #: [Build F] smooth-shading gradient is ALWAYS raw luminance.
    shade_L = _gfilter(raw_L, sigma=coarse_sigma)
    _shade_gy, _shade_gx = np.gradient(shade_L)
    if not surface_lum_only:
        act_key = "activity_2" if "activity_2" in maps else next(
            (k for k in sorted(maps) if k.startswith("activity_")), None)
        act_map = np.asarray(maps[act_key], dtype=np.float64) if act_key else None
    #: [Build F2] brightness-only local activity for Place ranking, in
    #: log-luminance so 0.7x dimming/exposure is a constant offset and the
    #: ranking is invariant (never chromatic dense activity).
    _lg_rank = np.log(np.maximum(grey, 0.0) + V2_LOG_EPS)
    _lum_bg = _gfilter(_lg_rank, sigma=max(1.0, float(support_r)))
    lum_act_map = np.abs(_lg_rank - _lum_bg)
    #: [Build O] v2 SURFACE bands come from the MASKED per-view
    #: precompute (_view_precomputed_view["surface_maps"], valid_col
    #: masked) inside _readouts_v2_for.  The old code computed
    #: UNMASKED full-frame DoG bands here and passed them in, which
    #: bypassed the masked path entirely (its `is None` branch was
    #: dead on the main build path) and let invalid/clipped pixels
    #: contaminate every v2 SURFACE readout.
    #: [Build F3 / #8] per-view v2 precompute (sliced by every Place) and
    #: the white-studio-backdrop test: a uniform border whose median
    #: linear grey is at/above the v2 clip threshold means the object
    #: silhouette against the backdrop must survive (see `_view_precompute`).
    _bright_border = False
    _view_precomputed_view = None
    if descriptor_version == "v2":
        _uniform, _mL, _mA, _mB = _uniform_border_stats(L_map, A_map, B_map)
        if _uniform:
            _bh, _bw = grey.shape[:2]
            _bb = max(1, int(round(0.06 * min(_bh, _bw))))
            _bvals = np.concatenate([
                grey[:_bb, :].ravel(), grey[-_bb:, :].ravel(),
                grey[:, :_bb].ravel(), grey[:, -_bb:].ravel()])
            _bright_border = bool(np.median(_bvals) >= V2_CLIP_MAX)
        _view_precomputed_view = _view_precompute(
            grey, img, support_r, bright_uniform_border=_bright_border)
        if typed_structure and fg_mask is None:
            #: [Part 2C-STR] foreground = the view's own valid-gradient
            #: pixels (measured luminance), reusing the per-view
            #: precompute above (no second full-frame pass).
            fg_mask = np.asarray(_view_precomputed_view["valid_grad"],
                                 dtype=bool)

    # --- candidates ---------------------------------------------------------
    if len(dense_pts) and len(dense_pts) == len(nodes):
        _dix = np.clip(np.rint(dense_pts[:, 0]).astype(int), 0,
                       lum_act_map.shape[1] - 1)
        _diy = np.clip(np.rint(dense_pts[:, 1]).astype(int), 0,
                       lum_act_map.shape[0] - 1)
        dense_acts = np.asarray(lum_act_map[_diy, _dix], dtype=np.float64)
    else:
        dense_acts = np.zeros(len(nodes), dtype=np.float64)
    act_scale = float(dense_acts.max()) if len(dense_acts) and dense_acts.max() > 0 else 1.0
    cands: List[Tuple[float, float, float, str, str]] = []   # x, y, salience, family, src
    cand_node: List[int] = []                # dense node list index or -1
    gids_set = set(gids)
    for u in sorted(anchors_u):
        a = anchors_u[u]
        x, y = float(a[0]), float(a[1])
        if u not in gids_set:
            continue
        if math.hypot(x - centroid[0], y - centroid[1]) > core_r:
            continue
        s = g.sigs.get(u)
        fam = _sig_family(s)
        cands.append((x, y, _FAMILY_PRIORITY[fam], fam, "graph"))
        cand_node.append(-1)
    p90_act = (float(np.percentile(dense_acts[dense_core_mask], 90))
               if len(dense_acts) and dense_core_mask.any() else None)
    for k, n in enumerate(nodes):
        if len(dense_core_mask) and not dense_core_mask[k]:
            continue
        act = float(dense_acts[k])
        fam = "peak" if (p90_act is not None and act >= p90_act) else "sample"
        sal = _FAMILY_PRIORITY[fam] - 3.0 + 1.0 + act / act_scale   # dense vs graph
        cands.append((float(n.x), float(n.y), sal, fam, "dense"))
        cand_node.append(k)
    #: [v2.2] higher-tier side-car detections become candidates too (where
    #: appropriate: only inside the active object core).
    for u, (sx, sy) in zip(side_ids, side_pts):
        if math.hypot(float(sx) - centroid[0], float(sy) - centroid[1]) > core_r:
            continue
        s = g.sigs.get(int(u))
        if s is None:
            continue
        fam = _sig_family(s)
        cands.append((float(sx), float(sy), _FAMILY_PRIORITY[fam], fam,
                      "sidecar"))
        cand_node.append(-1)
    # [Build Z hook] opt-in foreground gating of candidates
    # (default OFF -> bit-identical).  Abstains via FgMaskAbstain
    # when the gated set falls below PLACE_MIN; PLACE_MIN itself
    # is never lowered and nothing is upsampled.
    if gate_candidates_by_fg_mask and fg_mask is not None:
        _fm = np.asarray(fg_mask, bool)
        _keep = []
        for _j, _c in enumerate(cands):
            _ix, _iy = int(round(_c[0])), int(round(_c[1]))
            if (0 <= _iy < _fm.shape[0] and 0 <= _ix < _fm.shape[1]
                    and _fm[_iy, _ix]):
                _keep.append(_j)
        cands = [cands[_j] for _j in _keep]
        cand_node = [cand_node[_j] for _j in _keep]
        if len(cands) < PLACE_MIN:
            raise FgMaskAbstain(
                "view %r has only %d candidates inside fg_mask (< %d)"
                % (view_id, len(cands), PLACE_MIN))
    if len(cands) < PLACE_MIN:
        raise ValueError("view %r has only %d in-core candidates (< %d)"
                         % (view_id, len(cands), PLACE_MIN))

    # --- non-redundant salience selection ----------------------------------
    #: [Build A2] rotation-covariant deterministic tie-break: identical
    #: salience is ordered by object-centered radius, then angle relative to
    #: the moment principal axis (invariant under a 90 deg turn), never by
    #: raster y/x order which changed the selected subset under rotation.
    def _seed_key(c: Tuple[float, float, float, str, str]):
        dx, dy = c[0] - float(centroid[0]), c[1] - float(centroid[1])
        rr = math.hypot(dx, dy)
        ra = (math.atan2(dy, dx) - seed_orientation) % TWO_PI
        return (-round(c[2], 9), round(rr, 6), round(ra, 6),
                c[3], c[4])

    order_c = sorted(range(len(cands)),
                     key=lambda j: _seed_key(cands[j]))
    cands = [cands[j] for j in order_c]
    cand_node = [cand_node[j] for j in order_c]
    xs = np.asarray([c[0] for c in cands])
    ys = np.asarray([c[1] for c in cands])
    n = len(cands)
    accepted: List[int] = []
    acc_xy: List[Tuple[float, float]] = []

    def _far_enough(i: int, sep: float) -> bool:
        if not acc_xy:
            return True
        d = np.hypot(np.asarray([a[0] for a in acc_xy]) - xs[i],
                     np.asarray([a[1] for a in acc_xy]) - ys[i])
        return bool(d.min() >= sep)

    want = int(min(max(target, PLACE_MIN), PLACE_MAX))

    # Use the same rotation-aligned site selection regardless of whether the
    # border classifier supplied a pixel frame. Sites select measured
    # candidates only; the anchor frame is used when the border abstains.
    # Preserve dense activity in un-clipped views. As selective channel
    # clipping increases, blend toward median per-channel local contrast
    # so a clipped channel cannot dominate the candidate cutoff.
    #: [Build F] ranking contrast and saturation fallback use raw scene
    #: luminance only (never RGB chroma / chromatic dense activity).
    smooth = _gfilter(_lg_rank, sigma=1.0)
    local = _gfilter(_lg_rank, sigma=3.0)
    contrast = np.abs(smooth - local)
    px = np.clip(np.rint(xs).astype(int), 0, grey.shape[1] - 1)
    py = np.clip(np.rint(ys).astype(int), 0, grey.shape[0] - 1)
    dense_ids = [i for i, k in enumerate(cand_node)
                 if k >= 0 and getattr(nodes[k], "scale_index", None) == GRID_SCALE_INDEX]
    #: [Build F3 / #14] `grey` here is LINEAR light: the 248/255 and 7/255
    #: sRGB-code thresholds must be converted with `srgb_to_linear`
    #: BEFORE comparing against it (the old raw comparison treated
    #: 248/255 = 0.9725 as a linear value, starting the ramp at sRGB
    #: ~251 instead of 248 and compressing the blend window).
    from perception.filters import srgb_to_linear
    _clip_lo = float(srgb_to_linear(np.array([248.0 / 255.0]))[0])
    _clip_hi = float(srgb_to_linear(np.array([255.0 / 255.0]))[0])
    high = np.clip((grey - _clip_lo) / max(_clip_hi - _clip_lo, 1e-9),
                   0.0, 1.0)
    selective_clip = high
    # A small saturated highlight should not switch the whole rank policy.
    robust_mix = min(1., 12. * float(selective_clip.mean()))
    if robust_mix == 0.:
        rank = dense_acts
    else:
        fallback = contrast[py, px]
        fallback = fallback / max(float(fallback.max()), 1e-12)
        rank = (1. - robust_mix) * dense_acts / act_scale
    def grid_key(i):
        strength = rank[cand_node[i]]
        if robust_mix:
            strength += robust_mix * fallback[i]
        return (-round(float(strength), 9), *_seed_key(cands[i])[1:3],
                round(float(ys[i]), 6), round(float(xs[i]), 6), cand_node[i])
    dense_ids.sort(key=grid_key)
    if coverage_fill:
        #: [Build Z5] grid sites keep their coverage role but may pick
        #: the nearest candidate of ANY salience: low-activity interior
        #: candidates (smooth object parts) are no longer starved by
        #: the top-``GRID_MAX_NODES`` activity pool.
        pool = list(range(n))
    else:
        pool = dense_ids[:GRID_MAX_NODES]
        if len(pool) < want:
            preferred = set(pool)
            pool.extend(i for i in range(n) if i not in preferred)
    pool = np.asarray(pool, dtype=np.int64)
    spacing = math.sqrt(math.pi / (want * GRID_SITE_FACTOR)) * core_r
    if spacing > 1e-6:
        ca, sa = math.cos(seed_orientation), math.sin(seed_orientation)
        limit = int(math.ceil(core_r / spacing))
        sites = sorted((i*i + j*j, i, j)
                       for i in range(-limit, limit + 1)
                       for j in range(-limit, limit + 1)
                       if (i*i + j*j) * spacing**2 <= core_r**2 + 1e-9)
        available = np.ones(len(pool), dtype=bool)
        for _, i, j in sites:
            if len(accepted) >= want or not available.any():
                break
            sx = centroid[0] + spacing * (i * ca - j * sa)
            sy = centroid[1] + spacing * (i * sa + j * ca)
            dist = np.where(available, np.hypot(xs[pool] - sx, ys[pool] - sy), np.inf)
            k = int(np.argmin(dist))
            ci = int(pool[k])
            available[k] = False
            accepted.append(ci)
            acc_xy.append((xs[ci], ys[ci]))
    taken = set(accepted)
    for step in MIN_SEP_LADDER:
        for i in range(n):
            if len(accepted) >= want:
                break
            if i not in taken and _far_enough(i, step * support_r):
                taken.add(i)
                accepted.append(i)
                acc_xy.append((xs[i], ys[i]))
    #: coverage repair: greedily add the candidate covering the most still-
    #: uncovered active anchors until COVERAGE_GATE or no progress (relaxed
    #: separation).  Distances are precomputed once -- active x candidates.
    if len(active):
        D = np.hypot(active[:, None, 0] - xs[None, :],
                     active[:, None, 1] - ys[None, :])       # (A, N)
        near_act = D <= support_r                            # bool (A, N)
        covered = (near_act[:, np.asarray(accepted, dtype=np.int64)].any(axis=1)
                   if accepted else np.zeros(len(active), dtype=bool))
        repair_sep = MIN_SEP_RELAXED_FRAC * support_r
        taken = set(accepted)
        while covered.mean() < COVERAGE_GATE and len(accepted) < PLACE_MAX:
            gains = (near_act & (~covered)[:, None]).sum(axis=0).astype(np.float64)
            ok = np.ones(n, dtype=bool)
            if taken:
                ok[list(taken)] = False
                ax = np.asarray([a[0] for a in acc_xy])
                ay = np.asarray([a[1] for a in acc_xy])
                sep_ok = np.min(np.hypot(xs[None, :] - ax[:, None],
                                         ys[None, :] - ay[:, None]), axis=0) >= repair_sep
                ok &= sep_ok
            gains[~ok] = -1.0
            best = int(np.argmax(gains))
            if gains[best] <= 0.0:
                break
            accepted.append(best)
            acc_xy.append((xs[best], ys[best]))
            taken.add(best)
            covered = covered | near_act[:, best]

    # --- contracts ----------------------------------------------------------
    places: List[Place] = []
    reads: List[PlaceReadouts] = []
    gh, gw = grey.shape
    for idx, i in enumerate(accepted):
        x, y = xs[i], ys[i]
        fam = cands[i][3]
        r_norm = float(math.hypot(x - centroid[0], y - centroid[1]) / extent)
        #: [AUDIT 3 / v2 frame_mode] radial (default) or polarity-gated at
        #: every radius (opt-in ablation; polarity is noisy on smooth patches)
        polarity, coherence = _polarity_and_coherence(gx, gy, x, y, support_r)
        if frame_mode == "polarity_gated":
            phi = (float(polarity) % TWO_PI if
                   (polarity is not None
                    and coherence >= POLARITY_COHERENCE_MIN)
                   else _directed_frame(x, y, float(centroid[0]),
                                        float(centroid[1]), r_norm=r_norm,
                                        polarity=polarity,
                                        coherence=coherence))
        else:
            phi = _directed_frame(x, y, float(centroid[0]),
                                  float(centroid[1]), r_norm=r_norm,
                                  polarity=polarity, coherence=coherence)
        #: scale-normalized curvature of the supporting structure at the anchor
        #: (mean Hessian principal response x extent; dimensionless, bounded).
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        #: [v2.1] REAL signed isophote curvature (replaces the Laplacian
        #: trace, which mixed edge contrast/width with curvature):
        #:   kappa = -(gy^2*gxx - 2*gx*gy*gxy + gx^2*gyy) / |grad|^3
        #: gated to 0.0 where gradient magnitude or local coherence is below
        #: the floor, scaled by extent, clipped to [-5, 5].  Distinguishes
        #: convex/concave contour bends; same sign on a C-curve, opposite
        #: sign on an S-curve.
        curv_norm = isophote_curvature(
            float(gx[iy, ix]), float(gy[iy, ix]),
            float(gxx_map[iy, ix]), float(gxy_map[iy, ix]),
            float(gyy_map[iy, ix]), float(coherence), float(extent))
        pid = "%s:p%03d" % (view_id, idx)
        near_ids = [gids[k] for k in np.flatnonzero(
            _near_mask(graph_pts, x, y, support_r))]
        if side_pts is not None and len(side_pts) and side_ids:
            near_ids.extend(u for u, k in zip(side_ids,
                                             _near_mask(side_pts, x, y,
                                                        support_r)) if k)
        _flags = _graph_flags(g, near_ids, flag_mode=boundary_flag_mode,
                              separate_border_own=separate_border_own,
                              place_xy=(float(x), float(y)),
                              support_r=support_r)
        fw = _place_figure_weight(fig_map, uniform_border, x, y,
                                   support_r, _flags["border_own"],
                                   interior_map=interior_map,
                                   enable_l8_cluttered_figure_weight=(
                                       enable_l8_cluttered_figure_weight))
        #: [audit 1B] theta is the OBJECT-CENTERED angle everywhere; only
        #: frame_angle may fall back to gradient polarity near the centroid.
        #: Overwriting theta with phi there corrupted STRUCTURE's
        #: (cos theta, sin theta) plus radial_layout/bilateral_symmetry.
        dx_c, dy_c = x - float(centroid[0]), y - float(centroid[1])
        if dx_c == 0.0 and dy_c == 0.0:
            theta = phi                        #: exact-centre degenerate
        else:
            theta = math.atan2(dy_c, dx_c) % TWO_PI
        edge_flags = tuple()
        if descriptor_version == "v2":
            edge_flags = tuple((k, float(_flags[k])) for k in (
                "corner", "junction", "border_own", "t_junction",
                "vertex_junction", "termination"))
        place = Place(place_id=pid, view_id=view_id, object_id=object_id,
                      landmark=fam, anchor=(x, y),
                      centroid=(float(centroid[0]), float(centroid[1])),
                      extent=extent, frame_angle=phi, r_norm=r_norm,
                      theta=theta, curvature_norm=curv_norm,
                      n_rings=N_RINGS, n_sectors=N_SECTORS,
                      figure_weight=fw, edge_flags=edge_flags)
        reads.append(_readouts_for(
            place=place, grey=grey, grad_mag=grad_mag,
            L=L_map, A=A_map, B=B_map, act_map=act_map,
            g=g, gids=gids, nodes=nodes, graph_pts=graph_pts,
            dense_pts=dense_pts, support_r=support_r, pool_mode=pool_mode,
            #: [Audit] pinned support (e.g. enrollment scale under a
            #: fovea region) implies its own effective extent for the
            #: v2 STRUCTURE annulus; unpinned builds use place.extent.
            support_extent=(support_r / SUPPORT_FRAC
                            if support_radius is not None else None),
            coarse_L=coarse_L, coarse_chroma=coarse_chroma,
            side_ids=side_ids, side_pts=side_pts,
            gx=gx, gy=gy,
            shade_grad=(_shade_gx, _shade_gy),
            boundary_orient_mode=boundary_orient_mode,
            boundary_flag_mode=boundary_flag_mode,
            separate_border_own=separate_border_own,
            surface_lum_only=surface_lum_only,
            structure_mode=structure_mode,
            canonical_orientation=canonical_orientation,
            descriptor_version=descriptor_version,
            rgb=img,
            precomputed_flags=_flags,
            view_precomputed=_view_precomputed_view,
            bright_uniform_border=_bright_border,
            fg_mask=fg_mask))
        places.append(place)
    return PlaceMap(view_id=view_id, object_id=object_id,
                    centroid=(float(centroid[0]), float(centroid[1])),
                    extent=extent, support_radius=support_r,
                    places=tuple(places), readouts=tuple(reads),
                    colour_constancy=effective_constancy)


def build_foveated_place_map(path: str, *, view_id: str, object_id: str,
                             region: Sequence[float],
                             target: int = PLACE_TARGET,
                             pool_mode: str = "point",
                             frame_mode: str = "radial",
                             **kwargs: Any) -> PlaceMap:
    """[M70 Pack 1] True WHERE-FIRST foveation (opt-in; default path off).

    Builds the query Place map INSIDE the salience circle by passing
    ``region=(cx, cy, extent)`` down to :func:`build_place_map`, so graph
    anchors, dense-field nodes, side-car detections AND ``object_frame``
    are restricted at BUILD time.  This is strictly stronger than filtering
    an already-built full-frame PlaceMap afterwards (``circle_geometry``),
    which can only drop Places -- it cannot un-spend the full-frame build,
    and its frame statistics were already computed over the whole object.

    ``region`` follows the fovea contract: disk of radius ``extent / 2``
    around ``(cx, cy)``; validated fail-closed here so a malformed circle
    never reaches the builder.
    """
    if region is None:
        raise ValueError(
            "build_foveated_place_map requires region=(cx, cy, extent); "
            "omit this helper (use build_place_map) for the full frame")
    reg = tuple(float(v) for v in region)
    if len(reg) != 3:
        raise ValueError("region must be (cx, cy, extent), got %r" % (region,))
    cx, cy, ext = reg
    if not (math.isfinite(cx) and math.isfinite(cy)
            and math.isfinite(ext) and ext > 0.0):
        raise ValueError("region must be finite with extent > 0, got %r"
                         % (region,))
    return build_place_map(path, view_id=view_id, object_id=object_id,
                           target=target, region=reg,
                           pool_mode=pool_mode, frame_mode=frame_mode,
                           **kwargs)


def _covered_mask(acc_xy: Sequence[Tuple[float, float]], active: np.ndarray,
                  support_r: float) -> np.ndarray:
    if not len(acc_xy) or not len(active):
        return np.zeros(len(active), dtype=bool)
    ax = np.asarray([a[0] for a in acc_xy])
    ay = np.asarray([a[1] for a in acc_xy])
    d = np.min(np.hypot(active[:, None, 0] - ax[None, :],
                        active[:, None, 1] - ay[None, :]), axis=1)
    return d <= support_r


def _sample_area(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                 radius: float) -> np.ndarray:
    """[M5] area pooling: mean over a small integer box (>= 1 px half-width)
    around every site -- a true local average instead of a bilinear point."""
    h, w = arr.shape[:2]
    r = max(1, int(round(float(radius))))
    out = np.empty(len(xs), dtype=np.float64)
    for k, (x, y) in enumerate(zip(xs, ys)):
        ix = int(round(np.clip(float(x), 0.0, w - 1.0)))
        iy = int(round(np.clip(float(y), 0.0, h - 1.0)))
        x0, x1 = max(ix - r, 0), min(ix + r + 1, w)
        y0, y1 = max(iy - r, 0), min(iy + r + 1, h)
        out[k] = float(arr[y0:y1, x0:x1].mean())
    return out


def _grad2_full(a: np.ndarray):
    """(gy, gx) of a 2-D array (zeros for degenerate shapes)."""
    if a.ndim == 2 and a.shape[0] >= 2 and a.shape[1] >= 2:
        gy_, gx_ = np.gradient(a)
        return gy_, gx_
    z0 = np.zeros_like(np.asarray(a, dtype=np.float64))
    return z0, z0


def _structure_ref_angle(place: Place) -> float:
    """[Build F3 / #8] STRUCTURE reference angle with a tiny-r fallback.

    ``place.theta`` is the outward radial from the centroid: at
    ``r_norm ~ 0`` a 1-px centroid jitter flips it by ~180 deg and every
    sector of the 24-bin histogram rotates with it.  Below
    ``RADIAL_BLEND_LO`` the (stable) directed ``frame_angle`` is the
    reference; between LO and HI the two are circularly blended with the
    same smoothstep band ``_directed_frame`` uses; beyond HI the radial
    ``theta`` is used unchanged.

    [Part 2C-STR] stability hardening: the tangential (frame) component
    is weighted by the COHERENCE of the place frame -- a frame derived
    from a near-isotropic blob is itself unstable, so its weight is
    scaled by sqrt(coh) (coherence 0 -> radial-only blend, coherence 1
    -> the original blend).  The blend remains a circular mean of the
    two unit vectors, never an arithmetic angle average.
    """
    r_norm = float(getattr(place, "r_norm", 1.0))
    if r_norm <= RADIAL_BLEND_LO:
        return float(place.frame_angle) % TWO_PI
    if r_norm >= RADIAL_BLEND_HI:
        return float(place.theta) % TWO_PI
    u = (r_norm - RADIAL_BLEND_LO) / (RADIAL_BLEND_HI - RADIAL_BLEND_LO)
    u = u * u * (3.0 - 2.0 * u)
    #: [Part 2C-STR] weight the frame component by its coherence so an
    #: isotropic-blob frame cannot spin the histogram.
    _coh = float(getattr(place, "coherence", 0.0) or 0.0)
    _coh_w = math.sqrt(max(0.0, min(1.0, _coh)))
    w_frame = (1.0 - u) * _coh_w
    u = 1.0 - w_frame
    vx = (w_frame * math.cos(float(place.frame_angle))
          + u * math.cos(float(place.theta)))
    vy = (w_frame * math.sin(float(place.frame_angle))
          + u * math.sin(float(place.theta)))
    if math.hypot(vx, vy) > 1e-12:
        return math.atan2(vy, vx) % TWO_PI
    return float(place.theta) % TWO_PI


def _border_illuminant_correct(a_s, b_s, l_s, valid_col):
    """[Part 2B3] frame-level colour constancy on smoothed Lab.

    Estimates the illuminant chroma from the frame BORDER ring
    (median a*/b* over valid border pixels = robust shades-of-grey
    variant); if the border is mostly invalid/cluttered it falls
    back to the brightest-decile pixels' median chroma.  The
    estimate is subtracted from ``a_s``/``b_s`` everywhere.  Frame
    level ONLY: patch-local median subtraction would erase solid
    patch colours (the very signal COLOUR measures).  Returns the
    inputs unchanged when neither estimate is supportable.
    """
    h, w = a_s.shape
    bw = max(2, min(h, w) // 24)
    border = np.zeros((h, w), dtype=bool)
    border[:bw, :] = border[-bw:, :] = True
    border[:, :bw] = border[:, -bw:] = True
    ok = border & valid_col
    if ok.sum() >= 0.25 * max(1, int(border.sum())) and ok.sum() >= 16:
        ia = float(np.median(a_s[ok]))
        ib = float(np.median(b_s[ok]))
        return a_s - ia, b_s - ib
    # bright-reference fallback: brightest decile of valid pixels
    if valid_col.sum() >= 100:
        thr = float(np.quantile(l_s[valid_col], 0.9))
        bright = valid_col & (l_s >= thr)
        if bright.sum() >= 16:
            ia = float(np.median(a_s[bright]))
            ib = float(np.median(b_s[bright]))
            return a_s - ia, b_s - ib
    return a_s, b_s


def _view_precompute(grey, rgb, support_r: float, *,
                   bright_uniform_border: bool = False) -> Dict[str, Any]:
    """[Build F3 / #8 PERF_TRAP] Per-view v2 maps, computed ONCE per view.

    Previously ``_readouts_v2_for`` recomputed ~10 Gaussian filters over
    a slice around EVERY Place (~150x redundant work per view).  This
    helper computes, once on the full frame: masked (normalized-
    convolution over ``valid``) ``log_lum_s`` at sigma, sigma*2 and
    sigma*4; log-opponent planes smoothed over ``valid_col``; their
    gradients; the Di Zenzo tensor components with ``mag`` and the
    dominant gradient angle ``ang0`` (frame rotation applied per Place);
    and the raw-gradient pair for STRUCTURE.  ``_readouts_v2_for`` then
    only slices these views.

    Masking: dark (log ~ -9.21) pixels are excluded by normalized
    convolution instead of bleeding across sigma into valid disks.
    ``valid_col`` (per-channel clip, strict) gates only the chromatic
    gradients.  [Build Z8a L3] LUMINANCE validity waives the upper
    clip UNCONDITIONALLY (``g > V2_SHADOW_MIN & g <= 1.0``): clipped
    highlights are blind for COLOUR but keep their silhouette in
    BOUNDARY/SURFACE/STRUCTURE -- the 1-px erosion of ``valid_grad``
    must not erase a clipped-white object against mid-grey clutter.
    (``bright_uniform_border`` no longer changes luminance
    validity, but it is NOT dead: when set (bright uniform frame
    border), ``valid_col`` keeps the SNR mask alone instead of
    intersecting the luminance range -- reachable on
    bright-bordered frames and load-bearing there.  Removal was
    audited in Z9.5 F22 and rejected; see findings.)
    """
    from scipy.ndimage import gaussian_filter as _gf
    from scipy.ndimage import binary_erosion as _erode
    g = np.nan_to_num(np.asarray(grey, dtype=np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    sigma = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
    rgb_arr = None
    if rgb is not None:
        arr = np.asarray(rgb)
        if arr.ndim == 3 and arr.shape[:2] == g.shape[:2]:
            rgb_arr = arr
    valid_col, lin = _snr_valid_mask(g, rgb_arr)
    # [Build Z8a L3] decouple luminance validity from colour
    # validity UNCONDITIONALLY: clipped highlights (g at/above
    # V2_CLIP_MAX) are blind for COLOUR (valid_col stays strict:
    # chroma of a clipped channel is meaningless) but NOT for
    # luminance -- BOUNDARY/SURFACE/STRUCTURE keep the silhouette
    # of a clipped-white object (e.g. the white cat) against
    # mid-grey clutter.  Previously the upper clip gated `valid`
    # too unless the whole frame had a bright uniform border, so
    # clipped objects vanished from every luminance channel.
    valid = (g > V2_SHADOW_MIN) & (g <= 1.0)
    valid_col = valid_col & (g > V2_SHADOW_MIN) & (g < V2_CLIP_MAX) \
        if not bright_uniform_border else valid_col
    valid_grad = (_erode(valid, iterations=1, border_value=1)
                  if valid.size else valid)
    valid_col_grad = (_erode(valid_col, iterations=1, border_value=1)
                      if valid_col.size else valid_col)

    def _masked_smooth(vals, mask, sig, fallback):
        den = _gf(mask.astype(np.float64), sigma=sig)
        safe = den > 1e-8
        num = _gf(np.where(mask, vals, 0.0), sigma=sig)
        return np.where(safe, num / np.maximum(den, 1e-8), fallback)

    log_raw = np.log(np.maximum(g, 0.0) + V2_LOG_EPS)
    log_lum_s = _masked_smooth(log_raw, valid, sigma, log_raw)
    m2 = _masked_smooth(log_raw, valid, 2.0 * sigma, log_lum_s)
    m3 = _masked_smooth(log_raw, valid, 4.0 * sigma, log_lum_s)
    surface_maps = (np.abs(np.where(valid, log_raw, log_lum_s) - log_lum_s),
                    np.abs(log_lum_s - m2),
                    np.abs(m2 - m3))
    # [Build Z8b L5a] frozen-contract alignment guard: the 3-band
    # DoG spectrum consumer (figure.py) relies on exactly three
    # (H, W)-aligned band maps; assert here at the source.
    assert len(surface_maps) == 3 and all(
        m.shape == log_raw.shape for m in surface_maps), \
        "surface_maps contract: 3-band (H, W) alignment"
    gy_lg, gx_lg = _grad2_full(log_lum_s)
    gx_lg = np.where(valid_grad, gx_lg, 0.0)
    gy_lg = np.where(valid_grad, gy_lg, 0.0)
    eps = V2_LOG_EPS
    r_ch, g_ch, b_ch = lin[..., 0], lin[..., 1], lin[..., 2]
    o1 = (np.log(np.maximum(r_ch, 0.0) + eps)
          - np.log(np.maximum(g_ch, 0.0) + eps))
    o2 = (np.log(np.maximum(0.5 * (r_ch + g_ch), 0.0) + eps)
          - np.log(np.maximum(b_ch, 0.0) + eps))
    o1_s = _masked_smooth(o1, valid_col, sigma, 0.0)
    o2_s = _masked_smooth(o2, valid_col, sigma, 0.0)
    #: [Atoms 2.5a-audit] smoothed CIELAB planes, exposed for the v3
    #: COLOUR form (luminance-normalized Lab opponents).  Purely
    #: additive: no v2 consumer reads these keys (golden-pinned).
    #: When no usable rgb was supplied the planes are zeros (the v3
    #: COLOUR block then abstains via its SNR/validity gates downstream
    #: only if masks say so; values are simply uninformative).
    if rgb_arr is not None:
        _L_lab, _A_lab, _B_lab = _rgb_to_lab(rgb_arr)
        l_s = _masked_smooth(_L_lab, valid_col, sigma, 0.0)
        a_s = _masked_smooth(_A_lab, valid_col, sigma, 0.0)
        b_s = _masked_smooth(_B_lab, valid_col, sigma, 0.0)
        # [Part 2B3] frame/scene-level colour constancy: subtract the
        # border-illuminant chroma (robust median; bright-decile
        # fallback) from the smoothed opponents.  Frame-level only -
        # never patch-local (that would erase solid patch colours).
        a_s, b_s = _border_illuminant_correct(a_s, b_s, l_s, valid_col)
        a_raw = np.where(valid_col, _A_lab, 0.0)
        b_raw = np.where(valid_col, _B_lab, 0.0)
    else:
        l_s = np.zeros_like(log_raw)
        a_s = np.zeros_like(log_raw)
        b_s = np.zeros_like(log_raw)
        a_raw = np.zeros_like(log_raw)
        b_raw = np.zeros_like(log_raw)
    gy_o1, gx_o1 = _grad2_full(o1_s)
    gy_o2, gx_o2 = _grad2_full(o2_s)
    gx_o1 = np.where(valid_col_grad, gx_o1, 0.0)
    gy_o1 = np.where(valid_col_grad, gy_o1, 0.0)
    gx_o2 = np.where(valid_col_grad, gx_o2, 0.0)
    gy_o2 = np.where(valid_col_grad, gy_o2, 0.0)
    jxx = gx_lg * gx_lg + gx_o1 * gx_o1 + gx_o2 * gx_o2
    jyy = gy_lg * gy_lg + gy_o1 * gy_o1 + gy_o2 * gy_o2
    jxy = gx_lg * gy_lg + gx_o1 * gy_o1 + gx_o2 * gy_o2
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    lam_max = 0.5 * (jxx + jyy + disc)
    mag = np.sqrt(np.maximum(lam_max, 0.0))
    ang0 = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    log_struct = np.where(valid, log_raw, log_lum_s)
    gy_raw, gx_raw = _grad2_full(log_struct)
    gx_raw = np.where(valid_grad, gx_raw, 0.0)
    gy_raw = np.where(valid_grad, gy_raw, 0.0)
    return {
        "valid": valid, "valid_col": valid_col,
        "valid_grad": valid_grad, "valid_col_grad": valid_col_grad,
        "log_raw": log_raw, "log_lum_s": log_lum_s,
        "gx_lg": gx_lg, "gy_lg": gy_lg,
        "gx_o1": gx_o1, "gy_o1": gy_o1, "gx_o2": gx_o2, "gy_o2": gy_o2,
        #: [Atoms Part 1] smoothed log-opponent planes, exposed for
        #: the v3 basis (matching/atoms).  Purely additive: no v2
        #: consumer reads these keys (golden-pinned).
        "o1_s": o1_s, "o2_s": o2_s,
        "l_s": l_s, "a_s": a_s, "b_s": b_s,
        "a_raw": a_raw, "b_raw": b_raw,
        "mag": mag, "ang0": ang0,
        "gx_raw": gx_raw, "gy_raw": gy_raw,
        "surface_maps": surface_maps, "sigma": sigma,
    }


def _readouts_v2_for(*, place: Place, grey, grad_mag, L, A, B,
                     gx=None, gy=None, support_r: float,
                     support_extent=None,
                     structure_mode: str = "canonical_moments",
                     canonical_orientation: float = 0.0,
                     v2_surface_maps=None, v2_log_grey=None,
                     rgb=None, precomputed_flags=None,
                     view_precomputed=None,
                     bright_uniform_border: bool = False,
                     fg_mask=None) -> PlaceReadouts:
    """Atomic v2 descriptor: BOUNDARY 17 / COLOUR 8 / SURFACE 10 /
    STRUCTURE 24.

    * BOUNDARY: Di Zenzo max-eigenvalue tensor of log-luminance and
      log-opponent chromatic gradients, SNR gated, pure strength (no
      extent multiplier).
    * COLOUR: chroma-only inner/outer a*,b* + spread + SNR confidence
      and abstain flag; valid low-chroma gray/white/black are measured.
    * SURFACE: log-luminance DoG bands/contrast/patchiness and
      brightness-only directionality (never chromatic or shade_grad).
    * STRUCTURE: non-local object-scale contour layout strictly beyond
      BOUNDARY's support radius r (no local-disk duplication).
    """
    from scipy.ndimage import gaussian_filter as _gf
    from scipy.ndimage import binary_erosion as _erode
    dims = CT.READOUT_DIMS_V2
    #: [Build F3 / #8] one per-view precompute (or a slice-local fallback
    #: for direct callers that pass raw arrays).  Everything below slices
    #: these full-frame views instead of re-filtering per Place.
    if view_precomputed is None:
        view_precomputed = _view_precompute(grey, rgb, support_r,
                                        bright_uniform_border=
                                        bright_uniform_border)
    x0, y0 = place.anchor
    phi = float(place.frame_angle)
    r = max(float(support_r), 0.5)
    grey_arr = np.asarray(grey, dtype=np.float64)
    h, w = grey_arr.shape[:2]
    sigma = max(1.0, r * SMOOTH_SIGMA_FRAC)
    # Non-local STRUCTURE annulus begins strictly beyond the local support
    # disk (plus a small neighbour guard so interior perturbations cannot
    # leak into its raw log-luminance gradient).
    r_in = r + 2.0
    #: [Audit] the annulus outer radius uses the EFFECTIVE support
    #: extent when the builder pins one (support_radius pinned under a
    #: fovea `region`): place.extent is then the region-shrunk extent
    #: and would collapse the STRUCTURE annulus far inside the
    #: enrollment-scale layout it must match.  Direct callers without
    #: the arg keep place.extent.
    _ext_nl = (float(support_extent) if support_extent is not None
               else float(place.extent))
    r_nl = max(2.5 * r, _ext_nl, r_in + 1.5 * r)
    margin = int(math.ceil(3.0 * sigma)) + 2
    rad = r_nl + margin
    xmin = max(0, int(math.floor(x0 - rad)))
    xmax = min(w, int(math.ceil(x0 + rad)) + 1)
    ymin = max(0, int(math.floor(y0 - rad)))
    ymax = min(h, int(math.ceil(y0 + rad)) + 1)
    zero = PlaceReadouts(place.place_id,
                         (0.0,) * dims["BOUNDARY"],
                         (0.0,) * dims["COLOUR"],
                         (0.0,) * dims["SURFACE"],
                         (0.0,) * dims["STRUCTURE"])
    if xmax <= xmin or ymax <= ymin:
        return zero
    g_slice = np.nan_to_num(grey_arr[ymin:ymax, xmin:xmax],
                            nan=0.0, posinf=0.0, neginf=0.0)
    rgb_slice = None
    if rgb is not None:
        arr = np.asarray(rgb)
        if arr.ndim == 3 and arr.shape[:2] == (h, w):
            rgb_slice = arr[ymin:ymax, xmin:xmax, :3]
    valid_col, lin = _snr_valid_mask(g_slice, rgb_slice)
    #: [Build F3 / #8] validity masks come from the per-view precompute
    #: (sliced), not a per-Place recomputation.  `valid` is luminance-only
    #: so SURFACE / BOUNDARY stay independent of chromatic content under
    #: warm casts; `valid_col` additionally abstains when any RGB channel
    #: is clipped.
    valid = view_precomputed["valid"][ymin:ymax, xmin:xmax]
    valid_col = view_precomputed["valid_col"][ymin:ymax, xmin:xmax] & valid_col
    #: erosion by 1 px keeps gradients away from clipped/ultra-dark borders
    #: so a clip boundary cannot invent a fake luminance edge.
    valid_grad = view_precomputed["valid_grad"][ymin:ymax, xmin:xmax]
    #: per-channel RGB clipping uses its own eroded mask: a single clipped
    #: channel must not leak a fake chromatic edge into BOUNDARY v2, while
    #: luminance gradients stay on luminosity-only valid_grad (SURFACE is
    #: chroma-free).  The strict per-channel clip applies ONLY to the
    #: chromatic masks (valid_col_grad); the luminance path never sees it,
    #: so with a white studio backdrop the object's outer silhouette
    #: survives the erosion.
    valid_col_grad = view_precomputed["valid_col_grad"][ymin:ymax, xmin:xmax] \
        & valid_col
    yy, xx = np.mgrid[ymin:ymax, xmin:xmax]
    dx = xx.astype(np.float64) - x0
    dy = yy.astype(np.float64) - y0
    rr = np.hypot(dx, dy)
    disk = rr <= r
    #: [Audit] no early return on an empty geometric disk: BOUNDARY /
    #: COLOUR degrade to zeros/abstention through their own guards and
    #: the non-local STRUCTURE annulus below must still be evaluated
    #: (it does not depend on the local disk).
    inner = disk & (rr <= 0.5 * r)
    outer = disk & (rr > 0.5 * r)
    disk_v = disk & valid_grad
    #: [Audit] when NO disk pixel is valid, SURFACE (and the BOUNDARY
    #: strength mean) stay zero instead of falling back to the raw
    #: geometric disk and fabricating statistics over invalid pixels.
    use_disk = disk_v

    # ---------------- SNR-gated gradients (sliced from the precompute)
    def _grad2(a):
        return _grad2_full(a)

    log_lum_raw = view_precomputed["log_raw"][ymin:ymax, xmin:xmax]
    log_lum_s = view_precomputed["log_lum_s"][ymin:ymax, xmin:xmax]
    gx_lg = view_precomputed["gx_lg"][ymin:ymax, xmin:xmax]
    gy_lg = view_precomputed["gy_lg"][ymin:ymax, xmin:xmax]
    mag = view_precomputed["mag"][ymin:ymax, xmin:xmax]
    # dominant gradient orientation from the Di Zenzo structure tensor
    # (ang0 is frame-independent; the Place frame is applied here)
    ang = (view_precomputed["ang0"][ymin:ymax, xmin:xmax] - phi) % math.pi

    # ---------------- BOUNDARY v2: Di Zenzo tensor, 2 rings x 8 + strength
    boundary = np.zeros(dims["BOUNDARY"], dtype=np.float64)
    for ring_i, ring_mask in enumerate((inner, outer)):
        rm = ring_mask & valid_grad
        if rm.any() and float(mag[rm].sum()) > 1e-12:
            #: [Build F2] circular linear soft binning: small exposure/
            #: quantisation orientation jitter no longer flips hard bins.
            pos = (ang[rm] / math.pi * 8.0) % 8.0
            i0 = np.floor(pos).astype(int) % 8
            frac = pos - np.floor(pos)
            w0 = mag[rm] * (1.0 - frac)
            w1 = mag[rm] * frac
            hist = (np.bincount(i0, weights=w0, minlength=8)
                    + np.bincount((i0 + 1) % 8, weights=w1, minlength=8)
                    ).astype(float)
            tot = float(hist.sum())
            if tot > 1e-12:
                boundary[ring_i * 8:(ring_i + 1) * 8] = hist / tot
    # pure edge strength: mean Di Zenzo magnitude over valid disk, NO extent
    boundary[16] = (float(mag[use_disk].mean())
                    if use_disk.any() and math.isfinite(float(mag[use_disk].mean()))
                    else 0.0)

    # ---------------- COLOUR v2: inner/outer a*b + spread + SNR metadata
    colour = np.zeros(dims["COLOUR"], dtype=np.float64)
    A_arr = np.nan_to_num(np.asarray(A, dtype=np.float64)[ymin:ymax, xmin:xmax],
                          nan=0.0, posinf=0.0, neginf=0.0)
    B_arr = np.nan_to_num(np.asarray(B, dtype=np.float64)[ymin:ymax, xmin:xmax],
                          nan=0.0, posinf=0.0, neginf=0.0)
    pix_conf = _luminance_snr_conf(g_slice, valid_col)
    valid_frac = float((disk & valid_col).sum()) / max(1, int(disk.sum()))
    conf = float(np.clip(pix_conf[disk].mean(), 0.0, 1.0)) if disk.any() else 0.0
    if valid_frac < V2_VALID_FRAC_MIN or conf < V2_SNR_ABSTAIN:
        colour[6] = conf
        colour[7] = 1.0
    else:
        for base, mask in ((0, inner & valid_col), (2, outer & valid_col)):
            if not mask.any():
                mask = disk & valid_col
            if mask.any():
                colour[base] = float(A_arr[mask].mean())
                colour[base + 1] = float(B_arr[mask].mean())
        vm = disk & valid_col
        if vm.any():
            colour[4] = float(A_arr[vm].std())
            colour[5] = float(B_arr[vm].std())
        colour[6] = conf
        colour[7] = 0.0

    # ---------------- SURFACE v2: log-luminance DoG, brightness only
    surface = np.zeros(dims["SURFACE"], dtype=np.float64)
    if v2_surface_maps is None and view_precomputed is not None:
        # [Build F3 / #8] masked per-view DoG bands, sliced -- no per-Place
        # re-filtering.  (A caller-supplied `v2_surface_maps` still wins.)
        maps_local = tuple(np.asarray(m, dtype=np.float64)[ymin:ymax, xmin:xmax]
                           for m in view_precomputed["surface_maps"])
    elif v2_surface_maps is None:
        #: [Build O fallback] no precompute supplied (direct caller):
        #: unmasked DoG bands from grey -- the legacy behaviour, kept
        #: only so this branch can never crash on a missing precompute.
        _lg_f = np.log(np.maximum(grey, 0.0) + V2_LOG_EPS)
        _sig_f = max(1.0, float(support_r) * SMOOTH_SIGMA_FRAC)
        _b1_f = _gf(_lg_f, sigma=_sig_f)
        _b2_f = _gf(_lg_f, sigma=2.0 * _sig_f)
        _b3_f = _gf(_lg_f, sigma=4.0 * _sig_f)
        maps_local = tuple(
            np.asarray(m, dtype=np.float64)[ymin:ymax, xmin:xmax]
            for m in (np.abs(_lg_f - _b1_f), np.abs(_b1_f - _b2_f),
                      np.abs(_b2_f - _b3_f)))
    else:
        maps_local = tuple(np.asarray(m, dtype=np.float64)[ymin:ymax, xmin:xmax]
                           for m in v2_surface_maps)
    for k in range(3):
        mk = np.nan_to_num(maps_local[k], nan=0.0, posinf=0.0, neginf=0.0)
        surface[k] = float(mk[use_disk].mean()) if use_disk.any() else 0.0
    if use_disk.any():
        surface[3] = float(np.nan_to_num(log_lum_s[use_disk]).std())
        # brightness-only directionality (log-luminance tensor, never colour)
        gxd, gyd = gx_lg[use_disk], gy_lg[use_disk]
        jxx_s = float(np.mean(gxd * gxd))
        jyy_s = float(np.mean(gyd * gyd))
        jxy_s = float(np.mean(gxd * gyd))
        tr_s = jxx_s + jyy_s
        if tr_s > 1e-12:
            c2 = (jxx_s - jyy_s) / tr_s
            s2 = 2.0 * jxy_s / tr_s
            surface[4] = float(c2 * math.cos(2.0 * phi) + s2 * math.sin(2.0 * phi))
            surface[5] = float(-c2 * math.sin(2.0 * phi) + s2 * math.cos(2.0 * phi))
            surface[6] = float(min(1.0, math.hypot(c2, s2)))
        ef = np.nan_to_num(maps_local[0][use_disk], nan=0.0, posinf=0.0, neginf=0.0)
        if ef.size:
            mu, sd = float(ef.mean()), float(ef.std())
            surface[7] = float(sd)
            surface[8] = float(np.percentile(ef, 90))
            #: [Build F2] continuous patchiness fraction (soft indicator) so
            #: quantisation of exposure does not flip discrete bin counts.
            z_patch = (ef - mu) / max(sd, 1e-6)
            surface[9] = float(np.mean(1.0 / (1.0 + np.exp(
                -np.clip(z_patch - 1.0, -30.0, 30.0)))))

    # ---------------- STRUCTURE v2: strictly non-local contour layout
    # Uses raw log-luminance gradient (neighbour support only) and pixels
    # strictly beyond BOUNDARY's disk r, in canonical frame relative to
    # the object centroid ray; normalised layout, no self-position term.
    structure = np.zeros(dims["STRUCTURE"], dtype=np.float64)
    #: raw log-luminance gradient (shadow/clipped pixels replaced by the
    #: smoothed plane in the precompute) -- sliced, not recomputed
    gx_raw = view_precomputed["gx_raw"][ymin:ymax, xmin:xmax]
    gy_raw = view_precomputed["gy_raw"][ymin:ymax, xmin:xmax]
    mag_raw = np.hypot(gx_raw, gy_raw)
    ann = (rr > r_in) & (rr <= r_nl) & valid_grad
    #: [Part 2C-STR] coverage floor: a STRUCTURE histogram over a
    #: handful of annulus pixels (tiny/edge-clipped disks) is noise
    #: dressed as layout -- require >= 25% of the annulus measured
    #: before voting; below that the channel stays zeros (abstain
    #: semantics, same as an empty annulus).
    _ann_total = float(((rr > r_in) & (rr <= r_nl)).sum())
    _ann_cov = (float(ann.sum()) / _ann_total
                if _ann_total > 0 else 0.0)
    #: [Structure coverage] highlight dominance: when most of the
    #: annulus is clipped-highlight (valid_grad False), the remaining
    #: votes describe the highlight's silhouette edge, not object
    #: layout -- the coverage floor above already abstains there.
    if fg_mask is not None:
        #: [Build Q opt-in] foreground-gated STRUCTURE: only mask pixels
        #: vote in the non-local annulus.  None (default) is untouched.
        ann = ann & np.asarray(fg_mask, dtype=bool)[ymin:ymax, xmin:xmax]
    if ann.any() and _ann_cov >= 0.25 and float(mag_raw[ann].sum()) > 1e-12:
        #: [Build F3 / #8] stable reference angle (frame_angle fallback
        #: for r_norm ~ 0 Places) + circular soft binning in BOTH sector
        #: and ring so quantisation jitter cannot flip hard bins.
        ref = _structure_ref_angle(place)
        ang_pos = (np.arctan2(dy, dx) - ref) % TWO_PI
        _mag_ann = np.maximum(mag_raw[ann], 0.0)
        #: [Part 2C-STR] background/highlight dominance cap: clip the
        #: per-pixel vote at the annulus 90th percentile so one huge
        #: background edge cannot own the whole histogram.
        _cap = float(np.percentile(_mag_ann, 90.0)) if _mag_ann.size else 0.0
        wgt = np.minimum(_mag_ann, _cap) ** 2 if _cap > 0 else _mag_ann ** 2
        spos = (ang_pos[ann] / TWO_PI * 8.0) % 8.0
        si0 = np.floor(spos).astype(int) % 8
        sf = spos - np.floor(spos)
        span = max(r_nl - r_in, 1e-9)
        rpos = np.clip((rr[ann] - r_in) / span * 3.0, 0.0, 2.999999)
        ri0 = np.floor(rpos).astype(int)
        rf = rpos - ri0
        hist = np.zeros(24, dtype=np.float64)
        for dr, wr in ((0, 1.0 - rf), (1, rf)):
            for ds, ws in ((0, 1.0 - sf), (1, sf)):
                idx = np.clip(ri0 + dr, 0, 2) * 8 + ((si0 + ds) % 8)
                hist += np.bincount(idx, weights=wgt * wr * ws,
                                    minlength=24).astype(float)
        tot = float(hist.sum())
        if tot > 1e-12:
            structure[:] = hist / tot
    b_out = tuple(float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
                  for v in boundary)
    c_out = tuple(float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
                  for v in colour)
    s_out = tuple(float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
                  for v in surface)
    st_out = tuple(float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
                   for v in structure)
    return PlaceReadouts(place.place_id, b_out, c_out, s_out, st_out)


def _readouts_for(*, place: Place, grey, grad_mag, L, A, B, act_map,
                  g, gids, nodes, graph_pts, dense_pts,
                  support_r: float, pool_mode: str = "point",
                  support_extent=None,
                  coarse_L=None, coarse_chroma=None,
                  side_ids=None, side_pts=None,
                  gx=None, gy=None, shade_grad=None,
                  view_precomputed=None,
                  bright_uniform_border: bool = False,
                  boundary_orient_mode: str = "hist8",
                  boundary_flag_mode: str = "soft",
                  separate_border_own: bool = False,
                  surface_lum_only: bool = True,
                  structure_mode: str = "canonical_moments",
                  canonical_orientation: float = 0.0,
                  descriptor_version: str = CT.DEFAULT_DESCRIPTOR_VERSION,
                  v2_surface_maps=None, v2_log_grey=None, rgb=None,
                  precomputed_flags=None,
                  fg_mask=None) -> PlaceReadouts:
    if descriptor_version not in CT.DESCRIPTOR_VERSIONS:
        raise ValueError("unknown descriptor_version %r" % (descriptor_version,))
    if descriptor_version == "v2":
        return _readouts_v2_for(
            place=place, grey=grey, grad_mag=grad_mag, L=L, A=A, B=B,
            gx=gx, gy=gy, support_r=support_r,
            support_extent=support_extent, structure_mode=structure_mode,
            canonical_orientation=canonical_orientation,
            v2_surface_maps=v2_surface_maps, v2_log_grey=v2_log_grey,
            rgb=rgb, precomputed_flags=precomputed_flags,
            view_precomputed=view_precomputed,
            bright_uniform_border=bright_uniform_border,
            fg_mask=fg_mask)
    if len(nodes) != len(dense_pts):
        #: [v2 fix] dense_pts and nodes must be the same filtered population
        #: (the old code passed core-filtered nodes with unfiltered points).
        raise ValueError("nodes (%d) and dense_pts (%d) length mismatch"
                         % (len(nodes), len(dense_pts)))
    x0, y0 = place.anchor
    phi = place.frame_angle
    ring_i, sect_j, (dxs, dys) = _polar_offsets(phi)
    xs = x0 + dxs * support_r
    ys = y0 + dys * support_r
    n24 = N_RINGS * N_SECTORS
    area_r = 0.35 * support_r / N_RINGS

    def _pool(arr: np.ndarray) -> np.ndarray:
        if pool_mode == "area":
            return _sample_area(arr, xs, ys, area_r)
        return _sample(arr, xs, ys)

    # BOUNDARY: 24 sector gradient densities + corner + junction + SIGNED
    # figure-side border ownership + the stored scale-normalized curvature.
    boundary = np.zeros(BOUNDARY_DIM, dtype=np.float64)
    #: [Finding E] scale-normalized contrast: raw per-pixel gradient
    #: magnitude scales as 1/extent (the same object blurred over 2x the
    #: pixels halves it), so it is multiplied by extent -- dimensionless
    #: and consistent with curvature_norm's extent scaling in slot 27.
    boundary[:n24] = _pool(grad_mag) * float(place.extent)
    if precomputed_flags is not None:
        flags = precomputed_flags
    else:
        near_ids = [gids[k] for k in np.flatnonzero(
            _near_mask(graph_pts, x0, y0, support_r))]
        if side_pts is not None and len(side_pts) and side_ids:
            near_ids.extend(u for u, k in zip(side_ids,
                                              _near_mask(side_pts, x0, y0,
                                                         support_r)) if k)
        flags = _graph_flags(g, near_ids, flag_mode=boundary_flag_mode,
                             separate_border_own=separate_border_own,
                             place_xy=(float(x0), float(y0)),
                             support_r=support_r)
    boundary[n24] = flags["corner"]
    boundary[n24 + 1] = flags["junction"]
    boundary[n24 + 2] = flags["border_own"]
    boundary[n24 + 3] = place.curvature_norm
    #: [v2.1] junction type split: T = occlusion boundary, Y/L/ARROW =
    #: 3D-vertex / corner-in-depth cue (kept alongside the all-junction slot).
    boundary[n24 + 4] = flags["t_junction"]
    boundary[n24 + 5] = flags["vertex_junction"]
    #: [v2.2] end-stopped contour termination presence.
    boundary[n24 + 6] = flags["termination"]
    #: [v2.2] 8-bin axial oriented-energy histogram (slots 31..38), rotated
    #: into the Place's directed frame exactly like the polar sectors.
    boundary[n24 + 7:n24 + 7 + ORIENT_BINS] = _oriented_energy_hist(
        gx, gy, x0, y0, support_r, phi=phi, mode=boundary_orient_mode)

    # COLOUR: interleaved [a0,b0,a1,b1,...] sector pairs (24 x 2 = 48) +
    # nearest dense chroma-EDGE orientation AXIALLY encoded (cos 2theta,
    # sin 2theta, coh; zeros when absent; Finding G) rotated by -2*phi into
    # the Place canonical frame + the anchor's own Lab (L,a,b).
    colour = np.zeros(COLOUR_DIM, dtype=np.float64)
    n48 = n24 * 2
    colour[0:n48:2] = _pool(A)
    colour[1:n48:2] = _pool(B)
    h, w = grey.shape
    ix = int(round(np.clip(x0, 0, w - 1)))
    iy = int(round(np.clip(y0, 0, h - 1)))
    ch_c, ch_s, ch_coh = _nearest_dense_chroma(dense_pts, nodes, x0, y0)
    ch_c2, ch_s2 = math.cos(2.0 * phi), math.sin(2.0 * phi)
    colour[n48] = ch_c * ch_c2 + ch_s * ch_s2
    colour[n48 + 1] = -ch_c * ch_s2 + ch_s * ch_c2
    colour[n48 + 2] = ch_coh
    #: [audit 1D] lightly smoothed (3x3 box) anchor Lab: a single pixel
    #: is noisy for colour_continues/contrast_step decisions downstream.
    colour[n48 + 3:n48 + 6] = (_box_mean(L, ix, iy),
                               _box_mean(A, ix, iy),
                               _box_mean(B, ix, iy))
    #: [v2.1] coarse low-frequency colour summary (sigma = support_r / 2):
    #: L* mean, L* contrast (std over the 24 sites) and coarse chroma mean.
    if coarse_L is None:
        coarse_L = L
    if coarse_chroma is None:
        coarse_chroma = np.hypot(np.asarray(A, dtype=np.float64),
                                 np.asarray(B, dtype=np.float64))
    cl = _pool(np.asarray(coarse_L, dtype=np.float64))
    cc = _pool(np.asarray(coarse_chroma, dtype=np.float64))
    colour[n48 + 6] = float(cl.mean())
    colour[n48 + 7] = float(cl.std())
    colour[n48 + 8] = float(cc.mean())

    # SURFACE: 24 sector dense-activity + roughness + isotropy + mean
    # activity + mean coh + mean cos2phi + mean sin2phi (M4: slot names as
    # built).  The (cos 2phi, sin 2phi) pair is the double-angle fold /
    # chroma-edge orientation rotated by -2*frame_angle into the canonical frame.
    surface = np.zeros(SURFACE_DIM, dtype=np.float64)
    sc2, ss2 = math.cos(2.0 * phi), math.sin(2.0 * phi)
    if act_map is not None:
        surface[:n24] = _pool(act_map)
        mean = float(surface[:n24].mean())
        surface[n24] = float(np.clip(surface[:n24].std()
                                     / (abs(mean) + RGH_FLOOR), 0.0, 50.0))
    near_d = _near_mask(dense_pts, x0, y0, support_r)
    thetas = [float(n.theta) for n, nd in zip(nodes, near_d) if nd]
    cohs = [float(n.coh) for n, nd in zip(nodes, near_d) if nd]
    if surface_lum_only and gx is not None and gy is not None:
        h_g, w_g = grey.shape
        ix = int(round(np.clip(x0, 0, w_g - 1)))
        iy = int(round(np.clip(y0, 0, h_g - 1)))
        r_box = max(1, int(round(support_r / 2.0)))
        y_min, y_max = max(0, iy - r_box), min(h_g, iy + r_box + 1)
        x_min, x_max = max(0, ix - r_box), min(w_g, ix + r_box + 1)
        jxx = float(np.mean(gx[y_min:y_max, x_min:x_max] ** 2))
        jyy = float(np.mean(gy[y_min:y_max, x_min:x_max] ** 2))
        jxy = float(np.mean(gx[y_min:y_max, x_min:x_max] * gy[y_min:y_max, x_min:x_max]))
        tr = jxx + jyy
        if tr > 1e-12:
            c2 = (jxx - jyy) / tr
            s2 = 2.0 * jxy / tr
            strength = min(1.0, math.hypot(c2, s2))
            surface[n24 + 1] = float(np.clip(1.0 - strength, 0.0, 1.0))
            surface[n24 + 2] = float(tr)
            surface[n24 + 3] = strength
            surface[n24 + 4] = c2 * sc2 + s2 * ss2
            surface[n24 + 5] = -c2 * ss2 + s2 * sc2
        else:
            surface[n24 + 1] = 1.0
    elif thetas:
        #: [AUDIT 3] axial fold phase CIRCULAR: the mean of (cos 2phi, sin
        #: 2phi) over nearby dense orientations -- no wrap-around at the
        #: 0/pi seam (raw radians averaged across it would).
        c2 = float(np.mean(np.cos(2.0 * np.asarray(thetas))))
        s2 = float(np.mean(np.sin(2.0 * np.asarray(thetas))))
        strength = math.hypot(c2, s2)                    # axial vector strength
        #: [v2.1] shrink by n/(n + ISOTROPY_SHRINK): one noisy node cannot
        #: force isotropy to 0.0.
        n_th = float(len(thetas))
        strength *= n_th / (n_th + ISOTROPY_SHRINK)
        surface[n24 + 1] = float(np.clip(1.0 - strength, 0.0, 1.0))   # isotropy
        acts = [float(n.activity) for n, nd in zip(nodes, near_d) if nd]
        surface[n24 + 2] = float(np.mean(acts)) if acts else 0.0
        surface[n24 + 3] = float(np.mean(cohs))
        #: canonical-frame double-angle orientation (-2*frame_angle)
        surface[n24 + 4] = c2 * sc2 + s2 * ss2             # canonical cos 2th
        surface[n24 + 5] = -c2 * ss2 + s2 * sc2            # canonical sin 2th
    else:
        surface[n24 + 1] = 1.0                            # no structure: isotropic
        #: fold slots stay 0.0 -- the absent sentinel (no direction claimed)

    # SURFACE [v2.2]: smooth-shading gradient magnitude + direction in the
    # Place's directed frame (slots 30..32), from the coarse L* gradient.
    if shade_grad is not None:
        sgx, sgy = shade_grad
        mx = float(np.mean(_pool(np.asarray(sgx, dtype=np.float64))))
        my = float(np.mean(_pool(np.asarray(sgy, dtype=np.float64))))
        cf, sf = math.cos(phi), math.sin(phi)
        lx = mx * cf + my * sf
        ly = -mx * sf + my * cf
        q = math.hypot(lx, ly)
        surface[n24 + 6] = q * float(place.extent)
        if q > 1e-12:
            surface[n24 + 7] = lx / q
            surface[n24 + 8] = ly / q

    # STRUCTURE: normalized object-centered position + local landmark density
    # + elongation.  [v2.2] slot 3 is the fraction of the view's graph/side-car
    # nodes lying inside this Place's support disk: len(loc) / N_total.  This
    # varies smoothly in [0, 1] even on dense ETH-80 patches (median ~123
    # nodes, where 1 - exp(-n) pegged at 1.0) and is NOT the tautological
    # fixed fraction of support_r.
    structure = np.zeros(STRUCTURE_DIM, dtype=np.float64)
    structure[0] = place.r_norm
    if structure_mode == "canonical_moments":
        th_canon = 2.0 * (place.theta - canonical_orientation)
        structure[1] = math.cos(th_canon)
        structure[2] = math.sin(th_canon)
    else:
        structure[1] = math.cos(place.theta)
        structure[2] = math.sin(place.theta)
    loc_all = graph_pts
    if side_pts is not None and len(side_pts):
        loc_all = np.vstack([graph_pts, side_pts]) if len(graph_pts) \
            else np.asarray(side_pts, dtype=np.float64)
    loc = loc_all[_near_mask(loc_all, x0, y0, support_r)]
    n_total_view = len(graph_pts) + (len(side_pts) if side_pts is not None
                                     else 0)
    if n_total_view >= 1:
        structure[3] = float(np.clip(len(loc) / float(n_total_view),
                                     0.0, 1.0))
    if len(loc) >= 2:
        if len(loc) >= 3:
            cov = np.cov((loc - loc.mean(axis=0)).T)
            ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
            structure[4] = float(np.clip(
                1.0 - (ev[1] / ev[0] if ev[0] > 1e-12 else 1.0), 0.0, 1.0))
    # Local organization: directional dispersion and radial alignment of
    # neighboring landmarks, not photometric or contour-energy histograms.
    offsets = loc - np.array([x0, y0])
    radii = np.linalg.norm(offsets, axis=1)
    valid = radii > 1e-6
    if np.count_nonzero(valid) >= 2:
        directions = offsets[valid] / radii[valid, None]
        structure[5] = np.clip(1.0 - np.linalg.norm(directions.mean(axis=0)), 0, 1)
        radial = np.array([math.cos(place.theta), math.sin(place.theta)])
        structure[6] = np.mean((directions @ radial) ** 2)
    return PlaceReadouts(place_id=place.place_id, boundary=tuple(boundary),
                         colour=tuple(colour), surface=tuple(surface),
                         structure=tuple(structure))


def _near_mask(pts: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    if not len(pts):
        return np.zeros(0, dtype=bool)
    return np.hypot(pts[:, 0] - x, pts[:, 1] - y) <= r


def _sidecar_positions(g) -> Tuple[List[int], np.ndarray]:
    """[v2.2] Higher-tier detection positions as a READ-ONLY side-car.

    Reads ``g.node_positions`` (every graph node's minted (x, y), populated by
    ``graph.build.build_graph`` from the ConceptGraph position map).  Never
    touches ``g.subgraph.anchor_of_node`` or any Stage 4/5 output.  Returns
    ``(sorted node ids, (N, 2) points)`` for every node with a finite
    position; an empty list/array when the graph carries no side-car.
    """
    raw = getattr(g, "node_positions", None) or {}
    sigs = getattr(g, "sigs", None)
    ids: List[int] = []
    pts: List[Tuple[float, float]] = []
    for u in sorted(raw, key=lambda k: int(k)):
        #: [v2.2 fix] pruned/stale ConceptGraph positions without a graph
        #: signature are skipped, so they never enter candidates as "sample".
        if sigs is not None and int(u) not in sigs:
            continue
        p = raw[u]
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            ids.append(int(u))
            pts.append((x, y))
    arr = (np.asarray(pts, dtype=np.float64).reshape(-1, 2) if pts
           else np.zeros((0, 2), dtype=np.float64))
    return ids, arr


def _presence(count: int) -> float:
    """[v2.2] Bounded saturated presence in [0, 1): 1 - exp(-count).

    Replaces the sparse-landmark fraction count/all_nodes, whose denominator
    was dominated by the dense field (a single corner read ~0.008 and never
    reached the old 0.25 trigger).
    """
    return float(1.0 - math.exp(-max(int(count), 0)))


def _graph_flags(g, near_ids: Sequence[int], *,
                 flag_mode: str = "kernel",
                 separate_border_own: bool = False,
                 place_xy: Optional[Tuple[float, float]] = None,
                 support_r: Optional[float] = None) -> Dict[str, float]:
    """Bounded corner/junction/termination presence + T/3D-vertex presence
+ SIGNED border ownership (M6).

    ``border_own`` is the strength-weighted MEAN signed ownership scalar of
    nearby BORDER_OWNERSHIP detections, decoded exactly as
    ``perception.ownership.ownership_signed`` does from the second quantized
    slot ``(bin + 0.5) / 8 * 2 - 1`` in [-1, 1].

    Exact convention (verified against perception/ownership.py and
    lenses/v2.py): the scalar is ENTITY-vs-NEIGHBOUR ownership of that
    detection (+1 = the detection's own entity/alpha is the figure side,
    -1 = its named neighbour in rho is the figure side), NOT a bearing in
    the Place's radial frame.  The signed bins are therefore the SAME
    scalar convention for every detection regardless of travel orientation,
    so averaging is well defined; strength weights (slot 3 bin centre) keep
    weak detections from dominating.  Opposite-valued detections legitimately
    cancel toward 0 (ambiguous/conflicting ownership).  0.0 = no detection
    nearby (absent sentinel).  This replaces the old unsigned PRESENCE
    fraction that made the figure-ground sign unrecoverable from readouts.

    [Finding F] ``corner`` reads ``class_ in {CORNER, CORNERPOINT}`` from
    the signature slots; those classes come from ``lenses.corner_lens``
    (wired by the graph writer), NOT from the Contour/Curve
    lenses, so a legitimate 0 stays 0.

    [v2.1 audit] junction SUBTYPE (T occlusion vs Y/L/Arrow 3D vertex) is
    read from ``s[0]`` = ``Detection.k``, because ``lenses/v2.py`` keeps
    the signature class_ as "JUNCTION" and carries the family in ``k``.
    ``s[1].class_`` is only a fallback for generic/synthetic signatures.
    """
    counts = {"corner": 0, "junction": 0, "border_own": 0, "n": 0,
              "bo_w": 0.0, "bo_sum": 0.0,
              "t_junction": 0, "vertex_junction": 0, "termination": 0}
    for u in near_ids:
        s = g.sigs.get(int(u))
        if s is None:
            continue
        counts["n"] += 1
        #: s = (Detection.k, TypedSignature): graph sigs store the lens NAME
        #: in s[0] (lenses/v2.py writes "T", "Y", "L", "Arrow", "Corner"
        #: as k, while s[1].class_ stays "JUNCTION" -- signature untouched).
        raw_k = str(s[0]).upper() if len(s) > 0 and s[0] is not None else ""
        cls = (str(getattr(s[1], "class_", "")).upper()
               if len(s) > 1 and s[1] is not None else "")
        #: family/corner/junction counts stay class_-based (backward compat:
        #: JunctionLens k="Corner" is still counted as junction, not corner).
        fam = _family(cls)
        if fam == "corner":
            counts["corner"] += 1
        elif fam == "junction":
            counts["junction"] += 1
        #: [v2.1 audit] subtype comes from Detection.k (s[0]); fall back to
        #: class_ only for generic/synthetic signatures that lack a subtype
        #: in k (e.g. older synthetic inputs with class_="T" etc.).
        subtype = raw_k if raw_k in (
            "T", "TJUNCTION", "Y", "L", "ARROW", "YJUNCTION",
            "LJUNCTION", "CORNER", "CORNERPOINT") else cls
        if subtype in ("T", "TJUNCTION"):
            counts["t_junction"] += 1
        elif subtype in ("Y", "L", "ARROW", "YJUNCTION", "LJUNCTION"):
            counts["vertex_junction"] += 1
        #: [v2.2] end-stopped / contour-termination cue (optional kind).
        if cls in ("ENDSTOPPED", "ENDSTOPPEDCELL") or raw_k in (
                "ENDSTOPPED", "ENDSTOPPEDCELL", "ENDSTOP"):
            counts["termination"] += 1
        if cls == "BORDER_OWNERSHIP":
            q = tuple(getattr(s[1], "quantized", ()) or ())
            if len(q) >= 2:
                signed = (float(q[1]) + 0.5) / 8.0 * 2.0 - 1.0
                strength = ((float(q[3]) + 0.5) / 8.0
                            if len(q) >= 4 else 1.0)
                counts["bo_sum"] += signed * strength
                counts["bo_w"] += strength
    #: [Build C1] observation-owned junction geometry side-cars.  The graph
    #: minted T-junction contact points and Y/L/ARROW vertex junctions are
    #: read-only positions (not anchor_of_node entries); count the ones whose
    #: contact lies inside this Place's support disk.  Existing synthetic
    #: callers omit place_xy/support_r and keep the signature-only counts.
    if place_xy is not None and support_r is not None:
        sr = float(support_r)
        if math.isfinite(sr) and sr >= 0.0:
            px, py = float(place_xy[0]), float(place_xy[1])
            for rec in getattr(g, "t_junction_positions", ()) or ():
                try:
                    tx, ty = float(rec[0]), float(rec[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if (math.isfinite(tx) and math.isfinite(ty)
                        and math.hypot(tx - px, ty - py) <= sr):
                    counts["t_junction"] += 1
                    counts["junction"] += 1
            for rec in getattr(g, "vertex_junction_positions", ()) or ():
                try:
                    subtype = str(rec[0]).upper()
                    vx, vy = float(rec[1]), float(rec[2])
                except (TypeError, ValueError, IndexError):
                    continue
                if subtype not in ("Y", "L", "ARROW"):
                    continue
                if (math.isfinite(vx) and math.isfinite(vy)
                        and math.hypot(vx - px, vy - py) <= sr):
                    counts["vertex_junction"] += 1
                    counts["junction"] += 1
    bw = counts["bo_w"]
    def _pres(cnt: int) -> float:
        if flag_mode == "soft":
            return float(1.0 - math.exp(-0.25 * max(int(cnt), 0)))
        return _presence(cnt)
    if separate_border_own:
        bo_val = ((counts["bo_sum"] / bw + 2.0) / 3.0) if bw > 1e-12 else 0.0
    else:
        bo_val = (counts["bo_sum"] / bw) if bw > 1e-12 else 0.0
    return {"corner": _pres(counts["corner"]),
            "junction": _pres(counts["junction"]),
            "t_junction": _pres(counts["t_junction"]),
            "vertex_junction": _pres(counts["vertex_junction"]),
            "termination": _pres(counts["termination"]),
            "border_own": bo_val}


def _oriented_energy_hist(gx, gy, x: float, y: float, support_r: float,
                          n_bins: int = ORIENT_BINS, *,
                          phi: float = 0.0,
                          mode: str = "hist8") -> np.ndarray:
    """[v2.2] Compact axial oriented-energy histogram over the Place support.

    Samples every pixel inside the support disk, bins the AXIAL gradient
    orientation (mod pi) into ``n_bins`` and weights by gradient magnitude.
    ``phi`` rotates the gradient orientation into the Place's DIRECTED frame
    (``ang = (atan2(gy, gx) - phi) % pi``), so rotating the object rotates the
    histogram with it instead of moving all energy to other bins.  The bins
    sum to 1 when any energy is present, else all zero (absent sentinel).

    ``mode="fourier"`` computes rotation-invariant angular Fourier magnitudes
    |sum E_m e^{i 2 k theta_m}| for k=1..4 in slots 0..3 (zeros elsewhere).
    """
    out = np.zeros(int(n_bins), dtype=np.float64)
    if gx is None or gy is None:
        return out
    h, w = gx.shape[:2]
    r = max(float(support_r), 0.5)
    x0 = max(0, int(math.floor(x - r)))
    x1 = min(w, int(math.ceil(x + r)) + 1)
    y0 = max(0, int(math.floor(y - r)))
    y1 = min(h, int(math.ceil(y + r)) + 1)
    if x1 <= x0 or y1 <= y0:
        return out
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    if not mask.any():
        return out
    gxm = np.asarray(gx[y0:y1, x0:x1], dtype=np.float64)[mask]
    gym = np.asarray(gy[y0:y1, x0:x1], dtype=np.float64)[mask]
    mag = np.hypot(gxm, gym)
    total = float(mag.sum())
    if total <= 1e-12:
        return out
    if mode == "fourier":
        ang = np.arctan2(gym, gxm) % math.pi
        for k in range(1, min(5, int(n_bins) + 1)):
            c_k = float(np.sum(mag * np.cos(2.0 * k * ang)))
            s_k = float(np.sum(mag * np.sin(2.0 * k * ang)))
            out[k - 1] = math.hypot(c_k, s_k) / total
        return out
    ang = (np.arctan2(gym, gxm) - float(phi)) % math.pi
    idx = np.clip((ang / math.pi * int(n_bins)).astype(np.int64),
                  0, int(n_bins) - 1)
    hist = np.bincount(idx, weights=mag, minlength=int(n_bins)).astype(float)
    return hist / total


def _nearest_dense_chroma(dense_pts: np.ndarray, nodes, x: float,
                          y: float) -> Tuple[float, float, float]:
    """[Finding G] AXIAL chroma-EDGE orientation, double-angle encoding:
    ``(cos 2*theta_c, sin 2*theta_c, coherence)``.  This is the local chroma
    edge orientation (not a hue angle); it is rotated into the Place frame by
    the caller.

    ``perception/local_difference`` emits ``theta_c_c`` as an axial angle in
    ``[0, pi)`` (``0.5 * atan2(...) % pi`` -- an orientation LINE has no
    head).  Encoding it with ``(cos theta, sin theta)`` treated it as a
    directed angle: the 0/pi seam produced a false sign flip, and the hue
    histogram downstream could only ever fill half its bins.  The doubled
    angle lives on the 2*pi-periodic double cover, so the seam is smooth.
    ``(0, 0, 0)`` when no chroma exists (absent sentinel)."""
    if not len(dense_pts) or not len(nodes):
        return (0.0, 0.0, 0.0)
    d = np.hypot(dense_pts[:, 0] - x, dense_pts[:, 1] - y)
    k = int(np.argmin(d))
    ch = getattr(nodes[k], "chroma", None)
    if ch is None:
        return (0.0, 0.0, 0.0)
    th = float(ch[0])
    return (math.cos(2.0 * th), math.sin(2.0 * th), float(ch[1]))


# --------------------------------------------------------------------- gates

def active_anchors(path: str,
                   region: Optional[Sequence[float]] = None) -> np.ndarray:
    """The coverage population: in-core graph + dense-field anchors (no mask).

    ``region`` (fovea) filters the population exactly as ``build_place_map``
    does, so coverage at a ROI is measured only against in-ROI anchors.
    """
    from matching.m70.frontend import load_view

    view = load_view(path)
    g, field = view.graph, view.fields.dense
    anchors_u = getattr(g.subgraph, "anchor_of_node", {}) or {}
    graph_pts = np.asarray([(float(a[0]), float(a[1]))
                            for a in anchors_u.values()], dtype=np.float64)
    if region is not None:
        if len(graph_pts):
            graph_pts = graph_pts[_in_region(graph_pts, region)]
    #: [Build C1] mirror build_place_map's pixel-level figure frame whenever
    #: the view supplies one, so gate coverage is measured against the same
    #: active core the builder used.
    fig_map, uniform_border = figure_weight_map(view.fields.image)
    pf = _pixel_figure_frame(view.fields.image, fig_map, uniform_border,
                             region=region)
    if pf is not None:
        centroid, _extent, core_r, _seed = pf
    elif uniform_border and len(graph_pts):
        #: [Audit] mirror build_place_map:992's soft-figure weighted
        #: frame on a uniform border (same fig_map weights), so the
        #: coverage core matches the builder's active core instead of
        #: the unweighted object_frame.
        _fw = np.clip(_sample(fig_map, graph_pts[:, 0], graph_pts[:, 1]),
                      0.0, 1.0)
        centroid, _extent, core_r = _weighted_object_frame(graph_pts, _fw)
    else:
        centroid, _extent, core_r = object_frame(graph_pts)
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
    if mean <= 0.0:
        raise ValueError("mean count must be > 0")
    return float(np.max(np.abs(arr - mean)) / mean)


def map_gates(pm: PlaceMap, anchors: np.ndarray) -> Dict[str, Any]:
    """The Item-2 gate report for one view (coverage, size, dims, frame)."""
    cov = coverage(pm, anchors)
    taus = np.asarray([p.frame_angle for p in pm.places])
    #: [M4] observed dims come from THIS map's readouts (not the contract
    #: dict): a truncated vector is then visible as dims != READOUT_DIMS
    #: instead of being masked by echoing the contract back.
    observed = (dict(pm.readouts[0].dims) if pm.readouts else {})
    expected = (CT.readout_dims_for(CT.descriptor_version_of_readouts(pm.readouts))
                if pm.readouts else READOUT_DIMS)
    return {
        "view_id": pm.view_id,
        "n_places": len(pm.places),
        "coverage": cov,
        "coverage_ok": cov >= COVERAGE_GATE,
        "size_ok": PLACE_MIN <= len(pm.places) <= PLACE_MAX,
        "dims": observed,
        "dims_ok": bool(pm.readouts) and all(r.dims == expected
                                             for r in pm.readouts),
        "frame_directed_ok": bool(np.all((taus >= 0.0) & (taus < TWO_PI))),
    }
