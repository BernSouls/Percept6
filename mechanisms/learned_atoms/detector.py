"""Percept6 Learned Atoms - multi-scale detector (Part 2, spec v11.0).

Pure NumPy/SciPy (OpenCV-free): per v3 radius tier
(``v3_basis.radii_for_shape`` = short_side / {32, 22, 16}) a
Shi-Tomasi corner response on log-luminance (exposure-evened,
matching the placemap gradient convention) + non-maximum
suppression, plus a sparse interior grid (``kind="grid"``,
``is_grid=True`` downstream) covering flat interiors corners
cannot.  No masks anywhere: a ``*mask*`` keyword to any public
entry point raises (fail-closed).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter as _gf
from scipy.ndimage import maximum_filter as _mf
from scipy.spatial import cKDTree

from mechanisms.learned_atoms.v3_basis import radii_for_shape

RESP_ABS_MIN = 1e-6        # log-gradient^2 floor for lam_min
GRID_DEDUPE_FRAC = 0.45    # drop grid pts this close (x r) to a corner


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    radius: float
    kind: str            # "harris" | "grid"
    response: float      # Shi-Tomasi lam_min (0.0-ish for grid pts)


def _log_grey(grey) -> np.ndarray:
    arr = np.asarray(grey)
    if arr.ndim != 2:
        raise ValueError("grey must be a 2D plane, got shape %r"
                         % (arr.shape,))
    g = arr.astype(np.float64)
    if not np.all(np.isfinite(g)):
        raise ValueError("grey contains non-finite values")
    # scale by DTYPE first [audit]: integer data is 0..255 by
    # convention — an ultra-dark uint8 frame (max == 1) must not be
    # misread as float [0, 1].  Float data above 1.5 keeps the legacy
    # 0..255-float interpretation.
    if np.issubdtype(arr.dtype, np.integer):
        g = g / 255.0
    elif g.size and float(g.max()) > 1.5:
        g = g / 255.0
    return np.log(np.maximum(g, 1e-3))


def _shi_tomasi(lg: np.ndarray, radius: float) -> np.ndarray:
    """lam_min of the structure tensor at this tier's scale."""
    r = float(radius)
    sig_g = max(1.0, r / 8.0)          # gradient smoothing
    sig_i = max(1.5, 0.4 * r)          # tensor integration
    sm = _gf(lg, sigma=sig_g)
    gy, gx = np.gradient(sm)
    jxx = _gf(gx * gx, sigma=sig_i)
    jyy = _gf(gy * gy, sigma=sig_i)
    jxy = _gf(gx * gy, sigma=sig_i)
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    return 0.5 * ((jxx + jyy) - disc)


def _corners(resp: np.ndarray, radius: float, margin: int,
             response_rel: float, max_points: int,
             nms_frac: float) -> List[Tuple[int, int, float]]:
    h, w = resp.shape
    interior = resp[margin:h - margin:2, margin:w - margin:2] \
        if h > 2 * margin and w > 2 * margin else resp[::2, ::2]
    if interior.size == 0:
        return []
    robust_max = float(np.percentile(interior, 99.9))
    thr = max(RESP_ABS_MIN, response_rel * robust_max)
    work = resp.copy()
    work[:margin] = -np.inf
    work[h - margin:] = -np.inf
    work[:, :margin] = -np.inf
    work[:, w - margin:] = -np.inf
    win = int(round(2.0 * nms_frac * float(radius)))
    win = max(3, win | 1)
    keep = (work == _mf(work, size=win, mode="nearest")) & (work >= thr)
    ys, xs = np.nonzero(keep)
    if ys.size == 0:
        return []
    vals = work[ys, xs]
    if vals.size > max_points:
        top = np.argpartition(vals, -max_points)[-max_points:]
        ys, xs, vals = ys[top], xs[top], vals[top]
    order = np.argsort(-vals, kind="stable")
    return [(int(xs[i]), int(ys[i]), float(vals[i])) for i in order]


def _grid(shape, radius: float, margin: int,
          spacing_frac: float) -> List[Tuple[int, int]]:
    h, w = int(shape[0]), int(shape[1])
    spacing = max(6.0, float(spacing_frac) * float(radius))
    x0 = margin + 0.5 * spacing
    y0 = margin + 0.5 * spacing
    xs = np.arange(x0, w - margin, spacing)
    ys = np.arange(y0, h - margin, spacing)
    if xs.size == 0 or ys.size == 0:
        return []
    return [(int(round(float(x))), int(round(float(y))))
            for y in ys for x in xs
            if margin <= round(float(x)) < w - margin
            and margin <= round(float(y)) < h - margin]


def detect_by_tier(grey, radii: Optional[Sequence[float]] = None, *,
                   max_points_per_tier: int = 700,
                   grid_spacing_frac: float = 1.25,
                   response_rel: float = 0.01,
                   nms_frac: float = 0.75,
                   border_pad: int = 4,
                   **kw) -> Dict[float, List[Detection]]:
    """Detections per tier radius: Shi-Tomasi corners + interior grid."""
    _reject_mask_kwargs(kw)
    lg = _log_grey(grey)
    shape = lg.shape
    tiers = tuple(float(r) for r in (radii if radii is not None
                                     else radii_for_shape(shape)))
    out: Dict[float, List[Detection]] = {}
    for r in tiers:
        margin = int(np.ceil(r)) + int(border_pad)
        resp = _shi_tomasi(lg, r)
        corners = _corners(resp, r, margin, response_rel,
                           int(max_points_per_tier), nms_frac)
        dets = [Detection(float(x), float(y), r, "harris", float(v))
                for (x, y, v) in corners]
        grid = _grid(shape, r, margin, grid_spacing_frac)
        if dets and grid:
            tree = cKDTree(np.array([(d.x, d.y) for d in dets]))
            gxy = np.array(grid, dtype=np.float64)
            dist, _ = tree.query(gxy, k=1)
            grid = [g for g, dd in zip(grid, dist)
                    if dd >= GRID_DEDUPE_FRAC * r]
        for (gx_, gy_) in grid:
            dets.append(Detection(float(gx_), float(gy_), r, "grid",
                                  float(resp[gy_, gx_])))
        out[r] = dets
    return out


def detect(grey, radii: Optional[Sequence[float]] = None,
           **kw) -> List[Detection]:
    """All tiers flattened (radius, harris-before-grid, response desc)."""
    by_tier = detect_by_tier(grey, radii, **kw)
    flat: List[Detection] = []
    for r in sorted(by_tier):
        flat.extend(by_tier[r])
    return flat
