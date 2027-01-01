# CONTEXT BUNDLE — 11_learned_atoms

HEAD: e462598243692aee346902f3b7a21322a4ea10cd  (commit date 2027-01-01)

## Owned files (primary ownership)

- `learned_atoms/__init__.py` (11 lines)
- `learned_atoms/detector.py` (165 lines)
- `learned_atoms/fit_artifacts.py` (666 lines)
- `learned_atoms/metric.py` (347 lines)
- `learned_atoms/tracks.py` (1050 lines)
- `learned_atoms/v3_basis.py` (915 lines)
- `learned_atoms/vocab.py` (732 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:learned_atoms/__init__.py`
- block 3: `owned:learned_atoms/detector.py`
- block 4: `owned:learned_atoms/fit_artifacts.py`
- block 5: `owned:learned_atoms/metric.py`
- block 6: `owned:learned_atoms/tracks.py`
- block 7: `owned:learned_atoms/v3_basis.py`
- block 8: `owned:learned_atoms/vocab.py`
- block 9: `ext:channels_placemap/placemap_v2_precompute.py:V2_SHADOW_CONF`
- block 10: `ext:channels_placemap/placemap_v2_precompute.py:V2_SNR_ABSTAIN`
- block 11: `ext:channels_placemap/placemap_v2_precompute.py:V2_VALID_FRAC_MIN`
- block 12: `ext:channels_placemap/placemap_v2_precompute.py:_view_precompute`
- block 13: `ext:similarity_scoring/calibration.py:LLRCurve`
- block 14: `ext:similarity_scoring/calibration.py:fit_evidence`
- block 15: `caller:scripts/analyze_2_5b_phaseE.py:1`
- block 16: `caller:scripts/analyze_2_5b_phaseE.py:80`
- block 17: `caller:scripts/analyze_2_5b_phaseE.py:118`
- block 18: `caller:scripts/build_atoms_fit.py:1`
- block 19: `caller:scripts/build_atoms_fit.py:71`
- block 20: `caller:scripts/build_atoms_fit.py:177`
- block 21: `caller:scripts/diag_atoms_curves.py:1`
- block 22: `caller:scripts/diag_atoms_curves.py:25`
- block 23: `caller:scripts/diag_atoms_curves.py:54`
- block 24: `caller:scripts/make_xray_2_5b.py:25`
- block 25: `caller:scripts/make_xray_2_5b.py:67`
- block 26: `caller:scripts/make_xray_2_5b.py:119`
- block 27: `caller:scripts/mine_atom_tracks.py:1`
- block 28: `caller:scripts/mine_atom_tracks.py:86`
- block 29: `caller:scripts/mine_atom_tracks.py:225`
- block 30: `__PINS__`

### `learned_atoms/__init__.py:1-11`

```python
"""Percept6 Learned Atoms (spec v11.0).

Invariant: this package is DISABLED by default.  ``learned_atoms``
stays False until the frozen build sequence (Prompts 2-6) wires it
in behind explicit gates; the v2 pipeline is untouched and remains
golden-pinned (tests/fixtures/v2_golden.json).
"""

learned_atoms = False

__all__ = ["learned_atoms"]

```

### `learned_atoms/detector.py:1-165`

```python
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

from learned_atoms.v3_basis import radii_for_shape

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

```

### `learned_atoms/fit_artifacts.py:1-666`

```python
"""Percept6 Learned Atoms - FIT artifacts + raw-distance calibration
(Part 2.5a, spec v11.0).

Frozen on the FIT split ONLY (see ``tracks.assign_splits`` /
``assert_split_hygiene``; instance_group isolation is a split-level
property enforced fail-closed before any fitting):

* ``global_mean`` / ``global_spread`` (g_j) per v3 form - per-dim
  location/scale over FIT blocks (valid dims only; spread floored
  relative to |mean| so a constant FIT dim cannot explode dz).
  Global weights are FIXED at 1.0 (no learned per-dim weights in
  2.5a).
* ``READOUT_TEMPERATURE_V3`` (T_c) per form - label-free, fitted by
  bisection on FIT cross-pairs so the mean random-pair agreement
  ``exp(-d_raw / T_c)`` equals e^-1 (the v2 convention).
* ``min_dims_c`` per form (``v3_basis.MIN_DIMS``, frozen).
* ``L_c^raw`` per form - LLR curves over the calibration similarity
  ``sim_cal = 1 / (1 + exp(clip(d_raw / T_c, -60, 60)))`` fitted with
  ``matching.m70.calibration.fit_evidence`` (chance frozen at 0.0).
  A curve ABSTAINS (None) below ``MIN_PAIRS_PER_CURVE`` valid
  positive or negative FIT pairs.

Raw distance (per form): bounded per-dim kernel
``d_raw = mean_{j in V} (1 - exp(-dz_j^2 / T_dim,c))`` with
``V = mask(a) & mask(b)`` and ``dz_j = (a_j - b_j) / g_j``; ``None``
(abstain) when ``|V| < min_dims_c``.  [2.5a audit] the unbounded
mean-dz^2 let one corrupted dim (shadow crossing a ring) sink a
true pair; the bounded kernel (v2's proven per-dim combination)
caps per-dim damage at 1 and closed half the SURFACE dev gap.
``T_dim,c`` is FIT-only label-free (mean FIT-negative kernel
agreement = e^-1, v2 convention).  The invariance similarity is
``sim_inv = exp(-d_raw / T_c)`` (NOT the sigmoid - the sigmoid is
only the calibration input).  Zero masks: any ``*mask*`` keyword to
a public entry point raises (fail-closed).  OpenCV-free.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import learned_atoms.v3_basis as V3
from similarity_scoring.calibration import LLRCurve, fit_evidence

FORMS: Tuple[str, ...] = ("BOUNDARY-full", "BOUNDARY-collapsed",
                          "COLOUR", "SURFACE", "LAYOUT-pol", "LAYOUT-ax")
FORM_CHANNEL: Dict[str, str] = {
    "BOUNDARY-full": "BOUNDARY", "BOUNDARY-collapsed": "BOUNDARY",
    "COLOUR": "COLOUR", "SURFACE": "SURFACE",
    "LAYOUT-pol": "LAYOUT", "LAYOUT-ax": "LAYOUT",
}
#: channel -> candidate forms (two-sided selection picks one)
CHANNEL_FORMS: Dict[str, Tuple[str, ...]] = {
    "BOUNDARY": V3.BOUNDARY_FORMS, "COLOUR": ("COLOUR",),
    "SURFACE": ("SURFACE",), "LAYOUT": V3.LAYOUT_FORMS,
}
RELATION_RAW = "raw"
#: [Part 3] blended-curve relations (vocabulary-mixture distances;
#: separate coarse-only / fine curves, never mixed with L_c^raw).
RELATION_BLEND_COARSE = "blend-coarse"
RELATION_BLEND_FINE = "blend-fine"
BLEND_MODES = ("coarse_only", "fine")
MIN_PAIRS_PER_CURVE = 200

#: [2.5b] diagnostic reporting floor: per-form RAW (pre-curve)
#: TPR@1%FPR must reach this on BOTH held-out splits (dev + test)
#: for a GO verdict in the --full report.  Reporting only -- no
#: production gate consumes it; 0.50 = at least half the positives
#: recovered at a 1% false-positive budget.
REPORT_FLOOR_TPR = 0.50
#: per-dim spread floor: max(std, SPREAD_FLOOR_REL * (1 + |mean|))
SPREAD_FLOOR_REL = 1e-3
SCHEMA = "atoms-fit-v4"  # [1D.5] FORM_DIMS changed (BASIS v6: SURFACE 12, LAYOUT-pol 35, LAYOUT-ax 18, BOUNDARY-full 18, COLOUR 8)


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


# --------------------------------------------------------------- globals
def compute_globals(blocks_by_form: Mapping[str, Iterable[V3.V3Block]],
                    **kw) -> Tuple[Dict[str, Tuple[float, ...]],
                                   Dict[str, Tuple[float, ...]]]:
    """Per-form (global_mean, global_spread) over FIT blocks.

    Only dims valid on a block contribute.  A dim never valid in FIT
    gets mean 0.0 / spread 1.0 (it can only enter a distance if a
    later patch marks it valid on both sides - documented fallback).
    Spread uses ddof=1 and the relative floor above."""
    _reject_mask_kwargs(kw)
    means: Dict[str, Tuple[float, ...]] = {}
    spreads: Dict[str, Tuple[float, ...]] = {}
    for form in FORMS:
        dim = V3.FORM_DIMS[form]
        cols: List[List[float]] = [[] for _ in range(dim)]
        for blk in blocks_by_form.get(form, ()):
            if not blk.valid:
                continue  # [Audit B1] invalid blocks never enter FIT stats
            if (form == "COLOUR"
                    and blk.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
                # [Part 2A3] achromatic blocks (vec ~ 0) would shrink
                # the COLOUR spread toward the shadow-noise floor;
                # they abstain pair-wise anyway, so exclude them
                # from FIT globals entirely.
                continue
            if len(blk.vec) != dim:
                raise ValueError("block for %s has len %d != %d"
                                 % (form, len(blk.vec), dim))
            for j, ok in enumerate(blk.valid_mask):
                if ok:
                    cols[j].append(float(blk.vec[j]))
        mu = np.zeros(dim)
        sd = np.ones(dim)
        for j, vals in enumerate(cols):
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            mu[j] = float(arr.mean())
            s = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            sd[j] = max(s, SPREAD_FLOOR_REL * (1.0 + abs(mu[j])), 1e-12)
        means[form] = tuple(float(v) for v in mu)
        spreads[form] = tuple(float(v) for v in sd)
    return means, spreads


# -------------------------------------------------------------- distance
def dz2_vector(a: V3.V3Block, b: V3.V3Block,
               spread: Sequence[float], min_dims: int,
               **kw) -> Optional[np.ndarray]:
    """Per-dim squared z-distances over V = mask(a) & mask(b), or
    None (abstain) when |V| < min_dims.  ``spread`` is the form's FIT
    global_spread (g_j); global_mean cancels in the difference."""
    _reject_mask_kwargs(kw)
    # [Audit B1] an invalid block (flat BOUNDARY, low-contrast LAYOUT,
    # SNR-abstained COLOUR) carries no measurement, whatever its mask
    # bits say — never scored.
    if not (a.valid and b.valid):
        return None
    # [Audit C5] pair-level achromatic abstention: both sides below
    # the chroma floor carry no COLOUR identity signal (their
    # distance is ~0 to EVERY achromatic patch).  One achromatic
    # side vs a chromatic side is a valid mismatch measurement.
    if (a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
            and b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
        return None
    if len(a.vec) != len(b.vec) or len(a.vec) != len(spread):
        raise ValueError("vec/spread length mismatch: %d / %d / %d"
                         % (len(a.vec), len(b.vec), len(spread)))
    va = np.asarray(a.vec, dtype=np.float64)
    vb = np.asarray(b.vec, dtype=np.float64)
    g = np.asarray(spread, dtype=np.float64)
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))
            and np.all(np.isfinite(g)) and np.all(g > 0.0)):
        raise ValueError("non-finite vec/spread or non-positive spread")
    both = np.array([x and y for x, y in zip(a.valid_mask, b.valid_mask)])
    if int(both.sum()) < int(min_dims):
        return None
    dz = (va - vb) / g
    return dz[both] ** 2


def kernel_distance(dz2: Sequence[float], kernel_temp: float) -> float:
    """Bounded per-dim kernel distance mean_j (1 - exp(-dz2_j / T_dim))
    in [0, 1): 0 = identical, ->1 when every dim disagrees."""
    t = float(kernel_temp)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("kernel_temp must be finite > 0, got %r" % (t,))
    arr = np.asarray(dz2, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("empty dz2 vector")
    return float(np.mean(1.0 - np.exp(-arr / t)))


def raw_distance(a: V3.V3Block, b: V3.V3Block,
                 spread: Sequence[float], min_dims: int,
                 kernel_temp: float = 1.0, **kw) -> Optional[float]:
    """Bounded kernel d_raw over V = mask(a) & mask(b), or None
    (abstain) when |V| < min_dims."""
    _reject_mask_kwargs(kw)
    dz2 = dz2_vector(a, b, spread, min_dims)
    if dz2 is None:
        return None
    return kernel_distance(dz2, kernel_temp)


def fit_kernel_temperature(neg_dz2: Iterable[Sequence[float]], **kw) -> float:
    """Label-free T_dim,c: bisection so the mean FIT-negative kernel
    agreement mean_j exp(-dz2_j / T) equals e^-1 (v2 convention).
    Degenerate inputs (no rows, or all dz2 == 0) return 1.0."""
    _reject_mask_kwargs(kw)
    rows = [np.asarray(r, dtype=np.float64) for r in neg_dz2
            if r is not None and len(r) > 0]
    if not rows:
        return 1.0
    mx = max(float(r.max()) for r in rows)
    if not (math.isfinite(mx) and mx > 0.0):
        return 1.0
    # [Audit C6] unreachable-target guard: the agreement floor as
    # T->0 is the share of zero DIMENSIONS (empty histogram bins
    # produce those without whole rows being zero); if that share
    # exceeds the e^-1 target the bisection collapses T -> 1e-12.
    if float(np.mean([np.mean(r == 0.0) for r in rows])) \
            > math.exp(-1.0):
        return float(min(float(r[r > 0.0].min()) for r in rows
                         if np.any(r > 0.0)))
    target = math.exp(-1.0)
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        m = float(np.mean([np.mean(np.exp(-r / mid)) for r in rows]))
        if m > target:
            hi = mid
        else:
            lo = mid
    return float(math.sqrt(lo * hi))


def sim_cal(d_raw: float, temperature: float) -> float:
    """Calibration similarity: 1 / (1 + exp(clip(d/T, -60, 60)))."""
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    z = float(np.clip(float(d_raw) / t, -60.0, 60.0))
    return 1.0 / (1.0 + math.exp(z))


def sim_inv(d_raw: float, temperature: float) -> float:
    """Invariance similarity exp(-d/T) (NOT the sigmoid)."""
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    return float(math.exp(-max(0.0, float(d_raw)) / t))


def select_form(channel: str, forms_a: Mapping[str, V3.V3Block],
                forms_b: Mapping[str, V3.V3Block]) -> str:
    """Two-sided form selection for a channel (spec rules)."""
    if channel == "BOUNDARY":
        return V3.select_boundary_form(forms_a["BOUNDARY-full"],
                                       forms_b["BOUNDARY-full"])
    if channel == "LAYOUT":
        return V3.select_layout_form(forms_a["LAYOUT-pol"],
                                     forms_b["LAYOUT-pol"])
    if channel in CHANNEL_FORMS:
        return channel
    raise ValueError("unknown channel %r" % (channel,))


# ------------------------------------------------------------ temperature
def fit_temperature(d_neg: Sequence[float], **kw) -> float:
    """Label-free T_c: bisection so mean exp(-d/T) over FIT random
    cross-pairs equals e^-1 (v2 convention).  Degenerate inputs
    (no finite d, or all d == 0) return 1.0 (documented)."""
    _reject_mask_kwargs(kw)
    ds = np.asarray([float(d) for d in d_neg
                     if d is not None and math.isfinite(float(d))],
                    dtype=np.float64)
    if ds.size == 0 or float(ds.max()) <= 0.0:
        return 1.0
    if float(ds.min()) < 0.0:
        raise ValueError("negative d_raw in temperature fit")
    # [Audit] if more than e^-1 of distances are exactly 0 the target
    # mean exp(-d/T) = e^-1 is unreachable (limit as T->0 is P(d=0))
    # and bisection would silently collapse T toward 1e-12.  Fall
    # back to the smallest positive distance scale (documented).
    if float(np.mean(ds == 0.0)) > math.exp(-1.0):
        return float(ds[ds > 0.0].min())
    target = math.exp(-1.0)
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if float(np.mean(np.exp(-ds / mid))) > target:
            hi = mid
        else:
            lo = mid
    return float(math.sqrt(lo * hi))


# ----------------------------------------------------------------- curves
def fit_form_curve(form: str, d_pos: Sequence[Optional[float]],
                   objs_pos: Sequence[Tuple[str, str]],
                   d_neg: Sequence[Optional[float]],
                   objs_neg: Sequence[Tuple[str, str]],
                   temperature: float, **kw) -> Optional[LLRCurve]:
    """Fit L_c^raw for one form, or None (abstain) when either class
    has < MIN_PAIRS_PER_CURVE valid (finite, non-abstained) pairs or
    the calibrator returns the neutral zero-signal curve."""
    _reject_mask_kwargs(kw)
    if form not in FORMS:
        raise ValueError("unknown form %r" % (form,))
    # [Audit] zip would silently truncate mismatched lists — fail loud.
    if len(d_pos) != len(objs_pos) or len(d_neg) != len(objs_neg):
        raise ValueError(
            "distances/objs length mismatch for %s: pos %d/%d neg %d/%d"
            % (form, len(d_pos), len(objs_pos), len(d_neg), len(objs_neg)))
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    vp, op = [], []
    for d, (oa, ob) in zip(d_pos, objs_pos):
        if d is not None and math.isfinite(float(d)):
            vp.append(sim_cal(float(d), t))
            op.append((oa, ob))
    vn, on = [], []
    for d, (oa, ob) in zip(d_neg, objs_neg):
        if d is not None and math.isfinite(float(d)):
            vn.append(sim_cal(float(d), t))
            on.append((oa, ob))
    if len(vp) < MIN_PAIRS_PER_CURVE or len(vn) < MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence(vp + vn, [True] * len(vp) + [False] * len(vn),
                         [o for o, _ in op + on], [o for _, o in op + on],
                         form, RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None  # neutral zero-signal curve -> abstain
    return curve


def fit_blend_form_curve(form: str, d_pos: Sequence[Optional[float]],
                         objs_pos: Sequence[Tuple[str, str]],
                         d_neg: Sequence[Optional[float]],
                         objs_neg: Sequence[Tuple[str, str]],
                         temperature: float, mode: str, **kw
                         ) -> Optional[LLRCurve]:
    """Fit one ``L_c^blend`` curve (coarse-only or fine mode), or
    None (abstain).

    Counts NON-None finite distances per class against
    ``MIN_PAIRS_PER_CURVE`` (200 pos + 200 neg); below the floor -
    or on a neutral zero-signal calibrator output - the curve is
    None and callers abstain.  A blended LLR is NEVER filled with
    0.0 for a missing curve (that fabrication path exists only in
    the legacy raw ``score2`` fallback, pinned by Part 2.5a tests).
    """
    _reject_mask_kwargs(kw)
    if form not in FORMS:
        raise ValueError("unknown form %r" % (form,))
    if mode not in BLEND_MODES:
        raise ValueError("unknown blend mode %r" % (mode,))
    if len(d_pos) != len(objs_pos) or len(d_neg) != len(objs_neg):
        raise ValueError(
            "distances/objs length mismatch for %s: pos %d/%d neg %d/%d"
            % (form, len(d_pos), len(objs_pos), len(d_neg), len(o_neg)))
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    vp, op = [], []
    for d, (oa, ob) in zip(d_pos, objs_pos):
        if d is not None and math.isfinite(float(d)):
            vp.append(sim_cal(float(d), t))
            op.append((oa, ob))
    vn, on = [], []
    for d, (oa, ob) in zip(d_neg, objs_neg):
        if d is not None and math.isfinite(float(d)):
            vn.append(sim_cal(float(d), t))
            on.append((oa, ob))
    if len(vp) < MIN_PAIRS_PER_CURVE or len(vn) < MIN_PAIRS_PER_CURVE:
        return None
    relation = RELATION_BLEND_COARSE if mode == "coarse_only" \
        else RELATION_BLEND_FINE
    curve = fit_evidence(vp + vn, [True] * len(vp) + [False] * len(vn),
                         [o for o, _ in op + on], [o for _, o in op + on],
                         form, relation)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None  # neutral zero-signal curve -> abstain, never 0.0
    return curve


def tpr_at_fpr(pos_scores: Sequence[float], neg_scores: Sequence[float],
               fpr: float = 0.01,
               pos_tie: Optional[Sequence[float]] = None,
               neg_tie: Optional[Sequence[float]] = None) -> float:
    """TPR at the largest threshold whose FP count is <= fpr * n_neg
    (exact FP budget; constant scores honestly yield 0).

    [1C.1 tie-breaking] calibrated scores saturate in the curve's
    flat top/bottom regions (every sim beyond the last knot midpoint
    maps to the same LLR), so top-bin ties made post-curve TPR
    collapse to 0.000 even when the raw ranking was perfect.
    ``pos_tie``/``neg_tie`` (normalized raw distance ``-d / T_c``,
    higher = closer) break score ties lexicographically: thresholds
    are (score, tie) pairs, exact FP budget on the pair order.
    Without ties the legacy score-only behaviour is unchanged."""
    # [Audit] non-finite scores are a caller bug (abstentions must be
    # excluded by the CALLER and reported as coverage, consistently
    # across arms) — fail loud instead of silently changing denominators.
    pos = np.asarray([float(s) for s in pos_scores], dtype=np.float64)
    neg = np.asarray([float(s) for s in neg_scores], dtype=np.float64)
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(neg))):
        raise ValueError("non-finite scores in tpr_at_fpr")
    if (pos_tie is None) != (neg_tie is None):
        raise ValueError("pos_tie and neg_tie must be given together")
    if pos_tie is not None:
        pt = np.asarray([float(s) for s in pos_tie], dtype=np.float64)
        nt = np.asarray([float(s) for s in neg_tie], dtype=np.float64)
        if pt.shape != pos.shape or nt.shape != neg.shape:
            raise ValueError("tie arrays must match score shapes")
        if not (np.all(np.isfinite(pt)) and np.all(np.isfinite(nt))):
            raise ValueError("non-finite ties in tpr_at_fpr")
        if pos.size == 0 or neg.size == 0:
            return 0.0
        max_fp = int(float(fpr) * neg.size)
        pos_sorted = np.sort(pos)
        neg_sorted = np.sort(neg)
        best = 0.0
        for s in np.unique(pos)[::-1]:
            gt_fp = neg.size - int(np.searchsorted(
                neg_sorted, s, side="right"))
            gt_tp = pos.size - int(np.searchsorted(
                pos_sorted, s, side="right"))
            eq_nt = np.sort(nt[neg == s])
            eq_pt = np.sort(pt[pos == s])
            #: [S2.2-10] sorted tie arrays + searchsorted replace
            #: the per-threshold np.sum scans (quadratic in tie-
            #: group size under heavy ties).  Counts are exact:
            #: #{x >= t} == size - searchsorted(x_sorted, t, 'left').
            for t in np.unique(eq_pt)[::-1]:
                fp = gt_fp + int(eq_nt.size - np.searchsorted(
                    eq_nt, t, side="left"))
                if fp <= max_fp:
                    tp = (gt_tp + int(eq_pt.size - np.searchsorted(
                        eq_pt, t, side="left"))) / pos.size
                    best = max(best, tp)
        return float(best)
    if pos.size == 0 or neg.size == 0:
        return 0.0
    max_fp = int(float(fpr) * neg.size)
    neg_sorted = np.sort(neg)
    best = 0.0
    for s in np.unique(pos):
        fp = int(neg.size - np.searchsorted(neg_sorted, s, side="left"))
        if fp <= max_fp:
            tp = float(np.mean(pos >= s))
            best = max(best, tp)
    return float(best)


# --------------------------------------------------------------- artifact
@dataclass(frozen=True)
class AtomsFit:
    """Frozen FIT artifacts for raw-mode (2.5a) v3 scoring."""
    basis_version: str
    mode: str
    global_mean: Dict[str, Tuple[float, ...]]
    global_spread: Dict[str, Tuple[float, ...]]
    temperature_v3: Dict[str, float]
    kernel_temperature: Dict[str, float]
    min_dims: Dict[str, int]
    curves_raw: Dict[str, Optional[LLRCurve]]
    counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    split_map: Dict[str, str] = field(default_factory=dict)
    #: [Part 3] cross-fitted blended curves per mode (None per form
    #: until a --full FIT supplies >= MIN_PAIRS_PER_CURVE non-None
    #: OOF pairs per class; missing blend curves ALWAYS abstain in
    #: metric.py - never the raw 0.0 fallback).
    curves_blend_coarse: Dict[str, Optional[LLRCurve]] = \
        field(default_factory=dict)
    curves_blend_fine: Dict[str, Optional[LLRCurve]] = \
        field(default_factory=dict)
    #: [Part 3] serialized deployable HierarchicalVocab (vocab.py
    #: ``to_dict``) refit on full labelled FIT; None in raw-only
    #: mode.  Stored as a plain dict so this module stays
    #: import-cycle-free (vocab.py imports fit_artifacts).
    vocab: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        if self.basis_version != V3.BASIS_VERSION:
            raise ValueError("basis_version %r != %r"
                             % (self.basis_version, V3.BASIS_VERSION))
        for form in FORMS:
            for name, table in (("global_mean", self.global_mean),
                                ("global_spread", self.global_spread)):
                vals = table.get(form)
                if vals is None or len(vals) != V3.FORM_DIMS[form]:
                    raise ValueError("%s[%s] must have %d dims"
                                     % (name, form, V3.FORM_DIMS[form]))
                if not all(math.isfinite(float(v)) for v in vals):
                    raise ValueError("%s[%s] non-finite" % (name, form))
            if any(float(v) <= 0.0 for v in self.global_spread[form]):
                raise ValueError("global_spread[%s] must be > 0" % form)
            t = self.temperature_v3.get(form)
            if t is None or not (math.isfinite(float(t)) and float(t) > 0.0):
                raise ValueError("temperature_v3[%s] must be finite > 0"
                                 % form)
            kt = self.kernel_temperature.get(form)
            if kt is None or not (math.isfinite(float(kt))
                                  and float(kt) > 0.0):
                raise ValueError("kernel_temperature[%s] must be > 0"
                                 % form)
            md = self.min_dims.get(form)
            if md is None or not (1 <= int(md) <= V3.FORM_DIMS[form]):
                raise ValueError("min_dims[%s] out of range" % form)
            c = self.curves_raw.get(form)
            if c is not None and c.chance != 0.0:
                raise ValueError("curves_raw[%s] chance must be 0.0" % form)
        #: [Part 3] normalise blend-curve tables (missing -> None
        #: per form) and validate chance + vocab basis.
        for _name in ("curves_blend_coarse", "curves_blend_fine"):
            _tab = dict(getattr(self, _name) or {})
            for form in FORMS:
                _c = _tab.get(form)
                if _c is not None and _c.chance != 0.0:
                    raise ValueError("%s[%s] chance must be 0.0"
                                     % (_name, form))
                _tab[form] = _c
            object.__setattr__(self, _name, _tab)
        if self.vocab is not None:
            _vb = self.vocab.get("basis_version")
            if _vb is not None and str(_vb) != self.basis_version:
                raise ValueError(
                    "vocab basis_version %r != fit %r (hard reject)"
                    % (_vb, self.basis_version))

    # -- scoring ------------------------------------------------------
    def form_distance(self, channel: str,
                      forms_a: Mapping[str, V3.V3Block],
                      forms_b: Mapping[str, V3.V3Block], **kw
                      ) -> Tuple[str, Optional[float]]:
        """(selected form, d_raw or None-abstain) for a channel pair."""
        _reject_mask_kwargs(kw)
        form = select_form(channel, forms_a, forms_b)
        d = raw_distance(forms_a[form], forms_b[form],
                         self.global_spread[form], self.min_dims[form],
                         self.kernel_temperature[form])
        return form, d

    def similarity_inv(self, channel: str,
                       forms_a: Mapping[str, V3.V3Block],
                       forms_b: Mapping[str, V3.V3Block], **kw
                       ) -> Optional[float]:
        _form, d = self.form_distance(channel, forms_a, forms_b, **kw)
        if d is None:
            return None
        return sim_inv(d, self.temperature_v3[_form])

    def score2(self, channel: str, forms_a: Mapping[str, V3.V3Block],
               forms_b: Mapping[str, V3.V3Block], **kw
               ) -> Optional[Tuple[float, float]]:
        """(calibrated LLR, raw tie-break) for a channel pair.

        [1C.1] the raw term ``-d / T_form`` (higher = closer) breaks
        calibrated top-bin ties in ranking metrics (``tpr_at_fpr``)
        exactly, with no epsilon distortion of the LLR.  Sparse
        FALLBACK forms with no fitted curve (BOUNDARY-collapsed /
        LAYOUT-ax under MIN_PAIRS_PER_CURVE) return the neutral
        zero-signal LLR 0.0 -- a valid score, not an abstention --
        so they keep coverage; only a distance abstention (d None)
        returns None."""
        _reject_mask_kwargs(kw)
        form, d = self.form_distance(channel, forms_a, forms_b)
        if d is None:
            return None
        t = float(self.temperature_v3[form])
        raw = -float(d) / t
        curve = self.curves_raw.get(form)
        if curve is None:
            return (0.0, raw)
        return (float(curve.score(sim_cal(d, t))), raw)

    def score(self, channel: str, forms_a: Mapping[str, V3.V3Block],
              forms_b: Mapping[str, V3.V3Block], **kw) -> Optional[float]:
        """Calibrated LLR via L_c^raw; None only when the selected
        form's distance abstains (un-curved forms fall back to the
        neutral 0.0 -- see score2)."""
        r = self.score2(channel, forms_a, forms_b, **kw)
        return None if r is None else r[0]

    # -- serialization --------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "basis_version": self.basis_version,
            "mode": self.mode,
            "global_weights_fixed": 1.0,
            "global_mean": {f: [float(v) for v in self.global_mean[f]]
                            for f in FORMS},
            "global_spread": {f: [float(v) for v in self.global_spread[f]]
                              for f in FORMS},
            "temperature_v3": {f: float(self.temperature_v3[f])
                               for f in FORMS},
            "kernel_temperature": {f: float(self.kernel_temperature[f])
                                   for f in FORMS},
            "min_dims": {f: int(self.min_dims[f]) for f in FORMS},
            "curves_raw": {f: (self.curves_raw[f].as_dict()
                               if self.curves_raw.get(f) is not None
                               else None) for f in FORMS},
            "counts": {f: dict(self.counts.get(f, {})) for f in FORMS},
            "split_map": dict(self.split_map),
            "curves_blend_coarse": {
                f: (self.curves_blend_coarse[f].as_dict()
                    if self.curves_blend_coarse.get(f) is not None
                    else None) for f in FORMS},
            "curves_blend_fine": {
                f: (self.curves_blend_fine[f].as_dict()
                    if self.curves_blend_fine.get(f) is not None
                    else None) for f in FORMS},
            "vocab": (dict(self.vocab) if self.vocab is not None
                      else None),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AtomsFit":
        # [Audit C4] old artifacts must fail loud, never silently
        # score with wrong-meaning features (kernel_temperature
        # previously defaulted to 1.0 on pre-kernel JSONs).
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown atoms-fit schema %r (expected %r); "
                             "refit required" % (data.get("schema"), SCHEMA))
        _kt = data.get("kernel_temperature")
        if not isinstance(_kt, dict) or any(f not in _kt for f in FORMS):
            raise ValueError("atoms-fit artifact missing "
                             "kernel_temperature for some forms; "
                             "refit required")
        curves: Dict[str, Optional[LLRCurve]] = {}
        for f in FORMS:
            cd = (data.get("curves_raw") or {}).get(f)  # type: ignore[attr-defined]
            curves[f] = LLRCurve.from_dict(cd) if cd else None  # type: ignore[arg-type]

        def _blend(key: str) -> Dict[str, Optional[LLRCurve]]:
            out: Dict[str, Optional[LLRCurve]] = {}
            for f in FORMS:
                cd2 = (data.get(key) or {}).get(f)  # type: ignore[attr-defined]
                out[f] = LLRCurve.from_dict(cd2) if cd2 else None  # type: ignore[arg-type]
            return out

        return cls(
            basis_version=str(data["basis_version"]),
            mode=str(data["mode"]),
            global_mean={f: tuple(float(v) for v in
                                  data["global_mean"][f])  # type: ignore[index]
                         for f in FORMS},
            global_spread={f: tuple(float(v) for v in
                                    data["global_spread"][f])  # type: ignore[index]
                           for f in FORMS},
            temperature_v3={f: float(data["temperature_v3"][f])  # type: ignore[index]
                            for f in FORMS},
            kernel_temperature={f: float(_kt[f]) for f in FORMS},
            min_dims={f: int(data["min_dims"][f])  # type: ignore[index]
                      for f in FORMS},
            curves_raw=curves,
            counts={f: {k: int(v) for k, v in
                        (data.get("counts") or {}).get(f, {}).items()}  # type: ignore[attr-defined]
                    for f in FORMS},
            split_map={k: str(v) for k, v in
                       (data.get("split_map") or {}).items()},  # type: ignore[attr-defined]
            curves_blend_coarse=_blend("curves_blend_coarse"),
            curves_blend_fine=_blend("curves_blend_fine"),
            vocab=(dict(data["vocab"])  # type: ignore[arg-type]
                   if data.get("vocab") is not None else None),
        )

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1,
                                         sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "AtomsFit":
        return cls.from_dict(json.loads(Path(path).read_text()))

```

### `learned_atoms/metric.py:1-347`

```python
"""Percept6 Learned Atoms - masked mixture metric (Part 3, spec v11.0).

``E_c`` compares two v3 blocks of the selected form through the
hierarchical vocabulary (``learned_atoms.vocab`` - this module
imports and USES it for every assignment):

1. ``V = valid_dims(a) & valid_dims(b)``; abstain (None) when
   ``|V| < min_dims_c`` or the active mode curve is None.  Form
   selection is two-sided (BOUNDARY-collapsed iff either side
   ``dir_valid=False``; LAYOUT-ax iff either ``polarity_valid=
   False``) via ``fit_artifacts.select_form``.
2. Soft overlaps ``s_k = min(u_k(a), u_k(b))`` over the fine
   (resp. coarse) assignments give
   ``alpha_fine = clip(sum s_k * self_disc_k, 0, 1)`` (zeroed in
   coarse-only mode, ``a_f = 0``) and
   ``alpha_coarse = clip(sum s_c * self_disc_c, 0, 1)``; mixture
   weights ``a_f = alpha_fine``, ``a_c = (1 - a_f) * 0.5 *
   alpha_coarse``, ``alpha = a_f + a_c``.
3. Overlap weights ``q_fine`` / ``q_coarse`` are normalised to sum
   1 (each term 0 when its overlap is 0), so the per-dim sigma
   ``(1-alpha) g_j + a_f * sum q_fine view_kj + a_c * sum q_coarse
   view_cj`` stays an exact convex combination.
4. Short-circuit (``alpha < 1e-9``): ``d_blend = d_raw`` exactly
   (the bounded-kernel distance of ``fit_artifacts.raw_distance``,
   computed over ``V`` only so NaN in masked/unused dims can never
   leak in).  Blended: ``d_blend = (1-alpha) d_raw + alpha *
   (d_atom + logdet)`` with ``d_atom`` the same bounded kernel at
   the mixture sigma and ``logdet = mean_{j in V} log(sigma_j/g_j)``.
5. Two maps, NEVER mixed: ``sim_inv = exp(-d_raw / T_c)``
   (invariance checks only) and ``sim_cal = sigmoid(-d_blend/T_c)``
   feeding ``E_c = L_c^{mode}(sim_cal)`` (``L_c^blend`` coarse-only
   or fine).  ``bg_share`` is ranking-only and never enters ``E_c``.

Failure discipline: basis-version mismatch is the ONLY hard reject
(ValueError).  Curve absence, insufficient valid dims, invalid
blocks or dustbin-empty assignments are honest abstentions (None);
a blended LLR is NEVER fabricated as 0.0.  ``*mask*`` kwargs raise.
No LLRs are stored anywhere in this module.  OpenCV-free, LF.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

import learned_atoms.fit_artifacts as FA
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO

ALPHA_EPS = 1e-9
ALPHA_COARSE_WEIGHT = 0.5
MODE_COARSE = "coarse_only"
MODE_FINE = "fine"
MODES = (MODE_COARSE, MODE_FINE)


@dataclass(frozen=True)
class MixtureResult:
    channel: str
    form: str
    mode: str
    alpha: float
    alpha_fine: float
    alpha_coarse: float
    a_fine: float
    a_coarse: float
    d_raw: float
    d_atom: Optional[float]          # None on the short-circuit path
    logdet: float
    d_blend: float
    sim_inv: float
    sim_cal: float
    llr: Optional[float]             # None iff the mode curve is None
    tie: float                       # -d_blend / T_c (ranking tie-break)
    n_valid: int
    short_circuit: bool
    fine_overlap: Dict[int, float] = field(default_factory=dict)
    coarse_overlap: Dict[int, float] = field(default_factory=dict)
    fine_top_a: Optional[int] = None
    fine_top_b: Optional[int] = None


def _check_basis(block: V3.V3Block, expected: str) -> None:
    if block.basis_version != expected:
        raise ValueError("block basis_version %r != fit %r (hard reject)"
                         % (block.basis_version, expected))


def _masked_d_raw(a: V3.V3Block, b: V3.V3Block, V: Tuple[int, ...],
                  g: Sequence[float],
                  kernel_temp: float) -> float:
    """Bounded-kernel d_raw over V only (identical formula to
    ``fit_artifacts.raw_distance``; NaN outside V never enters)."""
    idx = list(V)
    xa = np.asarray(a.vec, dtype=np.float64)[idx]
    xb = np.asarray(b.vec, dtype=np.float64)[idx]
    gv = np.asarray(g, dtype=np.float64)[idx]
    dz2 = ((xa - xb) / gv) ** 2
    return FA.kernel_distance(dz2, kernel_temp)


def _overlaps(ua: Mapping[int, float], ub: Mapping[int, float]
              ) -> Dict[int, float]:
    keys = set(ua) | set(ub)
    return {k: min(ua.get(k, 0.0), ub.get(k, 0.0)) for k in sorted(keys)}


def _self_disc_sum(vocab: VO.HierarchicalVocab, form: str, level: str,
                   overlap: Mapping[int, float]) -> float:
    tot = 0.0
    for aid, s in overlap.items():
        atom = vocab.get(form, level, aid)
        if atom is not None:
            tot += float(s) * float(atom.self_disc)
    return min(1.0, max(0.0, tot))


def _q_weights(overlap: Mapping[int, float]) -> Dict[int, float]:
    tot = float(sum(overlap.values()))
    if tot <= 0.0:
        return {}
    return {k: float(v) / tot for k, v in overlap.items() if v > 0.0}


def _sigma(V: Tuple[int, ...], g: np.ndarray, alpha: float,
           a_f: float, a_c: float,
           vocab: Optional[VO.HierarchicalVocab], form: str,
           q_fine: Mapping[int, float], q_coarse: Mapping[int, float]
           ) -> np.ndarray:
    idx = list(V)
    sigma = (1.0 - alpha) * g[idx]
    if vocab is not None and a_f > 0.0 and q_fine:
        acc = np.zeros(len(idx))
        for aid, q in q_fine.items():
            atom = vocab.get(form, VO.LEVEL_FINE, aid)
            if atom is not None:
                acc += q * np.asarray(atom.view_spread,
                                      dtype=np.float64)[idx]
        sigma = sigma + a_f * acc
    if vocab is not None and a_c > 0.0 and q_coarse:
        acc = np.zeros(len(idx))
        for aid, q in q_coarse.items():
            atom = vocab.get(form, VO.LEVEL_COARSE, aid)
            if atom is not None:
                acc += q * np.asarray(atom.view_spread,
                                      dtype=np.float64)[idx]
        sigma = sigma + a_c * acc
    return sigma


class MixtureMetric:
    """Masked mixture comparison over a fit artifact + vocabulary.

    ``fit`` supplies globals/temperatures/min-dims and the sealed
    ``L_c^blend`` curves; ``vocab`` supplies the hierarchical atoms
    and soft assignments.  With ``vocab=None`` every pair takes the
    short-circuit (alpha = 0) raw path - the mixture degenerates
    honestly to ``d_raw`` rather than inventing overlaps."""

    def __init__(self, fit: FA.AtomsFit,
                 vocab: Optional[VO.HierarchicalVocab] = None, *,
                 tau: float = VO.TAU_DEFAULT, **kw) -> None:
        FA._reject_mask_kwargs(kw)
        if vocab is not None and vocab.basis_version != fit.basis_version:
            raise ValueError("vocab/fit basis_version mismatch "
                             "(hard reject)")
        if not (math.isfinite(float(tau)) and float(tau) > 0.0):
            raise ValueError("tau must be finite > 0")
        self.fit = fit
        self.vocab = vocab
        self.tau = float(tau)

    # -- form-level core --------------------------------------------------
    def compare_form(self, a: V3.V3Block, b: V3.V3Block, form: str,
                     mode: str = MODE_COARSE, channel: str = "",
                     *, alpha_override: Optional[float] = None,
                     **kw) -> Optional[MixtureResult]:
        """Mixture comparison of two blocks of one form.

        Returns None when the pair abstains on dims (|V| <
        min_dims), invalid blocks, or the pair-level achromatic
        COLOUR rule.  When only the mode curve is missing the
        result is returned with ``llr=None`` (distances/sims are
        still exact); ``score_form`` maps that to a plain None.
        ``alpha_override`` forces the blended branch at a given
        alpha (spec continuity tests); public scoring never sets it.
        """
        FA._reject_mask_kwargs(kw)
        if mode not in MODES:
            raise ValueError("unknown mode %r" % (mode,))
        if form not in V3.FORM_DIMS:
            raise ValueError("unknown form %r" % (form,))
        fit = self.fit
        _check_basis(a, fit.basis_version)
        _check_basis(b, fit.basis_version)
        if not (a.valid and b.valid):
            return None
        if (form == "COLOUR"
                and a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
                and b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
            return None
        V = tuple(j for j in range(len(a.vec))
                  if a.valid_mask[j] and b.valid_mask[j])
        min_dims = int(fit.min_dims[form])
        if len(V) < min_dims:
            return None
        g = np.asarray(fit.global_spread[form], dtype=np.float64)
        tk = float(fit.kernel_temperature[form])
        temp = float(fit.temperature_v3[form])
        d_raw = _masked_d_raw(a, b, V, g, tk)

        vocab = self.vocab
        fine_ov: Dict[int, float] = {}
        coarse_ov: Dict[int, float] = {}
        fine_top_a = fine_top_b = None
        alpha_fine = 0.0
        alpha_coarse = 0.0
        a_f = 0.0
        a_c = 0.0
        if vocab is not None:
            for level in (VO.LEVEL_COARSE, VO.LEVEL_FINE):
                if level == VO.LEVEL_FINE and mode == MODE_COARSE \
                        and alpha_override is None:
                    continue  # coarse-only fast path: a_f = 0
                aa = vocab.assign(a, form, level, V, tau=self.tau)
                bb = vocab.assign(b, form, level, V, tau=self.tau)
                ov = _overlaps(aa.as_map, bb.as_map)
                if level == VO.LEVEL_FINE:
                    fine_ov = ov
                    fine_top_a, fine_top_b = aa.top_atom(), bb.top_atom()
                    if mode == MODE_FINE:
                        alpha_fine = _self_disc_sum(vocab, form, level, ov)
                else:
                    coarse_ov = ov
                    alpha_coarse = _self_disc_sum(vocab, form, level, ov)
            a_f = float(alpha_fine) if mode == MODE_FINE else 0.0
            a_c = (1.0 - a_f) * ALPHA_COARSE_WEIGHT * float(alpha_coarse)
        alpha = a_f + a_c

        if alpha_override is not None:
            ov_alpha = float(alpha_override)
            if not (0.0 <= ov_alpha <= 1.0):
                raise ValueError("alpha_override must be in [0, 1]")
            if alpha > 0.0 and ov_alpha > 0.0:
                scale = ov_alpha / alpha
                a_f, a_c = a_f * scale, a_c * scale
            elif ov_alpha > 0.0:
                a_f, a_c = ov_alpha, 0.0
            else:
                a_f, a_c = 0.0, 0.0
            alpha = ov_alpha

        d_atom: Optional[float] = None
        logdet = 0.0
        short = alpha < ALPHA_EPS
        if short:
            d_blend = float(d_raw)
        else:
            sigma = _sigma(V, g, alpha, a_f, a_c, vocab, form,
                           _q_weights(fine_ov), _q_weights(coarse_ov))
            idx = list(V)
            xa = np.asarray(a.vec, dtype=np.float64)[idx]
            xb = np.asarray(b.vec, dtype=np.float64)[idx]
            dz2 = ((xa - xb) / sigma) ** 2
            d_atom = FA.kernel_distance(dz2, tk)
            logdet = float(np.mean(np.log(sigma / g[idx])))
            d_blend = float((1.0 - alpha) * d_raw
                            + alpha * (d_atom + logdet))
        sim_inv_v = FA.sim_inv(float(d_raw), temp)
        sim_cal_v = FA.sim_cal(float(d_blend), temp)
        curve = (fit.curves_blend_coarse.get(form) if mode == MODE_COARSE
                 else fit.curves_blend_fine.get(form))
        llr = float(curve.score(sim_cal_v)) if curve is not None else None
        return MixtureResult(
            channel=str(channel) if channel else FA.FORM_CHANNEL.get(form, ""),
            form=form, mode=mode, alpha=float(alpha),
            alpha_fine=float(alpha_fine), alpha_coarse=float(alpha_coarse),
            a_fine=float(a_f), a_coarse=float(a_c),
            d_raw=float(d_raw), d_atom=d_atom, logdet=float(logdet),
            d_blend=float(d_blend), sim_inv=float(sim_inv_v),
            sim_cal=float(sim_cal_v), llr=llr,
            tie=float(-d_blend / temp), n_valid=int(len(V)),
            short_circuit=bool(short),
            fine_overlap=dict(fine_ov), coarse_overlap=dict(coarse_ov),
            fine_top_a=fine_top_a, fine_top_b=fine_top_b)

    def score_form(self, a: V3.V3Block, b: V3.V3Block, form: str,
                   mode: str = MODE_COARSE, **kw) -> Optional[float]:
        """``E_c`` for one form pair (None = abstain; never 0.0)."""
        r = self.compare_form(a, b, form, mode, **kw)
        return None if r is None else r.llr

    # -- channel-level ------------------------------------------------------
    def compare(self, channel: str, forms_a: Mapping[str, V3.V3Block],
                forms_b: Mapping[str, V3.V3Block],
                mode: str = MODE_COARSE, **kw) -> Optional[MixtureResult]:
        """Channel comparison with two-sided form selection."""
        FA._reject_mask_kwargs(kw)
        form = FA.select_form(channel, forms_a, forms_b)
        return self.compare_form(forms_a[form], forms_b[form], form,
                                 mode, channel=channel, **kw)

    def compare_both_modes(self, channel: str,
                           forms_a: Mapping[str, V3.V3Block],
                           forms_b: Mapping[str, V3.V3Block], **kw
                           ) -> Dict[str, Optional[MixtureResult]]:
        """Both mode comparisons from the channel pair (the OOF/C0
        workhorse: coarse-only and fine distances in one pass)."""
        FA._reject_mask_kwargs(kw)
        form = FA.select_form(channel, forms_a, forms_b)
        return {
            MODE_COARSE: self.compare_form(forms_a[form], forms_b[form],
                                           form, MODE_COARSE,
                                           channel=channel, **kw),
            MODE_FINE: self.compare_form(forms_a[form], forms_b[form],
                                         form, MODE_FINE,
                                         channel=channel, **kw),
        }

    def score(self, channel: str, forms_a: Mapping[str, V3.V3Block],
              forms_b: Mapping[str, V3.V3Block],
              mode: str = MODE_COARSE, **kw) -> Optional[float]:
        r = self.compare(channel, forms_a, forms_b, mode, **kw)
        return None if r is None else r.llr

    def score2(self, channel: str, forms_a: Mapping[str, V3.V3Block],
               forms_b: Mapping[str, V3.V3Block],
               mode: str = MODE_COARSE, **kw) -> Optional[Tuple[float, float]]:
        """(E_c LLR, -d_blend/T tie-break) or None (never a 0.0 fill)."""
        r = self.compare(channel, forms_a, forms_b, mode, **kw)
        if r is None or r.llr is None:
            return None
        return (float(r.llr), float(r.tie))

    def similarity_inv(self, channel: str,
                       forms_a: Mapping[str, V3.V3Block],
                       forms_b: Mapping[str, V3.V3Block], **kw
                       ) -> Optional[float]:
        """Invariance similarity ``exp(-d_raw/T)`` (NOT sim_cal)."""
        r = self.compare(channel, forms_a, forms_b, MODE_COARSE, **kw)
        return None if r is None else float(r.sim_inv)


#: Spec-named alias.
TierMixtureMetric = MixtureMetric

```

### `learned_atoms/tracks.py:1-1050`

```python
"""Percept6 Learned Atoms - track schema + positive-pair rules (Part 2).

A *session* is one video sequence (all frames, one ``instance_group``
or ``None`` when unlabelled).  Detections are anchored at keyframes;
LK chains propagate them frame-to-frame (the PyrLK stepping itself
lives only in ``scripts/mine_atom_tracks.py``).  This module owns
everything downstream of the raw LK endpoints:

* ``TrackRow`` - the row schema (one observation at one frame).
* ``independent_affine`` - per point, the previous-keyframe->frame
  affine from
  NEIGHBOUR CONSENSUS (leave-one-out: neighbours within 2r fitted
  robustly, the point's own track never used) or, when no local
  consensus exists, an independent global keyframe alignment
  (leave-one-out).  It NEVER comes from the validated LK track.
* ``affine_keyframe_fb_err`` = ||A^{-1}(p_frame) - p_anchor|| under
  that independent affine (motion-compensated consistency).
* Positives: ``step_fb_err <= 1.0`` AND ``affine_keyframe_fb_err
  <= 1.5`` AND local consensus within 2r (>=5 neighbours, majority
  inliers; grid chains may instead validate via the global voter
  consensus - see ``_maybe_pair``); both endpoints non-carried.  BOUNDARY/LAYOUT require
  geometric change (rotation / scale / non-rigid deformation of the
  consensus affine); photometric-only change (exposure/blur) is a
  COLOUR/SURFACE view_spread positive.  Identical frames and pure
  pans therefore emit zero pairs.
* Carried rows (LK-propagated, not re-detected at that keyframe)
  never appear in pairs and never increment support.
* Unlabelled sessions (``instance_group is None``) are fit-only:
  their pairs carry ``use_for_identity=False`` (view_spread/globals
  only) and ``assert_split_hygiene`` rejects them in dev/test.
* Zero masks: any ``*mask*`` keyword raises (fail-closed).

All pure NumPy/SciPy (cKDTree); OpenCV-free by construction.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

CHANNELS: Tuple[str, ...] = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
GEOM_CHANNELS = frozenset(("BOUNDARY", "LAYOUT"))
PHOTO_CHANNELS = frozenset(("COLOUR", "SURFACE"))

STEP_FB_MAX = 1.0            # px, LK forward-backward (chain max)
AFFINE_KF_FB_MAX = 1.5       # px, independent-affine FB error
CONSENSUS_MIN_NEIGHBORS = 5  # VOTER neighbours within 2r;
GRID_MAX_BAD_STREAK = 3      # consecutive inconsistent grid rows -> retire
                             # 3 points fit an affine exactly
                             # (resid 0, inlier_frac 1 vacuously)
CONSENSUS_MIN_INLIER_FRAC = 0.5
CONSENSUS_NEIGHBOR_MULT = 2.0
ROT_MIN_RAD = 0.05           # ~2.9 deg of consensus rotation
SCALE_LOG_MIN = 0.05         # ~5% consensus scale change
DEFORM_MIN_PX = 1.5          # median neighbour residual (non-rigid);
                             # 0.75 sat in normal tracker noise and
                             # labelled pure pans as geometric
PHOTO_DELTA_MIN = 0.04       # mean |d log-lum| over the disk

IDENTITY_AFFINE: Tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


# ---------------------------------------------------------------- schema
@dataclass(frozen=True)
class TrackRow:
    session_id: str
    instance_group: Optional[str]
    frame: int
    point_id: int
    x: float
    y: float
    radius: float
    independent_affine: Tuple[float, ...]   # 2x3, prev-keyframe->frame
    step_fb_err: float
    affine_keyframe_fb_err: float
    carried: bool
    is_grid: bool
    kind: str                                # "harris" | "grid"


@dataclass(frozen=True)
class PairRecord:
    session_id: str
    instance_group: Optional[str]
    point_id: int
    frame_a: int
    frame_b: int
    x_a: float
    y_a: float
    x_b: float
    y_b: float
    radius: float
    is_grid: bool
    kind: str
    channels: Tuple[str, ...]                # subset of CHANNELS
    step_fb_err: float
    affine_keyframe_fb_err: float
    geometric_change: bool
    photometric_change: bool
    photo_delta: float
    use_for_identity: bool                   # False for unlabelled
    use_for_view_spread: bool


# ------------------------------------------------------------------ affine
def _as_pts(pts, name: str) -> np.ndarray:
    a = np.asarray(pts, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("%s must be Nx2, got shape %r" % (name, a.shape))
    if not np.all(np.isfinite(a)):
        raise ValueError("%s contains non-finite values" % name)
    return a


def fit_affine_ls(src, dst) -> np.ndarray:
    """Least-squares 2x3 affine src->dst (n=0: identity, n<3: shift/lstsq).

    n>=3 uses centred normal equations (2x2 solve - far cheaper than
    SVD lstsq on the thousands of tiny neighbour fits mining needs),
    falling back to lstsq when the centred scatter is singular."""
    s, d = _as_pts(src, "src"), _as_pts(dst, "dst")
    if s.shape != d.shape:
        raise ValueError("src/dst shape mismatch %r vs %r"
                         % (s.shape, d.shape))
    n = s.shape[0]
    if n == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    if n < 3:
        design = np.column_stack([s, np.ones(n)])
        sol, *_ = np.linalg.lstsq(design, d, rcond=None)
        return sol.T.copy()
    cs, cd = s.mean(axis=0), d.mean(axis=0)
    S, D = s - cs, d - cd
    try:
        Lt = np.linalg.solve(S.T @ S, S.T @ D)   # D ~= S @ Lt
    except np.linalg.LinAlgError:
        design = np.column_stack([s, np.ones(n)])
        sol, *_ = np.linalg.lstsq(design, d, rcond=None)
        return sol.T.copy()
    A = np.zeros((2, 3))
    A[:, :2] = Lt.T
    A[:, 2] = cd - Lt.T @ cs
    return A


def apply_affine(A, pts) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    p = _as_pts(pts, "pts")
    return p @ A[:, :2].T + A[:, 2]


def affine_residuals(A, src, dst) -> np.ndarray:
    return np.linalg.norm(apply_affine(A, src) - _as_pts(dst, "dst"),
                          axis=1)


def fit_affine_robust(src, dst, *, iters: int = 3,
                      resid_px: float = 3.0):
    """LS affine with inlier refits.  Returns (A, inlier_mask, resid)."""
    s, d = _as_pts(src, "src"), _as_pts(dst, "dst")
    if s.shape[0] == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), \
            np.zeros(0, dtype=bool), np.zeros(0)
    A = fit_affine_ls(s, d)
    for _ in range(int(iters)):
        resid = affine_residuals(A, s, d)
        inl = resid <= float(resid_px)
        if int(inl.sum()) < 3 or bool(inl.all()):
            break
        A = fit_affine_ls(s[inl], d[inl])
    resid = affine_residuals(A, s, d)
    return A, resid <= float(resid_px), resid


def invert_affine(A) -> Optional[np.ndarray]:
    A = np.asarray(A, dtype=np.float64)
    M = A[:, :2]
    det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
    scale = max(1e-12, float(np.max(np.abs(M))) ** 2)
    if not math.isfinite(det) or abs(det) <= 1e-12 * scale:
        return None
    Mi = np.linalg.inv(M)
    out = np.zeros((2, 3))
    out[:, :2] = Mi
    out[:, 2] = -(Mi @ A[:, 2])
    return out


def decompose_affine(A) -> Tuple[float, float, float]:
    """(rotation_rad, s1, s2) via polar decomposition; s1 >= s2 >= 0."""
    M = np.asarray(A, dtype=np.float64)[:, :2]
    U, S, Vt = np.linalg.svd(M)
    if S.size < 2:
        return 0.0, 0.0, 0.0
    R = U @ Vt
    rot = float(math.atan2(R[1, 0], R[0, 0]))
    return rot, float(S[0]), float(S[1])


@dataclass(frozen=True)
class GeomMetrics:
    rot_rad: float          # |rotation| of the consensus affine
    log_s1: float
    log_s2: float
    deform_px: float        # median neighbour residual (non-rigid)
    changed: bool


def _pooled_noise_sigma(results: Sequence[ConsensusResult]) -> float:
    """Pooled endpoint-noise sigma (px) for adaptive geom floors.

    Dof-corrected per-fit variance estimates (resid_ss / Wilson-
    Hilferty median chi2) from LOCAL fits with dof >= 1 (3-point
    fits interpolate and cannot estimate sigma - excluded), pooled
    by median over RIGID fits only (deform_px <= DEFORM_MIN_PX).
    [2.5a audit] pooling over ALL fits let widespread non-rigid
    motion (moving fur/limbs) inflate sigma_e and with it the
    rotation/scale floors, suppressing legitimate moderate
    rotations frame-wide.  Falls back to all dof>=1 fits when no
    rigid fit exists this keyframe."""
    rigid: List[float] = []
    allv: List[float] = []
    for c in results:
        if not (c.used_local and math.isfinite(c.resid_ss)):
            continue
        dof = 2 * int(c.n_inliers) - 6
        if dof < 1:
            continue
        med_chi2 = dof * (1.0 - 2.0 / (9.0 * dof)) ** 3
        var = float(c.resid_ss) / med_chi2
        allv.append(var)
        if float(c.deform_px) <= DEFORM_MIN_PX:
            rigid.append(var)
    pool = rigid if rigid else allv
    return float(np.sqrt(np.median(pool))) if pool else 0.0


def geometric_change_metrics(A, deform_px: float,
                             nbr_sigma_factor: float = 0.0, *,
                             rot_min: float = ROT_MIN_RAD,
                             scale_log_min: float = SCALE_LOG_MIN,
                             deform_min: float = DEFORM_MIN_PX,
                             noise_mult: float = 5.0,
                             noise_sigma_px: float = 0.0,
                             n_inliers: int = 0,
                             resid_ss: float = 0.0
                             ) -> GeomMetrics:
    """Geometric-change test with NOISE-ADAPTIVE rotation/scale floors.

    Endpoint noise sigma_e is estimated dof-corrected from fit
    residuals (per-point when dof >= 1, else the builder's pooled
    per-keyframe estimate ``noise_sigma_px`` - 3-neighbour fits
    interpolate noise exactly, so their own residuals read ~0 and
    cannot certify sigma).  Rotation/log-scale estimator sigma is
    ``sigma_e * nbr_sigma_factor`` with the factor from the actual
    neighbour scatter (anisotropic/thin sets inflate automatically);
    floors are ``max(absolute, noise_mult * that)`` - clean tracks
    keep the spec floors (2.9deg / 5%), noisy tracks must show
    proportionally more rotation/scale before BOUNDARY/LAYOUT
    positives fire.  (Fixed floors false-fired ~25% of points on
    0.8px pan jitter.)  Deformation itself is floored absolutely."""
    rot, s1, s2 = decompose_affine(A)
    eps = 1e-9
    ls1 = float(math.log(max(s1, eps)))
    ls2 = float(math.log(max(s2, eps)))
    sigma_e = float(noise_sigma_px or 0.0)
    dof = 2 * int(n_inliers) - 6
    if dof >= 1 and resid_ss and float(resid_ss) > 0.0:
        sigma_e = max(sigma_e,
                      math.sqrt(float(resid_ss) / float(dof)))
    if nbr_sigma_factor and float(nbr_sigma_factor) > 0.0:
        noise_floor = float(noise_mult) * sigma_e \
            * float(nbr_sigma_factor)
    else:
        noise_floor = 0.0
    # [Audit] inf sigma_factor (collinear neighbours) with sigma_e==0
    # multiplies to nan, and max(rot_min, nan) would silently fall
    # back to the absolute floor.  Fail closed instead: an
    # uncertifiable rotation/scale estimate never fires geometric
    # change (deformation below can still).
    if math.isfinite(noise_floor):
        rot_eff = max(float(rot_min), noise_floor)
        scale_eff = max(float(scale_log_min), noise_floor)
    else:
        rot_eff = scale_eff = float("inf")
    # [Audit C1] deform floor uses the POOLED rigid noise estimate
    # only (noise_sigma_px).  sigma_e here also folds in this
    # neighbourhood's own residuals, so a genuinely deforming
    # neighbourhood raises its own threshold past the clipped
    # median and the test can almost never fire.  (Jitter-only
    # neighbourhoods have resid ~ pooled noise, so the pooled
    # floor still suppresses pan-jitter false positives.)
    deform_floor = max(float(deform_min),
                       3.0 * float(noise_sigma_px or 0.0))
    deformed = float(deform_px) >= deform_floor
    changed = bool(abs(rot) >= rot_eff or abs(ls1) >= scale_eff
                   or abs(ls2) >= scale_eff or deformed)
    return GeomMetrics(rot_rad=abs(rot), log_s1=ls1, log_s2=ls2,
                       deform_px=float(deform_px), changed=changed)


def positive_channels(geometric_change: bool,
                      photometric_change: bool) -> Tuple[str, ...]:
    if geometric_change:
        return CHANNELS
    if photometric_change:
        return tuple(c for c in CHANNELS if c in PHOTO_CHANNELS)
    return ()


# --------------------------------------------------------------- consensus
@dataclass(frozen=True)
class ConsensusResult:
    affine: np.ndarray                 # 2x3, prev-keyframe->frame
    n_neighbors: int                   # neighbours within 2r (excl. self)
    inlier_frac: float                 # over those neighbours
    deform_px: float                   # median inlier residual
    used_local: bool
    nbr_rms_px: float = 0.0            # RMS neighbour distance from query
    sigma_factor: float = 0.0          # sqrt(0.5*tr(Sxx^-1)) over inliers:
                                       # estimator sigma = sigma_e * factor
    n_inliers: int = 0                 # inlier count of the fit
    resid_ss: float = 0.0              # sum sq inlier residuals (dof noise)


def consensus_affine(src_all, dst_all, query_idx: int, radius: float, *,
                     neighbor_mult: float = CONSENSUS_NEIGHBOR_MULT,
                     resid_px: float = 2.5,
                     neighbor_idx: Optional[Sequence[int]] = None
                     ) -> Optional[ConsensusResult]:
    """Leave-one-out neighbour-consensus affine for one point.

    Neighbours are the other tracked points within
    ``neighbor_mult * radius`` of the query's previous-keyframe
    row position,
    robustly fitted.  ``neighbor_idx`` may supply a precomputed
    neighbour set (e.g. from a KD-tree); it is still filtered to
    spec (excl. self, within 2r).  Returns None when fewer than
    ``CONSENSUS_MIN_NEIGHBORS`` neighbours exist (caller falls back
    to the independent global alignment)."""
    s, d = _as_pts(src_all, "src_all"), _as_pts(dst_all, "dst_all")
    q = s[int(query_idx)]
    if neighbor_idx is None:
        dist = np.linalg.norm(s - q, axis=1)
        nbr = np.nonzero((dist > 0.0)
                         & (dist <= float(neighbor_mult)
                            * float(radius)))[0]
    else:
        nbr = np.array(sorted({int(j) for j in neighbor_idx}), dtype=int)
        if nbr.size:
            dist = np.linalg.norm(s[nbr] - q, axis=1)
            nbr = nbr[(dist > 0.0)
                      & (dist <= float(neighbor_mult) * float(radius))]
    nbr = nbr[nbr != int(query_idx)] if nbr.size else nbr
    return _consensus_core(s, d, nbr, resid_px, query_xy=q)


def _consensus_core(s: np.ndarray, d: np.ndarray, nbr: np.ndarray,
                    resid_px: float,
                    query_xy: Optional[np.ndarray] = None
                    ) -> Optional[ConsensusResult]:
    """Robust neighbour fit on pre-validated arrays (builder path)."""
    if nbr.size < CONSENSUS_MIN_NEIGHBORS:
        return None
    A, inl, resid = fit_affine_robust(s[nbr], d[nbr], resid_px=resid_px)
    frac = float(inl.mean()) if inl.size else 0.0
    # [Audit] deform over ALL neighbours (residuals clipped at
    # 2*resid_px), not inliers only: genuine non-rigid motion beyond
    # the inlier cap was discarded as outliers before the median, so
    # the deform test rarely fired.  The clip + majority-inlier_frac
    # gate (in _maybe_pair) keep foreground/background borders from
    # false-firing on rigid scenes.
    deform = float(np.median(np.minimum(resid, 2.0 * float(resid_px)))) \
        if resid.size else float("inf")
    if inl.any():
        ctr = s[nbr[inl]]
        q = ctr.mean(axis=0) if query_xy is None \
            else np.asarray(query_xy, dtype=np.float64)
        rms = float(np.sqrt(np.mean(
            np.linalg.norm(ctr - q, axis=1) ** 2)))
        # estimator-noise factor from the actual neighbour scatter:
        # Var(rotation) ~= Var(log-scale) ~= sigma_e^2 * 0.5*tr(Sxx^-1)
        # (Sxx = centred inlier scatter).  Near-collinear/thin
        # neighbour sets blow up automatically (fail-closed).
        cen = ctr - ctr.mean(axis=0)
        sxx = cen.T @ cen
        det = float(sxx[0, 0] * sxx[1, 1] - sxx[0, 1] * sxx[1, 0])
        tr_max = float(sxx[0, 0] + sxx[1, 1])
        if det > 1e-12 * max(tr_max, 1e-30) ** 2:
            sigma_factor = float(np.sqrt(
                0.5 * tr_max / det))
        else:
            sigma_factor = float("inf")
    else:
        rms = 0.0
        sigma_factor = 0.0
    return ConsensusResult(affine=A, n_neighbors=int(nbr.size),
                           inlier_frac=frac, deform_px=deform,
                           used_local=True, nbr_rms_px=rms,
                           sigma_factor=sigma_factor,
                           n_inliers=int(inl.sum()),
                           resid_ss=float(np.sum(resid[inl] ** 2))
                           if inl.any() else 0.0)


def global_affine_loo(src_all, dst_all, exclude_idx: int, *,
                      resid_px: float = 3.0) -> ConsensusResult:
    """Independent global keyframe alignment excluding the query point."""
    s, d = _as_pts(src_all, "src_all"), _as_pts(dst_all, "dst_all")
    keep = np.ones(len(s), dtype=bool)
    keep[int(exclude_idx)] = False
    if int(keep.sum()) == 0:
        A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        return ConsensusResult(affine=A, n_neighbors=0, inlier_frac=0.0,
                               deform_px=float("inf"), used_local=False)
    A, inl, resid = fit_affine_robust(s[keep], d[keep], resid_px=resid_px)
    frac = float(inl.mean()) if inl.size else 0.0
    deform = float(np.median(np.minimum(resid, 2.0 * float(resid_px)))) \
        if resid.size else float("inf")
    rms = 0.0
    if inl.any():
        kept_idx = np.nonzero(keep)[0]
        ctr = s[kept_idx[inl]]
        rms = float(np.sqrt(np.mean(
            np.linalg.norm(ctr - s[int(exclude_idx)], axis=1) ** 2)))
    return ConsensusResult(affine=A, n_neighbors=int(keep.sum()),
                           inlier_frac=frac, deform_px=deform,
                           used_local=False, nbr_rms_px=rms,
                           n_inliers=int(inl.sum()),
                           resid_ss=float(np.sum(resid[inl] ** 2))
                           if inl.any() else 0.0)


# ----------------------------------------------------------------- builder
@dataclass
class _Chain:
    point_id: int
    radius: float
    is_grid: bool
    kind: str
    last_row: TrackRow
    bad_streak: int = 0      # grid only: consecutive kf-inconsistent rows


def _det_parts(det) -> Tuple[float, float, float, str]:
    if hasattr(det, "x"):
        x, y = float(det.x), float(det.y)
        r = float(det.radius)
        kind = str(getattr(det, "kind", "harris"))
    else:
        x, y, r, kind = det
        x, y, r, kind = float(x), float(y), float(r), str(kind)
    if not (math.isfinite(x) and math.isfinite(y)
            and math.isfinite(r) and r > 0.0):
        raise ValueError("bad detection %r" % (det,))
    return x, y, r, kind


class SessionBuilder:
    """Assembles TrackRows + positive pairs keyframe by keyframe.

    Feed detections anchored at each keyframe plus, for chains
    propagated by the script's LK, their endpoints
    ``incoming[point_id] = (x, y, step_fb_err)`` (chain-max FB since
    the previous keyframe) and optional per-point ``photo_deltas``
    (mean |d log-lum| over the disk, PREVIOUS keyframe vs current
    frame — the pair being judged, not the chain anchor).
    Chains not fed are dropped (LK death).  Carried rows never pair.
    """

    def __init__(self, session_id: str,
                 instance_group: Optional[str] = None, *,
                 redetect_tol_frac: float = 0.35,
                 grid_redetect_tol_frac: float = 0.9,
                 redetect_tol_min: float = 2.5,
                 photo_delta_min: float = PHOTO_DELTA_MIN,
                 **kw):
        _reject_mask_kwargs(kw)
        self.session_id = str(session_id)
        self.instance_group = instance_group
        self.redetect_tol_frac = float(redetect_tol_frac)
        self.grid_redetect_tol_frac = float(grid_redetect_tol_frac)
        self.redetect_tol_min = float(redetect_tol_min)
        self.photo_delta_min = float(photo_delta_min)
        self._chains: Dict[int, _Chain] = {}
        self._rows: List[TrackRow] = []
        self._pairs: List[PairRecord] = []
        self._next_pid = 0
        self._last_frame: Optional[int] = None

    # -- internals -----------------------------------------------------
    def _anchor_row(self, frame_idx: int, x: float, y: float,
                    radius: float, is_grid: bool, kind: str) -> TrackRow:
        return TrackRow(session_id=self.session_id,
                        instance_group=self.instance_group,
                        frame=int(frame_idx), point_id=self._next_pid,
                        x=float(x), y=float(y), radius=float(radius),
                        independent_affine=IDENTITY_AFFINE,
                        step_fb_err=0.0, affine_keyframe_fb_err=0.0,
                        carried=False, is_grid=bool(is_grid),
                        kind=str(kind))

    def _global_loo_voters(self, src, dst, qidx: int,
                           voters: List[int], cache: dict
                           ) -> ConsensusResult:
        """Global alignment over the VOTER pool excluding ``qidx``
        (cached robust fit on voters, one LS refit on inliers)."""
        if not voters:
            return ConsensusResult(
                affine=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                n_neighbors=0, inlier_frac=0.0,
                deform_px=float("inf"), used_local=False)
        vi = np.array(voters, dtype=int)
        if "inl" not in cache:
            _A, inl, _r = fit_affine_robust(src[vi], dst[vi],
                                            resid_px=3.0)
            cache["inl"] = set(vi[inl].tolist())
            cache["A"] = _A
        keep = [v for v in voters if v != qidx and v in cache["inl"]]
        if len(keep) >= 3:
            A = fit_affine_ls(src[keep], dst[keep])
        else:
            others = [v for v in voters if v != qidx]
            A = fit_affine_ls(src[others], dst[others]) \
                if others else cache["A"]
        others = [v for v in voters if v != qidx]
        rms = 0.0
        ss = 0.0
        nin = 0
        if others:
            resid = affine_residuals(A, src[others], dst[others])
            inl = resid <= 3.0
            frac = float(inl.mean())
            deform = float(np.median(np.minimum(resid, 6.0))) \
                if resid.size else float("inf")
            nin = int(inl.sum())
            ss = float(np.sum(resid[inl] ** 2)) if inl.any() else 0.0
            if inl.any():
                ctr = src[np.array(others, dtype=int)[inl]]
                rms = float(np.sqrt(np.mean(
                    np.linalg.norm(ctr - src[qidx], axis=1) ** 2)))
        else:
            frac, deform = 0.0, float("inf")
        return ConsensusResult(affine=A, n_neighbors=len(others),
                               inlier_frac=frac, deform_px=deform,
                               used_local=False, nbr_rms_px=rms,
                               n_inliers=nin, resid_ss=ss)

    def _consensus_for_fed(self, fed_pids, src, dst,
                           voter_ok: Sequence[bool]):
        """Per-chain ConsensusResult (local LOO, else global LOO).

        Only VOTER chains (re-detected this keyframe AND
        step_fb_err <= STEP_FB_MAX) may vote: carried or drifting
        endpoints must never corrupt a valid point's independent
        affine / deform / kf_err.  Every fed chain still RECEIVES a
        consensus (from the voter pool); the query point's own track
        is always excluded (leave-one-out)."""
        out: Dict[int, ConsensusResult] = {}
        if not fed_pids:
            return out
        voters = [i for i, ok in enumerate(voter_ok) if ok]
        tree = cKDTree(src[voters]) if voters else None
        glob_cache: dict = {}
        for i, pid in enumerate(fed_pids):
            local = None
            if tree is not None:
                r = float(self._chains[pid].radius)
                ball = tree.query_ball_point(
                    src[i], CONSENSUS_NEIGHBOR_MULT * r)
                nbr = np.array(sorted({voters[j] for j in ball
                                       if voters[j] != i}), dtype=int)
                if nbr.size:
                    dd = np.linalg.norm(src[nbr] - src[i], axis=1)
                    nbr = nbr[dd > 0.0]
                if nbr.size < CONSENSUS_MIN_NEIGHBORS and len(voters) > 1:
                    # [Audit] sparse voter fields (e.g. lattice
                    # spacing whose diagonals fall just outside 2r)
                    # must not silently demote every point to the
                    # global fallback, which _maybe_pair rejects:
                    # take the nearest voters instead - still local,
                    # still leave-one-out.
                    kk = min(len(voters),
                             CONSENSUS_MIN_NEIGHBORS + 3)
                    # [Audit C3] capped neighbourhood: an uncapped
                    # kNN let voters hundreds of px away masquerade
                    # as a LOCAL consensus (used_local=True).
                    _dd, idxs = tree.query(
                        src[i], k=kk, distance_upper_bound=4.0 * r)
                    nbr = np.array(sorted(
                        {voters[int(j)] for j in np.atleast_1d(idxs)
                         if int(j) < len(voters)
                         and voters[int(j)] != i}), dtype=int)
                local = _consensus_core(src, dst, nbr, resid_px=2.5,
                                        query_xy=src[i])
            out[pid] = local if local is not None else \
                self._global_loo_voters(src, dst, i, voters, glob_cache)
        return out

    # -- public --------------------------------------------------------
    def add_keyframe(self, frame_idx: int, detections,
                     incoming: Optional[Mapping[int, Tuple[float, float, float]]] = None,
                     photo_deltas: Optional[Mapping[int, float]] = None,
                     **kw) -> List[TrackRow]:
        _reject_mask_kwargs(kw)
        frame_idx = int(frame_idx)
        if self._last_frame is not None and frame_idx <= self._last_frame:
            raise ValueError("keyframe frames must strictly increase "
                             "(%r after %r)" % (frame_idx, self._last_frame))
        dets = [_det_parts(d) for d in detections]
        incoming = dict(incoming or {})
        photo_deltas = dict(photo_deltas or {})
        for pid, val in incoming.items():
            if int(pid) not in self._chains:
                raise ValueError("incoming point_id %r has no live chain"
                                 % (pid,))
            ex, ey, fb = (float(val[0]), float(val[1]), float(val[2]))
            if not (math.isfinite(ex) and math.isfinite(ey)
                    and math.isfinite(fb) and fb >= 0.0):
                raise ValueError("bad LK endpoint for point %r: %r"
                                 % (pid, val))
        # [Audit] _last_frame advances only AFTER all validation, so a
        # rejected call leaves the builder retryable at the same frame.
        self._last_frame = frame_idx
        fed_pids = sorted(int(p) for p in incoming)
        # chains the LK did not feed are dead
        for pid in [p for p in self._chains if p not in set(fed_pids)]:
            del self._chains[pid]

        # greedy re-detection matching (endpoint <-> detection),
        # SAME radius tier AND SAME kind only (a detection at one
        # tier/kind must never be stolen by a chain of another:
        # [Audit B5] a lost corner must not claim a grid lattice
        # node and thereby vote/count as re-detected).  KD-tree ball
        # queries per (tier, kind, tol) group give the in-tolerance
        # candidate set without an O(P x D) scan.
        cands = []
        if dets and fed_pids:
            det_xy = np.array([(dx, dy) for (dx, dy, _r, _k) in dets],
                              dtype=np.float64)
            by_tier: Dict[Tuple[float, str], List[int]] = {}
            for j, (_dx, _dy, dr, dk) in enumerate(dets):
                by_tier.setdefault((round(float(dr), 6), str(dk)),
                                   []).append(j)
            tier_trees = {rk: (cKDTree(det_xy[idxs]), idxs)
                          for rk, idxs in by_tier.items()}
            groups: Dict[Tuple[float, str, float],
                         List[Tuple[int, float, float]]] = {}
            for pid in fed_pids:
                ch = self._chains[pid]
                cr = float(ch.radius)
                _frac = self.grid_redetect_tol_frac if ch.is_grid \
                    else self.redetect_tol_frac
                tol = max(self.redetect_tol_min, _frac * cr)
                groups.setdefault((round(cr, 6), str(ch.kind), float(tol)),
                                  []).append(
                    (pid, float(incoming[pid][0]),
                     float(incoming[pid][1])))
            for (rk, ckind, tol), group in groups.items():
                tk = (rk, ckind)
                if tk not in tier_trees:
                    continue
                tree_r, idxs_r = tier_trees[tk]
                pts_q = np.array([(x, y) for (_p, x, y) in group])
                for gi, ball in enumerate(
                        tree_r.query_ball_point(pts_q, tol)):
                    pid, ex, ey = group[gi]
                    for jj in ball:
                        j = idxs_r[jj]
                        dx, dy = det_xy[j]
                        cands.append(
                            (float(math.hypot(dx - ex, dy - ey)),
                             pid, int(j)))
        cands.sort()
        claimed_det: Dict[int, int] = {}
        used_det = set()
        for _dist, pid, j in cands:
            if pid in claimed_det or j in used_det:
                continue
            claimed_det[pid] = j
            used_det.add(j)

        # consensus affines over fed chains (prev row -> endpoint)
        src = np.array([(self._chains[p].last_row.x,
                         self._chains[p].last_row.y) for p in fed_pids],
                       dtype=np.float64).reshape(-1, 2)
        dst = np.array([(incoming[p][0], incoming[p][1])
                        for p in fed_pids],
                       dtype=np.float64).reshape(-1, 2)
        # consensus voters: re-detected NON-GRID chains with clean
        # step-FB.  Carried / high-FB chains receive a consensus but
        # never vote, and GRID chains never vote at all [Audit C2]:
        # on flat interiors LK returns ~zero flow with ~zero FB
        # error, which would let meaningless endpoints validate
        # each other.  Grid points are judged by voter consensus.
        voter_ok = [(not self._chains[pid].is_grid
                     and pid in claimed_det
                     and float(incoming[pid][2]) <= STEP_FB_MAX)
                    for pid in fed_pids]
        cons = self._consensus_for_fed(fed_pids, src, dst, voter_ok) \
            if fed_pids else {}
        # pooled endpoint-noise estimate for adaptive geom floors
        # (rigid fits only - see _pooled_noise_sigma).
        noise_sigma = _pooled_noise_sigma(list(cons.values()))

        new_rows: List[TrackRow] = []
        for i, pid in enumerate(fed_pids):
            chain = self._chains[pid]
            prev_row = chain.last_row
            ex, ey, fb = incoming[pid]
            cres = cons[pid]
            A = cres.affine
            if chain.is_grid:
                # [Audit C2] grid chains emit the LK ENDPOINT and
                # are non-carried on clean step-FB alone - requiring
                # a fixed lattice node within tol dropped ~75% of
                # endpoints (hit area at r=8/16), so consecutive
                # non-carried grid rows were rare.  A nearby node is
                # still CONSUMED via the wider grid tol (claim) so
                # duplicate chains don't pile up; the position/
                # consistency of the row is judged at the endpoint
                # under NON-GRID voter consensus (grid never votes),
                # which is also the flat-area guard: zero-flow LK
                # on flat interiors fails kf_err under real motion.
                row_x, row_y = float(ex), float(ey)
                carried = bool(float(fb) > STEP_FB_MAX)
            elif pid in claimed_det:
                dx, dy, _dr, _dk = dets[claimed_det[pid]]
                row_x, row_y, carried = float(dx), float(dy), False
            else:
                row_x, row_y, carried = float(ex), float(ey), True
            # kf consistency is evaluated at the EMITTED point (the
            # position downstream actually uses), under the voter
            # consensus affine - never the point's own track.
            Ainv = invert_affine(A)
            if Ainv is None:
                kf_err = float("inf")
            else:
                back = apply_affine(Ainv, np.array([[row_x, row_y]]))[0]
                kf_err = float(np.linalg.norm(
                    back - np.array([prev_row.x, prev_row.y])))
            if chain.is_grid:
                # [Part 1.3a] a grid row is only as good as its
                # consensus consistency: zero-flow LK on flat
                # interiors has step_fb ~ 0 but fails kf_err under
                # real motion.  Such rows go carried, and
                # GRID_MAX_BAD_STREAK consecutive bad rows RETIRE
                # the chain (row suppressed, chain dropped) so
                # flat chains don't linger forever.  Valid interior
                # tracks keep kf_err small under voter consensus
                # (local or global - see _maybe_pair) and survive.
                bad = bool(float(fb) > STEP_FB_MAX
                           or kf_err > AFFINE_KF_FB_MAX)
                chain.bad_streak = chain.bad_streak + 1 if bad else 0
                carried = bool(carried or bad)
                if chain.bad_streak >= GRID_MAX_BAD_STREAK:
                    del self._chains[pid]
                    continue
            row = TrackRow(
                session_id=self.session_id,
                instance_group=self.instance_group,
                frame=frame_idx, point_id=pid, x=row_x, y=row_y,
                radius=chain.radius,
                independent_affine=tuple(float(v) for v in A.ravel()),
                step_fb_err=float(fb), affine_keyframe_fb_err=kf_err,
                carried=carried, is_grid=chain.is_grid, kind=chain.kind)
            new_rows.append(row)
            self._maybe_pair(prev_row, row, cres,
                             float(photo_deltas.get(pid, 0.0)),
                             noise_sigma_px=noise_sigma)
            chain.last_row = row

        for j, (dx, dy, dr, dk) in enumerate(dets):
            if j in used_det:
                continue
            row = self._anchor_row(frame_idx, dx, dy, dr,
                                   dk == "grid", dk)
            self._next_pid += 1
            self._chains[row.point_id] = _Chain(
                point_id=row.point_id, radius=dr,
                is_grid=(dk == "grid"), kind=dk, last_row=row)
            new_rows.append(row)

        self._rows.extend(new_rows)
        return new_rows

    def _maybe_pair(self, prev_row: TrackRow, row: TrackRow,
                    cres: ConsensusResult, photo_delta: float,
                    noise_sigma_px: float = 0.0) -> None:
        if prev_row.carried or row.carried:
            return
        if row.step_fb_err > STEP_FB_MAX:
            return
        if row.affine_keyframe_fb_err > AFFINE_KF_FB_MAX:
            return
        local_ok = (cres.used_local
                    and cres.n_neighbors >= CONSENSUS_MIN_NEIGHBORS
                    and cres.inlier_frac >= CONSENSUS_MIN_INLIER_FRAC)
        if not local_ok and row.is_grid:
            # [Part 1.3a] valid FLAT-INTERIOR grid tracks have no
            # Harris voters within 4r, so no LOCAL consensus exists;
            # they may still pair when the GLOBAL voter consensus
            # (harris-only voters, grid never votes) certifies the
            # motion: majority inliers + the kf_err gate above
            # applied at the emitted endpoint.  Harris chains keep
            # the strict local requirement.
            local_ok = bool(cres.n_neighbors >= CONSENSUS_MIN_NEIGHBORS
                            and cres.n_inliers >= 3
                            and cres.inlier_frac
                            >= CONSENSUS_MIN_INLIER_FRAC)
        if not local_ok:
            return
        A = np.array(row.independent_affine,
                     dtype=np.float64).reshape(2, 3)
        geom = geometric_change_metrics(A, cres.deform_px,
                                        cres.sigma_factor,
                                        noise_sigma_px=noise_sigma_px,
                                        n_inliers=cres.n_inliers,
                                        resid_ss=cres.resid_ss)
        photo_change = bool(photo_delta >= self.photo_delta_min)
        channels = positive_channels(geom.changed, photo_change)
        if not channels:
            return
        self._pairs.append(PairRecord(
            session_id=self.session_id,
            instance_group=self.instance_group,
            point_id=row.point_id,
            frame_a=prev_row.frame, frame_b=row.frame,
            x_a=prev_row.x, y_a=prev_row.y, x_b=row.x, y_b=row.y,
            radius=row.radius, is_grid=row.is_grid, kind=row.kind,
            channels=channels, step_fb_err=row.step_fb_err,
            affine_keyframe_fb_err=row.affine_keyframe_fb_err,
            geometric_change=bool(geom.changed),
            photometric_change=photo_change,
            photo_delta=float(photo_delta),
            use_for_identity=self.instance_group is not None,
            use_for_view_spread=True))

    def finalize(self) -> Tuple[List[TrackRow], List[PairRecord]]:
        return list(self._rows), list(self._pairs)

    @property
    def rows(self) -> List[TrackRow]:
        return list(self._rows)

    @property
    def pairs(self) -> List[PairRecord]:
        return list(self._pairs)


# ------------------------------------------------------------- diagnostics
def support_count(rows: Sequence[TrackRow],
                  session_id: Optional[str] = None) -> int:
    """Detected (non-carried) rows only: carried never counts."""
    return sum(1 for r in rows if not r.carried
               and (session_id is None or r.session_id == session_id))


def channel_yield(pairs: Sequence[PairRecord],
                  session_ids: Optional[Sequence[str]] = None
                  ) -> Dict[Tuple[str, str], int]:
    """Per (session, channel) positive counts, zeros included."""
    if session_ids is None:
        session_ids = sorted({p.session_id for p in pairs})
    counts = {(s, c): 0 for s in session_ids for c in CHANNELS}
    for p in pairs:
        for c in p.channels:
            counts[(p.session_id, c)] = \
                counts.get((p.session_id, c), 0) + 1
    return counts


def median_channel_yield(pairs: Sequence[PairRecord],
                         session_ids: Sequence[str]) -> Dict[str, float]:
    counts = channel_yield(pairs, session_ids)
    return {c: float(np.median([counts.get((s, c), 0)
                                 for s in session_ids]))
            for c in CHANNELS}


@dataclass(frozen=True)
class YieldReport:
    sessions: Tuple[str, ...]
    counts: Dict[Tuple[str, str], int]
    medians: Dict[str, float]


def yield_report(pairs: Sequence[PairRecord],
                 session_ids: Sequence[str]) -> YieldReport:
    sessions = tuple(session_ids)
    return YieldReport(sessions=sessions,
                       counts=channel_yield(pairs, sessions),
                       medians=median_channel_yield(pairs, sessions))


# ------------------------------------------------------------------- splits
def assign_splits(metas: Sequence[Tuple[str, Optional[str]]],
                  smoke_sessions: Sequence[str] = (),
                  sizes: Optional[Mapping[str, int]] = None
                  ) -> Dict[str, str]:
    """session_id -> "fit"|"dev"|"test", split BY INSTANCE_GROUP.

    All sessions of one instance_group share a split (no group ever
    spans splits - checked by ``assert_split_hygiene``).  Each group
    is assigned by a STABLE hash of its ID (md5): non-smoke groups
    over (fit, dev, test), smoke groups over (fit, dev) only - smoke
    clips are NEVER test.  [Audit] the hash (vs sorted rotation)
    means adding/removing groups never moves existing assignments.
    A group containing any smoke session is treated as smoke.
    Unlabelled sessions are always fit (identity-excluded by
    construction; operators must not pool clips of test animals as
    unlabelled - that leakage is not detectable from metadata)."""
    out: Dict[str, str] = {}
    smoke = set(smoke_sessions or ())
    groups: Dict[str, List[str]] = {}
    for s, g in metas:
        if g is None:
            out[s] = "fit"
        else:
            groups.setdefault(g, []).append(s)
    def _hash_idx(group: str, n: int) -> int:
        return int(hashlib.md5(group.encode("utf-8"))
                   .hexdigest()[:8], 16) % n

    smoke_groups = {g for g, ss in groups.items()
                    if any(s in smoke for s in ss)}
    if sizes is not None:
        #: [1C.1 balanced FIT] greedy by group pair-count: largest
        #: groups first (deterministic tie-break on group id) into
        #: the currently lightest eligible split.  The md5 hash path
        #: (default, sizes=None) can strand a single tiny clip as
        #: the whole FIT split (the cat5-only FIT imbalance); with
        #: sizes known the splits balance by mined-pair mass instead
        #: of relying on manual --split-override.  Unlabelled
        #: sessions pre-load the fit total (they are fit-only).
        # NOTE: the sizes path trades the hash path's add-one-group
        # stability for balance -- callers opt in explicitly.
        totals = {"fit": 0, "dev": 0, "test": 0}
        for s, g in metas:
            if g is None:
                totals["fit"] += int(sizes.get(s, 0))
        gsize = {g: sum(int(sizes.get(s, 0)) for s in ss)
                 for g, ss in groups.items()}
        #: smoke groups first: they may only take fit/dev, so dealing
        #: them before the open groups keeps "test" reachable for the
        #: remaining groups instead of stranding it empty.
        _order = sorted(groups, key=lambda gg: (gg not in smoke_groups,
                                                -gsize[gg], gg))
        for g in _order:
            eligible = ("fit", "dev") if g in smoke_groups \
                else ("fit", "dev", "test")
            split = min(eligible,
                        key=lambda sp: (totals[sp], eligible.index(sp)))
            totals[split] += gsize[g]
            for s in groups[g]:
                out[s] = split
        return out
    for g, ss in groups.items():
        if g in smoke_groups:
            split = ("fit", "dev")[_hash_idx(g, 2)]
        else:
            split = ("fit", "dev", "test")[_hash_idx(g, 3)]
        for s in ss:
            out[s] = split
    return out


def assert_split_hygiene(pairs: Sequence[PairRecord],
                         split_map: Mapping[str, str],
                         smoke_sessions: Sequence[str] = ()) -> None:
    """Fail-closed split hygiene over mined pairs:
    unlabelled sessions are fit-only and never carry identity
    weight; smoke sessions never sit in test; every instance_group
    is disjoint across splits (zero group overlap)."""
    smoke = set(smoke_sessions or ())
    group_splits: Dict[str, set] = {}
    for p in pairs:
        split = split_map.get(p.session_id)
        if split is None:
            raise AssertionError(
                "session %r missing from split_map" % (p.session_id,))
        if p.instance_group is None:
            if split != "fit":
                raise AssertionError(
                    "unlabelled session %r assigned to %r (fit-only)"
                    % (p.session_id, split))
            if p.use_for_identity:
                raise AssertionError(
                    "unlabelled pair (session %r, point %r) claims "
                    "identity weight" % (p.session_id, p.point_id))
            continue
        if p.session_id in smoke and split == "test":
            raise AssertionError(
                "smoke session %r assigned to test (smoke clips are "
                "excluded from test)" % (p.session_id,))
        group_splits.setdefault(p.instance_group, set()).add(split)
    for g, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            raise AssertionError(
                "instance_group %r spans splits %s (must be disjoint)"
                % (g, sorted(splits)))


def assert_session_hygiene(metas: Sequence[Tuple[str, Optional[str]]],
                           split_map: Mapping[str, str],
                           smoke_sessions: Sequence[str] = ()) -> None:
    """Fail-closed split hygiene over ALL session metadata (not just
    sessions that happen to have pairs).  [Audit] zero-pair /
    globals-only sessions must not slip past unchecked: every meta
    session must appear in split_map exactly once, groups disjoint,
    smoke never test, unlabelled fit-only."""
    smoke = set(smoke_sessions or ())
    group_splits: Dict[str, set] = {}
    seen = set()
    for s, g in metas:
        if s in seen:
            raise AssertionError("duplicate session %r in metas" % (s,))
        seen.add(s)
        split = split_map.get(s)
        if split is None:
            raise AssertionError("session %r missing from split_map"
                                 % (s,))
        if g is None:
            if split != "fit":
                raise AssertionError(
                    "unlabelled session %r assigned to %r (fit-only)"
                    % (s, split))
            continue
        if s in smoke and split == "test":
            raise AssertionError(
                "smoke session %r assigned to test (smoke clips are "
                "excluded from test)" % (s,))
        group_splits.setdefault(g, set()).add(split)
    for g, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            raise AssertionError(
                "instance_group %r spans splits %s (must be disjoint)"
                % (g, sorted(splits)))

```
