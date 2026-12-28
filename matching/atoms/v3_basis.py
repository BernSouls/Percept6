"""Percept6 Learned Atoms - v3 patch basis (Part 1, spec v11.0 s.1).

Six atom forms over the per-view v2 precompute (placemap
``_v2_precompute``, which also exposes the smoothed log-opponent
planes ``o1_s``/``o2_s``).  Every block returns
``(vec, valid, valid_dims, dir_valid, coherence)`` plus
``basis_version="v3"`` (see :class:`V3Block`); LAYOUT blocks add
``polarity_valid`` / ``axial_valid`` / ``contrast``.

Forms (dims / min_dims frozen for Part 1):
  BOUNDARY-full      17 / 9   Di Zenzo tensor, 2 rings x 8 axial
                              soft bins relative to ang0(center)
                              + mean magnitude.  Validity: mean
                              tensor trace over the valid disk
                              >= TRACE_FLOOR (total Di Zenzo trace,
                              so isoluminant chroma edges - zero
                              luminance gradient, nonzero opponent
                              gradients - stay valid).  ang0 is kept
                              at low centre coherence
                              (dir_valid=False then).
  BOUNDARY-collapsed 2 / 2   (mean_mag_inner, mean_mag_outer) raw
                              Di Zenzo magnitude means - never a
                              normalised histogram.  Used iff either
                              side's dir_valid is False.
  COLOUR              6 / 3   inner/outer means + disk std of
                              (o1_s, o2_s) over valid_col.  Flat,
                              non-dark/non-clipped patches are valid
                              (no chroma-presence requirement).
  SURFACE            10 / 5   As v2 (3 log-lum DoG bands, log std,
                              directionality rotated to ang0(center),
                              coherence, band-0 std/p90/patchiness).
                              Valid unless dark/clipped/empty.
  LAYOUT-pol         17 / 9   Polar sampling of log-lum smoothed at
                              r/8 (8 rings x 64 sectors, mean
                              subtracted), aligned to ang0 with the
                              +pi flip toward the brighter
                              half-disk when |half_diff|/c_pol
                              >= POLARITY_FLOOR (else
                              polarity_valid=False).  vec = 2x8
                              ring x half-disk means + (centre -
                              outer), all / c_pol.  Invalid if
                              c_pol < CONTRAST_FLOOR.
  LAYOUT-ax           9 / 5   Independent axial form: recomputed
                              from the raw zero-mean polar samples
                              (fold s <-> s+32), c_ax = std of the
                              folded samples, vec = 2x4 (merged
                              rings x axial quadrants) + (centre -
                              outer), all / c_ax.  axial_valid=False
                              if c_ax < CONTRAST_FLOOR.  Used iff
                              either side's polarity_valid is False.

STRUCTURE (24) is context-only in the spec and deliberately NOT
one of the six atom forms; it never enters an atom.  Radii are
short_side / {32, 22, 16} tiers (detector scaling is Prompt 2).
No GT masks anywhere: inputs are the pipeline's own validity
planes only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter as _gf

BASIS_VERSION = "v3"
RADII_DIVISORS: Tuple[int, ...] = (32, 22, 16)

#: Frozen Part-1 floors (spec starred values; dev-tunable later).
TRACE_FLOOR = 1e-3          # mean Di Zenzo trace (log-grad^2 units)
DIR_COHERENCE_MIN = 0.30    # centre tensor coherence for dir_valid
POLARITY_FLOOR = 0.20       # |half_diff| / c_pol
CONTRAST_FLOOR = 0.05       # c_pol / c_ax floor (log-lum std units)

FORM_DIMS: Dict[str, int] = {
    "BOUNDARY-full": 17, "BOUNDARY-collapsed": 2, "COLOUR": 6,
    "SURFACE": 10, "LAYOUT-pol": 17, "LAYOUT-ax": 9,
}
MIN_DIMS: Dict[str, int] = {
    "BOUNDARY-full": 9, "BOUNDARY-collapsed": 2, "COLOUR": 3,
    "SURFACE": 5, "LAYOUT-pol": 9, "LAYOUT-ax": 5,
}
BOUNDARY_FORMS = ("BOUNDARY-full", "BOUNDARY-collapsed")
LAYOUT_FORMS = ("LAYOUT-pol", "LAYOUT-ax")


@dataclass(frozen=True)
class V3Block:
    """One form's measurement on one patch (the spec block contract)."""
    vec: Tuple[float, ...]
    valid: bool
    valid_dims: int
    dir_valid: bool
    coherence: float
    basis_version: str = BASIS_VERSION
    #: LAYOUT gates (True = not polarity/axial gated; only
    #: meaningful on LAYOUT-pol / LAYOUT-ax blocks).
    polarity_valid: bool = True
    axial_valid: bool = True
    #: c_pol (LAYOUT-pol) / c_ax (LAYOUT-ax) in log-lum units.
    contrast: float = 0.0


def radii_for_shape(shape) -> Tuple[int, ...]:
    """Tier radii: short_side / {32, 22, 16} (never whole-frame)."""
    short = int(min(int(shape[0]), int(shape[1])))
    return tuple(max(2, short // d) for d in RADII_DIVISORS)


# ------------------------------------------------------------- geometry
class _Patch:
    """Bbox-sliced disk geometry + plane slices for one anchor."""

    def __init__(self, pre, anchor, radius):
        self.pre = pre
        h, w = np.asarray(pre["log_raw"]).shape[:2]
        r = max(float(radius), 0.5)
        self.r = r
        x0, y0 = float(anchor[0]), float(anchor[1])
        self.cx = int(np.clip(round(x0), 0, w - 1))
        self.cy = int(np.clip(round(y0), 0, h - 1))
        rad = int(math.ceil(r)) + 1
        self.xmin, self.xmax = max(0, int(math.floor(x0 - rad))), \
            min(w, int(math.ceil(x0 + rad)) + 1)
        self.ymin, self.ymax = max(0, int(math.floor(y0 - rad))), \
            min(h, int(math.ceil(y0 + rad)) + 1)
        yy, xx = np.mgrid[self.ymin:self.ymax, self.xmin:self.xmax]
        self.dx = xx.astype(np.float64) - x0
        self.dy = yy.astype(np.float64) - y0
        self.rr = np.hypot(self.dx, self.dy)
        self.disk = self.rr <= r
        self.inner = self.disk & (self.rr <= 0.5 * r)
        self.outer = self.disk & (self.rr > 0.5 * r)

    def plane(self, key):
        return np.asarray(self.pre[key])[self.ymin:self.ymax,
                                         self.xmin:self.xmax]

    @property
    def ang0_center(self) -> float:
        return float(self.plane("ang0")[self.cy - self.ymin,
                                        self.cx - self.xmin]) \
            if self.disk.any() else 0.0


def _tensor(planes):
    """Di Zenzo (jxx, jyy, jxy, trace, coherence) from gradient planes."""
    gx_lg, gy_lg = planes["gx_lg"], planes["gy_lg"]
    gx_o1, gy_o1 = planes["gx_o1"], planes["gy_o1"]
    gx_o2, gy_o2 = planes["gx_o2"], planes["gy_o2"]
    jxx = gx_lg * gx_lg + gx_o1 * gx_o1 + gx_o2 * gx_o2
    jyy = gy_lg * gy_lg + gy_o1 * gy_o1 + gy_o2 * gy_o2
    jxy = gx_lg * gy_lg + gx_o1 * gy_o1 + gx_o2 * gy_o2
    trace = jxx + jyy
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    coh = np.where(trace > 0.0, disc / np.maximum(trace, 1e-30), 0.0)
    return jxx, jyy, jxy, trace, coh


def _center_stats(patch: _Patch, trace, coh):
    """Centre-pixel (trace, coherence, dir_valid) - ang0 kept regardless."""
    cy, cx = patch.cy - patch.ymin, patch.cx - patch.xmin
    tr_c = float(trace[cy, cx]) if trace.size else 0.0
    co_c = float(coh[cy, cx]) if coh.size else 0.0
    dir_valid = bool(tr_c > 0.0 and co_c >= DIR_COHERENCE_MIN)
    return tr_c, co_c, dir_valid


# --------------------------------------------------------------- forms
def _boundary_blocks(patch: _Patch):
    mag = patch.plane("mag").astype(np.float64)
    ang0 = patch.plane("ang0").astype(np.float64)
    valid_grad = patch.plane("valid_grad")
    _jxx, _jyy, _jxy, trace, coh = _tensor(
        {k: patch.plane(k).astype(np.float64)
         for k in ("gx_lg", "gy_lg", "gx_o1", "gy_o1", "gx_o2", "gy_o2")})
    _tr_c, co_c, dir_valid = _center_stats(patch, trace, coh)
    disk_v = patch.disk & valid_grad
    mean_trace = float(trace[disk_v].mean()) if disk_v.any() else 0.0
    valid = bool(disk_v.any() and mean_trace >= TRACE_FLOOR)
    rel = (ang0 - patch.ang0_center) % math.pi
    vec = np.zeros(17, dtype=np.float64)
    collapsed = np.zeros(2, dtype=np.float64)
    full_dims = 0
    coll_dims = 0
    for ring_i, ring_mask in enumerate((patch.inner, patch.outer)):
        rm = ring_mask & valid_grad
        if rm.any():
            collapsed[ring_i] = float(mag[rm].mean())
            coll_dims += 1
        if rm.any() and float(mag[rm].sum()) > 1e-12:
            pos = (rel[rm] / math.pi * 8.0) % 8.0
            i0 = np.floor(pos).astype(int) % 8
            frac = pos - np.floor(pos)
            hist = (np.bincount(i0, weights=mag[rm] * (1.0 - frac),
                                minlength=8)
                    + np.bincount((i0 + 1) % 8,
                                  weights=mag[rm] * frac,
                                  minlength=8)).astype(float)
            tot = float(hist.sum())
            if tot > 1e-12:
                vec[ring_i * 8:(ring_i + 1) * 8] = hist / tot
                full_dims += 8
    use_disk = disk_v if disk_v.any() else patch.disk
    if use_disk.any():
        vec[16] = float(mag[use_disk].mean())
        full_dims += 1
    full = V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_dims=int(full_dims), dir_valid=dir_valid,
                   coherence=float(co_c))
    coll = V3Block(vec=tuple(float(v) for v in collapsed), valid=valid,
                   valid_dims=coll_dims, dir_valid=dir_valid,
                   coherence=float(co_c))
    return full, coll


def _colour_block(patch: _Patch):
    from matching.m70.placemap import V2_VALID_FRAC_MIN
    valid_col = patch.plane("valid_col")
    o1 = patch.plane("o1_s").astype(np.float64)
    o2 = patch.plane("o2_s").astype(np.float64)
    vec = np.zeros(6, dtype=np.float64)
    valid_dims = 0
    for base, mask in ((0, patch.inner & valid_col),
                       (2, patch.outer & valid_col)):
        if not mask.any():
            mask = patch.disk & valid_col
        if mask.any():
            vec[base] = float(o1[mask].mean())
            vec[base + 1] = float(o2[mask].mean())
            valid_dims += 2
    vm = patch.disk & valid_col
    if vm.any():
        vec[4] = float(o1[vm].std())
        vec[5] = float(o2[vm].std())
        valid_dims += 2
    frac = float(vm.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    valid = bool(patch.disk.any() and frac >= V2_VALID_FRAC_MIN)
    return V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_dims=int(valid_dims), dir_valid=True,
                   coherence=0.0)


def _surface_block(patch: _Patch):
    valid_grad = patch.plane("valid_grad")
    disk_v = patch.disk & valid_grad
    vec = np.zeros(10, dtype=np.float64)
    valid = bool(disk_v.any())
    coherence = 0.0
    if valid:
        maps = patch.pre["surface_maps"]
        for k in range(3):
            mk = np.nan_to_num(
                np.asarray(maps[k])[patch.ymin:patch.ymax,
                                    patch.xmin:patch.xmax].astype(
                                        np.float64),
                nan=0.0, posinf=0.0, neginf=0.0)
            vec[k] = float(mk[disk_v].mean())
        log_s = np.nan_to_num(patch.plane("log_lum_s").astype(np.float64),
                              nan=0.0, posinf=0.0, neginf=0.0)
        vec[3] = float(log_s[disk_v].std())
        gx = patch.plane("gx_lg").astype(np.float64)[disk_v]
        gy = patch.plane("gy_lg").astype(np.float64)[disk_v]
        jxx_s = float(np.mean(gx * gx))
        jyy_s = float(np.mean(gy * gy))
        jxy_s = float(np.mean(gx * gy))
        tr_s = jxx_s + jyy_s
        if tr_s > 1e-12:
            a2 = 2.0 * patch.ang0_center
            c2 = (jxx_s - jyy_s) / tr_s
            s2 = 2.0 * jxy_s / tr_s
            vec[4] = float(c2 * math.cos(a2) + s2 * math.sin(a2))
            vec[5] = float(-c2 * math.sin(a2) + s2 * math.cos(a2))
            coherence = float(min(1.0, math.hypot(c2, s2)))
            vec[6] = coherence
        mk0 = np.nan_to_num(
            np.asarray(maps[0])[patch.ymin:patch.ymax,
                                patch.xmin:patch.xmax].astype(np.float64),
            nan=0.0, posinf=0.0, neginf=0.0)[disk_v]
        if mk0.size:
            mu, sd = float(mk0.mean()), float(mk0.std())
            vec[7] = sd
            vec[8] = float(np.percentile(mk0, 90))
            z_patch = (mk0 - mu) / max(sd, 1e-6)
            vec[9] = float(np.mean(1.0 / (1.0 + np.exp(
                -np.clip(z_patch - 1.0, -30.0, 30.0)))))
    return V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_dims=10 if valid else 0, dir_valid=True,
                   coherence=float(coherence))


# -------------------------------------------------------------- LAYOUT
def _polar_samples(patch: _Patch):
    """Zero-mean 8x64 polar samples of log-lum smoothed at r/8.

    Returns (Z, present) with Z mean-subtracted over present cells
    (missing cells read 0 after subtraction)."""
    h, w = np.asarray(patch.pre["log_raw"]).shape[:2]
    log_raw = np.asarray(patch.pre["log_raw"], dtype=np.float64)
    valid = np.asarray(patch.pre["valid"], dtype=bool)
    sigma = max(1.0, patch.r / 8.0)
    den = _gf(valid.astype(np.float64), sigma=sigma)
    num = _gf(np.where(valid, log_raw, 0.0), sigma=sigma)
    smooth = np.where(den > 1e-8, num / np.maximum(den, 1e-8), log_raw)
    sm = smooth[patch.ymin:patch.ymax, patch.xmin:patch.xmax]
    vm = patch.plane("valid") & patch.disk
    theta = np.mod(np.arctan2(patch.dy, patch.dx), 2.0 * math.pi)
    sector = np.clip((theta / (2.0 * math.pi) * 64.0).astype(int), 0, 63)
    ring = np.clip((patch.rr / patch.r * 8.0).astype(int), 0, 7)
    Z = np.zeros((8, 64), dtype=np.float64)
    present = np.zeros((8, 64), dtype=bool)
    vals = sm[vm]
    if vals.size:
        np.add.at(Z, (ring[vm], sector[vm]), vals)
        cnt = np.zeros((8, 64), dtype=np.float64)
        np.add.at(cnt, (ring[vm], sector[vm]), 1.0)
        present = cnt > 0
        Z = np.where(present, Z / np.maximum(cnt, 1.0), 0.0)
        Z = np.where(present, Z - float(Z[present].mean()), 0.0)
    return Z, present


def _layout_blocks(patch: _Patch):
    Z, present = _polar_samples(patch)
    present_frac = float(present.mean()) if present.size else 0.0
    c_pol = float(Z[present].std()) if present.any() else 0.0
    ang0c = patch.ang0_center % math.pi
    shift = int(round(ang0c / (2.0 * math.pi) * 64.0)) % 64
    bright0 = [(shift - 16 + k) % 64 for k in range(32)]
    dark0 = [(shift + 16 + k) % 64 for k in range(32)]
    prof = np.where(present, Z, np.nan)
    with np.errstate(all="ignore"):
        half_diff = float(np.nanmean(prof[:, bright0])
                          - np.nanmean(prof[:, dark0])) \
            if present.any() else 0.0
    ratio = abs(half_diff) / c_pol if c_pol > 0.0 else 0.0
    polarity_valid = bool(c_pol >= CONTRAST_FLOOR
                          and present_frac >= 0.5
                          and ratio >= POLARITY_FLOOR)
    if half_diff < 0.0:
        bright0, dark0 = dark0, bright0
    center_c = float(np.nanmean(prof[0])) if present[0].any() else 0.0
    outer_c = float(np.nanmean(prof[7])) if present[7].any() else 0.0
    # ---- polarized: 2 (half-disks) x 8 rings + centre-outer, / c_pol
    pol_vec = np.zeros(17, dtype=np.float64)
    pol_dims = 0
    if c_pol > 0.0:
        for ri in range(8):
            for hi, cols in enumerate((bright0, dark0)):
                sel = present[ri, cols]
                if sel.any():
                    pol_vec[hi * 8 + ri] = \
                        float(Z[ri, cols][sel].mean()) / c_pol
                    pol_dims += 1
        pol_vec[16] = (center_c - outer_c) / c_pol
        pol_dims += 1
    pol = V3Block(vec=tuple(float(v) for v in pol_vec),
                  valid=bool(polarity_valid), valid_dims=int(pol_dims),
                  dir_valid=bool(polarity_valid),
                  coherence=float(min(1.0, ratio)),
                  polarity_valid=bool(polarity_valid),
                  axial_valid=False, contrast=float(c_pol))
    # ---- axial: INDEPENDENT fold of the raw zero-mean samples
    F = np.zeros((8, 32), dtype=np.float64)
    fpresent = np.zeros((8, 32), dtype=bool)
    for s in range(32):
        both = present[:, s] & present[:, s + 32]
        only_a = present[:, s] & ~present[:, s + 32]
        only_b = present[:, s + 32] & ~present[:, s]
        F[both, s] = 0.5 * (Z[both, s] + Z[both, s + 32])
        F[only_a, s] = Z[only_a, s]
        F[only_b, s] = Z[only_b, s + 32]
        fpresent[:, s] = both | only_a | only_b
    c_ax = float(F[fpresent].std()) if fpresent.any() else 0.0
    axial_valid = bool(c_ax >= CONTRAST_FLOOR and present_frac >= 0.5)
    shift_ax = int(round(ang0c / math.pi * 32.0)) % 32
    quad0 = [(shift_ax + k) % 32 for k in range(16)]
    quad1 = [(shift_ax + 16 + k) % 32 for k in range(16)]
    ax_vec = np.zeros(9, dtype=np.float64)
    ax_dims = 0
    if c_ax > 0.0:
        for mi in range(4):
            rows = (2 * mi, 2 * mi + 1)
            for qi, cols in enumerate((quad0, quad1)):
                sel = fpresent[list(rows)][:, cols]
                if sel.any():
                    ax_vec[mi * 2 + qi] = \
                        float(F[list(rows)][:, cols][sel].mean()) / c_ax
                    ax_dims += 1
        ax_vec[8] = (center_c - outer_c) / c_ax
        ax_dims += 1
    ax = V3Block(vec=tuple(float(v) for v in ax_vec),
                 valid=bool(axial_valid), valid_dims=int(ax_dims),
                 dir_valid=False, coherence=float(min(1.0, ratio)),
                 polarity_valid=False, axial_valid=bool(axial_valid),
                 contrast=float(c_ax))
    return pol, ax


# ------------------------------------------------------------- public
def extract_forms(precompute, anchor, radius) -> Dict[str, V3Block]:
    """All six v3 forms for one (anchor, radius) on a precompute dict.

    ``precompute`` is a placemap ``_v2_precompute`` return (with
    ``o1_s``/``o2_s`` exposed).  ``anchor`` is pixel ``(x, y)``."""
    patch = _Patch(precompute, anchor, radius)
    full, coll = _boundary_blocks(patch)
    pol, ax = _layout_blocks(patch)
    return {
        "BOUNDARY-full": full,
        "BOUNDARY-collapsed": coll,
        "COLOUR": _colour_block(patch),
        "SURFACE": _surface_block(patch),
        "LAYOUT-pol": pol,
        "LAYOUT-ax": ax,
    }


def extract_form(precompute, anchor, radius, form) -> V3Block:
    return extract_forms(precompute, anchor, radius)[form]


def select_boundary_form(a: V3Block, b: V3Block) -> str:
    """Two-sided rule: collapsed iff either side lacks dir_valid."""
    return "BOUNDARY-full" if (a.dir_valid and b.dir_valid) \
        else "BOUNDARY-collapsed"


def select_layout_form(a: V3Block, b: V3Block) -> str:
    """Two-sided rule: axial iff either side lacks polarity_valid.

    Inputs are the two patches' LAYOUT-pol blocks."""
    return "LAYOUT-pol" if (a.polarity_valid and b.polarity_valid) \
        else "LAYOUT-ax"


class MultiScaleV3:
    """Lazy per-tier v2 precompute cache + v3 form extraction.

    Radii come from :func:`radii_for_shape` (short_side /
    {32, 22, 16}); each tier's precompute is built once via
    placemap ``_v2_precompute`` and cached."""

    def __init__(self, grey, rgb):
        self.grey = grey
        self.rgb = rgb
        self._cache: Dict[float, dict] = {}

    def radii(self) -> Tuple[int, ...]:
        return radii_for_shape(np.asarray(self.grey).shape)

    def precompute(self, radius) -> dict:
        key = float(radius)
        if key not in self._cache:
            from matching.m70.placemap import _v2_precompute
            self._cache[key] = _v2_precompute(self.grey, self.rgb, key)
        return self._cache[key]

    def forms(self, anchor, radius) -> Dict[str, V3Block]:
        return extract_forms(self.precompute(radius), anchor, radius)
