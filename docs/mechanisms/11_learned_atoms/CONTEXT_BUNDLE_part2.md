### `learned_atoms/v3_basis.py:1-915`

```python
"""Percept6 Learned Atoms - patch basis (spec v11.0; BASIS_VERSION below).

Six atom forms over the per-view v2 precompute (placemap
``_view_precompute``, which also exposes smoothed opponent planes).
Every block returns
``(vec, valid, valid_dims, dir_valid, coherence)`` plus
``basis_version="v7"`` (see :class:`V3Block`); LAYOUT blocks add
``polarity_valid`` / ``axial_valid`` / ``contrast``.

Forms (dims / min_dims frozen for Part 1):
  BOUNDARY-full      18 / 9   Di Zenzo tensor, 2 rings x 8 axial
                              soft bins relative to the pooled inner-disk
                              orientation + mean magnitude + [1D.5]
                              chroma log energy share.  Validity: mean
                              tensor trace over the valid disk
                              >= TRACE_FLOOR (total Di Zenzo trace,
                              so isoluminant chroma edges - zero
                              luminance gradient, nonzero opponent
                              gradients - stay valid).  ang0 is kept
                              at low centre coherence
                              (dir_valid=False then).
  BOUNDARY-collapsed 2 / 1   (mean_mag_inner, mean_mag_outer) raw
                              Di Zenzo magnitude means - never a
                              normalised histogram.  Used iff either
                              side's dir_valid is False.
  COLOUR              8 / 3   inner/outer means + disk std of
                              luminance-normalized Lab opponents
                              (a_s, b_s scaled by the patch cube-root
                              luminance factor) over valid_col, with
                              the v2 SNR abstain restored per region,
                              + [1D.5] centre-surround vector dAB and
                              dL in the same per-ring denom units.
                              Flat, non-dark/non-clipped patches are
                              valid (no chroma-presence requirement).
  SURFACE            12 / 5   As v2 (3 log-lum DoG bands, log std,
                              directionality rotated to the pooled
                              orientation, coherence, band-0
                              std/p90/patchiness) + [1D.5] log-band
                              energy ratios log(E1/E0), log(E2/E0).
                              Valid unless dark/clipped/empty.
  LAYOUT-pol         35 / 14  Polar sampling of log-lum smoothed at
                              r/8 (8 rings x 64 bins, mean
                              subtracted), aligned to ang0 with the
                              +pi flip toward the brighter
                              half-disk when |half_diff|/c_pol
                              >= POLARITY_FLOOR (else
                              polarity_valid=False).  vec = 4 ring
                              groups x 8 angular sectors (pi/4 each,
                              centred at ang0 + k*pi/4) + (centre -
                              outer) + [1D.5] log(c_pol) +
                              normalized polarity, sectors / c_pol -
                              distinguishes
                              junctions (+, T, L, line-end) that
                              BOUNDARY cannot.  Invalid if
                              c_pol < CONTRAST_FLOOR.
  LAYOUT-ax          18 / 1   Independent axial form: recomputed
                              from the raw zero-mean polar samples
                              (fold s <-> s+32), c_ax = std of the
                              folded samples, vec = 4 ring groups
                              x 4 axial sectors (pi/4 each, centred
                              at ang0 + k*pi/4) + (centre - outer)
                              + [1D.5] log(c_ax), sectors / c_ax.
                              axial_valid=False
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

BASIS_VERSION = "v7"  # [S2.2-3] COLOUR vec[7] raw dL* -> log-luminance contrast (was v6: [1D.5] SURFACE band ratios; LAYOUT 4-group + logcontrast/polarity; BOUNDARY chroma share; COLOUR centre-surround dims)
RADII_DIVISORS: Tuple[int, ...] = (32, 22, 16)

#: Frozen Part-1 floors (spec starred values; dev-tunable later).
TRACE_FLOOR = 1e-3          # mean Di Zenzo trace (log-grad^2 units)
#: pair-level: both sides below this mean chroma (Lab units) abstain
COLOUR_CHROMA_FLOOR = 0.5
#: cube-root luminance denominator floor for COLOUR (L* ~ 25)
COLOUR_DENOM_FLOOR = 0.35
#: per-ring/disk valid-pixel coverage floor for dim validity
COVERAGE_RING_MIN = 0.5
DIR_COHERENCE_MIN = 0.30    # pooled inner-disk tensor coherence for dir_valid
POLARITY_FLOOR = 0.20       # |half_diff| / c_pol
CONTRAST_FLOOR = 0.05       # c_pol / c_ax floor (log-lum std units)

FORM_DIMS: Dict[str, int] = {
    "BOUNDARY-full": 18, "BOUNDARY-collapsed": 2, "COLOUR": 8,
    "SURFACE": 12, "LAYOUT-pol": 35, "LAYOUT-ax": 18,
}
MIN_DIMS: Dict[str, int] = {
    #: [1A.3] BOUNDARY-collapsed 2->1 and LAYOUT-ax 5->1: both are
    #: designed fallbacks whose whole point is scoring on a REDUCED
    #: dim set (one surviving ring under partial occlusion; the
    #: rotation-invariant centre-outer dim alone when the alignment
    #: axis is unreliable).  At 2/5 those pairs abstained in
    #: dz2_vector (|mask_a & mask_b| < min_dims) exactly when the
    #: form was selected as the fallback.
    "BOUNDARY-full": 9, "BOUNDARY-collapsed": 1, "COLOUR": 3,
    "SURFACE": 5, "LAYOUT-pol": 14, "LAYOUT-ax": 1,
}
BOUNDARY_FORMS = ("BOUNDARY-full", "BOUNDARY-collapsed")
LAYOUT_FORMS = ("LAYOUT-pol", "LAYOUT-ax")


@dataclass(frozen=True)
class V3Block:
    """One form's measurement on one patch (the spec block contract).

    ``valid_mask`` is the per-dimension validity tuple
    (``len == len(vec)``); ``valid_dims`` is its count.  Pairwise
    distances AND the two masks: V = mask(a) & mask(b) (Prompt 3),
    so a half-clipped ring invalidates only its own dims."""
    vec: Tuple[float, ...]
    valid: bool
    valid_mask: Tuple[bool, ...]
    dir_valid: bool
    coherence: float
    basis_version: str = BASIS_VERSION
    #: LAYOUT gates (True = not polarity/axial gated; only
    #: meaningful on LAYOUT-pol / LAYOUT-ax blocks).
    polarity_valid: bool = True
    axial_valid: bool = True
    #: c_pol (LAYOUT-pol) / c_ax (LAYOUT-ax) in log-lum units.
    contrast: float = 0.0
    #: mean chroma magnitude (Lab units) over the disk; COLOUR
    #: blocks only (``inf`` elsewhere).  Pair-level achromatic
    #: abstention lives in ``fit_artifacts.dz2_vector`` — a single
    #: grey patch is a valid measurement vs a chromatic one.
    chroma_mean: float = float("inf")

    def __post_init__(self) -> None:
        if len(self.valid_mask) != len(self.vec):
            raise ValueError(
                "valid_mask len %d != vec len %d"
                % (len(self.valid_mask), len(self.vec)))

    @property
    def valid_dims(self) -> int:
        return int(sum(self.valid_mask))


def radii_for_shape(shape) -> Tuple[int, ...]:
    """Tier radii: short_side / {32, 22, 16} (never whole-frame).
    Duplicates from very small frames are collapsed (order kept)."""
    short = int(min(int(shape[0]), int(shape[1])))
    return tuple(dict.fromkeys(
        max(2, short // d) for d in RADII_DIVISORS))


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

    def _pooled_stats(self) -> Tuple[float, float, float]:
        """(ang0, coherence, mean_trace) of the Di Zenzo tensor pooled
        over inner & valid_grad — the reference orientation for every
        form.  [2.5a audit] replaces the single unpooled centre pixel
        (which spun bins on 1px shifts and incoherently gated
        dir_valid at corners/textures).  Falls back to the centre
        pixel angle with zero coherence when no inner pixel is valid."""
        cached = self.__dict__.get("_pooled_stats_cache")
        if cached is not None:
            return cached
        m = self.inner & self.plane("valid_grad")
        if m.any():
            def pl(k):
                return self.plane(k).astype(np.float64)
            gx_lg, gy_lg = pl("gx_lg"), pl("gy_lg")
            gx_o1, gy_o1 = pl("gx_o1"), pl("gy_o1")
            gx_o2, gy_o2 = pl("gx_o2"), pl("gy_o2")
            jxx = float(np.mean(
                (gx_lg * gx_lg + gx_o1 * gx_o1 + gx_o2 * gx_o2)[m]))
            jyy = float(np.mean(
                (gy_lg * gy_lg + gy_o1 * gy_o1 + gy_o2 * gy_o2)[m]))
            jxy = float(np.mean(
                (gx_lg * gy_lg + gx_o1 * gy_o1 + gx_o2 * gy_o2)[m]))
            tr = jxx + jyy
            disc = math.sqrt(max((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
            coh = disc / tr if tr > 0.0 else 0.0
            ang = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
            out = (float(ang), float(coh), float(tr))
        elif self.disk.any():
            ang = float(self.plane("ang0")[self.cy - self.ymin,
                                           self.cx - self.xmin])
            out = (float(ang), 0.0, 0.0)
        else:
            out = (0.0, 0.0, 0.0)
        self.__dict__["_pooled_stats_cache"] = out
        return out

    @property
    def ang0_center(self) -> float:
        return self._pooled_stats()[0]

    @property
    def ang0_coherence(self) -> float:
        return self._pooled_stats()[1]

    @property
    def ang0_trace(self) -> float:
        return self._pooled_stats()[2]

    def _lum_stats(self) -> Tuple[float, float, float]:
        """(ang0, coherence, mean_trace) of the LUMINANCE-ONLY pooled
        tensor (gx_lg, gy_lg) over inner & valid_grad [Part 2B1].
        SURFACE dims 4-5 and LAYOUT alignment use this reference so
        chroma cannot rotate luminance channels; the mixed Di Zenzo
        pooled stats above remain BOUNDARY's reference."""
        cached = self.__dict__.get("_lum_stats_cache")
        if cached is not None:
            return cached
        m = self.inner & self.plane("valid_grad")
        if m.any():
            gx = self.plane("gx_lg").astype(np.float64)
            gy = self.plane("gy_lg").astype(np.float64)
            jxx = float(np.mean((gx * gx)[m]))
            jyy = float(np.mean((gy * gy)[m]))
            jxy = float(np.mean((gx * gy)[m]))
            tr = jxx + jyy
            disc = math.sqrt(max((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
            coh = disc / tr if tr > 0.0 else 0.0
            ang = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
            out = (float(ang), float(coh), float(tr))
        elif self.disk.any():
            gx = float(self.plane("gx_lg")[self.cy - self.ymin,
                                            self.cx - self.xmin])
            gy = float(self.plane("gy_lg")[self.cy - self.ymin,
                                            self.cx - self.xmin])
            ang = 0.5 * math.atan2(2.0 * gx * gy, gx * gx - gy * gy)
            out = (float(ang), 0.0, 0.0)
        else:
            out = (0.0, 0.0, 0.0)
        self.__dict__["_lum_stats_cache"] = out
        return out

    @property
    def lum_ang0_center(self) -> float:
        return self._lum_stats()[0]

    @property
    def lum_coherence(self) -> float:
        return self._lum_stats()[1]

    @property
    def lum_trace(self) -> float:
        return self._lum_stats()[2]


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


def _dir_valid(patch: _Patch) -> Tuple[float, bool]:
    """(pooled inner coherence, dir_valid) for BOUNDARY selection:
    pooled trace must be positive and pooled coherence must clear
    DIR_COHERENCE_MIN (spec: collapsed iff either side lacks it)."""
    co_c = float(patch.ang0_coherence)
    return co_c, bool(patch.ang0_trace >= TRACE_FLOOR
                      and co_c >= DIR_COHERENCE_MIN)


# --------------------------------------------------------------- forms
def _sync_mask(mask, valid: bool):
    """[Part 2B2] block.valid=False => every valid_mask bit False,
    so no per-dim consumer can treat an invalid block as measured."""
    return tuple(bool(x) for x in mask) if valid else (False,) * len(mask)


def _boundary_blocks(patch: _Patch):
    mag = patch.plane("mag").astype(np.float64)
    ang0 = patch.plane("ang0").astype(np.float64)
    valid_grad = patch.plane("valid_grad")
    _jxx, _jyy, _jxy, trace, coh = _tensor(
        {k: patch.plane(k).astype(np.float64)
         for k in ("gx_lg", "gy_lg", "gx_o1", "gy_o1", "gx_o2", "gy_o2")})
    co_c, dir_valid = _dir_valid(patch)
    disk_v = patch.disk & valid_grad
    mean_trace = float(trace[disk_v].mean()) if disk_v.any() else 0.0
    valid = bool(disk_v.any() and mean_trace >= TRACE_FLOOR)
    rel = (ang0 - patch.ang0_center) % math.pi
    vec = np.zeros(18, dtype=np.float64)
    full_mask = [False] * 18
    collapsed = np.zeros(2, dtype=np.float64)
    coll_mask = [False, False]
    for ring_i, ring_mask in enumerate((patch.inner, patch.outer)):
        rm = ring_mask & valid_grad
        # [Part 2B4/4.1d] ring coverage floor: a ring measured on a
        # small valid fragment does not normalize into a histogram.
        _ring_cov = float(rm.sum()) / max(1, int(ring_mask.sum())) \
            if ring_mask.any() else 0.0
        #: [1A.3] the collapsed (per-ring mean magnitude) form must
        #: stay usable on a partially occluded ring -- a mean over
        #: the surviving fragment is exactly its robustness point.
        #: Only the normalized full histogram is coverage-gated.
        if rm.any():
            collapsed[ring_i] = float(mag[rm].mean())
            coll_mask[ring_i] = True
        if _ring_cov < COVERAGE_RING_MIN:
            continue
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
                for k in range(8):
                    full_mask[ring_i * 8 + k] = True
    _dcov_b = float(disk_v.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    if disk_v.any() and _dcov_b >= COVERAGE_RING_MIN:
        vec[16] = float(mag[disk_v].mean())
        full_mask[16] = True
        #: [1D.5] chroma energy share: log density ratio of opponent
        #: gradient energy (o1+o2) to luminance gradient energy --
        #: the v3 analogue of the m70 BOUNDARY[47] slot.  Relative
        #: floor; both sides measured over the same disk population.
        _e_lum = 0.0
        _e_chr = 0.0
        for _k in ("gx_lg", "gy_lg"):
            _p = patch.plane(_k).astype(np.float64)[disk_v]
            _e_lum += float(np.mean(_p * _p)) if _p.size else 0.0
        for _k in ("gx_o1", "gy_o1", "gx_o2", "gy_o2"):
            _p = patch.plane(_k).astype(np.float64)[disk_v]
            _e_chr += float(np.mean(_p * _p)) if _p.size else 0.0
        _f = 1e-9 * (_e_lum + _e_chr) + 1e-18
        vec[17] = float(math.log((_e_chr + _f) / (_e_lum + _f)))
        full_mask[17] = True
    full = V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_mask=_sync_mask(full_mask, valid),
                   dir_valid=dir_valid, coherence=float(co_c))
    coll = V3Block(vec=tuple(float(v) for v in collapsed), valid=valid,
                   valid_mask=_sync_mask(coll_mask, valid),
                   dir_valid=dir_valid, coherence=float(co_c))
    return full, coll


def _colour_block(patch: _Patch):
    """COLOUR = luminance-normalized Lab opponents (2.5a audit).

    Raw log-opponent (o1_s/o2_s) chrominance lost ~30pts TPR@1%FPR
    to v2's Lab on real (dark/muted) fur under every combination
    rule: 8-bit quantization steps in log ratios are not compressed
    the way perceptual Lab compresses them.  We therefore measure
    smoothed a*/b* but divide by the patch's cube-root luminance
    factor (L̄*+16)/116 — under a global linear exposure scale s the
    Lab opponents scale by ~s^(1/3) exactly like that factor (in the
    cube-root regime), so the normalized dims keep Lab's
    discrimination AND exposure invariance.  The v2 SNR abstain is
    restored: disk-mean luminance confidence g/(g+V2_SHADOW_CONF)
    below V2_SNR_ABSTAIN (or valid fraction below V2_VALID_FRAC_MIN)
    invalidates every dim instead of emitting dark-noise chroma.
    """
    from channels_placemap.placemap_v2_precompute import V2_SHADOW_CONF, V2_SNR_ABSTAIN, V2_VALID_FRAC_MIN
    valid_col = patch.plane("valid_col")
    a_s = patch.plane("a_s").astype(np.float64)
    b_s = patch.plane("b_s").astype(np.float64)
    l_s = patch.plane("l_s").astype(np.float64)
    vec = np.zeros(8, dtype=np.float64)
    mask_out = [False] * 8
    vm = patch.disk & valid_col
    frac = float(vm.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    g_lin = np.maximum(np.exp(patch.plane("log_raw").astype(np.float64))
                       - 1e-4, 0.0)
    conf_map = np.where(valid_col, g_lin / (g_lin + V2_SHADOW_CONF), 0.0)
    conf = float(conf_map[patch.disk].mean()) if patch.disk.any() else 0.0
    # block-level valid mirrors the v2 abstain (whole-vector);
    # per-dim masks gate each measurement region by its OWN mean
    # confidence, so a half-clipped patch keeps its measured ring
    # dims (phase-A per-dim honesty) instead of fabricating the rest.
    # [Audit C5] achromaticity is a PAIR-level rule, not a block
    # gate: a grey/white/black patch is a legitimate COLOUR
    # measurement against a chromatic one (grey vs orange must
    # count as a mismatch).  Only when BOTH sides are achromatic
    # does dz2_vector abstain (distance ~0 to every flat patch =
    # false-positive fuel).  Record the magnitude for that check.
    chroma_mean = float(np.sqrt(a_s[vm] ** 2 + b_s[vm] ** 2).mean()) \
        if vm.any() else 0.0
    valid = bool(patch.disk.any() and frac >= V2_VALID_FRAC_MIN
                 and conf >= V2_SNR_ABSTAIN)
    if vm.any():
        # [Part 2B3] per-region cube-root denominator with a floor:
        # in the dark linear toe (mean L* ~ 0-8) (L+16)/116 ~ 0.14
        # amplifies 8-bit shadow noise 3-7x vs bright patches and
        # couples dark/bright sides of straddling patches through
        # one global denom.  Floor 0.35 (~L*=25) per region.
        def _denom(region_mask):
            return max((float(l_s[region_mask].mean()) + 16.0) / 116.0,
                       COLOUR_DENOM_FLOOR)
        _ring_ab = {}
        _ring_l = {}
        for base, ring in ((0, patch.inner), (2, patch.outer)):
            rm = ring & valid_col
            # [Part 2B4] ring coverage floor (>=50% valid pixels)
            _rcov = float(rm.sum()) / max(1, int(ring.sum())) \
                if ring.any() else 0.0
            if _rcov < COVERAGE_RING_MIN:
                continue
            if rm.any() and float(conf_map[rm].mean()) \
                    >= V2_SNR_ABSTAIN:
                dn = _denom(rm)
                vec[base] = float(a_s[rm].mean()) / dn
                vec[base + 1] = float(b_s[rm].mean()) / dn
                mask_out[base] = mask_out[base + 1] = True
                _ring_ab[base] = (vec[base], vec[base + 1])
                _ring_l[base] = float(l_s[rm].mean())
        #: [1D.5] centre-surround dims: vector dAB ||outer-inner||
        #: in per-ring _denom units (hue rotations count, not only
        #: saturation change), and [S2.2-3] vec[7] = log-luminance
        #: contrast log((L_out+16)/(L_in+16)) over smoothed ring L*
        #: means -- exposure-invariant (a linear exposure gain
        #: multiplies both (L+16) terms by the same s or s^(1/3)
        #: factor), matching the _denom invariance contract of
        #: vec[0..3]/vec[6].  (Raw outer-inner dL* scaled as
        #: ~s^(1/3) under exposure gain and broke that contract.)
        #: Both rings must be measured.
        if 0 in _ring_ab and 2 in _ring_ab:
            vec[6] = float(np.linalg.norm(
                np.array(_ring_ab[2]) - np.array(_ring_ab[0])))
            vec[7] = float(np.log((_ring_l[2] + 16.0)
                                  / (_ring_l[0] + 16.0)))
            mask_out[6] = mask_out[7] = True
        if (frac >= COVERAGE_RING_MIN
                and float(conf_map[vm].mean()) >= V2_SNR_ABSTAIN):
            dn = _denom(vm)
            vec[4] = float(a_s[vm].std()) / dn
            vec[5] = float(b_s[vm].std()) / dn
            mask_out[4] = mask_out[5] = True
    return V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_mask=_sync_mask(mask_out, valid), dir_valid=True,
                   coherence=float(min(1.0, max(0.0, conf))),
                   chroma_mean=float(chroma_mean))


def _surface_block(patch: _Patch):
    valid_grad = patch.plane("valid_grad")
    disk_v = patch.disk & valid_grad
    vec = np.zeros(12, dtype=np.float64)
    mask_out = [False] * 12
    # [Part 2B4] disk coverage floor: below 50% valid pixels the
    # block abstains instead of normalizing a fragment.
    _dcov = float(disk_v.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    valid = bool(disk_v.any() and _dcov >= COVERAGE_RING_MIN)
    coherence = 0.0
    dir_valid = False
    if valid:
        for k in range(4):
            mask_out[k] = True
        maps = patch.pre["surface_maps"]
        for k in range(3):
            mk = np.nan_to_num(
                np.asarray(maps[k])[patch.ymin:patch.ymax,
                                    patch.xmin:patch.xmax].astype(
                                        np.float64),
                nan=0.0, posinf=0.0, neginf=0.0)
            vec[k] = float(mk[disk_v].mean())
        #: [1D.5] log-band energy ratios: vec[0..2] are absolute band
        #: mean energies (contrast/exposure coupled); the ratios are
        #: the scale-free spectral shape.  Relative floor; masked
        #: valid only when the patch carries real band energy.
        _etot = float(vec[0] + vec[1] + vec[2])
        #: absolute dust floor: a flat patch's band means are
        #: ~1e-16 round-off, and ratios of dust are fabrication.
        if _etot > 1e-12:
            _f = 1e-9 * _etot + 1e-18
            vec[10] = float(math.log((vec[1] + _f) / (vec[0] + _f)))
            vec[11] = float(math.log((vec[2] + _f) / (vec[0] + _f)))
            mask_out[10] = mask_out[11] = True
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
            a2 = 2.0 * patch.lum_ang0_center   # [Part 2B1] lum-only reference
            c2 = (jxx_s - jyy_s) / tr_s
            s2 = 2.0 * jxy_s / tr_s
            vec[4] = float(c2 * math.cos(a2) + s2 * math.sin(a2))
            vec[5] = float(-c2 * math.sin(a2) + s2 * math.cos(a2))
            coherence = float(min(1.0, math.hypot(c2, s2)))
            vec[6] = coherence
            mask_out[6] = True
            # [2.5a audit] dims 4-5 are rotated by the pooled reference
            # angle; when the inner-disk orientation itself is
            # incoherent they are rotated noise — mask them invalid
            # instead of emitting them (dim 6, the rotation-invariant
            # coherence magnitude, stays valid).
            if (patch.lum_coherence >= DIR_COHERENCE_MIN
                    and patch.lum_trace >= TRACE_FLOOR):
                mask_out[4] = mask_out[5] = True
                dir_valid = True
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
            mask_out[7] = mask_out[8] = mask_out[9] = True
    return V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_mask=_sync_mask(mask_out, valid),
                   dir_valid=bool(valid and dir_valid),
                   coherence=float(coherence))


# -------------------------------------------------------------- LAYOUT
def _smooth_r8(patch: _Patch) -> np.ndarray:
    """Masked log-lum smoothed at sigma = r/8, cached per precompute.

    When sigma equals the precompute's own smoothing sigma
    (patch radius == precompute support radius) this IS
    ``pre["log_lum_s"]`` (identical normalized convolution) and is
    reused; otherwise the plane is computed once per (pre, sigma)
    and stashed on the precompute dict - never per patch."""
    pre = patch.pre
    #: [1A.3] floor 0.5 (was 1.0): at r=4..8 the 1.0 floor upscaled
    #: sigma up to 2x, over-smoothing small patches toward flat.
    sigma = max(0.5, float(patch.r) / 8.0)
    if abs(sigma - float(pre.get("sigma", -1.0))) < 1e-9:
        return np.asarray(pre["log_lum_s"], dtype=np.float64)
    cache = pre.setdefault("_v3_smooth_cache", {})
    key = round(float(sigma), 4)
    if key not in cache:
        log_raw = np.asarray(pre["log_raw"], dtype=np.float64)
        valid = np.asarray(pre["valid"], dtype=bool)
        den = _gf(valid.astype(np.float64), sigma=sigma)
        num = _gf(np.where(valid, log_raw, 0.0), sigma=sigma)
        cache[key] = np.where(den > 1e-8,
                              num / np.maximum(den, 1e-8), log_raw)
    return cache[key]


#: minimum valid pixels for a LAYOUT sector/ring dim to be measured
LAYOUT_SECTOR_MIN_PX = 4


def _polar_samples(patch: _Patch):
    """Raw (uncentered) 8x64 polar cell means of log-lum smoothed at
    r/8, with per-cell valid-pixel counts [Part 2B4].

    Returns (Zraw, present, cnt).  Centering is the caller's job so
    the axial fold can happen BEFORE mean subtraction (folding
    already-centered samples leaks polarity into LAYOUT-ax when
    missing data is asymmetric)."""
    smooth = _smooth_r8(patch)
    sm = smooth[patch.ymin:patch.ymax, patch.xmin:patch.xmax]
    vm = patch.plane("valid") & patch.disk
    theta = np.mod(np.arctan2(patch.dy, patch.dx), 2.0 * math.pi)
    sector = np.clip((theta / (2.0 * math.pi) * 64.0).astype(int), 0, 63)
    ring = np.clip((patch.rr / patch.r * 8.0).astype(int), 0, 7)
    Z = np.zeros((8, 64), dtype=np.float64)
    cnt = np.zeros((8, 64), dtype=np.float64)
    vals = sm[vm]
    if vals.size:
        np.add.at(Z, (ring[vm], sector[vm]), vals)
        np.add.at(cnt, (ring[vm], sector[vm]), 1.0)
        Z = np.where(cnt > 0, Z / np.maximum(cnt, 1.0), 0.0)
    return Z, cnt > 0, cnt


def _wmean(vals, wts):
    w = np.asarray(wts, dtype=np.float64)
    return float(np.sum(np.asarray(vals, dtype=np.float64) * w)
                 / max(1e-30, float(w.sum())))


def _wstd(vals, wts):
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(wts, dtype=np.float64)
    if v.size == 0 or float(w.sum()) <= 0.0:
        return 0.0
    mu = float(np.sum(v * w) / float(w.sum()))
    return float(math.sqrt(max(0.0, float(
        np.sum(w * (v - mu) ** 2) / float(w.sum())))))


def _layout_blocks(patch: _Patch):
    Zraw, present, cnt = _polar_samples(patch)
    # polarized path: center the RAW samples (count-weighted), then
    # downstream stats weight cells by their valid-pixel counts so
    # 1-pixel cells never count as full cells [Part 2B4].
    Z = Zraw.copy()
    if present.any():
        Z = np.where(present, Zraw - _wmean(Zraw[present], cnt[present]),
                     0.0)
    # [Audit B2] coverage = valid disk pixels / disk pixels.  The old
    # present.mean() over the 8x64 polar grid can never reach 0.5 at
    # small radii (an r=8 disk has ~200 px < 256 cells), making
    # LAYOUT structurally invalid exactly where tiers live.
    _vm = patch.disk & patch.plane("valid")
    present_frac = float(_vm.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    c_pol = _wstd(Z[present], cnt[present]) if present.any() else 0.0
    ang0c = patch.lum_ang0_center % math.pi   # [Part 2B1] lum-only
    shift = int(round(ang0c / (2.0 * math.pi) * 64.0)) % 64
    bright0 = [(shift - 16 + k) % 64 for k in range(32)]
    dark0 = [(shift + 16 + k) % 64 for k in range(32)]
    prof = np.where(present, Z, np.nan)
    _halves_ok = bool(present[:, bright0].any()
                      and present[:, dark0].any())
    if _halves_ok:
        half_diff = float(
            _wmean(Z[:, bright0][present[:, bright0]],
                   cnt[:, bright0][present[:, bright0]])
            - _wmean(Z[:, dark0][present[:, dark0]],
                     cnt[:, dark0][present[:, dark0]]))
    else:
        half_diff = 0.0
    ratio = abs(half_diff) / c_pol if c_pol > 0.0 else 0.0
    # [Audit C7] sector alignment trusts ang0_center only when the
    # pooled orientation is coherent AND above the trace floor -
    # on isotropic blobs/crosses the axis spins arbitrarily between
    # frames and aligned sectors become noise.
    _dir_ok = bool(patch.lum_coherence >= DIR_COHERENCE_MIN
                   and patch.lum_trace >= TRACE_FLOOR)
    polarity_valid = bool(c_pol >= CONTRAST_FLOOR
                          and present_frac >= 0.5
                          and ratio >= POLARITY_FLOOR
                          and _dir_ok)
    base_shift = (shift + 32) % 64 if half_diff < 0.0 else shift
    center_c = _wmean(Z[0][present[0]], cnt[0][present[0]]) \
        if present[0].any() else 0.0
    outer_c = _wmean(Z[7][present[7]], cnt[7][present[7]]) \
        if present[7].any() else 0.0
    center_ok = bool(cnt[0].sum() >= LAYOUT_SECTOR_MIN_PX
                     and cnt[7].sum() >= LAYOUT_SECTOR_MIN_PX)
    # ---- polarized (spec v11.0 + [1D.5] finer radial profile):
    # 4 ring groups x 8 angular sectors (pi/4 sectors centred at
    # ang0 + k*pi/4 over the full circle, bright half toward ang0
    # after the pi flip) + centre-outer [32] + log-contrast [33] +
    # normalized polarity [34].
    pol_vec = np.zeros(35, dtype=np.float64)
    pol_mask = [False] * 35
    if c_pol > 0.0:
        for gi, rows in enumerate(((0, 1), (2, 3), (4, 5), (6, 7))):
            sub_z = Z[list(rows)]
            sub_p = present[list(rows)]
            sub_c = cnt[list(rows)]
            for k in range(8):
                cols = [(base_shift + 8 * k - 4 + j) % 64
                        for j in range(8)]
                sel = sub_p[:, cols]
                _px = float(sub_c[:, cols][sel].sum()) if sel.any() else 0.0
                if sel.any() and _px >= LAYOUT_SECTOR_MIN_PX:
                    pol_vec[gi * 8 + k] = _wmean(
                        sub_z[:, cols][sel], sub_c[:, cols][sel]) / c_pol
                    pol_mask[gi * 8 + k] = True
        if center_ok:
            pol_vec[32] = (center_c - outer_c) / c_pol
            pol_mask[32] = True
        #: [1D.5] log contrast (c_pol was metadata-only) and the
        #: normalized polarity magnitude.  The polarity sign is
        #: consumed by the pi-flip canonicalization (bright half
        #: toward ang0), so the stored canonical value is
        #: +|half_diff|/c_pol; a pre-flip signed value would break
        #: pi-rotation invariance of the form.
        pol_vec[33] = float(math.log(max(c_pol, 1e-12)))
        pol_mask[33] = True
        if _halves_ok:
            pol_vec[34] = float(abs(half_diff) / c_pol)
            pol_mask[34] = True
    pol = V3Block(vec=tuple(float(v) for v in pol_vec),
                  valid=bool(polarity_valid),
                  valid_mask=_sync_mask(pol_mask, polarity_valid),
                  dir_valid=bool(polarity_valid),
                  coherence=float(min(1.0, ratio)),
                  polarity_valid=bool(polarity_valid),
                  axial_valid=False, contrast=float(c_pol))
    # ---- axial: fold the RAW samples FIRST, then center the folded
    # field [Part 2B4] - folding the pol-centered Z leaked polarity
    # into ax under asymmetric missing data.  Folded cells weight by
    # their combined pixel counts.
    F = np.zeros((8, 32), dtype=np.float64)
    Fcnt = np.zeros((8, 32), dtype=np.float64)
    fpresent = np.zeros((8, 32), dtype=bool)
    for s_ in range(32):
        ca, cb = cnt[:, s_], cnt[:, s_ + 32]
        tot = ca + cb
        both = present[:, s_] & present[:, s_ + 32]
        F[both, s_] = (Zraw[both, s_] * ca[both]
                       + Zraw[both, s_ + 32] * cb[both]) \
            / np.maximum(tot[both], 1.0)
        only_a = present[:, s_] & ~present[:, s_ + 32]
        only_b = present[:, s_ + 32] & ~present[:, s_]
        F[only_a, s_] = Zraw[only_a, s_]
        F[only_b, s_] = Zraw[only_b, s_ + 32]
        Fcnt[:, s_] = tot
        fpresent[:, s_] = both | only_a | only_b
    if fpresent.any():
        F = np.where(fpresent,
                     F - _wmean(F[fpresent], Fcnt[fpresent]), 0.0)
    c_ax = _wstd(F[fpresent], Fcnt[fpresent]) if fpresent.any() else 0.0
    # ax centre/outer from the FOLDED centered field (not pol's Z)
    ax_center_c = _wmean(F[0][fpresent[0]], Fcnt[0][fpresent[0]]) \
        if fpresent[0].any() else 0.0
    ax_outer_c = _wmean(F[7][fpresent[7]], Fcnt[7][fpresent[7]]) \
        if fpresent[7].any() else 0.0
    ax_center_ok = bool(Fcnt[0].sum() >= LAYOUT_SECTOR_MIN_PX
                        and Fcnt[7].sum() >= LAYOUT_SECTOR_MIN_PX)
    # [Part 1.1] LAYOUT-ax is the low-coherence FALLBACK for
    # LAYOUT-pol: it must NOT share pol's _dir_ok gate (that starved
    # the fallback exactly when needed).  Instead, sector dims are
    # orientation-aligned and are masked off when the axis is
    # unreliable; the rotation-invariant centre-outer dim (and the
    # folded radial profile it summarises) stays valid.
    axial_valid = bool(c_ax >= CONTRAST_FLOOR and present_frac >= 0.5)
    shift_ax = int(round(ang0c / math.pi * 32.0)) % 32
    # ---- axial (spec v11.0 + [1D.5] finer radial profile): 4 ring
    # groups x 4 axial sectors (pi/4 each) CENTRED at ang0 + k*pi/4
    # - sector k covers folded bins shift_ax+8k-4 .. shift_ax+8k+3
    # (NOT split at ang0) - plus centre-outer [16] and log(c_ax)
    # [17], normalised by the true axial contrast c_ax.
    ax_vec = np.zeros(18, dtype=np.float64)
    ax_mask = [False] * 18
    if c_ax > 0.0 and _dir_ok:
        for gi, rows in enumerate(((0, 1), (2, 3), (4, 5), (6, 7))):
            sub_f = F[list(rows)]
            sub_p = fpresent[list(rows)]
            sub_c = Fcnt[list(rows)]
            for k in range(4):
                cols = [(shift_ax + 8 * k - 4 + j) % 32
                        for j in range(8)]
                sel = sub_p[:, cols]
                _px = float(sub_c[:, cols][sel].sum()) if sel.any() else 0.0
                if sel.any() and _px >= LAYOUT_SECTOR_MIN_PX:
                    ax_vec[gi * 4 + k] = _wmean(
                        sub_f[:, cols][sel], sub_c[:, cols][sel]) / c_ax
                    ax_mask[gi * 4 + k] = True
    if c_ax > 0.0 and ax_center_ok:
        # rotation-invariant centre-outer dim: valid even when the
        # alignment axis is unreliable (sector dims stay masked then)
        ax_vec[16] = (ax_center_c - ax_outer_c) / c_ax
        ax_mask[16] = True
    if c_ax > 0.0:
        #: [1D.5] log-contrast: valid with the centre-outer fallback
        #: (rotation/reflection invariant scalar), so the axial
        #: fallback pair is dims {16, 17}.
        ax_vec[17] = float(math.log(max(c_ax, 1e-12)))
        ax_mask[17] = True
    #: [1A.3 typo fix] with no orientation-aligned sector dims the
    #: axial form stands or falls with the rotation-invariant
    #: centre-outer dim [16] (was ax_mask[0] over ax_mask[1:];
    #: index moved by the [1D.5] finer radial profile).
    if not any(ax_mask[:16]):
        axial_valid = bool(axial_valid and ax_mask[16])
    ax = V3Block(vec=tuple(float(v) for v in ax_vec),
                 valid=bool(axial_valid),
                 valid_mask=_sync_mask(ax_mask, axial_valid),
                 dir_valid=False, coherence=float(min(1.0, ratio)),
                 polarity_valid=False, axial_valid=bool(axial_valid),
                 contrast=float(c_ax))
    return pol, ax


# ------------------------------------------------------------- public
def extract_forms(precompute, anchor, radius) -> Dict[str, V3Block]:
    """All six v3 forms for one (anchor, radius) on a precompute dict.

    ``precompute`` is a placemap ``_view_precompute`` return (with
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
    placemap ``_view_precompute`` and cached."""

    def __init__(self, grey, rgb):
        self.grey = grey
        self.rgb = rgb
        self._cache: Dict[float, dict] = {}

    def radii(self) -> Tuple[int, ...]:
        return radii_for_shape(np.asarray(self.grey).shape)

    def precompute(self, radius) -> dict:
        key = float(radius)
        if key not in self._cache:
            from channels_placemap.placemap_v2_precompute import _view_precompute
            self._cache[key] = _view_precompute(self.grey, self.rgb, key)
        return self._cache[key]

    def forms(self, anchor, radius) -> Dict[str, V3Block]:
        return extract_forms(self.precompute(radius), anchor, radius)

    def tier_agreement(self, anchor) -> Dict[str, V3Block]:
        """[1D.5] cross-scale tier agreement per pair-form.

        Extracts BOUNDARY-full / COLOUR / SURFACE / LAYOUT-pol at
        every tier radius and reports adjacent-tier agreement dims
        [agree(t1,t2), agree(t2,t3)] on shared-valid dims:
        agree = mean_d clip(1 - |a-b|/(|a|+|b|+eps), 0, 1) with a
        relative floor eps = 1e-9*(|a|+|b|) + 1e-18 (two identical
        zero dims agree at 1.0 but only count when both sides
        measured them).  These blocks are measurement-only: mining
        records carry a single radius per endpoint, so FIT
        registration (FORM_DIMS / artifact curves) lands with the
        Step-2 refit, not here."""
        pair_forms = ("BOUNDARY-full", "COLOUR", "SURFACE",
                      "LAYOUT-pol")
        tiers = [self.forms(anchor, r) for r in self.radii()]
        out: Dict[str, V3Block] = {}
        for f in pair_forms:
            vec = np.zeros(2, dtype=np.float64)
            mask = [False, False]
            for i in range(min(2, len(tiers) - 1)):
                a, b = tiers[i][f], tiers[i + 1][f]
                _sh = [d for d in range(len(a.vec))
                       if a.valid_mask[d] and b.valid_mask[d]]
                if _sh:
                    _ag = []
                    for d in _sh:
                        _den = abs(float(a.vec[d])) + abs(float(b.vec[d]))
                        _ag.append(1.0 - abs(float(a.vec[d])
                                             - float(b.vec[d]))
                                   / (_den + 1e-9 * _den + 1e-18))
                    vec[i] = float(np.clip(np.mean(_ag), 0.0, 1.0))
                    mask[i] = True
            out[f] = V3Block(vec=tuple(float(v) for v in vec),
                             valid=any(mask),
                             valid_mask=_sync_mask(mask, any(mask)),
                             dir_valid=False, coherence=0.0)
        return out

```

### `channels_placemap/placemap_v2_precompute.py:207-207` — const `V2_SHADOW_CONF`

```python
V2_SHADOW_CONF = 0.01          # SNR confidence half-saturation luminance
```

### `channels_placemap/placemap_v2_precompute.py:208-208` — const `V2_SNR_ABSTAIN`

```python
V2_SNR_ABSTAIN = 0.20          # confidence below this abstains chroma
```

### `channels_placemap/placemap_v2_precompute.py:209-209` — const `V2_VALID_FRAC_MIN`

```python
V2_VALID_FRAC_MIN = 0.50       # usable-pixel fraction below this abstains
```

### `channels_placemap/placemap_v2_precompute.py:438-591` — def `_view_precompute`

```python
def _view_precompute(grey, rgb, support_r: float) -> Dict[str, Any]:
    """[Build F3 / #8 PERF_TRAP] Per-view masked maps, computed ONCE.

    [Part 3] formerly the v2 descriptor's per-view precompute
    (``_readouts_v2_for`` consumed these slices); the v2 readout is
    deleted, but the atoms v3 basis + fit scripts consume this helper
    directly, so its bit-identity contract is pinned by the golden
    precompute test.  Computes, once on the full frame: masked
    (normalized-convolution over ``valid``) ``log_lum_s`` at sigma,
    sigma*2 and sigma*4; log-opponent planes smoothed over
    ``valid_col``; their gradients; the Di Zenzo tensor components
    with ``mag`` and the dominant gradient angle ``ang0``; and the
    raw-gradient pair.

    Masking: dark (log ~ -9.21) pixels are excluded by normalized
    convolution instead of bleeding across sigma into valid disks.
    ``valid_col`` (per-channel clip, strict) gates only the chromatic
    gradients.  [Build Z8a L3] LUMINANCE validity waives the upper
    clip UNCONDITIONALLY (``g > V2_SHADOW_MIN & g <= 1.0``): clipped
    highlights are blind for COLOUR but keep their silhouette in
    BOUNDARY/SURFACE/STRUCTURE -- the 1-px erosion of ``valid_grad``
    must not erase a clipped-white object against mid-grey clutter.
    [S2.2-4] ``valid_col`` intersects the SNR mask with the
    luminance range UNCONDITIONALLY (clipped/shadow chroma is not
    evidence); the former ``bright_uniform_border`` waiver is
    removed -- it was never passed True by any caller, and the
    Z9.5 F22 retention rationale does not survive a clipped-pixel
    poisoning audit.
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
    valid_col = valid_col & (g > V2_SHADOW_MIN) & (g < V2_CLIP_MAX)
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
        #: [S2.2-4/-15] frame-level colour constancy UNIFIED with the
        #: m70 colour_fields rule over the lin already computed
        #: above (no second _rgb_to_lab pass): shared uniform-border
        #: gate over valid_col border pixels only (clipped/shadow
        #: border pixels cannot poison the estimate), then the
        #: shared multiplicative linear-light gains.  valid_col
        #: carries the same _illuminant_valid_mask definition
        #: (_snr_valid_mask core, ANDed with the grey SNR terms).
        #: (The former subtractive smoothed-Lab median rule gated
        #: on mask-filled planes ignoring valid_col and diverged
        #: from m70 on the same frame.)
        _L_lab, _A_lab, _B_lab = _lab_from_linear(lin)
        _uniform, _mL, _mA, _mB = _uniform_border_stats(
            _L_lab, _A_lab, _B_lab, valid=valid_col)
        if _uniform:
            _L_lab, _A_lab, _B_lab = _lab_from_linear(
                lin * _border_illuminant_gains(lin, valid=valid_col))
        l_s = _masked_smooth(_L_lab, valid_col, sigma, 0.0)
        a_s = _masked_smooth(_A_lab, valid_col, sigma, 0.0)
        b_s = _masked_smooth(_B_lab, valid_col, sigma, 0.0)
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
    #: [Commit G2/F33] shared Di Zenzo tail (elementwise identical)
    _tr_t, disc, _coh_t, ang0 = structure_tensor_stats(jxx, jyy, jxy)
    lam_max = 0.5 * (jxx + jyy + disc)
    mag = np.sqrt(np.maximum(lam_max, 0.0))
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
```

### `similarity_scoring/calibration.py:119-244` — class `LLRCurve`

```python
class LLRCurve:
    """A calibrated LLR curve for one (channel, relation)
    (exported as ``Evidence`` for backward compatibility -- distinct from
    contracts.Evidence, the per-pair record).

    ``llr[i]`` is the PAVA-monotone, shrinkage-attenuated log p(stat in
    quantile bin i | same) / p(stat in bin i | cross) computed for EVERY
    bin (pure tails included); ``support[i]`` = min(distinct same-label,
    distinct cross-label objects) behind bin i and ``n_same``/``n_cross``
    the pair counts -- AUDIT ONLY, score() never floors on them.
    ``chance`` is frozen at 0.0 (zero-signal contract).
    """
    channel: str
    relation: str
    edges: Tuple[float, ...]
    llr: Tuple[float, ...]
    support: Tuple[int, ...]
    chance: float
    n_same: Tuple[int, ...] = ()
    n_cross: Tuple[int, ...] = ()
    provenance: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chance != 0.0:
            raise ValueError(
                "LLRCurve.chance must be frozen at exactly 0.0 "
                "(zero-signal contract), got %r" % (self.chance,))
        k = len(self.edges) - 1
        if k < 1 or len(self.edges) < 2:
            raise ValueError("LLRCurve needs >= 2 edges, got %r"
                             % (self.edges,))
        if len(self.llr) != k or len(self.support) != k:
            raise ValueError(
                "LLRCurve llr/support must have len(edges)-1 = %d bins" % k)
        if any(s < 0 for s in self.support):
            raise ValueError("support must be non-negative")
        if not all(math.isfinite(float(x)) for x in self.llr):
            raise ValueError("llr must be finite")
        #: [P0-2] the calibrator output is non-decreasing (isotonic)
        for a, b in zip(self.llr, self.llr[1:]):
            if b < a - 1e-9:
                raise ValueError(
                    "LLRCurve llr must be non-decreasing (PAVA), "
                    "got %r then %r" % (a, b))
        ns = tuple(int(x) for x in self.n_same) or (0,) * k
        nc = tuple(int(x) for x in self.n_cross) or (0,) * k
        if len(ns) != k or len(nc) != k:
            raise ValueError("n_same/n_cross must have %d bins" % k)
        object.__setattr__(self, "n_same", ns)
        object.__setattr__(self, "n_cross", nc)
        #: knot midpoints for continuous interpolation at score time
        mids = tuple(0.5 * (a + b)
                     for a, b in zip(self.edges, self.edges[1:]))
        object.__setattr__(self, "_mids", mids)

    def score(self, value: float) -> float:
        """Calibrated LLR for a raw agreement in [0, 1].

        Continuous midpoint interpolation of the knots -- NO per-bin floor
        (a hard ``support < MIN_SUPPORT -> 0`` check zeroed 54% of knots,
        broke monotonicity at score time, and wiped the discriminative
        pure tails; the zero-signal guarantee is the CURVE-LEVEL guard in
        ``fit_evidence`` instead).  Non-decreasing because the knots are.
        """
        v = float(value)
        if not math.isfinite(v):
            return 0.0
        v = min(1.0, max(0.0, v))
        k = len(self.llr)
        mids = self._mids                                  # type: ignore[attr-defined]
        if k == 1 or v <= mids[0]:
            return float(self.llr[0])
        if v >= mids[-1]:
            return float(self.llr[-1])
        j = int(np.searchsorted(mids, v, side="right")) - 1
        j = min(k - 2, max(0, j))
        lo, hi = mids[j], mids[j + 1]
        t = (v - lo) / (hi - lo) if hi > lo else 0.0
        return float(self.llr[j] + t * (self.llr[j + 1] - self.llr[j]))

    def score2(self, value: float) -> Tuple[float, float]:
        """(llr, clamped raw value) for tie-break-aware ranking.

        [1C.1] ``score`` flat-clamps beyond the end knots, so every
        raw value in the top region ties at the same LLR.  Ranking
        consumers (``fit_artifacts.tpr_at_fpr``) break those ties
        lexicographically on the returned raw value -- exact, with
        no epsilon perturbation of the calibrated LLR itself (the
        zero-signal ``channel_llr == 0.0`` contract is preserved)."""
        v = float(value)
        cv = min(1.0, max(0.0, v)) if math.isfinite(v) else 0.0
        return self.score(value), cv

    @property
    def max_abs(self) -> float:
        return float(np.max(np.abs(self.llr))) if self.llr else 0.0

    @classmethod
    def neutral(cls, channel: str, relation: str,
                provenance: Optional[Mapping[str, str]] = None) -> "LLRCurve":
        """The zero-signal curve: exact zeros everywhere, chance 0.0."""
        return cls(channel=channel, relation=relation, edges=EDGES,
                   llr=(0.0,) * NBINS, support=(0,) * NBINS, chance=0.0,
                   provenance=dict(provenance or {}))

    def as_dict(self) -> Dict[str, object]:
        #: [M15] round float-noise out of the serialized knots/edges
        return {"channel": self.channel, "relation": self.relation,
                "edges": [round(float(x), 10) for x in self.edges],
                "llr": [round(float(x), 6) for x in self.llr],
                "support": [int(x) for x in self.support],
                "n_same": [int(x) for x in self.n_same],
                "n_cross": [int(x) for x in self.n_cross],
                "chance": float(self.chance),
                "provenance": dict(self.provenance)}

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "LLRCurve":
        return cls(channel=str(d["channel"]), relation=str(d["relation"]),
                   edges=tuple(float(x) for x in d["edges"]),  # type: ignore
                   llr=tuple(float(x) for x in d["llr"]),      # type: ignore
                   support=tuple(int(x) for x in d["support"]),  # type: ignore
                   n_same=tuple(int(x) for x in d.get("n_same") or ()),
                   n_cross=tuple(int(x) for x in d.get("n_cross") or ()),
                   chance=float(d["chance"]),                  # type: ignore
                   provenance=dict(d.get("provenance") or {}))  # type: ignore
```

### `similarity_scoring/calibration.py:251-382` — def `fit_evidence`

```python
def fit_evidence(values: Sequence[float], labels: Sequence[bool],
                 objs_a: Sequence[str], objs_b: Sequence[str],
                 channel: str, relation: str, *,
                 alpha: Optional[float] = None,
                 shrink: Optional[float] = None,
                 max_abs_llr: Optional[float] = None,
                 root: Optional[Path] = None) -> LLRCurve:
    """Fit one monotone LLR curve on fit32 values (P0-1 + P0-2).

    CURVE-LEVEL zero-signal guard: no positive pairs, no negative pairs,
    or < MIN_SUPPORT distinct objects overall -> exact neutral curve.
    Otherwise quantile bins; EVERY bin (including pure tails) gets a
    Jeffreys-smoothed log-odds; knots shrink by the bin's total distinct
    objects and PAVA is weighted by pair counts (n_same + n_cross).
    ``support`` = min(per-class distinct objects), audit-only.

    [Build K / L2-fix; Part 4] smoothing is the SOLE path: ``alpha``
    pseudo-count replacing ALPHA, ``shrink`` replacing SHRINK,
    ``max_abs_llr`` hard bound on |LLR| (applied after PAVA; clipping
    preserves monotonicity), and one monotone-preserving 3-tap
    ([0.25, 0.5, 0.25]) smoothing pass over the PAVA knots so a
    pure-tail jump ramps over neighbouring bins instead of stepping
    at a single knot.  (The ``smooth_knots`` opt-in is deleted.)
    """
    vals = np.asarray(values, dtype=np.float64)
    labs = np.asarray(labels, dtype=bool)
    #: [Audit] drop non-finite evidence rows (aligned across vals /
    #: labs / objs_a / objs_b) BEFORE the empty/single-class guard and
    #: the length assert, so a NaN/inf pair can neither poison the
    #: quantile bins nor masquerade as a class by itself.
    _keep = np.isfinite(vals)
    if not _keep.all():
        vals = vals[_keep]
        labs = labs[_keep]
        objs_a = [o for o, _k in zip(objs_a, _keep) if _k]
        objs_b = [o for o, _k in zip(objs_b, _keep) if _k]
    if vals.size == 0 or not np.any(labs) or not np.any(~labs):
        return LLRCurve.neutral(channel, relation)
    assert len(objs_a) == len(objs_b) == vals.size
    #: [P0-1 curve-level] too few distinct objects overall -> no evidence
    if len(set(objs_a) | set(objs_b)) < MIN_SUPPORT:
        return LLRCurve.neutral(channel, relation)

    #: quantile edges on the pooled fit values (deduped, rounded -- M15);
    #: [Part 2A1] FIT_NBINS levels warped toward 1 for tail resolution
    _u = np.linspace(0.0, 1.0, FIT_NBINS + 1)
    _levels = 1.0 - (1.0 - _u) ** 1.5
    q = np.quantile(vals, _levels)
    edges = np.unique(np.round(q, 10))
    if edges.size < 3:
        return LLRCurve.neutral(channel, relation)
    k = edges.size - 1

    n_same = np.zeros(k, dtype=np.int64)
    n_cross = np.zeros(k, dtype=np.int64)
    sup = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    for b in range(k):
        lo, hi = float(edges[b]), float(edges[b + 1])
        #: outer bins are open-ended so M15's edge rounding can never drop
        #: the min/max value out of every bin (counts must sum to n)
        if k == 1:
            mask = np.ones(vals.size, dtype=bool)
        elif b == 0:
            mask = vals < hi
        elif b == k - 1:
            mask = vals >= lo
        else:
            mask = (vals >= lo) & (vals < hi)
        s_idx = np.flatnonzero(mask & labs)
        c_idx = np.flatnonzero(mask & ~labs)
        n_same[b] = s_idx.size
        n_cross[b] = c_idx.size
        #: [P0-1 audit] distinct objects per class (both endpoints count)
        s_objs = {objs_a[i] for i in s_idx} | {objs_b[i] for i in s_idx}
        c_objs = {objs_a[i] for i in c_idx} | {objs_b[i] for i in c_idx}
        sup[b] = min(len(s_objs), len(c_objs))
        #: [P0-2] TOTAL distinct objects in the bin -- the shrink weight
        tot[b] = len(s_objs | c_objs)

    a_s = ALPHA if alpha is None else float(alpha)
    s_k = SHRINK if shrink is None else float(shrink)
    if not (math.isfinite(a_s) and a_s > 0.0):
        raise ValueError("alpha must be finite > 0, got %r" % (alpha,))
    if not (math.isfinite(s_k) and s_k >= 0.0):
        raise ValueError("shrink must be finite >= 0, got %r" % (shrink,))
    cap = None
    if max_abs_llr is not None:
        cap = float(max_abs_llr)
        if not (math.isfinite(cap) and cap >= 0.0):
            raise ValueError("max_abs_llr must be finite >= 0, got %r"
                             % (max_abs_llr,))
    n_s = int(n_same.sum())
    n_c = int(n_cross.sum())
    raw = np.zeros(k, dtype=np.float64)
    w = np.zeros(k, dtype=np.float64)
    for b in range(k):
        #: [bugfix] Jeffreys-smoothed log-odds for EVERY bin, pure tails
        #: included (the old `continue` wiped exactly the most
        #: discriminative bins and their evidence)
        raw[b] = (math.log((n_same[b] + a_s) / (n_s + a_s * k))
                  - math.log((n_cross[b] + a_s) / (n_c + a_s * k)))
        #: PAVA weight = pair counts: empty/sparse knots never distort
        #: well-supported neighbours
        w[b] = float(n_same[b] + n_cross[b])
    #: [P0-2] shrink by TOTAL bin distinct objects BEFORE the isotonic fit
    #: (so PAVA's output stays non-decreasing; min(same,cross) here would
    #: zero every pure-tail bin -- the Phase-B floor bug)
    shrunk = [raw[b] * (tot[b] / (tot[b] + s_k)) for b in range(k)]
    llr_list = _pava_non_decreasing(shrunk, w)
    if len(llr_list) >= 3:  # [Part 4] knot smoothing sole path
        #: [Build K] 3-tap smoothing of a non-decreasing sequence stays
        #: non-decreasing (each output difference is a non-negative
        #: combination of input differences) while spreading a tail
        #: jump over the neighbouring knots.
        sm = list(llr_list)
        sm[0] = 0.75 * llr_list[0] + 0.25 * llr_list[1]
        sm[-1] = 0.25 * llr_list[-2] + 0.75 * llr_list[-1]
        for i in range(1, len(llr_list) - 1):
            sm[i] = (0.25 * llr_list[i - 1] + 0.5 * llr_list[i]
                     + 0.25 * llr_list[i + 1])
        llr_list = sm
    if cap is not None:
        llr_list = [min(cap, max(-cap, float(x))) for x in llr_list]
    llr = tuple(float(x) for x in llr_list)
    return LLRCurve(channel=channel, relation=relation,
                    edges=tuple(float(x) for x in edges),
                    llr=llr,
                    support=tuple(int(x) for x in sup),
                    n_same=tuple(int(x) for x in n_same),
                    n_cross=tuple(int(x) for x in n_cross),
                    chance=0.0)
```

### caller `scripts/analyze_2_5b_phaseE.py:1-25` (references `dz2_vector`)

```python
#!/usr/bin/env python3
"""[Phase E] 2.5b hardening analysis on the --full artifact:

  * Wilson 95% CIs for TPR@1%FPR (raw distances, production-gated
    lists) per form x split, plus rec-cluster bootstrap CIs
    (pairs sharing a positive/negative record are not independent;
    Wilson alone is anti-conservative -- both reported, bootstrap
    is the headline).
  * Abstention breakdown by cause per form x split:
    block_invalid / achromatic_pair / mask_overlap_lt_min_dims /
    scored (replicating dz2_vector's gates on the selected form).
  * BOUNDARY-collapsed d~0 diagnosis: negative/positive distance
    mass at exactly 0 / <1e-6 / <1e-3, quantiles, and the raw
    (mean_mag_inner, mean_mag_outer) vectors of near-zero pairs.
  * sim_cal vs sim_inv parity + dspace behaviour read from the
    --full report variants (verification, no recomputation).

Reads atoms_mining/atoms_fit_full.{json,report.json} (build via
build_atoms_fit.py --full after mine_atom_tracks.py).  Writes
docs/verification/xray_2_5b/phaseE_analysis.json and prints tables.
tier_agreement is NOT wired (report-only, unchanged).

[Phase 3.3] bootstrap honesty fix.  The legacy "cluster" bootstrap
resampled POSITIVE recs only, with the 1%-quantile threshold fixed
at its full-sample value, and rec ids were bare per-stem indices
```

### caller `scripts/analyze_2_5b_phaseE.py:80-108` (references `dz2_vector`)

```python
SEED = 20261223


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, cen - half)), float(min(1.0, cen + half)))


def classify_abstain(artifact, form, fa, fb):
    """Replicate dz2_vector gates for the selected form's blocks."""
    blk_a = fa.get(form) if hasattr(fa, "get") else None
    blk_b = fb.get(form) if hasattr(fb, "get") else None
    if blk_a is None or blk_b is None:
        return "block_missing"
    if not (blk_a.valid and blk_b.valid):
        return "block_invalid"
    if (blk_a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
            and blk_b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
        return "achromatic_pair"
    both = sum(1 for x, y in zip(blk_a.valid_mask, blk_b.valid_mask)
               if x and y)
    if both < int(V3.MIN_DIMS[form]):
        return "mask_overlap_lt_min_dims"
    return "scored"
```

### caller `scripts/analyze_2_5b_phaseE.py:118-146` (references `tpr_at_fpr`)

```python


def _boot_ci(boots):
    if not boots:
        return None
    return [float(np.quantile(boots, 0.025)),
            float(np.quantile(boots, 0.975))]


def _draw_counts(rng, n):
    return np.bincount(rng.integers(0, n, size=n), minlength=n)


def exact_budget_stats(pos, neg, fpr=0.01):
    """Production tpr_at_fpr semantics in distance space: largest
    threshold with FP <= fpr * n_neg (strict <), returned as
    (thr, tpr, fpr_actual, fp_budget).  At small n_neg the budget
    is 0 FP -- the interpolated-quantile rule silently admits
    1 FP instead (FPR 0.0303 at n_neg=33)."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    max_fp = int(fpr * len(neg))
    thr = float(np.sort(neg)[max_fp])
    return (thr, float((pos < thr).mean()),
            float((neg < thr).mean()), int(max_fp))


def boot_tpr_option_a(pos, pos_rec, thr, rng, n_boot=1000):
    """[Phase 3.3 Option A, legacy] resample POSITIVE rec-clusters
```

### caller `scripts/build_atoms_fit.py:1-21` (references `assign_splits`)

```python
#!/usr/bin/env python3
"""Build frozen Learned Atoms FIT artifacts (Part 2.5a raw mode).

Reads mined pair JSONL from ``scripts/mine_atom_tracks.py`` plus the
source videos, extracts v3 forms at every pair endpoint, and fits
pair endpoint, and fits - on the FIT split ONLY (instance_group
disjoint splits via ``tracks.assign_splits``, fail-closed hygiene):

* per-form ``global_mean`` / ``global_spread`` over FIT blocks
  (unlabelled FIT sessions contribute globals/view-spread only),
* per-form kernel temperatures ``T_dim`` + ``READOUT_TEMPERATURE_V3``
  (label-free bisections on FIT negatives),
* per-form raw LLR curves ``L_c^raw`` over the bounded-kernel
  distance (abstain < 200 pos + 200 neg).

Negatives are deterministic within-session mismatches: for each
positive pair, one endpoint-matched other point (same frame pair +
radius tier, spatially > 2.5 radii away), seeded RNG.  Objects for
calibration support are ``session:point_id``.

[Part 3] Arm A (the placemap v2 calibration comparison,
```

### caller `scripts/build_atoms_fit.py:62-90` (references `PairRecord`)

```python
#: READOUT_TEMPERATURE_V2 agreement) deleted with the v2
#: descriptor; this script fits/evaluates the atoms v3
#: basis (Arm B) only.


# ------------------------------------------------------------------ io
def _load_pairs(mining_dir: str, stem: str) -> List[dict]:
    path = os.path.join(mining_dir, "%s_pairs.jsonl" % stem)
    if not os.path.exists(path):
        raise SystemExit("pairs file not found: %s" % path)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _pair_records(recs: List[dict]) -> List[tracks.PairRecord]:
    out = []
    for r in recs:
        d = dict(r)
        d["channels"] = tuple(d.get("channels") or ())
        out.append(tracks.PairRecord(**d))
    return out


# --------------------------------------------------------------- negatives
def _make_negatives(recs: List[dict], rng: np.random.Generator
                    ) -> Dict[int, int]:
    """positive index -> negative partner index (deterministic).

    Partner: another positive in the same (frame_a, frame_b, radius)
```

### caller `scripts/build_atoms_fit.py:168-196` (references `extract_forms`)

```python
                break
            frame_idx += 1
            pts = wanted.pop(frame_idx, None)
            if pts is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            by_radius: Dict[float, List[Tuple[float, float]]] = {}
            for (x, y, rad) in pts:
                by_radius.setdefault(rad, []).append((x, y))
            for rad, xy_list in by_radius.items():
                grey, _s, _x, _y, _gm = smoothed_grey_grad(
                    rgb, rad)
                pre = _view_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    key = data.key(frame_idx, x, y, rad)

                    data.endpoints[key] = (forms,)
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    if _cache_file:
        import pickle as _pickle
        os.makedirs(cache_dir, exist_ok=True)
        with open(_cache_file, "wb") as _fh:
            _pickle.dump(data.endpoints, _fh)
```

### caller `scripts/diag_atoms_curves.py:1-17` (references `sim_cal`)

```python
#!/usr/bin/env python3
"""[Part 2.5b diagnostic (a)] Curve-variant comparison on ONE mined
corpus.  Variants: sim_cal (current) vs d-space (-d/T) vs sim_inv
(exp(-d/T)).  Per form x split (dev/test) prints raw TPR@1%FPR
(score-only on -d/T), post-curve score-only, post-curve tie-broken
(production score2 semantics), coverage.  FIT split only for curves;
globals/temps mirror build_atoms_fit.build() exactly.
"""
import sys, os, math
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import numpy as np
import build_atoms_fit as BAF
import learned_atoms.fit_artifacts as FA
```

### caller `scripts/diag_atoms_curves.py:25-53` (references `select_form`)

```python
    dz_pos = {f: [] for f in FA.FORMS}
    dz_neg = {f: [] for f in FA.FORMS}
    o_pos = {f: [] for f in FA.FORMS}
    o_neg = {f: [] for f in FA.FORMS}
    tot = {f: [0, 0] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get('use_for_identity'):
                continue
            for ch in (r.get('channels') or ()):
                fa, fb = BAF._endpoints_of(data, r, None, recs)
                form = FA.select_form(ch, fa, fb)
                z = FA.dz2_vector(fa[form], fb[form], spread[form],
                                  V3.MIN_DIMS[form])
                tot[form][0] += 1
                dz_pos[form].append(z)
                o_pos[form].append((BAF._obj(stem, r['point_id']),
                                    BAF._obj(stem, r['point_id'])))
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                    form2 = FA.select_form(ch, fa2, fb2)
                    z2 = FA.dz2_vector(fa2[form2], fb2[form2],
                                       spread[form2], V3.MIN_DIMS[form2])
                    tot[form2][1] += 1
                    dz_neg[form2].append(z2)
```

### caller `scripts/diag_atoms_curves.py:54-82` (references `sim_inv`)

```python
                    o_neg[form2].append(
                        (BAF._obj(stem, r['point_id']),
                         BAF._obj(stem, recs[j]['point_id'])))
                else:
                    dz_neg[form].append(None)
                    o_neg[form].append((BAF._obj(stem, r['point_id']),
                                        BAF._obj(stem, r['point_id'])))
    return dz_pos, dz_neg, o_pos, o_neg, tot


def _xforms(T):
    return {
        'sim_cal': lambda d: FA.sim_cal(d, T),
        'dspace': lambda d: -float(d) / T,
        'sim_inv': lambda d: FA.sim_inv(d, T),
    }


def _fit_variant(form, d_pos, o_pos, d_neg, o_neg, xf):
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence([v for v, _ in vp + vn],
                         [True] * len(vp) + [False] * len(vn),
                         [o for _, o in vp + vn], [o for _, o in vp + vn],
                         form, FA.RELATION_RAW)
```

### caller `scripts/make_xray_2_5b.py:25-53` (references `AtomsFit`)

```python
spec.loader.exec_module(BAF)
import learned_atoms.fit_artifacts as FA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MINING = ROOT / "atoms_mining"
OUT = ROOT / "docs" / "verification" / "xray_2_5b"
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = {"cat1": ROOT / "cat1.mov", "cat3": ROOT / "cat3.mov",
          "cat5": ROOT / "cat5.mov", "white": Path("/tmp/white.mp4")}
SPLIT_MAP = {"cat3": "fit", "cat1": "fit", "cat5": "dev", "white": "test"}
CACHE = "/tmp/atoms_endpoints_cache"

artifact = FA.AtomsFit.load(str(MINING / "atoms_fit_full.json"))
report = json.loads((MINING / "atoms_fit_full.report.json").read_text())
assert report["split_map"] == SPLIT_MAP, report["split_map"]

stems = sorted(VIDEOS)
rng = np.random.default_rng(20261223)
sessions, negs = {}, {}
for stem in stems:
    recs = BAF._load_pairs(str(MINING), stem)
    negs[stem] = BAF._make_negatives(recs, rng)
    sessions[stem] = (recs, BAF._extract_session(str(VIDEOS[stem]), recs,
                                                 cache_dir=CACHE))
print("sessions extracted (cache-warm expected)", file=sys.stderr)

lists = {}
```

### caller `scripts/make_xray_2_5b.py:67-95` (references `FORMS`)

```python
                form, d = artifact.form_distance(
                    ch, *BAF._endpoints_of(data, r, None, recs))
                if d is not None and artifact.curves_raw.get(form):
                    detail.setdefault((form, split), []).append(
                        (stem, i, None, float(d), 1))
                j = negs[stem].get(i)
                if j is not None:
                    form2, d2 = artifact.form_distance(
                        ch, *BAF._endpoints_of(data, r, j, recs))
                    if d2 is not None and artifact.curves_raw.get(form2):
                        detail.setdefault((form2, split), []).append(
                            (stem, i, j, float(d2), 0))
print("detail lists built", file=sys.stderr)

FORMS = list(FA.FORMS)

# ---- 1. raw distance histograms -------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, f in zip(axes.ravel(), FORMS):
    for split, ls in (("dev", "-"), ("test", "--")):
        (dp, dn), _ = lists[split][0][f], lists[split][1]
        if dp:
            ax.hist(dp, bins=60, alpha=0.45, density=True, ls=ls,
                    color="tab:blue", label="%s pos" % split)
        if dn:
            ax.hist(dn, bins=60, alpha=0.45, density=True, ls=ls,
                    color="tab:orange", label="%s neg" % split)
    ax.set_title("%s  raw d (verdict %s)" % (f, report["verdicts"][f]))
    ax.set_xlabel("raw distance d"); ax.set_ylabel("density")
```

### caller `scripts/make_xray_2_5b.py:119-147` (references `sim_cal`)

```python
                       0, len(centers) - 1)
        idxn = np.clip(np.searchsorted(edges, sn, side="right") - 1,
                       0, len(centers) - 1)
        emp, ctr = [], []
        for b in range(len(centers)):
            npb = int((idxp == b).sum()); nnb = int((idxn == b).sum())
            if npb + nnb >= 10:
                emp.append(np.log((npb + 0.5) / (len(dp) + 0.5))
                           - np.log((nnb + 0.5) / (len(dn) + 0.5)))
                ctr.append(centers[b])
        ax.plot(ctr, emp, "o", ms=4, color="tab:red",
                label="empirical LLR (dev+test pooled)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("%s LLR calibration" % f)
    ax.set_xlabel("sim_cal bin"); ax.set_ylabel("LLR")
    ax.legend(fontsize=7)
fig.suptitle("Part 2.5b: fitted LLR curve vs empirical held-out LLR")
fig.tight_layout(); fig.savefig(OUT / "llr_calibration.png", dpi=110)
plt.close(fig)

# ---- 3. ROC + coverage ------------------------------------------------
def roc(pos, neg):
    order = np.argsort(-np.concatenate([pos, neg]))
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])[order]
    tp = np.cumsum(y == 1) / max(len(pos), 1)
    fp = np.cumsum(y == 0) / max(len(neg), 1)
    return np.concatenate([[0], fp]), np.concatenate([[0], tp])

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
```

### caller `scripts/mine_atom_tracks.py:1-23` (references `SessionBuilder`)

```python
#!/usr/bin/env python3
"""Mine LK track pairs for Percept6 Learned Atoms (Part 2).

The ONLY place cv2 (PyrLK) is used - strictly scripts-only,
single-threaded for determinism.  Detector + all schema/pairing
rules live in ``matching/atoms/`` (pure NumPy/SciPy); this script
is glue: decode frames, step LK chains frame-to-frame, and at
each keyframe hand detections + LK endpoints + patch photometric
deltas to ``tracks.SessionBuilder``.  Zero masks (enforced by the
library, fail-closed).

Usage:
    python scripts/mine_atom_tracks.py cat1.mov cat3.mov cat5.mov \
        --out atoms_mining --max-frames 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict

```

### caller `scripts/mine_atom_tracks.py:86-114` (references `fit_affine_ls`)

```python
    raises BOTH medians, so the min stays sensitive to real
    photometric change while suppressing motion artifacts.

    MEDIAN, not mean: exposure/blur shifts move the whole disk,
    while a few-px endpoint error on high-frequency texture moves
    only edge pixels - the median responds to the former and is
    robust to the latter.  Shadow pixels (grey <= 0.01 in either
    frame) are excluded so log-noise in the dark cannot masquerade
    as photometric change."""
    h, w = log_a.shape
    out: Dict[int, float] = {}
    pids_all = [p for p in incoming if p in anchor_pos]
    if len(pids_all) >= 3:
        try:
            A = tracks.fit_affine_ls(
                np.array([anchor_pos[p] for p in pids_all],
                         dtype=np.float64),
                np.array([(incoming[p][0], incoming[p][1])
                          for p in pids_all], dtype=np.float64))
            log_bw = cv2.warpAffine(
                log_b, A.astype(np.float64), (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
            grey_bw = cv2.warpAffine(
                grey_b, A.astype(np.float64), (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            log_bw, grey_bw = log_b, grey_b
```

### caller `scripts/mine_atom_tracks.py:225-253` (references `SessionBuilder`)

```python
    ok = (st.reshape(-1).astype(bool) & bst.reshape(-1).astype(bool)
          & np.isfinite(fb))
    return {p: float(min(fb[i], _KF_FB_CAP))
            for i, p in enumerate(pids) if ok[i]}


def mine_video(path: str, *, gap: int = 8, stride: int = 1,
               max_frames=None, max_points_per_tier: int = 700,
               grid_spacing_frac: float = 1.25,
               instance_group=None, labelled: bool = True,
               max_carried_streak: int = 3):
    session_id = os.path.splitext(os.path.basename(path))[0]
    group = (instance_group if instance_group is not None
             else (session_id if labelled else None))
    builder = tracks.SessionBuilder(session_id, group)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("cannot open video %r" % path)
    active: dict = {}
    chain_fb: dict = {}
    anchor_pos: dict = {}
    radii: dict = {}
    carried_streak: dict = {}
    prev_grey_u8 = None
    prev_kf_log = None
    prev_kf_grey = None
    prev_kf_u8 = None
    frame_idx = -1
    proc_idx = -1
```

## Pin tests (index only — bodies live in tests/)

- `tests/dense_harness.py`: (helpers)
- `tests/test_atoms_part1.py`: `test_axial_contrast_independent_of_polarity`, `test_boundary_aligned_to_patch_ang0_invariance`, `test_boundary_chroma_share_isoluminant`, `test_boundary_collapsed_raw_mag_nonconstant`, `test_colour_centre_surround_dims`, `test_empty_disk_no_fabrication`, `test_flat_colour_valid`, `test_form_contracts_and_radii`, `test_golden_precompute_bit_identity`, `test_isoluminant_boundary_valid`, `test_layout_ax_sector_centered_on_ridge`, `test_layout_logcontrast_and_polarity_dims`, `test_layout_separates_junctions`, `test_polar_smooth_cached_per_precompute`, `test_surface_band_ratios_present_and_gated`, `test_tier_agreement_blocks`, `test_two_sided_form_selection`, `test_valid_mask_partial_clipping`, `test_zero_cv2_in_atoms_package`
- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_atoms_part2_5a.py`: `test_artifact_roundtrip_and_guards`, `test_blob_layout_abstains_low_coherence`, `test_boundary_collapsed_survives_partial_occlusion`, `test_compute_globals_mean_spread_and_floor`, `test_fit_form_curve_gate_and_neutral_abstain`, `test_fit_kernel_temperature_bisection`, `test_fit_temperature_bisection`, `test_flat_patch_colour_pair_level_abstain`, `test_invariance_gate_exposure_and_rotation`, `test_old_artifact_schema_raises`, `test_raw_distance_mask_overlap_and_value`, `test_split_isolation_and_unlabelled_guards`, `test_textured_patch_layout_valid_small_radius`
- `tests/test_atoms_part2_5b.py`: `test_endpoint_cache_equivalence`, `test_full_mode_hygiene_fail_closed`, `test_full_mode_report_structure`, `test_variant_transforms_monotone_and_bounded`
- `tests/test_atoms_stage0_live.py`: `test_basis_version_live_v7`, `test_form_dims_live`, `test_min_dims_live`, `test_no_cv2_in_package`, `test_package_disabled_by_default`, `test_radii_live`, `test_structure_deliberately_absent`, `test_tier_agreement_exists_report_only`
- `tests/test_build_a1_contracts.py`: `test_absent_is_not_clamped_to_zero_in_texture_contrast`, `test_build_graph_mints_nodes_without_binder_edges`, `test_carrier_to_tangent_matches_gabor_bar_axis`, `test_contour_peak_slot_order_and_endpoint_clamping`, `test_curve_complex_template_hits_skip_absent_sequence_slots`, `test_junction_lens_absent_gaps_are_sentinel_and_none`, `test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize`, `test_population_distance_soft_bumps_are_not_uniform_for_small_axes`, `test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius`, `test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys`, `test_wrapped_bin_distance_wraps_before_min`
- `tests/test_build_c1_real_stability.py`: `test_graph_flags_reads_junction_sidecar_within_support`, `test_real_128_place_stability_and_scale_normalized_drift`, `test_real_scene_t_and_vertex_junction_signals`, `test_vertex_detector_emits_y_l_and_arrow_subtypes`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_k.py`: `test_l3_mean_one_normalization_and_differentiation`, `test_l3_saturation_guard_and_counts_audit`, `test_l4_nonstacking_invariant_k3_modes`, `test_l4_reliability_only_and_smoothed_agreement`, `test_multiview_pool_parity_constants`, `test_smoothed_llr_monotone_bounded_and_ramped`, `test_smoothed_llr_zero_signal_neutral_and_legacy_default`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_s.py`: `test_affine_scale_none_tilted_plane`, `test_drift_uses_anchor_predicted_residuals`, `test_estimator_recovers_twin_depth_order`, `test_fuse_chained_points_drops_sentinel_and_validates`, `test_global_scale_regions_independent`, `test_keyframe_track_id_snapshot`, `test_partgraph_calibrate_permutation_null`, `test_partgraph_dustbin_4_vs_6`, `test_partgraph_legs_vs_spokes`, `test_partgraph_polarity_abstains_isotropic_top`, `test_planar_twin_proper_and_involution`, `test_ptp_per_axis_ortho_scale`, `test_reference_cov_frozen_baseline_and_z_guard`, `test_reinit_clears_all_stage2_state`, `test_require_frame_rejects_stale_despite_consistency`, `test_reslice_child_prunes_and_fallback`, `test_score_uses_child_place_map`, `test_seam_band_margin_classification`, `test_stage3_non_stacking_and_abstention`, `test_stage3_top_unambiguous_only`, `test_verify_staged_recovers_proper_pose`, `test_verify_staged_twin_branch_never_mirror`
- `tests/test_build_t.py`: `test_lk_fb_filter_keeps_tracks_despite_patch_ssd`, `test_repeated_rejection_triggers_reinit`, `test_split_bg_moving_consensus_fallback`, `test_split_bg_static_consensus_preferred`, `test_stage3_scores_never_stack_into_evidence`, `test_track_gray_gain_invariance`, `test_verified_pose_det_positive`, `test_zero_crash_all_abstained_frames`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_v.py`: `test_articulated_hinge_stage3_end_to_end`, `test_causal_pair_selection`, `test_child_live_pose_and_per_part_parallax`, `test_deformgraph_metric_units_pairing`, `test_depth_order_dropped_past_80deg_nonplanar`, `test_enroll_stores_per_pin_covariance`, `test_epipolar_band_scale`, `test_grandchild_routing`, `test_meas_depth_uses_head_pid_vintage`, `test_mixed_baseline_pins_stay_rigid`, `test_perspective_relief_outlier_safe`, `test_phaseb_obs_lock_1to1`, `test_reslice_observable_places_nonempty`, `test_rotation_validation`, `test_score_never_stale_child_map`, `test_stage3_world_frame_unification`, `test_staged_accept_capped_with_outlier_pin`, `test_stale_map_guard_abstains`, `test_synth_map_b_centroid_unbiased`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_calibration_ties.py`: `test_assign_splits_size_balanced`, `test_atomsfit_un_curved_fallback_and_score2`, `test_llr_curve_score2_breaks_top_bin_ties`, `test_tpr_at_fpr_heavy_ties_fast_and_exact`, `test_tpr_at_fpr_lexicographic_tie_break`
- `tests/test_commit3_support_decoupling.py`: `test_gate_support_count_recorded`, `test_gate_support_union_widens_region_past_mover`, `test_provisional_fg_minority_unions_enclosure_strong_rows`, `test_provisional_fg_sufficient_stays_fg_only`
- `tests/test_commitD_tracked_frames.py`: `test_F15_antipodal_midpoint_perpendicular_slerp`, `test_F15_directed_frame_continuous_in_coherence`, `test_F17_frame_prior_blends_and_provenance_reported`, `test_F17_objectness_excludes_dense_samples_on_cluttered_border`, `test_F24_border_gate_hysteresis_band`, `test_drift_cap_stales_teleporting_tracks`
- `tests/test_dorsal_seam_cut.py`: `test_hinge_link_overrides_seam_cut_for_that_pair_only`, `test_legacy_none_parity`, `test_seam_cut_stops_blind_merge_and_tags_provenance`, `test_seam_cut_validation`, `test_seam_keep_vote_cannot_create_or_remove_links`, `test_singleton_fragment_preserved_only_when_opted_in`, `test_spatial_singleton_fragment_tagged_under_preserve`
- `tests/test_h3c_provisional_coverage.py`: `test_minority_union_fires_against_uncapped_strong_count`
- `tests/test_i4_provisional_dedup.py`: `test_fallback_return_has_no_duplicates`, `test_minority_trigger_uses_unique_strong_count`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m38_f6_keypoints.py`: `test_a_blank_frame_emits_nothing`, `test_across_the_edge_is_tighter_than_along_it`, `test_the_floor_does_not_cost_a_real_image_a_keypoint`, `test_the_pair_is_two_numbers`, `test_the_variance_is_not_the_clip_and_has_more_than_one_value`
- `tests/test_m57_endstop_strength.py`: `test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin`, `test_the_strength_the_lens_reports_is_continuous`, `test_two_sharpnesses_give_different_endstopped_signatures`
- `tests/test_m57_polarity_split.py`: `test_the_on_and_off_halves_are_separated_and_reach_the_class`, `test_the_reading_is_taken_at_the_subpixel_position`, `test_the_two_sides_of_a_stripe_have_opposite_polarity`
- `tests/test_m57_scale_invariance.py`: `test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size`, `test_the_endstopped_flank_length_scales_with_the_frame`, `test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size`
- `tests/test_m57_surface_hue.py`: `test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues`, `test_the_flank_reports_its_own_hue_and_the_hue_step`, `test_the_surface_hue_population_follows_the_measured_hue`
- `tests/test_m57_texture_colour_roles.py`: `test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role`, `test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role`, `test_the_two_roles_carry_their_own_class_and_unit_table`
- `tests/test_m63_d14_elongation_arm.py`: `test_unmeasured_elongation_preserves_peak_with_absent_slot`
- `tests/test_m63_p0_chroma_wiring.py`: `test_chroma_credit_combined_with_luminance`
- `tests/test_m64_phase2_2_chroma_polarity.py`: `test_polarity_uses_rich_summary_before_field`
- `tests/test_new_cues.py`: `test_build_2d`, `test_common_fate_pause_holds`, `test_ego_gate_unblocks_parallax_map_build`, `test_ego_regimes`, `test_form_cues_segregated`, `test_fusion_conflict_and_ablation`, `test_looming`, `test_occlusion_and_accretion`, `test_ordinal_pairs_populated_and_ablated`, `test_parallax_order_and_yaw_ambiguity`, `test_ref2d_refresh_on_overlap_drop`, `test_rigidity_2d`, `test_track_mask_and_split`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_provisional_starve_rescue.py`: `test_all_bg_tracks_rescued_by_enclosure`, `test_fg_enclosure_path_unchanged_when_sufficient`, `test_motion_branch_sufficient_unchanged`, `test_motion_enc_strong_subset_returned`, `test_motion_enc_weak_prefers_enclosure_rescue`, `test_no_enclosure_map_no_unranked_dump`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_tracking_identity_commit2.py`: `test_bg_identity_kd_fallback_degrades_with_drift`, `test_bg_identity_persistent_ids_exact`, `test_lktracks_cap_raised_to_enrollment`, `test_runner_bg_ids_contract_and_glue`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z4_flags.py`: `test_cf_smoothing_pulls_isolated_mover`, `test_local_ordinal_locality_gate`, `test_motion_gate_off_is_legacy_passthrough`, `test_motion_gate_region_and_disjoint_rejection`, `test_ref2d_population_admits_new_tracks_without_refresh`, `test_ref2d_population_retires_stale_tracks`, `test_robust_fg_keep_dominant_cluster`, `test_robust_fg_keep_small_or_connected`, `test_z4_flags_default_off`, `test_z4_flags_opt_in`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint1.py`: `test_f11_abstained_colour_rows_do_not_inflate_richness`, `test_f11_all_abstained_colour_term_zero`, `test_f14_cf_weights_keyed_by_track_id_bounded`, `test_f1_collision_nearest_wins_loser_unassigned`, `test_f1_far_tracks_never_claim_cat_places`, `test_f2_no_live_ids_legacy_update_only`, `test_f2_prune_floored_at_place_min`, `test_f2_replenished_added_dead_pruned`, `test_f4_hold_still_expands`, `test_f4_veto_relax_abstain_never_expand`, `test_f7_2d_only_valid_map_is_liveness`, `test_f7_reinit_clears_session_state`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
- `tests/test_z95_checkpoint4.py`: `test_f15_winsorize_bounds_gross_outliers`, `test_f15_winsorize_preserves_hinge_power`, `test_founding_cohort_restriction`, `test_stage2_enroll_records_epoch`, `test_stage2_test_part_uses_founding_cohort_and_sigma_floor`
- `tests/test_z95_phaseA_cohort.py`: `test_founding_cohort_fold_cap`, `test_founding_cohort_numeric_epoch_order`, `test_full_coverage_cohort_not_extended`, `test_one_sided_founding_cohort_expands_for_coverage`
- `tests/test_z95_phaseA_rigidity.py`: `test_articulated_subset_still_non_rigid`, `test_epoch_tiebreak_numeric_not_lexicographic`, `test_epoch_tiebreak_numeric_strings`, `test_moderate_hinge_still_non_rigid`, `test_outlier_exclusion_shrinks_n_keep`, `test_two_gross_outliers_keep_rigid_at_calibrated_noise`
- `tests/test_z9_phase2.py`: `test_ambiguous_split_abstains_empty_fg`, `test_featureless_border_refuses_promotion_new_module`, `test_reexport_identity`, `test_shaken_camera_twelve_still_points_dominant_wins`, `test_still_camera_keeps_strict_witnesses`, `test_z95_age1_pan_tracks_classified_bg_under_dominant`, `test_z95_age1_static_tracks_classified_bg`, `test_z95_ambiguous_abstains_empty_bg_contract`, `test_z95_fourteen_still_hundred_pan_dominant_bg`
