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
    from mechanisms.channels_placemap.placemap_v2_precompute import V2_SHADOW_CONF, V2_SNR_ABSTAIN, V2_VALID_FRAC_MIN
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
            from mechanisms.channels_placemap.placemap_v2_precompute import _view_precompute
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
