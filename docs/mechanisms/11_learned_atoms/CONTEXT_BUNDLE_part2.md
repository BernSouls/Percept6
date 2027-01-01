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

### `learned_atoms/vocab.py:1-732`

```python
"""Percept6 Learned Atoms - hierarchical vocabulary (Part 3, spec v11.0).

Deployable vocabulary refit on the FULL labelled FIT split: coarse
atoms (the fast retrieval/backoff level) and fine atoms (each with
a ``parent_id`` pointing at its coarse parent).  Fit discipline:

* centres/spreads from FIT blocks only; unlabelled FIT endpoints
  (``identity=False``) contribute centres/member+view spread only -
  never identity statistics (no fabricated ``identity_weight=1``);
* ``carried=True`` endpoints are excluded from member candidates,
  support counts and promotion entirely;
* ``member_spread / g`` clipped to [0.25, 2.0], ``view_spread / g``
  clipped to [0.5, 2.0] (view spread is the mixture sigma input);
* ``identity_weight`` mean-1 over identity-supported atoms,
  clipped to [0, 4], shrunk toward 1 by ``n / (n + 30)``;
* ``bg_share`` is a soft background share (ranking-only; it never
  enters the mixture evidence ``E_c`` - see metric.py);
* ``self_disc`` (fine) and ``self_disc_c`` (coarse) are filled from
  OUT-OF-FOLD cross-fit statistics inside FIT
  (:func:`apply_oob_self_disc`), shrunk toward the level global
  when sparse; atoms with no OOB data keep 0.0 (honest no-signal).

Assignment (two-stage, over a mutually-valid dim set ``V``):
gate survivors by Mahalanobis distance to the atom centre
(``d_mahal <= C_dust_gate``), rank survivors by a complexity-
penalised cost, keep the top-3, and softmax with temperature
``tau`` against ``C_dust_rank``.  No survivors (or none under the
rank cap) is the dustbin outcome: an empty assignment, which the
metric treats as no overlap (never as a match).

Cross-fitting is STRICTLY by ``instance_group``:
:func:`crossfit_fold_of_group` assigns whole groups to folds and
:func:`pair_oof_fold` only returns a fold when BOTH pair endpoints'
groups land in it.  Session ids alone never define a fold.

Zero masks (``*mask*`` kwargs raise), basis-version hard reject,
OpenCV-free, LF endings.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import learned_atoms.fit_artifacts as FA
import learned_atoms.v3_basis as V3

SCHEMA = "atoms-vocab-v1"
LEVEL_COARSE = "coarse"
LEVEL_FINE = "fine"
LEVELS = (LEVEL_COARSE, LEVEL_FINE)

TAU_DEFAULT = 1.0          # assignment softmax temperature (explicit)
C_DUST_GATE = 2.0          # d_mahal survivor gate
C_DUST_RANK = 3.0          # rank_cost cap for softmax membership
ASSIGN_TOPK = 3            # survivors kept for the softmax
MEMBER_SPREAD_RATIO = (0.25, 2.0)
VIEW_SPREAD_RATIO = (0.5, 2.0)
IDENTITY_WEIGHT_MAX = 4.0
SHRINKAGE_N0 = 30.0        # n / (n + SHRINKAGE_N0) shrinkage
N_COARSE_DEFAULT = 12
FINE_PER_COARSE_DEFAULT = 6
SUBSAMPLE_CAP_DEFAULT = 6000


# ------------------------------------------------------------------- atoms
@dataclass(frozen=True)
class Atom:
    """One vocabulary atom (coarse or fine) for one v3 form."""
    atom_id: int
    form: str
    level: str
    parent_id: int          # fine -> coarse atom_id; coarse -> itself
    center: Tuple[float, ...]
    member_spread: Tuple[float, ...]
    view_spread: Tuple[float, ...]
    self_disc: float = 0.0
    identity_weight: float = 0.0
    bg_share: float = 0.0
    n_support: int = 0
    basis_version: str = V3.BASIS_VERSION

    def __post_init__(self) -> None:
        if self.form not in V3.FORM_DIMS:
            raise ValueError("unknown form %r" % (self.form,))
        if self.level not in LEVELS:
            raise ValueError("unknown level %r" % (self.level,))
        d = V3.FORM_DIMS[self.form]
        for name in ("center", "member_spread", "view_spread"):
            vals = getattr(self, name)
            if len(vals) != d:
                raise ValueError("%s must have %d dims" % (name, d))
            if not all(math.isfinite(float(v)) for v in vals):
                raise ValueError("%s must be finite" % name)
        if any(float(v) <= 0.0 for v in self.member_spread) \
                or any(float(v) <= 0.0 for v in self.view_spread):
            raise ValueError("atom spreads must be > 0")
        if not (0.0 <= float(self.self_disc) <= 1.0):
            raise ValueError("self_disc must be in [0, 1]")
        if not (0.0 <= float(self.identity_weight) <= IDENTITY_WEIGHT_MAX):
            raise ValueError("identity_weight must be in [0, 4]")
        if not (0.0 <= float(self.bg_share) <= 1.0):
            raise ValueError("bg_share must be in [0, 1]")
        if int(self.n_support) < 0 or int(self.atom_id) < 0 \
                or int(self.parent_id) < 0:
            raise ValueError("ids/support must be non-negative")

    def to_dict(self) -> Dict[str, object]:
        return {
            "atom_id": int(self.atom_id), "form": self.form,
            "level": self.level, "parent_id": int(self.parent_id),
            "center": [float(v) for v in self.center],
            "member_spread": [float(v) for v in self.member_spread],
            "view_spread": [float(v) for v in self.view_spread],
            "self_disc": float(self.self_disc),
            "identity_weight": float(self.identity_weight),
            "bg_share": float(self.bg_share),
            "n_support": int(self.n_support),
            "basis_version": self.basis_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Atom":
        return cls(
            atom_id=int(data["atom_id"]),  # type: ignore[arg-type]
            form=str(data["form"]), level=str(data["level"]),
            parent_id=int(data["parent_id"]),  # type: ignore[arg-type]
            center=tuple(float(v) for v in data["center"]),  # type: ignore[attr-defined]
            member_spread=tuple(float(v) for v in data["member_spread"]),  # type: ignore[attr-defined]
            view_spread=tuple(float(v) for v in data["view_spread"]),  # type: ignore[attr-defined]
            self_disc=float(data.get("self_disc", 0.0)),  # type: ignore[arg-type]
            identity_weight=float(data.get("identity_weight", 0.0)),  # type: ignore[arg-type]
            bg_share=float(data.get("bg_share", 0.0)),  # type: ignore[arg-type]
            n_support=int(data.get("n_support", 0)),  # type: ignore[arg-type]
            basis_version=str(data.get("basis_version") or V3.BASIS_VERSION))


@dataclass(frozen=True)
class Assignment:
    """Soft two-stage assignment of one block to atoms of one level."""
    form: str
    level: str
    u: Tuple[Tuple[int, float], ...]          # (atom_id, weight)
    rank_cost: Tuple[Tuple[int, float], ...]  # kept atoms only
    d_mahal: Tuple[Tuple[int, float], ...]    # kept atoms only
    V: Tuple[int, ...] = ()
    gated: bool = False                       # True = dustbin outcome

    @property
    def as_map(self) -> Dict[int, float]:
        return {int(k): float(v) for k, v in self.u}

    def get(self, atom_id: int) -> float:
        return self.as_map.get(int(atom_id), 0.0)

    def top_atom(self) -> Optional[int]:
        if not self.u:
            return None
        return int(self.u[0][0])


@dataclass(frozen=True)
class HierarchicalVocab:
    basis_version: str
    global_spread: Dict[str, Tuple[float, ...]]
    atoms_by_form: Dict[str, Tuple[Atom, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.basis_version != V3.BASIS_VERSION:
            raise ValueError("basis_version %r != %r (hard reject)"
                             % (self.basis_version, V3.BASIS_VERSION))
        norm: Dict[str, Tuple[Atom, ...]] = {}
        for form in V3.FORM_DIMS:
            atoms = tuple(self.atoms_by_form.get(form, ()))
            g = self.global_spread.get(form)
            if atoms and (g is None or len(g) != V3.FORM_DIMS[form]):
                raise ValueError("vocab needs global_spread for %s" % form)
            coarse_ids = {a.atom_id for a in atoms if a.level == LEVEL_COARSE}
            seen = set()
            for a in atoms:
                if a.form != form:
                    raise ValueError("atom form %r filed under %r"
                                     % (a.form, form))
                if a.basis_version != self.basis_version:
                    raise ValueError("atom basis_version %r != vocab %r "
                                     "(hard reject)"
                                     % (a.basis_version, self.basis_version))
                key = (a.level, a.atom_id)
                if key in seen:
                    raise ValueError("duplicate atom %r" % (key,))
                seen.add(key)
                if a.level == LEVEL_FINE and a.parent_id not in coarse_ids:
                    raise ValueError("fine atom %d parent %d missing"
                                     % (a.atom_id, a.parent_id))
            norm[form] = atoms
        object.__setattr__(self, "atoms_by_form", norm)

    # -- accessors ------------------------------------------------------
    def atoms(self, form: str, level: Optional[str] = None) -> Tuple[Atom, ...]:
        out = self.atoms_by_form.get(form, ())
        if level is None:
            return out
        return tuple(a for a in out if a.level == level)

    def coarse_atoms(self, form: str) -> Tuple[Atom, ...]:
        return self.atoms(form, LEVEL_COARSE)

    def fine_atoms(self, form: str) -> Tuple[Atom, ...]:
        return self.atoms(form, LEVEL_FINE)

    def get(self, form: str, level: str, atom_id: int) -> Optional[Atom]:
        for a in self.atoms(form, level):
            if a.atom_id == int(atom_id):
                return a
        return None

    def parent_of(self, form: str, fine_atom_id: int) -> Optional[Atom]:
        a = self.get(form, LEVEL_FINE, fine_atom_id)
        if a is None:
            return None
        return self.get(form, LEVEL_COARSE, a.parent_id)

    # -- assignment ------------------------------------------------------
    def assign(self, block: V3.V3Block, form: str, level: str,
               V: Optional[Sequence[int]] = None, *,
               tau: float = TAU_DEFAULT, gate: float = C_DUST_GATE,
               rank_cap: float = C_DUST_RANK, topk: int = ASSIGN_TOPK,
               **kw) -> Assignment:
        """Two-stage soft assignment of ``block`` over dims ``V``
        (default: the block's own valid dims).  Basis mismatch is a
        hard reject; an invalid block or a fully gated candidate set
        is an empty (dustbin) assignment, never an exception."""
        FA._reject_mask_kwargs(kw)
        if block.basis_version != self.basis_version:
            raise ValueError("block basis_version %r != vocab %r "
                             "(hard reject)"
                             % (block.basis_version, self.basis_version))
        if form not in V3.FORM_DIMS:
            raise ValueError("unknown form %r" % (form,))
        if level not in LEVELS:
            raise ValueError("unknown level %r" % (level,))
        atoms = self.atoms(form, level)
        if V is None:
            V = tuple(j for j, ok in enumerate(block.valid_mask) if ok) \
                if block.valid else ()
        V = tuple(int(j) for j in V)
        if not block.valid or not V or not atoms:
            return Assignment(form=form, level=level, u=(), rank_cost=(),
                              d_mahal=(), V=V, gated=True)
        x = np.asarray(block.vec, dtype=np.float64)[list(V)]
        return _assign_vec(x, V, atoms, self.global_spread[form],
                           form, level, tau, gate, rank_cap, topk)

    # -- OOB self-disc ---------------------------------------------------
    def with_self_disc(self, updates: Mapping[Tuple[str, str, int], float]
                       ) -> "HierarchicalVocab":
        """New vocab with ``self_disc`` replaced per (form, level, id)."""
        out: Dict[str, Tuple[Atom, ...]] = {}
        for form, atoms in self.atoms_by_form.items():
            new = []
            for a in atoms:
                key = (form, a.level, a.atom_id)
                if key in updates:
                    v = float(updates[key])
                    if not (0.0 <= v <= 1.0):
                        raise ValueError("self_disc update out of [0, 1]")
                    new.append(replace(a, self_disc=v))
                else:
                    new.append(a)
            out[form] = tuple(new)
        return HierarchicalVocab(basis_version=self.basis_version,
                                 global_spread=dict(self.global_spread),
                                 atoms_by_form=out)

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "basis_version": self.basis_version,
            "global_spread": {f: [float(v) for v in self.global_spread[f]]
                              for f in V3.FORM_DIMS
                              if f in self.global_spread},
            "atoms": [a.to_dict()
                      for f in sorted(self.atoms_by_form)
                      for a in self.atoms_by_form[f]],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "HierarchicalVocab":
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown atoms-vocab schema %r (expected %r)"
                             % (data.get("schema"), SCHEMA))
        by_form: Dict[str, List[Atom]] = {f: [] for f in V3.FORM_DIMS}
        for ad in (data.get("atoms") or []):  # type: ignore[union-attr]
            a = Atom.from_dict(ad)  # type: ignore[arg-type]
            by_form[a.form].append(a)
        return cls(
            basis_version=str(data["basis_version"]),
            global_spread={f: tuple(float(v) for v in vals)  # type: ignore[union-attr]
                           for f, vals in (data.get("global_spread") or {}).items()},
            atoms_by_form={f: tuple(v) for f, v in by_form.items()})

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1,
                                         sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "HierarchicalVocab":
        return cls.from_dict(json.loads(Path(path).read_text()))


#: Backward-compatible alias (the deployable vocabulary IS hierarchical).
AtomVocab = HierarchicalVocab


def _assign_vec(x: np.ndarray, V: Tuple[int, ...], atoms: Tuple[Atom, ...],
                g_form: Sequence[float], form: str, level: str,
                tau: float, gate: float, rank_cap: float,
                topk: int) -> Assignment:
    tau = float(tau)
    if not (math.isfinite(tau) and tau > 0.0):
        raise ValueError("tau must be finite > 0, got %r" % (tau,))
    gate = float(gate)
    rank_cap = float(rank_cap)
    if not ((math.isfinite(gate) and gate > 0.0)
            and (math.isfinite(rank_cap) and rank_cap > 0.0)):
        raise ValueError("gate/rank_cap must be finite > 0")
    topk = int(topk)
    if topk < 1:
        raise ValueError("topk must be >= 1")
    P = np.array([a.center for a in atoms], dtype=np.float64)[:, list(V)]
    M = np.array([a.member_spread for a in atoms],
                 dtype=np.float64)[:, list(V)]
    gV = np.asarray(g_form, dtype=np.float64)[list(V)]
    if not np.all(np.isfinite(x)):
        return Assignment(form=form, level=level, u=(), rank_cost=(),
                          d_mahal=(), V=V, gated=True)
    dz = (x[None, :] - P) / M
    d_mahal = np.mean(dz * dz, axis=1)
    penalty = np.mean(2.0 * np.log(M / gV[None, :]), axis=1)
    rank_cost = d_mahal + penalty
    surv = [i for i in range(len(atoms))
            if math.isfinite(float(d_mahal[i])) and d_mahal[i] <= gate]
    if not surv:
        return Assignment(form=form, level=level, u=(), rank_cost=(),
                          d_mahal=(), V=V, gated=True)
    surv.sort(key=lambda i: (float(rank_cost[i]), atoms[i].atom_id))
    kept = [i for i in surv[:topk] if rank_cost[i] <= rank_cap]
    if not kept:
        return Assignment(form=form, level=level, u=(), rank_cost=(),
                          d_mahal=(), V=V, gated=True)
    costs = np.array([float(rank_cost[i]) for i in kept])
    e = np.exp(-(costs - costs.min()) / tau)
    w = e / float(e.sum())
    order = sorted(range(len(kept)), key=lambda t: (-float(w[t]), atoms[kept[t]].atom_id))
    return Assignment(
        form=form, level=level,
        u=tuple((atoms[kept[t]].atom_id, float(w[t])) for t in order),
        rank_cost=tuple(sorted(((atoms[i].atom_id, float(rank_cost[i]))
                                 for i in kept), key=lambda kv: kv[1])),
        d_mahal=tuple(sorted(((atoms[i].atom_id, float(d_mahal[i]))
                              for i in kept), key=lambda kv: kv[1])),
        V=V, gated=False)


# --------------------------------------------------------------- cross-fit
def crossfit_fold_of_group(groups: Iterable[Optional[str]], K: int = 3,
                           **kw) -> Dict[str, int]:
    """Deterministic whole-group fold assignment (sorted round-robin
    over distinct non-None ``instance_group`` values).  ``None``
    (unlabelled) groups are never assigned a fold."""
    FA._reject_mask_kwargs(kw)
    uniq = sorted({g for g in groups if g is not None})
    if not uniq:
        return {}
    k = max(1, min(int(K), len(uniq)))
    return {g: (i % k) for i, g in enumerate(uniq)}


def pair_oof_fold(group_a: Optional[str], group_b: Optional[str],
                  fold_of: Mapping[str, int], **kw) -> Optional[int]:
    """OOF fold for a pair, or None: BOTH endpoints' groups must be
    assigned to the SAME fold (checked endpoint-wise; a pair whose
    endpoints straddle folds - or touch an unassigned/unlabelled
    group - is never OOF)."""
    FA._reject_mask_kwargs(kw)
    if group_a is None or group_b is None:
        return None
    fa = fold_of.get(group_a)
    fb = fold_of.get(group_b)
    if fa is None or fb is None or int(fa) != int(fb):
        return None
    return int(fa)


# --------------------------------------------------------------------- AUC
def auc_score(pos_values: Sequence[float], neg_values: Sequence[float],
              **kw) -> Optional[float]:
    """Mann-Whitney AUC (ties averaged); None when a class is empty."""
    FA._reject_mask_kwargs(kw)
    p = np.asarray([float(v) for v in pos_values
                    if v is not None and math.isfinite(float(v))])
    n = np.asarray([float(v) for v in neg_values
                    if v is not None and math.isfinite(float(v))])
    if p.size == 0 or n.size == 0:
        return None
    vals = np.concatenate([p, n])
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(vals.size, dtype=np.float64)
    sorted_vals = vals[order]
    i = 0
    while i < vals.size:
        j = i
        while j + 1 < vals.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rp = float(ranks[:p.size].sum())
    return float((rp - p.size * (p.size + 1) / 2.0) / (p.size * n.size))


OobStats = Mapping[Tuple[str, str, int], Tuple[Sequence[float], Sequence[float]]]


def apply_oob_self_disc(vocab: HierarchicalVocab, stats: Mapping[
        Tuple[str, str, int], Tuple[Sequence[float], Sequence[float]]],
        **kw) -> HierarchicalVocab:
    """Fill ``self_disc`` from OOB overlap statistics.

    ``stats`` maps (form, level, atom_id) -> (pos overlaps, neg
    overlaps) gathered under CROSS-FITTED vocabularies (held-out
    groups only).  disc = clip(2*(AUC-0.5), 0, 1), shrunk toward
    the level's global mean disc by ``n/(n+30)`` when sparse.
    Atoms without OOB data keep 0.0."""
    FA._reject_mask_kwargs(kw)
    raw: Dict[Tuple[str, str, int], Tuple[float, int]] = {}
    for key, (pv, nv) in stats.items():
        auc = auc_score(list(pv), list(nv))
        if auc is None:
            continue
        disc = min(1.0, max(0.0, 2.0 * (auc - 0.5)))
        raw[key] = (disc, len(list(pv)) + len(list(nv)))
    by_level: Dict[Tuple[str, str], List[float]] = {}
    for (form, level, _aid), (disc, _n) in raw.items():
        by_level.setdefault((form, level), []).append(disc)
    gmean = {k: float(np.mean(v)) for k, v in by_level.items() if v}
    updates: Dict[Tuple[str, str, int], float] = {}
    for key, (disc, n) in raw.items():
        form, level, _aid = key
        w = n / (n + SHRINKAGE_N0)
        shrunk = w * disc + (1.0 - w) * gmean.get((form, level), 0.0)
        updates[key] = min(1.0, max(0.0, float(shrunk)))
    return vocab.with_self_disc(updates)


# -------------------------------------------------------------------- fit
def _eligible(block: V3.V3Block, form: str) -> bool:
    if not block.valid:
        return False
    if form == "COLOUR" and block.chroma_mean < V3.COLOUR_CHROMA_FLOOR:
        return False
    return True


def _zmatrix(blocks: Sequence[V3.V3Block], mu: np.ndarray,
             g: np.ndarray) -> np.ndarray:
    X = np.array([b.vec for b in blocks], dtype=np.float64)
    Msk = np.array([b.valid_mask for b in blocks], dtype=bool)
    Z = np.where(Msk, (X - mu[None, :]) / g[None, :], 0.0)
    return Z


def _farthest_point(Z: np.ndarray, k: int, seed_idx: int) -> List[int]:
    n = Z.shape[0]
    if n == 0:
        return []
    k = max(1, min(int(k), n))
    chosen = [int(seed_idx) % n]
    dmin = np.sum((Z - Z[chosen[0]]) ** 2, axis=1)
    dmin[chosen[0]] = -np.inf
    while len(chosen) < k:
        nxt = int(np.argmax(dmin))
        if not math.isfinite(float(dmin[nxt])):
            break
        chosen.append(nxt)
        d = np.sum((Z - Z[nxt]) ** 2, axis=1)
        dmin = np.minimum(dmin, d)
        dmin[nxt] = -np.inf
    return chosen


def _atom_stats(members: Sequence[V3.V3Block], mu: np.ndarray,
                g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(center, member_spread, view_spread) x-space for one atom."""
    d = len(g)
    X = np.array([b.vec for b in members], dtype=np.float64) \
        if members else np.zeros((0, d))
    Msk = np.array([b.valid_mask for b in members], dtype=bool) \
        if members else np.zeros((0, d), dtype=bool)
    center = mu.copy()
    memb = g.copy()
    lo_m, hi_m = MEMBER_SPREAD_RATIO
    lo_v, hi_v = VIEW_SPREAD_RATIO
    for j in range(d):
        col = X[Msk[:, j], j] if members else np.zeros(0)
        if col.size:
            center[j] = float(col.mean())
            sd = float(col.std(ddof=1)) if col.size > 1 else 0.0
            memb[j] = min(max(sd, lo_m * g[j]), hi_m * g[j])
    view = np.minimum(np.maximum(memb, lo_v * g), hi_v * g)
    return center, memb, view


def fit_hierarchical_vocab(
        blocks_by_form: Mapping[str, Sequence[V3.V3Block]],
        global_mean: Mapping[str, Sequence[float]],
        global_spread: Mapping[str, Sequence[float]],
        *, identity_by_form: Optional[Mapping[str, Sequence[bool]]] = None,
        carried_by_form: Optional[Mapping[str, Sequence[bool]]] = None,
        n_coarse: int = N_COARSE_DEFAULT,
        fine_per_coarse: int = FINE_PER_COARSE_DEFAULT,
        subsample_cap: int = SUBSAMPLE_CAP_DEFAULT,
        seed: int = 20261223, **kw) -> HierarchicalVocab:
    """Refit the deployable hierarchical vocabulary on FIT blocks.

    ``identity_by_form`` / ``carried_by_form`` are aligned with
    ``blocks_by_form`` when given (default: all identity, none
    carried).  Carried blocks are excluded before EVERYTHING
    (centres, spreads, support, promotion); non-identity blocks
    still shape centres/spreads (view statistics) but never the
    identity weights.  Clustering is deterministic farthest-point
    sampling in global-standardised space; final member statistics
    use ALL eligible blocks assigned to their nearest parents."""
    FA._reject_mask_kwargs(kw)
    if int(n_coarse) < 1 or int(fine_per_coarse) < 1:
        raise ValueError("n_coarse/fine_per_coarse must be >= 1")
    if int(subsample_cap) < 1:
        raise ValueError("subsample_cap must be >= 1")
    atoms_by_form: Dict[str, Tuple[Atom, ...]] = {}
    form_index = {f: i for i, f in enumerate(sorted(V3.FORM_DIMS))}
    for form in sorted(V3.FORM_DIMS):
        blocks = list(blocks_by_form.get(form, ()))
        ident = list((identity_by_form or {}).get(form, ()))
        carr = list((carried_by_form or {}).get(form, ()))
        if ident and len(ident) != len(blocks):
            raise ValueError("identity flags misaligned for %s" % form)
        if carr and len(carr) != len(blocks):
            raise ValueError("carried flags misaligned for %s" % form)
        for b in blocks:
            if b.basis_version != V3.BASIS_VERSION:
                raise ValueError("block basis_version %r != %r (hard "
                                 "reject)" % (b.basis_version,
                                              V3.BASIS_VERSION))
        idx = [i for i, b in enumerate(blocks)
               if _eligible(b, form) and not (carr and carr[i])]
        if not idx:
            atoms_by_form[form] = ()
            continue
        mu = np.asarray(global_mean.get(
            form, (0.0,) * V3.FORM_DIMS[form]), dtype=np.float64)
        g = np.asarray(global_spread.get(
            form, (1.0,) * V3.FORM_DIMS[form]), dtype=np.float64)
        elig = [blocks[i] for i in idx]
        elig_ident = [bool(ident[i]) if ident else True for i in idx]
        Z = _zmatrix(elig, mu, g)
        rng = np.random.default_rng(int(seed) + 1009 * form_index[form])
        if len(elig) > int(subsample_cap):
            samp = np.sort(rng.choice(len(elig), size=int(subsample_cap),
                                      replace=False))
        else:
            samp = np.arange(len(elig))
        Zs = Z[samp]
        centroid = Zs.mean(axis=0)
        seed_idx = int(np.argmin(np.sum((Zs - centroid[None, :]) ** 2,
                                        axis=1)))
        coarse_seeds = _farthest_point(Zs, int(n_coarse), seed_idx)
        coarse_centers_z = Zs[coarse_seeds]
        d2 = np.sum((Z[:, None, :] - coarse_centers_z[None, :, :]) ** 2,
                    axis=2) if len(elig) * len(coarse_seeds) <= 4_000_000 \
            else None
        if d2 is None:  # chunked fallback for very large eligible sets
            assign_c = np.empty(len(elig), dtype=int)
            for s in range(0, len(elig), 4096):
                Dc = np.sum((Z[s:s + 4096, None, :]
                             - coarse_centers_z[None, :, :]) ** 2, axis=2)
                assign_c[s:s + 4096] = np.argmin(Dc, axis=1)
        else:
            assign_c = np.argmin(d2, axis=1)
        # fine seeds per coarse cluster (sampled space)
        fine_parent: List[int] = []
        fine_seeds_samp: List[int] = []
        samp_pos = {int(s): t for t, s in enumerate(samp)}
        for ci in range(len(coarse_seeds)):
            members_s = [samp_pos[int(s)] for s in samp
                         if int(assign_c[int(s)]) == ci]
            if not members_s:
                continue
            sub = Zs[members_s]
            cen = sub.mean(axis=0)
            s0 = int(np.argmin(np.sum((sub - cen[None, :]) ** 2, axis=1)))
            picks = _farthest_point(sub, int(fine_per_coarse), s0)
            for p in picks:
                fine_parent.append(ci)
                fine_seeds_samp.append(members_s[int(p)])
        # assign every eligible block to nearest fine (z-space)
        fine_centers_z = Zs[fine_seeds_samp]
        if len(elig) * len(fine_centers_z) <= 4_000_000:
            Df = np.sum((Z[:, None, :] - fine_centers_z[None, :, :]) ** 2,
                        axis=2)
            assign_f = np.argmin(Df, axis=1)
        else:
            assign_f = np.empty(len(elig), dtype=int)
            for s in range(0, len(elig), 4096):
                Df = np.sum((Z[s:s + 4096, None, :]
                             - fine_centers_z[None, :, :]) ** 2, axis=2)
                assign_f[s:s + 4096] = np.argmin(Df, axis=1)
        global_rate = (float(np.mean(elig_ident)) if elig_ident else 0.0)
        atoms: List[Atom] = []

        def _weights(member_idx: Sequence[int]) -> float:
            lab = [elig_ident[i] for i in member_idx]
            n_lab = sum(1 for v in lab if v)
            if n_lab == 0 or global_rate <= 0.0:
                return 0.0
            rate = n_lab / max(1, len(member_idx))
            w_raw = min(max(rate / global_rate, 0.0), IDENTITY_WEIGHT_MAX)
            shrink = n_lab / (n_lab + SHRINKAGE_N0)
            return 1.0 + (w_raw - 1.0) * shrink

        # coarse atoms first (ids 0..C-1), then fine (own id space)
        coarse_w_raw: List[float] = []
        coarse_stats = []
        for ci in range(len(coarse_seeds)):
            mem = [i for i in range(len(elig)) if int(assign_c[i]) == ci]
            coarse_stats.append(mem)
            coarse_w_raw.append(_weights(mem))
        fine_w_raw: List[float] = []
        fine_stats = []
        for fi in range(len(fine_parent)):
            mem = [i for i in range(len(elig)) if int(assign_f[i]) == fi]
            fine_stats.append(mem)
            fine_w_raw.append(_weights(mem))

        def _finalize(raws: List[float], supports_id: List[int]) -> List[float]:
            sup = [i for i, n in enumerate(supports_id) if n > 0]
            if not sup:
                return [0.0] * len(raws)
            mean_w = float(np.mean([raws[i] for i in sup]))
            out = []
            for i, w in enumerate(raws):
                if supports_id[i] == 0:
                    out.append(0.0)
                elif mean_w > 0.0:
                    out.append(min(max(w / mean_w, 0.0),
                                   IDENTITY_WEIGHT_MAX))
                else:
                    out.append(1.0)
            return out

        coarse_id_sup = [sum(1 for i in mem if elig_ident[i])
                         for mem in coarse_stats]
        fine_id_sup = [sum(1 for i in mem if elig_ident[i])
                       for mem in fine_stats]
        coarse_w = _finalize(coarse_w_raw, coarse_id_sup)
        fine_w = _finalize(fine_w_raw, fine_id_sup)
        for ci, mem in enumerate(coarse_stats):
            center, memb, view = _atom_stats([elig[i] for i in mem], mu, g)
            atoms.append(Atom(
                atom_id=ci, form=form, level=LEVEL_COARSE, parent_id=ci,
                center=tuple(float(v) for v in center),
                member_spread=tuple(float(v) for v in memb),
                view_spread=tuple(float(v) for v in view),
                self_disc=0.0, identity_weight=float(coarse_w[ci]),
                bg_share=0.0, n_support=len(mem)))
        for fi, mem in enumerate(fine_stats):
            center, memb, view = _atom_stats([elig[i] for i in mem], mu, g)
            atoms.append(Atom(
                atom_id=fi, form=form, level=LEVEL_FINE,
                parent_id=int(fine_parent[fi]),
                center=tuple(float(v) for v in center),
                member_spread=tuple(float(v) for v in memb),
                view_spread=tuple(float(v) for v in view),
                self_disc=0.0, identity_weight=float(fine_w[fi]),
                bg_share=0.0, n_support=len(mem)))
        atoms_by_form[form] = tuple(atoms)
    vocab = HierarchicalVocab(
        basis_version=V3.BASIS_VERSION,
        global_spread={f: tuple(float(v) for v in global_spread.get(
            f, (1.0,) * V3.FORM_DIMS[f])) for f in V3.FORM_DIMS},
        atoms_by_form=atoms_by_form)
    # soft bg_share (ranking-only): mean assignment over sampled
    # eligible blocks per level; renormalised per (form, level).
    bg_updates: Dict[Tuple[str, str, int], float] = {}
    for form in sorted(V3.FORM_DIMS):
        blocks = list(blocks_by_form.get(form, ()))
        carr = list((carried_by_form or {}).get(form, ()))
        idx = [i for i, b in enumerate(blocks)
               if _eligible(b, form) and not (carr and carr[i])]
        if len(idx) > int(subsample_cap):
            rng = np.random.default_rng(int(seed) + 77)
            idx = [idx[int(i)] for i in np.sort(
                rng.choice(len(idx), size=int(subsample_cap),
                           replace=False))]
        for level in LEVELS:
            acc: Dict[int, float] = {}
            tot = 0.0
            for i in idx:
                a = vocab.assign(blocks[i], form, level)
                for aid, w in a.u:
                    acc[aid] = acc.get(aid, 0.0) + w
                    tot += w
            if tot > 0.0:
                for aid, w in acc.items():
                    bg_updates[(form, level, aid)] = float(w / tot)
    if bg_updates:
        rebuilt: Dict[str, Tuple[Atom, ...]] = {}
        for form, atoms in vocab.atoms_by_form.items():
            rebuilt[form] = tuple(
                replace(a, bg_share=float(bg_updates.get(
                    (form, a.level, a.atom_id), 0.0))) for a in atoms)
        vocab = HierarchicalVocab(basis_version=vocab.basis_version,
                                  global_spread=dict(vocab.global_spread),
                                  atoms_by_form=rebuilt)
    return vocab


#: Alias matching the Part 3 entry-point name.
fit_vocab = fit_hierarchical_vocab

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

### caller `scripts/build_atoms_fit.py:71-99` (references `PairRecord`)

```python
VOCAB_FINE_PER_COARSE = 6
VOCAB_SUBSAMPLE_CAP = 6000
OOF_MAX_RECORDS_PER_FOLD = 20000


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

### caller `scripts/build_atoms_fit.py:177-205` (references `extract_forms`)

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
