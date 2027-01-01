"""Screened-Poisson enclosure field (extracted from p6ext.figure).

Stage-2 Step 1: verbatim move of the enclosure diffusion stack
(constants + ``_sp_assemble`` + ``_diffuse_enclosure`` +
``_texture_ridge`` + ``_enclosure_map``) out of ``p6ext.figure``.
``p6ext.figure`` re-exports every name here so existing import
paths (``from p6ext.figure import _enclosure_map`` etc.) keep
working unchanged.  Zero behaviour change: this is a pure move.

The B5 border-abstain encoding lives in ``_diffuse_enclosure``
(``enc[_vf_full >= 0.9] = 0.5``) and moves with it.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Dict, Tuple

import numpy as np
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
# measured 80-84 ms on the same scenes).
_SP_KAPPA = 60.0
_SP_K_LAM = 36.0
_SP_WORK = 128
_SP_FREE_CACHE: Dict[Tuple[int, int, float], np.ndarray] = {}


def _sp_assemble(cond: np.ndarray, lam: float):
    """Screened-Poisson operator ``-div(c grad v) + lam*v`` on the
    coarse grid, 5-point stencil, Dirichlet ``v = 1`` on the four
    frame borders (border rows are identity; couplings into border
    nodes fold into the rhs).  ``cond`` is the per-node conductivity
    with border nodes already forced to 1.0 by the caller; link
    weights are the harmonic mean ``2*c_a*c_b/(c_a+c_b+1e-12)``.
    Returns ``(A_csc, rhs)``."""
    hw, ww = cond.shape

    def _harm(a, b):
        return 2.0 * a * b / (a + b + 1e-12)

    wh = _harm(cond[:, :-1], cond[:, 1:])
    wv = _harm(cond[:-1, :], cond[1:, :])
    border = np.zeros((hw, ww), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    bf = border.ravel()
    idx = np.arange(hw * ww).reshape(hw, ww)
    diag = np.full((hw, ww), float(lam))
    diag[:, :-1] += wh
    diag[:, 1:] += wh
    diag[:-1, :] += wv
    diag[1:, :] += wv
    diag[border] = 1.0
    rhs = border.ravel().astype(np.float64)
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    data = [diag.ravel()]
    for a2, b2, w2 in ((idx[:, :-1], idx[:, 1:], wh),
                       (idx[:-1, :], idx[1:, :], wv)):
        a = a2.ravel()
        b = b2.ravel()
        wgt = w2.ravel()
        # [Build Z8a pre-step] off-diagonal couplings ONLY between
        # interior nodes: a border coupling is folded into rhs
        # (v[border]=1) AND kept in diag -- adding the -wgt matrix
        # entry into the border column as well double-counted it
        # (border-adjacent interior pixels reached v=1.291 > 1).
        m = ~bf[a] & ~bf[b]
        rows.append(a[m])
        cols.append(b[m])
        data.append(-wgt[m])
        sel = ~bf[a] & bf[b]
        np.add.at(rhs, a[sel], wgt[sel])
        m2 = ~bf[b] & ~bf[a]
        rows.append(b[m2])
        cols.append(a[m2])
        data.append(-wgt[m2])
        # [Build Z8b Bug 0.1] sel2 must be ~bf[b] & bf[a]: the Z8a
        # form `m2 & bf[a]` was identically False (m2 carries
        # ~bf[a]), dropping every top/left Dirichlet rhs fold.
        sel2 = ~bf[b] & bf[a]
        np.add.at(rhs, b[sel2], wgt[sel2])
    A = csc_matrix((np.concatenate(data),
                    (np.concatenate(rows), np.concatenate(cols))),
                   shape=(hw * ww, hw * ww))
    return A, rhs


def _diffuse_enclosure(shape: Tuple[int, int],
                       edge: np.ndarray) -> np.ndarray:
    """Screened-Poisson enclosure over a caller-composed barrier.

    [Build Z7h] replaces the Z7f nearest-border chamfer difference
    and the Z7g 4-wall chamfer excess.  Both propagated geodesic
    cost on the block-MAX coarse grid; the 4-wall min removed the
    midline wall-switch cliff but its axis-aligned propagation
    painted sharp rectangular "Mondrian" box shadows on real
    frames (Panel 4, cat1 t40/52/53, cat3 t100, cat5 t236/239 in
    xray_z7g) at 8 chamfer passes per frame.  Here the border is a
    heat source (``v = 1`` on all four frame borders) screened by
    ``-div(c . grad v) + lam*v = 0`` with conductivity
    ``c = 1/(1 + _SP_KAPPA*clip(edge,0,1))`` (mapped edges are
    near-insulating) and ``lam = _SP_K_LAM/min(Hw,Ww)^2`` (diffusion
    length ``min(Hw,Ww)/6``).  A sealed interior keeps ``v_edge``
    low; open space matches the free-space solve (``c = 1``,
    cached by ``(Hw, Ww, lam)`` -- one sparse solve per frame in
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
        warnings.simplefilter("ignore", MatrixRankWarning)
        v_edge = spsolve(A, rhs)
    if not np.isfinite(v_edge).all():
        return np.zeros((h, w), np.float32)
    v_edge = v_edge.reshape(hw, ww)
    key = (hw, ww, float(lam))
    v_free = _SP_FREE_CACHE.get(key)
    if v_free is None:
        Af, rhsf = _sp_assemble(np.ones((hw, ww)), lam)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MatrixRankWarning)
            _vf = spsolve(Af, rhsf)
        if not np.isfinite(_vf).all():
            return np.zeros((h, w), np.float32)
        v_free = _vf.reshape(hw, ww)
        # [Build Z9.5 F22] bound the free-solve cache (pure memo;
        # keys are work-grid shapes x lam, practically a handful).
        if len(_SP_FREE_CACHE) >= 32:
            _SP_FREE_CACHE.clear()
        _SP_FREE_CACHE[key] = v_free
    enc = np.clip(1.0 - v_edge / np.maximum(v_free, 1e-9), 0.0, 1.0)
    if enc.shape != (h, w):
        enc = np.clip(_upsample(enc, ycen, xcen, h, w), 0.0, 1.0)
    # [Phase B/Addendum-5] frame-border ABSTENTION: where the free
    # solve is border-dominated (v_free >= 0.9, ~4px at cat1 scale,
    # scaling with the diffusion length) the ratio carries no
    # enclosure evidence -- a contour touching the frame edge is
    # indistinguishable from open space there.  Encode can't-tell
    # as the neutral midpoint 0.5 (signed field 0.0): threshold
    # gates calibrated below/above abstain-pass / witness-absent
    # respectively instead of voting "open" (0.0).
    _vf_full = v_free
    if _vf_full.shape != (h, w):
        _vf_full = _upsample(_vf_full, ycen, xcen, h, w)
    enc = np.asarray(enc, np.float64)
    enc[_vf_full >= 0.9] = 0.5
    return enc.astype(np.float32)


def _texture_ridge(arr: np.ndarray,
                     layers: BoundaryLayers) -> np.ndarray:
    """[Build Z8b L6a] high-coherence NMS ridge on ``layers.texture``
    in [0, 1]: texture magnitude (p99.5-normalised) gated by the
    luminance structure-tensor coherence (x1.5 ramp) and thinned to
    local maxima.  Raw ``layers.texture`` is never mutated; this is
    a derived specialist view for the enclosure barrier only.
    Measured: isoluminant stripe ring closes with or without it
    (inside 0.969 raw / 0.971 ridge); uniform tabby field rises to
    mean 0.087 (bounded, no flooding); cat1_t53 enclosure mean
    +0.051 when augmented -- hence the explicit opt-in flag."""
    tex = getattr(layers, "texture", None)
    # [p6ext audit] capture uint8 BEFORE the float cast: a dark
    # uint8 frame (max <= 1) defeated the max > 1.5 heuristic and
    # its luminance ridge was computed on the raw 0-255 scale.
    is_u8 = np.asarray(arr).dtype == np.uint8
    a = np.asarray(arr, float)
    h, w = a.shape[:2]
    if tex is None:
        return np.zeros((h, w), float)
    tex = np.asarray(tex, float)
    if tex.shape != (h, w):
        return np.zeros((h, w), float)
    lum = a.mean(axis=-1) if a.ndim == 3 else a
    if is_u8 or (lum.size and float(lum.max()) > 1.5):
        lum = lum / 255.0
    from scipy.ndimage import gaussian_filter as _gf, maximum_filter as _mf
    #: [F2.3] chroma-aware coherence (INTERIOR_TEXRIDGE_CHROMA):
    #: `arr.mean(-1)` is blind to isoluminant texture (red/green
    #: stripes of equal mean read flat, coherence ~0, ridge dead).
    #: The structure tensor is now summed over the adapted L* plane
    #: plus the opponent rg/by planes (each gradient-normalised by
    #: its own p99.5, so no plane dominates by units alone), and the
    #: texture magnitude is augmented in quadrature by a chroma
    #: local-std term (0.25 weight: a full opponent swing counts
    #: like a strong luminance swing; subtle chroma stays under the
    #: F10 absolute gate below).  Toggle off restores the legacy
    #: mean-luminance tensor bit-for-bit.
    _chroma_on = bool(getattr(P, "INTERIOR_TEXRIDGE_CHROMA", True)) \
        and a.ndim == 3
    _pl = planes_from_rgb(np.asarray(arr), linear_chroma=True) \
        if _chroma_on else None
    if _pl is None or "rg" not in _pl:
        _chroma_on = False
    if _chroma_on:
        jxx = np.zeros((h, w)); jyy = np.zeros((h, w)); jxy = np.zeros((h, w))
        _tex_c2 = np.zeros((h, w))
        for _plane in (np.asarray(_pl["lum"], float),
                       np.asarray(_pl["rg"], float),
                       np.asarray(_pl["by"], float)):
            _sm = _gf(_plane, 1.0, mode="nearest")
            _gy, _gx = np.gradient(_sm)
            _gm = np.hypot(_gx, _gy)
            _scale = float(np.percentile(_gm, 99.5)) if _gm.size else 0.0
            # [Audit fix + Stage2/F2.3] physical gradient-noise
            # floor, applied as a SMOOTH Wiener weight: a plane
            # whose p99.5 gradient is at quantization scale (1-LSB
            # chroma dither on an achromatic frame, p99.5 ~0.0016)
            # must not be amplified to unit magnitude -- its
            # isotropic tensor swamps the luminance coherence
            # (measured pre-fix: striped-frame ridge mean 0.0156
            # with +-1 LSB R/B dither).  The tensor (power-like)
            # contribution is weighted by s^2/(s^2+f^2) with
            # f = 0.01 in adapted plane units (~2.5 LSB/px; real
            # texture gradients measure ~0.085): at dither scale
            # the weight is ~0.025 (tensor suppressed ~40x), at
            # real-texture scale ~0.99, and the response is
            # CONTINUOUS through f -- the Part I hard gate
            # (skip-if-below-floor) jumped 0->full weight at
            # s == f, so two near-identical frames could straddle
            # the cliff.  A zero-scale plane contributes nothing.
            # Measured (orthogonal chroma-stripe sweep across f):
            # hard gate ridge mean jumps 0.231 -> 0.042 between
            # p99.5 scales 0.0086 and 0.0115; the Wiener weight
            # moves 0.226 -> 0.223 across the same bracket and
            # reaches the suppressed state only as s >> f.
            _floor = 0.01
            if _scale <= 0.0:
                continue
            _w = (_scale * _scale) / (_scale * _scale + _floor * _floor)
            _gx = _gx / _scale; _gy = _gy / _scale
            jxx += _w * _gf(_gx * _gx, 2.0, mode="nearest")
            jyy += _w * _gf(_gy * _gy, 2.0, mode="nearest")
            jxy += _w * _gf(_gx * _gy, 2.0, mode="nearest")
        for _kp in ("rg", "by"):
            _cp = np.asarray(_pl[_kp], float)
            _m = _gf(_cp, 1.0, mode="nearest")
            _lstd = np.sqrt(np.maximum(
                _gf(_cp * _cp, 1.0, mode="nearest") - _m * _m, 0.0))
            _tex_c2 += _lstd * _lstd
        tex = np.sqrt(tex * tex + (0.25 ** 2) * _tex_c2)
    else:
        sm = _gf(lum, 1.0, mode="nearest")
        gy, gx = np.gradient(sm)
        jxx = _gf(gx * gx, 2.0, mode="nearest")
        jyy = _gf(gy * gy, 2.0, mode="nearest")
        jxy = _gf(gx * gy, 2.0, mode="nearest")
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) \
        / np.maximum(jxx + jyy, 1e-12)
    coh = np.clip(coh, 0.0, 1.0)
    # [Build Z9.5 F10] noise floor BEFORE p99.5 normalisation:
    # on a near-flat frame a 2/255 ripple (tex ~0.039, far below
    # the consensus texture threshold 0.7 L*/px) became a 1.0
    # enclosure wall.  Gate at 1/10 of that threshold (0.07).
    _tex_floor = 0.07
    tn = np.where(tex >= _tex_floor,
                  np.clip(tex / max(float(np.percentile(tex, 99.5)),
                                    1e-9), 0.0, 1.0),
                  0.0)
    ridge = tn * np.clip(coh * 1.5, 0.0, 1.0)
    nms = ridge >= _mf(ridge, size=3, mode="nearest") - 1e-12
    return np.where(nms, ridge, 0.0)


def _enclosure_map(arr: np.ndarray, is_colour: bool,
                   layers: BoundaryLayers,
                   texture_ridge: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Dense enclosure from a *normalised* composed barrier (HxW
    retained — never collapsed to a scalar here; see
    :func:`_diffuse_enclosure` for why the diffusion is driven
    directly).  Returns (interior [0,1], signed [-1,1]).

    Barrier = max(luminance edge, chroma edge), each normalised to
    [0,1] against the frame's own noise floor + p90 scale:
    ``_edge_magnitude(lum)`` for luminance, and — colour frames —
    ``_normalise_magnitude`` over the *pre-dilation* ``act_col`` map
    (``layers.colour_pre``; pooled ``layers.colour`` only as a
    pre-Z7d fallback).  The Z7c version fed the pooled act_col map
    clipped to [0,1], bypassing all normalisation: cost flooded and
    the enclosure clipped to 1.0 across ~95% of real frames.
    Greyscale frames have no chroma barrier: luminance edge only."""
    if is_colour:
        pl = planes_from_rgb(arr, linear_chroma=True)
        if pl is not None and "lum" in pl:
            lum = np.asarray(pl["lum"], float)
        else:
            # [p6ext audit] fallback: reduce RGB to 2D luminance
            # (_edge_magnitude takes 2D) and scale by dtype BEFORE
            # dividing -- unconditional /255 crushed [0, 1] floats.
            _fb = np.asarray(arr, float)
            if _fb.ndim == 3:
                _fb = _fb.mean(axis=-1)
            if np.asarray(arr).dtype == np.uint8 or \
                    (_fb.size and float(_fb.max()) > 1.5):
                _fb = _fb / 255.0
            lum = _fb
        lum = np.asarray(lum, float)
        edge = _edge_magnitude(lum)
        act = getattr(layers, "colour_pre", None)
        if act is None:
            act = layers.colour  # pre-Z7d layers: pooled fallback
        if act is not None:
            e_col = _normalise_magnitude(np.asarray(act, float))
            edge = np.maximum(edge, e_col)
    else:
        lum = np.asarray(arr, float)
        if np.asarray(arr).dtype == np.uint8 or \
                (lum.size and float(lum.max()) > 1.5):
            lum = lum / 255.0
        edge = _edge_magnitude(lum)
    if texture_ridge:
        # [Build Z8b L6a] ridge-gated texture barrier augmentation.
        # Explicit flag: callers can compute/inspect raw (False) and
        # augmented (True) enclosures independently; raw layers are
        # never mutated.  NEVER raw texture/lstd into the barrier.
        edge = np.maximum(edge, _texture_ridge(arr, layers))
    interior = _diffuse_enclosure(arr.shape[:2], np.clip(edge, 0.0, 1.0))
    signed = (2.0 * interior - 1.0).astype(np.float32)
    return interior, signed
