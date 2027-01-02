# CONTEXT BUNDLE — 04_enclosure

HEAD: 8136918f62745da7a17e2be1d1d41af8fc34cb67  (commit date 2027-01-02)

## Owned files (primary ownership)

- `enclosure/__init__.py` (0 lines)
- `enclosure/enclosure.py` (369 lines)
- `enclosure/interior_field.py` (667 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:enclosure/__init__.py`
- block 3: `owned:enclosure/enclosure.py`
- block 4: `owned:enclosure/interior_field.py`
- block 5: `ext:consensus/consensus.py:BoundaryLayers`
- block 6: `ext:contours_ownership/chain_flanks.py:planes_from_rgb`
- block 7: `ext:contracts/_text.py:INTERIOR_CHROMA_BARRIER`
- block 8: `ext:contracts/_text.py:INTERIOR_DS_PCTILE`
- block 9: `ext:contracts/_text.py:INTERIOR_EDGE_ABS_MIN`
- block 10: `ext:contracts/_text.py:INTERIOR_EDGE_FLOOR_PCT`
- block 11: `ext:contracts/_text.py:INTERIOR_EDGE_NOISE_K`
- block 12: `ext:contracts/_text.py:INTERIOR_EDGE_PENALTY`
- block 13: `ext:contracts/_text.py:INTERIOR_EDGE_SCALE_PCT`
- block 14: `ext:contracts/_text.py:INTERIOR_ENCLOSURE_SCALE`
- block 15: `ext:contracts/_text.py:INTERIOR_FIELD_CACHE_SIZE`
- block 16: `ext:contracts/_text.py:INTERIOR_PROBE_PX`
- block 17: `ext:contracts/_text.py:INTERIOR_TEXTURE_BARRIER`
- block 18: `ext:contracts/_text.py:INTERIOR_WORK_SIZE`
- block 19: `ext:fixed_features/filters.py:luminance_adapt`
- block 20: `ext:fixed_features/filters.py:opponent_channels`
- block 21: `caller:orchestrator/runner.py:1650`
- block 22: `caller:orchestrator/runner.py:2761`
- block 23: `caller:orchestrator/runner.py:2833`
- block 24: `caller:scripts/eval_figure_iou.py:55`
- block 25: `caller:scripts/eval_figure_iou.py:123`
- block 26: `caller:scripts/make_xray_z8b.py:20`
- block 27: `caller:scripts/make_xray_z8b.py:128`
- block 28: `caller:scripts/make_xray_z8b.py:428`
- block 29: `caller:contours_ownership/fragment_ownership.py:268`
- block 30: `caller:contours_ownership/fragment_ownership.py:308`
- block 31: `caller:contours_ownership/fragment_ownership.py:714`
- block 32: `caller:figure/figure.py:47`
- block 33: `caller:figure/figure.py:95`
- block 34: `caller:figure/figure.py:575`
- block 35: `caller:fixed_features/v4.py:17`
- block 36: `caller:fixed_features/v4.py:330`
- block 37: `caller:fixed_features/v4.py:373`
- block 38: `__PINS__`

### `enclosure/__init__.py:1-0`

```python

```

### `enclosure/enclosure.py:1-369`

```python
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

```

### `enclosure/interior_field.py:1-667`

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
u=1 on the frame is u==1 everywhere for ANY positive conductance g, i.e. it
carries no enclosure at all. So the field is a bounded (fixed-sweep) min-plus
relaxation, the discrete analogue of a bounded diffusion.

CONTRACT (the mission's requirements for every mechanism):
  * deterministic; no randomness, no per-pixel ODE.
  * bounded compute: O((h+w) * hw) sweeps on a grid of longest side
    INTERIOR_WORK_SIZE, with early exit when the relaxation stops changing.
  * pure function of (luminance, parameters); memoised by content hash +
    front-end fingerprint (mirrors lenses/peak_lens.py::_field_key).
  * scale-aware BY CONSTRUCTION: the working grid is a fixed size, so the same
    INTERIOR_ENCLOSURE_SCALE means the same thing at every image resolution.
"""
from __future__ import annotations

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
             round(float(getattr(P, "INTERIOR_EDGE_ABS_MIN", 0.5 / 255.0)), 9),
             bool(getattr(P, "INTERIOR_CHROMA_BARRIER", True)),
             #: [Build Z7f audit fix] the texture barrier changes the
             #: field exactly like the chroma barrier does; a cache
             #: keyed without it could serve a barrier-built field
             #: under barrier-off parameters (and vice versa).
             bool(getattr(P, "INTERIOR_TEXTURE_BARRIER", False)),
             #: [F2] the local-floor blend, the speckle-safe pooling
             #: percentile and the chroma texture ridge all change
             #: the composed barrier; a field cached without them
             #: must never be served under them.
             round(float(getattr(P, "INTERIOR_FLOOR_LOCAL", 1.0)), 3),
             round(float(getattr(P, "INTERIOR_DS_PCTILE", 75.0)), 3),
             bool(getattr(P, "INTERIOR_TEXRIDGE_CHROMA", True)),
             "v4-f2-localfloor-ds75-texchroma")
    return "|".join(str(v) for v in _params() + extra)


def _local_floor_map(mag: np.ndarray, k: float, abs_min: float,
                     block: int = 32) -> np.ndarray:
    """[F2.1] Per-block ``median + k*1.4826*MAD`` floor, bilinearly
    upsampled and smoothed -- the local noise floor of each region.
    Clutter is spatially concentrated (fur, rug): a frame-global
    floor set by the cluttered region zeroes a genuine contour in
    a quiet region.  The caller blends
    ``(1-beta)*global + beta*min(global, local)`` (beta =
    INTERIOR_FLOOR_LOCAL, default 1.0 = pure min), so the local map
    can only LOWER the numerator floor where a region is locally
    quiet; the normalisation scale stays pooled above the GLOBAL
    floor (Part I audit fix) so scale-minus-floor cannot collapse.
    On a uniform frame local ~= global up to per-block MAD variation
    and the blend is a near no-op.  Partial edge blocks pool over
    valid pixels only ([Stage2/N3])."""
    from scipy.ndimage import gaussian_filter
    h, w = mag.shape
    bh = int(np.ceil(h / block)); bw = int(np.ceil(w / block))
    padded = np.pad(mag, ((0, bh * block - h), (0, bw * block - w)),
                    mode="edge")
    blocks = padded.reshape(bh, block, bw, block).transpose(
        0, 2, 1, 3).reshape(bh, bw, -1)
    med = np.median(blocks, axis=2)
    mad = np.median(np.abs(blocks - med[..., None]), axis=2)
    # [Stage2/N3] valid-only stats for partial edge blocks: edge
    # replication let the duplicated border row/column dominate
    # the block median/MAD (measured: floor 88 from padding vs ~0
    # valid-only when only the last row carried signal).  Only the
    # last block row/column can be partial; recompute those blocks
    # on their valid slices.  Fully-valid blocks unchanged.
    _partial = []
    if bh * block > h:
        _partial += [(bh - 1, bx) for bx in range(bw)]
    if bw * block > w:
        # [Stage A/M1] when bh*block == h (no row padding) the
        # corner block (bh-1, bw-1) is still column-partial and
        # must be recomputed valid-only; range(bh - 1) skipped it
        # whenever the row side was exact.
        _partial += [(by, bw - 1)
                     for by in range(bh - 1 if bh * block > h else bh)]
    for _by, _bx in _partial:
        _v = mag[_by * block:min((_by + 1) * block, h),
                 _bx * block:min((_bx + 1) * block, w)]
        med[_by, _bx] = np.median(_v)
        mad[_by, _bx] = np.median(np.abs(_v - med[_by, _bx]))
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
    #: frame-global p90-above-floor; only the floor adapts.
    beta = float(getattr(P, "INTERIOR_FLOOR_LOCAL", 1.0))
    floor_arr = None
    if beta > 0.0 and mag.ndim == 2 and min(mag.shape) >= 64:
        floor_arr = (1.0 - beta) * floor + beta * np.minimum(
            floor, _local_floor_map(mag, k, abs_min))
    # [Audit fix] the scale pool is thresholded by the GLOBAL
    # floor (as legacy) even when the numerator floor is local:
    # thresholding by floor_arr lets quiet-region pixels dominate
    # `above`, the p90 scale can fall BELOW the global floor, and
    # `scale - floor` collapses to 1e-12 -- saturating every
    # above-local-floor pixel to 1.0.  With the global pool,
    # scale > floor strictly and the range is mutually consistent.
    above = mag[mag > floor]
    if above.size == 0:
        return np.zeros_like(mag)
    scale = float(np.percentile(above, top))
    if floor_arr is not None:
        return np.clip((mag - floor_arr) / max(scale - floor, 1e-12),
                       0.0, 1.0)
    return np.clip((mag - floor) / max(scale - floor, 1e-12), 0.0, 1.0)


def _chroma_magnitude(chroma: np.ndarray) -> np.ndarray:
    """[M38 / F8] The CHROMATIC boundary energy: |grad(rg)| and |grad(by)| combined.

    An isoluminant boundary -- red on green at equal luminance -- has `grad(lum) = 0` everywhere,
    so a barrier built from luminance alone does not exist there and the enclosure field leaks
    straight through it.  The opponent planes carry the boundary that luminance cannot see.
    """
    from scipy.ndimage import gaussian_filter
    c = np.asarray(chroma, dtype=np.float64)
    if c.ndim == 2:
        c = c[..., None]
    total = None
    for i in range(c.shape[-1]):
        sm = gaussian_filter(c[..., i], sigma=1.0, mode="nearest")
        gy, gx = np.gradient(sm)
        m = np.hypot(gx, gy)
        total = m if total is None else np.maximum(total, m)
    if total is None:
        return np.zeros(c.shape[:2])
    return _normalise_magnitude(total)


def _edge_magnitude(lum: np.ndarray) -> np.ndarray:
    """Gradient magnitude in [0, 1] with a MEASURED noise floor.

    floor = median + k * 1.4826 * MAD of the gradient magnitude -- the frame's own
    noise level at k-sigma significance (k=2: the largest k whose
    boundary floor still admits a contour of ~3x the texture amplitude; k=3
    put the floor ON such a boundary and the enclosure leaked) (INTERIOR_EDGE_NOISE_K, default 2).
    scale = INTERIOR_EDGE_SCALE_PCT (default 90) percentile of the magnitudes ABOVE
    the floor, i.e. what real edges look like in THIS frame.

    The previous pair (floor = p95, scale = p95) had a span of exactly zero, so the
    map collapsed to a binary 'top 5% of pixels by rank' whatever the image held:
    0.5% luminance noise put barriers on 5% of the background. Here nothing is
    forced to occupy a fixed fraction of the frame, and the output is continuous.
    """
    from scipy.ndimage import gaussian_filter

    sm = gaussian_filter(lum.astype(np.float64), sigma=1.0, mode="nearest")
    gy, gx = np.gradient(sm)
    return _normalise_magnitude(np.hypot(gx, gy))


def _frame_mask(h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = True
    return m


def _chamfer(cost: np.ndarray) -> np.ndarray:
    """Geodesic distance from the frame through per-pixel traversal `cost`
    (8-neighbour chamfer / min-plus relaxation, diagonal step sqrt(2)).

    A DIAGONAL step may not slip between two diagonally-adjacent barrier pixels:
    it pays max(cost[target], min(cost[a], cost[b])) where a, b are the two
    4-neighbours shared by source and target. Without this rule a 1-px, 8-connected
    diagonal barrier is crossable for free (measured: extra path cost 0.41 vs 8.0
    for the same barrier axis-aligned). In an edge-free image every cost is 1 and
    the result is bit-identical to the plain chamfer, so geo_barrier - geo_free
    remains a like-for-like comparison.
    """
    h, w = cost.shape
    d = np.full((h, w), _INF, dtype=np.float64)
    frame = _frame_mask(h, w)
    d[frame] = 0.0
    sqrt2 = math.sqrt(2.0)
    pc = np.pad(cost, 1, constant_values=_INF)
    dcost = {}
    for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        ca = pc[1 + dy:1 + dy + h, 1:1 + w]
        cb = pc[1:1 + h, 1 + dx:1 + dx + w]
        dcost[(dy, dx)] = np.maximum(cost, np.minimum(ca, cb))

    def shifted(dy: int, dx: int) -> np.ndarray:
        out = np.full_like(d, _INF)
        ys = slice(max(0, -dy), h - max(0, dy))
        xs = slice(max(0, -dx), w - max(0, dx))
        yd = slice(max(0, dy), h - max(0, -dy))
        xd = slice(max(0, dx), w - max(0, -dx))
        out[ys, xs] = d[yd, xd]            # out[y, x] = d[y + dy, x + dx]
        return out

    cap = h + w + 2
    for _ in range(cap):
        axial = np.minimum(np.minimum(shifted(-1, 0), shifted(1, 0)),
                           np.minimum(shifted(0, -1), shifted(0, 1)))
        best = axial + cost
        for (dy, dx), dc in dcost.items():
            best = np.minimum(best, shifted(dy, dx) + sqrt2 * dc)
        nd = np.minimum(d, best)
        nd[frame] = 0.0
        if np.array_equal(nd, d):
            break
        d = nd
    return d


def _downsample(arr: np.ndarray, work: int):
    """Block MAX over valid pixels to a grid whose longest side is <= work.

    Returns (coarse, y_centres, x_centres, f), centres in fine-pixel units.
    MAX, not mean: a barrier anywhere inside a block bars the block, so the
    crossing cost does not shrink as 1/f when the image is larger than the work
    grid (block-mean made the same scene read enclosure 1.00 / 0.78 / 0.39 at
    256 / 512 / 1024 px). Partial edge blocks pool over valid pixels only
    ([Stage2/N3]: NaN-excluded padding, never replicated border pixels).
    """
    h, w = arr.shape
    f = max(1, int(np.ceil(max(h, w) / max(1, work))))
    if f == 1:
        return (arr.astype(np.float64), np.arange(h, dtype=np.float64),
                np.arange(w, dtype=np.float64), 1)
    ys = np.arange(0, h, f)
    xs = np.arange(0, w, f)
    cy = np.diff(np.append(ys, h))
    cx = np.diff(np.append(xs, w))
    a = arr.astype(np.float64)
    #: [F2.2] speckle-safe pooling (INTERIOR_DS_PCTILE, default 75;
    #: >=100 restores the legacy block-MAX bit-for-bit).  Block-MAX
    #: promoted a lone speckle pixel to a full-strength coarse
    #: barrier (false pockets); percentile+second-max pooling needs
    #: either broad support (top quartile) or a corroborating
    #: second pixel, while a 1-px contour crossing the block --
    #: >= f supported pixels -- survives at full strength.
    pct = float(getattr(P, "INTERIOR_DS_PCTILE", 75.0))
    if pct >= 100.0:
        mx = np.maximum.reduceat(np.maximum.reduceat(a, ys, axis=0), xs, axis=1)
    else:
        hb, wb = len(ys), len(xs)
        # [Stage2/N3] valid-only partial blocks.  Edge-replication
        # padding duplicated border pixels into partial edge
        # blocks: a lone edge speckle corroborated ITSELF in the
        # second-max term (measured at f=4: edge-block speckle
        # pooled 1.0 vs interior speckle 0.0) and skewed the
        # percentile.  NaN padding excludes padded cells from the
        # percentile; -inf padding keeps them out of second-max.
        # Fully-valid blocks are bit-identical to the unpadded
        # computation.
        padded = np.pad(a, ((0, hb * f - h), (0, wb * f - w)),
                        mode="constant", constant_values=np.nan)
        blocks = padded.reshape(hb, f, wb, f).transpose(
            0, 2, 1, 3).reshape(hb, wb, f * f)
        # [Speedup Step 3] vectorized nanpercentile (linear method,
        # identical formula): np.nanpercentile ureduces per block
        # (72960 Python-level calls / 10 frames measured).  Sorting
        # puts NaNs last, so each block's valid prefix is sorted;
        # rank = pct/100*(m-1) over the m valid values interpolates
        # exactly as numpy does.  Empty blocks keep NaN.
        _counts = np.sum(~np.isnan(blocks), axis=2)
        _sorted = np.sort(blocks, axis=2)
        _rank = (pct / 100.0) * np.maximum(_counts - 1, 0)
        _lo = np.floor(_rank).astype(np.int64)
        _hi = np.minimum(_lo + 1, np.maximum(_counts - 1, 0))
        _frac = _rank - _lo
        _alo = np.take_along_axis(_sorted, _lo[:, :, None], axis=2)[:, :, 0]
        _ahi = np.take_along_axis(_sorted, _hi[:, :, None], axis=2)[:, :, 0]
        mx = _alo + (_ahi - _alo) * _frac
        mx = np.where(_counts > 0, mx, np.nan)
        if f * f >= 2:
            binf = np.where(np.isnan(blocks), -np.inf, blocks)
            second = np.partition(binf, binf.shape[2] - 2,
                                   axis=2)[:, :, -2]
            mx = np.maximum(mx, second)
    return mx, ys + (cy - 1) / 2.0, xs + (cx - 1) / 2.0, f


def _upsample(coarse: np.ndarray, ycen: np.ndarray, xcen: np.ndarray,
              h: int, w: int) -> np.ndarray:
    """Bilinear sample of a coarse grid whose node (i, j) sits at
    (ycen[i], xcen[j]) fine pixels (scipy.zoom aligned corners instead, which
    shifted the field by up to ~f/2 px and more at partial blocks)."""
    def axis(c: np.ndarray, n: int):
        p = np.arange(n, dtype=np.float64)
        if len(c) < 2:
            z = np.zeros(n, dtype=np.int64)
            return z, z, np.zeros(n)
        i1 = np.clip(np.searchsorted(c, p, side="right"), 1, len(c) - 1)
        i0 = i1 - 1
        den = np.where(c[i1] - c[i0] == 0, 1.0, c[i1] - c[i0])
        return i0, i1, np.clip((p - c[i0]) / den, 0.0, 1.0)
    y0, y1, ty = axis(ycen, h)
    x0, x1, tx = axis(xcen, w)
    r = coarse[y0, :] * (1 - ty)[:, None] + coarse[y1, :] * ty[:, None]
    return r[:, x0] * (1 - tx)[None, :] + r[:, x1] * tx[None, :]


def interior_field(lum: np.ndarray,
                   edge: Optional[np.ndarray] = None,
                   chroma: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Bounded-diffusion interior/exterior field.

    Returns {"interior": [0,1] HxW, "signed": [-1,1] HxW, "edge": [0,1] HxW}.

    [M38 / F8] `chroma` (HxWx2 of the opponent planes `rg`, `by`, or None) raises the barrier on
    boundaries with NO luminance gradient: an isoluminant red-on-green edge is a wall the eye
    sees and a luminance-only field does not.  The barrier is the pixel-wise MAXIMUM of the
    normalised luminance and chromatic magnitudes, so a boundary either channel can see is a
    boundary, and the field's own edge scale still sets what counts as an edge in THIS frame.
    """
    arr = np.asarray(lum, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape
    if h < 3 or w < 3:
        z = np.zeros((h, w), dtype=np.float32)
        return {"interior": z, "signed": z, "edge": z}

    penalty, enclose_scale, work, _cache, _floor_pct = _params()
    e_full = _edge_magnitude(arr) if edge is None else np.clip(
        np.asarray(edge, dtype=np.float64), 0.0, 1.0)
    if chroma is not None:
        c = np.asarray(chroma)
        if c.ndim == 3 and c.shape[:2] == e_full.shape:
            e_full = np.maximum(e_full, _chroma_magnitude(c))
    if bool(getattr(P, "INTERIOR_TEXTURE_BARRIER", False)):
        e_full = np.maximum(e_full, _texture_orientation_barrier(arr))

    e, ycen, xcen, _f = _downsample(e_full, work)
    cost = 1.0 + penalty * e
    geo_barrier = _chamfer(cost)
    geo_free = _chamfer(np.ones_like(cost))
    enc = np.clip((geo_barrier - geo_free) / max(enclose_scale, 1e-6), 0.0, 1.0)

    if enc.shape != (h, w):
        enc = np.clip(_upsample(enc, ycen, xcen, h, w), 0.0, 1.0)

    interior = enc.astype(np.float32)
    signed = (2.0 * interior - 1.0).astype(np.float32)
    return {"interior": interior, "signed": signed,
            "edge": e_full.astype(np.float32)}


def _texture_orientation_barrier(arr: np.ndarray) -> np.ndarray:
    """[M53 / C3, D9] Orientation-divergence barrier from the smoothed structure tensor.

    On two adjacent gratings of equal mean luminance and colour but different orientation,
    the doubled-angle orientation field (cos 2theta, sin 2theta) jumps across the seam,
    creating a barrier where luminance and chroma gradients are both ~0.
    """
    from scipy.ndimage import gaussian_filter
    gx = np.zeros_like(arr, dtype=np.float64)
    gy = np.zeros_like(arr, dtype=np.float64)
    gx[:, 1:-1] = 0.5 * (arr[:, 2:] - arr[:, :-2])
    gy[1:-1, :] = 0.5 * (arr[2:, :] - arr[:-2, :])
    jxx = gaussian_filter(gx * gx, sigma=2.5, mode="nearest")
    jyy = gaussian_filter(gy * gy, sigma=2.5, mode="nearest")
    jxy = gaussian_filter(gx * gy, sigma=2.5, mode="nearest")
    trace = jxx + jyy
    denom = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) + 1e-6
    coh = np.clip((np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / (trace + 1e-6), 0.0, 1.0)
    c2 = ((jxx - jyy) / denom) * coh
    s2 = ((2.0 * jxy) / denom) * coh
    dcx = np.zeros_like(c2)
    dcy = np.zeros_like(c2)
    dsx = np.zeros_like(s2)
    dsy = np.zeros_like(s2)
    dcx[:, 1:-1] = 0.5 * (c2[:, 2:] - c2[:, :-2])
    dcy[1:-1, :] = 0.5 * (c2[2:, :] - c2[:-2, :])
    dsx[:, 1:-1] = 0.5 * (s2[:, 2:] - s2[:, :-2])
    dsy[1:-1, :] = 0.5 * (s2[2:, :] - s2[:-2, :])
    mag = np.sqrt(dcx * dcx + dcy * dcy + dsx * dsx + dsy * dsy)
    peak = float(np.percentile(mag, 99.0)) if mag.size else 0.0
    #: [Build F3 / #16] absolute floor before the relative normalisation:
    #: on a flat frame `mag` is pure float noise (~1e-7) and dividing by
    #: its own p99 would amplify that noise to a full-strength barrier.
    #: `INTERIOR_EDGE_ABS_MIN` is the same absolute gradient floor
    #: `_normalise_magnitude` already applies to ordinary edges.  Below
    #: the floor there is no texture seam to report -> zeros.
    abs_min = float(getattr(P, "INTERIOR_EDGE_ABS_MIN", 0.5 / 255.0))
    if peak <= abs_min:
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip(mag / max(peak, abs_min), 0.0, 1.0)


def _bilinear(field: np.ndarray, y: float, x: float) -> float:
    h, w = field.shape
    if not (0.0 <= y <= h - 1 and 0.0 <= x <= w - 1):
        return 0.0
    y0, x0 = int(np.floor(y)), int(np.floor(x))
    y1, x1 = min(y0 + 1, h - 1), min(x0 + 1, w - 1)
    fy, fx = y - y0, x - x0
    return float(
        field[y0, x0] * (1 - fy) * (1 - fx)
        + field[y1, x0] * fy * (1 - fx)
        + field[y0, x1] * (1 - fy) * fx
        + field[y1, x1] * fy * fx)


def ownership_from_enclosure(field: Dict[str, np.ndarray],
                             point: Tuple[float, float],
                             normal: Tuple[float, float],
                             probe: Optional[float] = None) -> float:
    """Enclosure cue at a boundary point: positive when the +normal side is the
    enclosed (interior) side, negative when the -normal side is, 0 when the
    field is flat there (no enclosure evidence). `point` is (x, y); `normal` is
    a (nx, ny) whose sign is the candidate figure direction."""
    interior = field.get("interior")
    if interior is None:
        return 0.0
    p = float(P.INTERIOR_PROBE_PX) if probe is None else float(probe)
    x, y = float(point[0]), float(point[1])
    nx, ny = float(normal[0]), float(normal[1])
    nrm = (nx * nx + ny * ny) ** 0.5
    if nrm <= 1e-9:
        return 0.0
    nx, ny = nx / nrm, ny / nrm
    plus = _bilinear(interior, y + ny * p, x + nx * p)
    minus = _bilinear(interior, y - ny * p, x - nx * p)
    diff = (plus - minus) * 2.0
    # [A2] propagate non-finite evidence as NaN instead of clamping it
    # to a fabricated +1.0 vote; the sole caller (_enclosure_cue)
    # abstains per-probe on non-finite values.
    if not math.isfinite(diff):
        return float("nan")
    return float(max(-1.0, min(1.0, diff)))


def interior_weighted_sample(
    plane: np.ndarray,
    interior: np.ndarray,
    x: float,
    y: float,
    radius: float,
    sigma: Optional[float] = None,
) -> Optional[float]:
    """Soft interior-weighted mean of `plane` around (x, y).

    The weight of each pixel is the product of the CONTINUOUS interior field
    (an enclosure strength in [0, 1], never thresholded) and a Gaussian falloff
    of radius `sigma` (default `radius`). No hard mask is ever formed: a pixel
    on the exterior simply contributes proportionally less, so a surface sample
    is pulled toward the enclosed material without a boundary cut. Returns None
    when the window falls entirely outside the plane or the weights vanish, so
    the caller can keep its own default rather than read a fabricated 0.
    """
    if plane is None or interior is None:
        return None
    p = np.asarray(plane, dtype=np.float64)
    enc = np.asarray(interior, dtype=np.float64)
    if p.ndim != 2 or enc.ndim != 2 or p.shape != enc.shape:
        return None
    h, w = p.shape
    r = max(1, int(math.ceil(float(radius))))
    s = float(sigma) if sigma and sigma > 0.0 else max(float(radius), 1e-6)
    x0, x1 = int(math.floor(x - r)), int(math.ceil(x + r))
    y0, y1 = int(math.floor(y - r)), int(math.ceil(y + r))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w - 1, x1), min(h - 1, y1)
    if x1 < x0 or y1 < y0:
        return None
    num = 0.0
    den = 0.0
    for yy in range(y0, y1 + 1):
        dy = (yy - y) / s
        for xx in range(x0, x1 + 1):
            dx = (xx - x) / s
            gw = math.exp(-0.5 * (dx * dx + dy * dy))
            iw = float(enc[yy, xx])
            if not math.isfinite(iw):
                continue
            wgt = gw * iw
            if wgt <= 0.0:
                continue
            v = float(p[yy, xx])
            if not math.isfinite(v):
                continue
            num += wgt * v
            den += wgt
    if den <= 1e-12:
        return None
    return float(num / den)


_CACHE: Dict[Any, Dict[str, np.ndarray]] = {}


def _cache_key(lum: np.ndarray) -> Tuple:
    h = hashlib.blake2b(
        np.ascontiguousarray(np.asarray(lum, dtype=np.float32)).tobytes(),
        digest_size=16).digest()
    return (np.asarray(lum).shape, h, interior_fingerprint())


def _chroma_planes(observation: Any) -> Optional[np.ndarray]:
    """[M38 / F8] the observation's opponent planes, when it still holds the image it came from.

    `_raw_image` is what `get_luminance` falls back to; the same source gives the colour, and the
    barrier needs it: an isoluminant boundary is invisible to luminance alone (measured: a
    red-on-green disc at equal BT.709 luminance produces `edge.max() = 0.000` from luminance and
    `1.000` once chroma is consulted).
    """
    if observation is None or not bool(getattr(P, "INTERIOR_CHROMA_BARRIER", True)):
        return None
    raw = getattr(observation, "_raw_image", None)
    if raw is None:
        return None
    a = np.asarray(raw)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    try:
        from fixed_features.filters import opponent_channels
        opp = opponent_channels(a)
    except Exception:
        return None
    if opp.ndim != 3 or opp.shape[-1] < 3:
        return None
    return np.stack([opp[..., 1], opp[..., 2]], axis=-1)


def interior_field_for(observation: Any = None,
                       luminance: Any = None,
                       chroma: Any = None) -> Optional[Dict[str, np.ndarray]]:
    """Share one interior field per observation, memoised by content hash +
    fingerprint (module-level, bounded). Returns None when no luminance is
    reachable."""
    cached = None
    if observation is not None:
        c = getattr(observation, "_interior_field_cache", None)
        if isinstance(c, dict) and "interior" in c:
            cached = c
    lum = luminance
    if lum is None and observation is not None:
        getter = getattr(observation, "get_luminance", None)
        if callable(getter):
            lum = getter()
    if lum is None:
        # [U30 D7] The observation's cached field is only handed back when
        # the fingerprint it was computed under is still the current one.
        # Without this check the observation cache silently outlived
        # changes to any INTERIOR_* constant that moved enclosure — the
        # cached field was handed back with no parameters verification at
        # all.  Unverifiable -> abstain (the caller keeps its own
        # default), never a stale field.
        fp = getattr(observation, "_interior_field_fingerprint", None)
        if (cached is not None
                and fp is not None
                and fp == interior_fingerprint()):
            return cached
        return None
    arr = np.asarray(lum)
    if arr.ndim == 3:
        from fixed_features.filters import luminance_adapt, opponent_channels
        opp = opponent_channels(arr.astype(np.float32))
        if chroma is None:
            # [M53 / D1] Preserve opponent chroma when an RGB image is passed directly.
            chroma = np.stack([opp[..., 1], opp[..., 2]], axis=-1).astype(np.float32)
        arr = luminance_adapt(opp[..., 0])
    if arr.ndim != 2:
        return cached
    arr = arr.astype(np.float32, copy=False)
    if chroma is None:
        chroma = _chroma_planes(observation)
    else:
        chroma = np.asarray(chroma, dtype=np.float32)
    key = _cache_key(arr)
    if chroma is not None:
        #: [M38 / F8] the field now depends on the colour as well as on the luminance, so the
        #: content hash must too -- otherwise two frames with the same grey and different
        #: colours share one cached field.
        key = key + (":c" + str(zlib.crc32(np.ascontiguousarray(chroma).tobytes()) & 0xFFFFFFFF),)
    if cached is not None and getattr(
            observation, "_interior_field_cache_key", None) == key:
        return cached
    hit = _CACHE.get(key)
    if hit is None:
        hit = interior_field(arr, chroma=chroma)
        size = int(P.INTERIOR_FIELD_CACHE_SIZE)
        if size > 0:
            if len(_CACHE) >= size:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = hit
    if observation is not None:
        try:
            observation._interior_field_cache = hit
            observation._interior_field_cache_key = key
            observation._interior_field_fingerprint = interior_fingerprint()
        except (AttributeError, TypeError):
            pass
    return hit

```

### `consensus/consensus.py:176-226` — class `BoundaryLayers`

```python
class BoundaryLayers:
    """Dense typed boundary output.  ``motion`` is None when motion
    was unobservable (flow not supplied); ``colour`` likewise for
    greyscale input.  All other arrays are always measured."""
    cause: np.ndarray             # int8 HxW cause codes (CAUSE_*)
    strength: np.ndarray          # float32 HxW summed capped cue ratios
    luminance: np.ndarray         # activity_lum ratio map (max over scales)
    colour: Optional[np.ndarray]  # activity_col ratio map, or None
    texture: np.ndarray           # two-sided local-std difference:
                                  #   max(|E(x+d)-E(x-d)|,
                                  #       |E(y+d)-E(y-d)|) / (2d),
                                  #   E = gaussian local std of L*
                                  #   (sigma=texture_sigma), d=texture_offset
    motion: Optional[np.ndarray]  # flow gradient norm, or None
    available: Dict[str, bool]    # per-cue observability
    # [Build Z7c] two-part physical shadow likelihood in [0,1] (edge-
    # gated): high where a luminance edge is consistent with a cast
    # shadow (chromaticity preserved AND uniform multiplicative
    # attenuation on the darker side).  A tag, never a deletion: raw
    # cue maps and causes are unchanged; downstream F/ownership may
    # down-weight shadow-consistent edges.
    shadow: Optional[np.ndarray] = None
    # [Build Z7d] pre-ridge-assignment activity maps (before the
    # thin ridge assignment that produces `luminance`/`colour`;
    # [G6] the retired 5x5 maximum_filter pooling and its import
    # were removed -- assignment is _thin_ridge_assign since 6b):
    # crisp centre-surround flank peaks, exposed so downstream
    # consumers (F's enclosure barrier) can use a non-dilated edge
    # map through interior_field's own normalisation instead of the
    # blocky pooled map.  B typing still reads ONLY the pooled maps
    # (unchanged bit-for-bit); these fields are read-only exports.
    luminance_pre: Optional[np.ndarray] = None
    colour_pre: Optional[np.ndarray] = None
    # [Cleanup-2] per-pixel 3-state motion observability: True where
    # the motion cue is MEASURED trustworthy, False where the FB
    # check abstains (pair doesn't close / unverifiable border).
    # None when no flow was supplied.  ``motion`` itself stays
    # zeroed at abstains (backwards-compatible cause typing), so
    # without this mask can't-tell is indistinguishable from a
    # measured zero gradient.
    motion_valid: Optional[np.ndarray] = None
    # [Phase 3] unsuppressed typing exports: cause/strength recomputed
    # from the RAW pooled luminance map (periodic suppression off).
    # Figure's exterior wall cap reads these when present, so
    # periodic suppression (typing/display only) cannot demote
    # walls.  None when periodic_strength == 0 (cause/strength are
    # already the raw typing then).  periodic_mask marks pixels
    # where suppression was applied (ridge groups >= min_groups).
    cause_raw: Optional[np.ndarray] = None
    strength_raw: Optional[np.ndarray] = None
    periodic_mask: Optional[np.ndarray] = None
```

### `contours_ownership/chain_flanks.py:130-169` — def `planes_from_rgb`

```python
def planes_from_rgb(rgb: Any, *, linear_chroma: bool = False) -> Optional[Dict[str, Any]]:
    #: [Build L / #13 audit] the ``linear_chroma=False`` default is
    #: DELIBERATE: the lens consumers (lenses/v2.py, lenses/v4.py) and
    #: tests/test_m57_surface_hue.py call this with the default and
    #: were built on gamma-coded opponent channels, while
    #: local_difference._planes passes ``linear_chroma=True``
    #: explicitly.  Flipping the default here would silently change
    #: every lens flank plane; consumers that want linear chroma must
    #: say so (as local_difference does).
    """The front-end planes, from ONE luminance path, for every flank consumer.

    Before this existed, chain geometry came from
    `luminance_adapt(opponent_channels(rgb)[..., 0])` while the flank
    samplers read `compute_opponent_retinex(rgb)['lum_comp']`. Measured
    directly, those two planes differ by up to 0.95 in absolute value
    (retinex mean -0.06 / min -0.53 / max 0.87; adapted mean 0.48 / range
    0.40-0.60). A flank therefore had its contrast measured on a plane the
    chain it belongs to was never derived from.

    Both now use the SAME adapted luminance, so a flank's two samples and
    the contour linking them live on one plane. The opponent channels stay
    raw and signed: `luminance_adapt` is a Weber-regime divisive transform
    defined for luminance, and applying it to a signed red-green axis would
    map it into [0,1) and destroy the sign that ownership is computed from.
    """
    if rgb is None:
        return None
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    from fixed_features.filters import luminance_adapt, opponent_channels
    opp = opponent_channels(a.astype(np.float32), linear_chroma=linear_chroma)
    lum = luminance_adapt(opp[..., 0])
    if np.asarray(lum).ndim != 2 or np.asarray(lum).size == 0:
        return None
    return {"lum": np.asarray(lum, dtype=np.float64),
            "rg": np.asarray(opp[..., 1], dtype=np.float64),
            "by": np.asarray(opp[..., 2], dtype=np.float64)}
```

### `contracts/_text.py:824-824` — const `INTERIOR_CHROMA_BARRIER`

```python
INTERIOR_CHROMA_BARRIER: bool = os.environ.get("INTERIOR_CHROMA_BARRIER", "1") != "0"
```

### `contracts/_text.py:537-537` — const `INTERIOR_DS_PCTILE`

```python
INTERIOR_DS_PCTILE: float = 75.0
```

### `contracts/_text.py:822-822` — const `INTERIOR_EDGE_ABS_MIN`

```python
INTERIOR_EDGE_ABS_MIN: float = float(os.environ.get("INTERIOR_EDGE_ABS_MIN", "%.10f" % (0.5 / 255.0)))
```

### `contracts/_text.py:511-511` — const `INTERIOR_EDGE_FLOOR_PCT`

```python
INTERIOR_EDGE_FLOOR_PCT: float = 95.0
```

### `contracts/_text.py:513-513` — const `INTERIOR_EDGE_NOISE_K`

```python
INTERIOR_EDGE_NOISE_K: float = 2.0
```

### `contracts/_text.py:501-501` — const `INTERIOR_EDGE_PENALTY`

```python
INTERIOR_EDGE_PENALTY: float = 6.0
```

### `contracts/_text.py:515-515` — const `INTERIOR_EDGE_SCALE_PCT`

```python
INTERIOR_EDGE_SCALE_PCT: float = 90.0
```

### `contracts/_text.py:503-503` — const `INTERIOR_ENCLOSURE_SCALE`

```python
INTERIOR_ENCLOSURE_SCALE: float = 3.0
```

### `contracts/_text.py:509-509` — const `INTERIOR_FIELD_CACHE_SIZE`

```python
INTERIOR_FIELD_CACHE_SIZE: int = 8
```

### `contracts/_text.py:507-507` — const `INTERIOR_PROBE_PX`

```python
INTERIOR_PROBE_PX: float = 3.0
```

### `contracts/_text.py:428-428` — const `INTERIOR_TEXTURE_BARRIER`

```python
INTERIOR_TEXTURE_BARRIER = True
```

### `contracts/_text.py:505-505` — const `INTERIOR_WORK_SIZE`

```python
INTERIOR_WORK_SIZE: int = 64
```

### `fixed_features/filters.py:43-60` — def `luminance_adapt`

```python
def luminance_adapt(lum: np.ndarray) -> np.ndarray:
    """Divisive local luminance adaptation (Weber regime).

    R = L / (L + L0 + A * Lbar_local).

    Scaling the whole scene by k leaves R unchanged once k*Lbar >> L0, so a
    shadowed and a sunlit copy of the same material produce the SAME
    signature. Output in [0, 1).

    [B19 NOTE] R is in [0,1) but its MEAN is well below 1 (typically ~0.4-0.5),
    so every absolute threshold calibrated on raw luminance is now too high by
    roughly 2x. B18's noise floor must be measured on ADAPTED energy; see the
    B18 note. Re-measure the B1 block weights at the same time.
    """
    lum = np.clip(np.asarray(lum, np.float64), 0.0, None)
    s = max(2.0, P.LUM_ADAPT_FRAC * min(lum.shape[:2]))
    lbar = gaussian_filter(lum, sigma=s, mode="reflect")
    return (lum / (lum + P.LUM_ADAPT_L0 + P.LUM_ADAPT_A * lbar + _TINY)).astype(np.float32)
```

### `fixed_features/filters.py:82-106` — def `opponent_channels`

```python
def opponent_channels(rgb, *, linear_chroma: bool = True):
    """Retinal/LGN colour transform.

    Hurvich & Jameson 1957; De Valois 1960; Zeki 1980; Buchsbaum 1980.
    """
    arr = np.asarray(rgb)
    # Luminance is always linear BT.709 before any configured output transfer.
    # The old encoded-chroma readout stays available for frozen experiments.
    lum = linear_grey(arr)
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        rgb3 = arr[..., :3]
        if (rgb3.dtype == np.uint8 or np.issubdtype(rgb3.dtype, np.integer)
                or _max_gt_1p5(rgb3)):
            rgb3 = rgb3.astype(np.float32) / 255.0
        if linear_chroma:
            rgb3 = srgb_to_linear(np.clip(rgb3, 0.0, 1.0))
        r, g, b = rgb3[..., 0], rgb3[..., 1], rgb3[..., 2]
        rg, by = r - g, b - 0.5 * (r + g)
    else:
        # Grayscale (2D or <3 channels): there is no chroma to measure.
        rg = np.zeros_like(lum, dtype=np.float32)
        by = np.zeros_like(lum, dtype=np.float32)
    return np.stack(
        [lum, rg, by], axis=-1
    ).astype(np.float32)
```

### caller `orchestrator/runner.py:1650-1678` (references `_enclosure_map`)

```python
            _r2 = 0.5 * float(_extent)
            _yy, _xx = np.ogrid[:_img.shape[0], :_img.shape[1]]
            _m = ((_xx - float(_c[0])) ** 2
                  + (_yy - float(_c[1])) ** 2) <= _r2 * _r2
            if 0.02 <= float(_m.mean()) <= 0.85:
                fgm = _m
        # gate stays False: the region alone restricts candidates;
        # the mask only restricts STRUCTURE annulus voting.
        return region, fgm, False

    def _l8_interior_map(self):
        """[L8] enclosure interior map for tracked builds.

        [Part 4] unconditional, re-wired to the shared per-frame
        enclosure cache (``_frame_enc_map`` -> figure._enclosure_map:
        noise-floored p90-normalised luminance + pre-dilation chroma
        barrier + texture ridge).  The previous raw
        interior_field_for(luminance-only) field saturated at
        frac@1 = 0.80-0.82 on cluttered frames (interior/exterior
        contrast +0.11..0.15, IoU ~0.23 vs GT fg on dense_harness
        clutter); the enclosure map measures frac@1 = 0.000,
        contrast +0.32..0.46, IoU 0.39..0.55 on the same frames
        (clean frame IoU 0.90 vs 0.46).  Returns None when the
        current frame (``self._image``) is unavailable or the
        computation fails -- the placemap then abstains to
        figure_weight 1.0 on non-uniform borders, exactly like
        legacy."""
        try:
            _img = getattr(self, "_image", None)
```

### caller `orchestrator/runner.py:2761-2789` (references `_enclosure_map`)

```python
            _claimed_n.add(_bn)
        return obs_uv

    # ------------------------------------------------------------- one frame
    def _frame_enc_map(self, arr):
        """[Build Z8d L7] this frame's enclosure map, computed
        once and cached identity-keyed on the frame array (the
        freeze witness and _update_figure_gain share it within
        the frame; a new frame array always misses).  Raw layers
        are never mutated (boundary layers are a fresh read)."""
        _cached = getattr(self, "_enc_cache", None)
        if _cached is not None and _cached[0] is arr:
            return _cached[1]
        from consensus.consensus import compute_boundary_layers
        from enclosure.enclosure import _enclosure_map
        _layers = compute_boundary_layers(arr)
        _enc, _ = _enclosure_map(arr, arr.ndim == 3, _layers,
                                 texture_ridge=True)
        self._enc_cache = (arr, _enc)
        return _enc

    def _freeze_enc_contrast(self, snap):
        """Delegate: see p6ext.freeze_witnesses.freeze_enc_contrast."""
        return freeze_enc_contrast(self._image, self._frame_enc_map, snap)

    def _freeze_fg_motion_frac(self, snap, prev_pos=None, cur_pos=None):
        """Delegate: see p6ext.freeze_witnesses.freeze_fg_motion_frac."""
        return freeze_fg_motion_frac(
            snap, prev_pos, cur_pos, getattr(self, "_last_ego_T", None))
```

### caller `orchestrator/runner.py:2833-2861` (references `_enclosure_map`)

```python
        # sidecar companions are DELETED (dead/metadata-only or a
        # risky secondary solver -- see figure.py notes).
        # [p6ext audit] drop last frame's static_matched witness up
        # front (before every early return): it is re-added below
        # only when this frame's witnessed points are non-empty --
        # otherwise a stale entry kept reporting a static
        # association that no longer exists.
        _p2d = getattr(self, "_parts2d", None)
        if _p2d is not None:
            _p2d.pop("static_matched:%s" % str(
                getattr(self, "_cur_part_id", "part")), None)
        import cv2
        from channels_placemap.placemap_v2_precompute import _rgb_to_lab
        from consensus.consensus import compute_boundary_layers
        from figure.figure import FigureConfig, SeedFilterConfig, TemporalFigurePersistence, _enclosure_map, belief_present, build_figure, clip_seed_stamp, filter_seed_points, lab_gate_trim, rasterize_depth_order, resolve_store_mask, seeds_from_points, trim_prototype
        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            return None
        h, w = arr.shape[:2]
        prev = getattr(self, "_z7e_prev_image", None)
        flow = flow_bwd = None

        def _to_u8(a):
            # [Build Z7f audit fix] cv2 colour conversion and
            # Farneback require uint8; float frames ([0,1] or
            # [0,255]) cast safely instead of raising/scaling
            # silently.  uint8 input passes through bit-identical.
            a = np.asarray(a)
            if a.dtype == np.uint8:
```

### caller `scripts/eval_figure_iou.py:55-83` (references `_enclosure_map`)

```python
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from consensus.consensus import compute_boundary_layers
from figure.figure import SeedFilterConfig, TemporalFigurePersistence, build_figure, clip_seed_stamp, filter_seed_points, lab_gate_trim, resolve_store_mask, seeds_from_points, strong_typed_wall
from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from enclosure.enclosure import _enclosure_map


# ----------------------------------------------------------------------
# IoU core (pure functions -- unit tested exactly)
# ----------------------------------------------------------------------
def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-union of two binary masks.  Two empty
    masks score 1.0 (perfect agreement on absence); empty vs
    non-empty scores 0.0."""
    p = np.asarray(pred, bool)
    g = np.asarray(gt, bool)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    union = int((p | g).sum())
```

### caller `scripts/eval_figure_iou.py:123-151` (references `_enclosure_map`)

```python
    layers = compute_boundary_layers(image, flow=flow)
    shape = image.shape[:2]
    # [F4/S3] an empty belief mask is belief-ABSENT (runner
    # parity): never pass an empty gating belief.
    if belief_mask is not None and not np.asarray(belief_mask).any():
        belief_mask = None
    kept = np.zeros((0, 2), float)
    finfo = {"reason": "empty_candidates"}
    if cand_pts is not None and len(cand_pts):
        # [Build Z9.5 F16] production parity: the runner's frame
        # enclosure is computed WITH the texture ridge
        # (runner._frame_enc_map); the eval previously used the
        # unridged map, so seed-filter enclosure gating replayed
        # a different F than production.
        enc_map, _ = _enclosure_map(image, image.ndim == 3, layers,
                                    texture_ridge=True)
        penc = _sample(enc_map, cand_pts, shape)
        plab = None
        if image.ndim == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab_img = np.stack(_rgb_to_lab(image), axis=-1)
            plab = _sample(lab_img, cand_pts, shape)
        # [Build Z7g] production parity: cold-origin candidates
        # carry is_cold into the filter (cold re-acquisition).
        _is_cold = None
        if origins is not None:
            _org_arr = np.asarray(origins, dtype=object)
            if len(_org_arr) == len(np.asarray(cand_pts)):
```

### caller `scripts/make_xray_z8b.py:20-48` (references `_diffuse_enclosure`)

```python
are aggregated per clip when the trace generation recorded
them (Z8a.1+ traces; earlier traces report 0 with
frames_with_par_report=0)."""
import sys, os, json, pickle, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO); sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2; cv2.setNumThreads(1)
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inspect_channels import load_frames
from consensus.consensus import compute_boundary_layers
from collections import Counter
from enclosure.enclosure import _diffuse_enclosure, _enclosure_map
from channels_placemap.placemap_v2_precompute import _view_precompute

_ap = argparse.ArgumentParser()
_ap.add_argument('--trace-prefix', default='/tmp/z8b_trace_')
_ap.add_argument('--out', default=os.path.join(_REPO, 'docs/verification/xray_z8b'))
_ap.add_argument('--z7h-stats', default=os.path.join(_REPO, 'docs/verification/xray_z7h/stats.json'))
_args = _ap.parse_args()
OUT = _args.out
os.makedirs(OUT, exist_ok=True)
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}
SHEETS = {'cat1': [15,26,28,38,40,52,53,54], 'cat5': [51,236,239],
          'cat3': [100], 'white': [5,60,115]}
CLIPS = {'cat1': (12,58), 'cat5': (232,244), 'cat3': (90,100), 'white': (0,120)}
```

### caller `scripts/make_xray_z8b.py:128-156` (references `_enclosure_map`)

```python
            _ce[_k] += int(_v)
    stats[f'cue_edges_{tag}'] = {'edge_totals': dict(_ce),
        'frames_with_any': sum(1 for _f in figs.values()
                               if any(((_f.get('seed_info') or {}).get('cue_edges', {}) or {}).values())),
        'frames': len(figs)}
    # sheets
    for t in SHEETS[tag]:
        f = figs.get(t)
        if f is None:
            print(f'  !! {tag} t{t} no figure'); continue
        img = frames[t]
        lay = compute_boundary_layers(img, flow=flow_of(frames[t-1], img) if t>0 else None)
        enc = f.get('enclosure')
        if enc is None:
            enc, _ = _enclosure_map(img, True, lay)
        enc = np.asarray(enc, float)
        mask = f['mask']; frac = float(mask.mean())
        pl = places.get(t)
        cap = float(np.mean(mask[pl[:,1].astype(int).clip(0,mask.shape[0]-1),
                                 pl[:,0].astype(int).clip(0,mask.shape[1]-1)])) if pl is not None and len(pl) else 0.0
        es = enc_stats(enc, mask if f['abstain_reason'] is None else None)
        si = f['seed_info'] or {}
        pooled = np.asarray(lay.colour, float) if getattr(lay,'colour',None) is not None else np.zeros(mask.shape)
        pre = np.asarray(lay.colour_pre, float) if getattr(lay,'colour_pre',None) is not None else np.zeros(mask.shape)
        # [Build Z7g] share at the ACTIVE threshold tau: fraction
        # of pooled-support pixels (colour >= tau) whose pre-pool
        # value also reaches tau.  (Z7f counted >0, which reads
        # ~1.00 everywhere because smoothed opponents are rarely
        # exactly zero.)
```

### caller `scripts/make_xray_z8b.py:428-456` (references `_diffuse_enclosure`)

```python
    axs[1].imshow(pc["valid"].astype(float), cmap="gray", vmin=0, vmax=1); axs[1].set_title(f"valid (luminance) centre={bool(pc['valid'][96,128])}", fontsize=9)
    axs[2].imshow(pc["valid_col"].astype(float), cmap="gray", vmin=0, vmax=1); axs[2].set_title(f"valid_col centre={bool(pc['valid_col'][96,128])}", fontsize=9)
    axs[3].imshow(pc["mag"], cmap="inferno"); axs[3].set_title(f"DiZenzo mag (lum grads on)\nrim BOUNDARY[16] max={rim_b16:.3f}", fontsize=9)
    for ax in axs: ax.axis("off")
    fig.suptitle(f"Z8b L3 decoupling: COLOUR[7]={centre_col7} (blind) | rim BOUNDARY[16]={rim_b16:.3f} | STRUCTURE norm={struct_rim:.3f}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    out = f"{OUT}/synthetic_l3_strip.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  L3 strip -> {out} col7={centre_col7} rimB16={rim_b16:.3f}")
    return {"centre_valid": bool(pc["valid"][96, 128]), "centre_valid_col": bool(pc["valid_col"][96, 128]),
            "centre_COLOUR7": centre_col7, "rim_BOUNDARY16_max": rim_b16, "rim_STRUCTURE_max": struct_rim}

def render_enclosure_strip():
    """[Build Z7h] synthetic screened-Poisson probe strip: edge map
    (top) and production _diffuse_enclosure output (bottom) for the
    calibration scenes.  Numbers in stats['synthetic_enclosure_probe']
    are computed through the production path."""
    HH, WW = 96, 128
    yy, xx = np.mgrid[0:HH, 0:WW]
    rC = np.sqrt((xx - 64) ** 2 + (yy - 48) ** 2)
    def ring(cx, cy, rad, val=1.0, gap=None):
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        e = np.zeros((HH, WW)); m = np.abs(rr - rad) <= 1.5
        if gap is not None:
            ang = np.degrees(np.arctan2(yy - cy, xx - cx))
            m &= ~((ang > gap[0]) & (ang < gap[1]))
        e[m] = val
        return e
    scenes = {}
```

### caller `contours_ownership/fragment_ownership.py:268-296` (references `interior_field_for`)

```python
        return None
    sfs = field.get("sfs")
    if sfs is None:
        return None
    arr = np.asarray(sfs, dtype=np.float64).ravel()
    if arr.size == 0:
        return None
    wl = float(np.median(1.0 / np.maximum(arr, 1e-6)))
    if not math.isfinite(wl) or wl <= 0.0:
        return None
    return wl


#: [A3] enclosure-field availability, recorded once: the producer used
#: to swallow a failed `interior_field_for` import silently (interior =
#: None looked identical to a genuinely flat field).  We now warn once
#: and carry the outcome so callers/tests can tell "no enclosure
#: evidence available" from "enclosure evidence says flat".
_ENCLOSURE_AVAILABLE: Optional[bool] = None
_ENCLOSURE_WARNED = False


def _note_enclosure_import(ok: bool) -> None:
    global _ENCLOSURE_AVAILABLE, _ENCLOSURE_WARNED
    _ENCLOSURE_AVAILABLE = bool(ok)
    if not ok and not _ENCLOSURE_WARNED:
        _ENCLOSURE_WARNED = True
        warnings.warn(
            "enclosure.interior_field import failed; ownership "
```

### caller `contours_ownership/fragment_ownership.py:308-336` (references `interior_field`)

```python

def _enclosure_cue(field: Optional[Dict[str, np.ndarray]],
                   point: Tuple[float, float],
                   normal: Tuple[float, float]) -> Optional[float]:
    """Multi-scale interior-field difference across the edge.

    The interior field is sampled at several probes (multiples of
    INTERIOR_PROBE_PX). The nearer probes carry more weight, because the local
    interior/exterior split at the edge is the more specific evidence; the
    wider probes supply the global enclosedness. Returns None when there is no
    field, so the cue is a non-vote rather than a fabricated 0.
    """
    if field is None:
        return None
    from enclosure.interior_field import ownership_from_enclosure
    probes = tuple(getattr(P, "BO_SURROUND_PROBES", (1.0, 2.0, 4.0)))
    if not probes:
        return None
    num = 0.0
    den = 0.0
    for k, scale in enumerate(probes):
        probe = float(P.INTERIOR_PROBE_PX) * float(scale)
        v = ownership_from_enclosure(field, point, normal, probe=probe)
        # [A2] non-finite probe values abstain (their weight leaves the
        # denominator too); all probes non-finite -> None non-vote
        # below, never a fabricated +1.0 from clamping NaN.
        if v is None or not math.isfinite(float(v)):
            continue
        w = 1.0 / (k + 1.0)
```

### caller `contours_ownership/fragment_ownership.py:714-742` (references `interior_field`)

```python
      the owner is on when ``signed > 0``.
    * ``turn`` -- signed discrete turn in TRAVEL order, normalised by pi/2
      into [-1, 1].  Owner-relative curvature is ``turn * sign(signed)``.
    * ``chain``, ``n_chain``, ``closed`` -- chain membership and closure.

    These keys are derived from the same travel walk as ``signed``; adding
    them changes no existing value.
    """
    if not chain_dets or not anchor_positions:
        return []

    lum = _luminance(observation)
    interior = None
    try:
        from enclosure.interior_field import interior_field_for
        interior = interior_field_for(observation, luminance=lum)
        _note_enclosure_import(True)
    except Exception:
        # [A3] warn-once + recorded flag instead of silent swallow.
        _note_enclosure_import(False)
        interior = None
    median_wl = _median_wavelength(observation)
    if median_wl is None or median_wl <= 0.0:
        base = float(extraction_scale) if extraction_scale > 0.0 else 1.0
        median_wl = base * 0.5
    offset = float(PERPENDICULAR_SCALE) * float(median_wl)
    tjs = _t_junctions(observation, t_junction_positions)
    junction_radius = float(P.BO_PARTNER_RADIUS_SCALE) * offset
    weights = _weights()
```

### caller `figure/figure.py:47-75` (references `_diffuse_enclosure`)

```python
  depth order of the seeded surface relative to the boundary).
  HARD RULE (Nadler / Angelaki / DeAngelis: parallax has meaning
  only relative to a self-motion reference): **near != figure.**
  Depth order never labels the figure — it enters only the
  border-ownership fusion below (an order flip across a boundary is
  seam evidence).  Production depth order comes from
  ``matching.m70.dorsal.motion_parallax_order`` (ego-gated; abstains
  unless the regime is translation-parallax); callers rasterize it.
  ``None`` for either map = unobservable = clean abstention.
* **Enclosure reconciliation:** the dense enclosure map (retained
  H×W — not collapsed to a per-place scalar as in the lens path) is
  exposed as ``FigureRegion.enclosure``.  [Build Z7d] its barrier is
  composed from noise-floor-normalised components (luminance edge +
  pre-dilation ``act_col``) and diffused with a screened-Poisson
  solver [Build Z7h] (see :func:`_diffuse_enclosure`) — the raw
  texture-orientation barrier that ``interior_field()`` injects
  internally is measured to flood textured frames and is excluded
  (see :func:`_diffuse_enclosure`).  It reconciles with the
  consistency growth in the gain fusion; it does not gate the mask
  (the mask is the measured consistency region).
* **Border-ownership gain fusion:** the soft output ``prob`` is a
  read-only gain layer (Roelfsema, Lamme & Spekreijse 1998: gain
  spread across a figure without overwriting raw feature maps)
  fused through ``perception.ownership`` (``ownership_logodds`` +
  ``ownership_probability``) from per-pixel cues: enclosure sign,
  consistency sign, and parallax depth order when supplied.  This is
  the dense analogue of border-ownership assignment (Zhou, Friedman
  & von der Heydt 2000) with contour-completion-side support in the
  spirit of the association field (Field, Hayes & Hess 1993); the
```

### caller `figure/figure.py:95-123` (references `_enclosure_map`)

```python
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
try:
    import cv2 as _cv2_fig
except Exception:  # pragma: no cover - cv2 is a hard env dependency
    _cv2_fig = None
from scipy.ndimage import (binary_closing, binary_dilation,
                           binary_erosion, binary_fill_holes,
                           distance_transform_edt, gaussian_filter, label,
                           sobel, uniform_filter)

from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from consensus.consensus import CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY, CAUSE_MOTION_ONLY, CAUSE_MULTI, CAUSE_TEXTURE_ONLY, BoundaryLayers
from enclosure.enclosure import _enclosure_map

# cause code -> reporting barrier weight multiplier (luminance down)
_CAUSE_W = {
    CAUSE_MULTI: 1.0,
    CAUSE_COLOUR_ONLY: 0.85,
    CAUSE_TEXTURE_ONLY: 0.85,
    CAUSE_MOTION_ONLY: 0.85,
    CAUSE_LUMINANCE_ONLY: 0.25,
}


@dataclass(frozen=True)
class FigureConfig:
    """All thresholds of F.
```

### caller `figure/figure.py:575-603` (references `_enclosure_map`)

```python
    off-object candidates survived both gates and locked F onto
    background (cat1 t52 top-blanket lock; cat5 t51 blinds).  This
    filter rejects such candidates in four zero-hardcoded steps
    (the enclosure gate is what stops a poisoned belief from
    sustaining itself: points outside every sealed region are
    rejected before belief appearance is even consulted):

    1. **Memory-match appearance** — ``pair_cos`` (per-candidate
       median descriptor cosine across COLOUR/SURFACE/BOUNDARY/
       STRUCTURE against the bank anchor it matched) must clear
       ``app_cos_min``.  Cross-material proximity accidents (a
       blanket place paired to a fur bank anchor under drift) score
       low; same-place matches score high.
    2. **Enclosure support** — ``point_enc`` (the dense enclosure
       value at the point, from :func:`_enclosure_map`) must clear
       ``enc_min``.  A seed is interior evidence for a figure;
       points the bounded diffusion reaches freely (open
       background, frame-border strips) carry no such evidence —
       measured: legitimate kept points >= 0.33, border junk
       <= 0.12 (cat1/cat5 candidate distributions).
    3. **Belief appearance** — when a tracked belief exists, the
       candidate's Lab colour must lie within ``lab_gate`` of the
       belief prototype (median Lab of the previous accepted F mask,
       warped to this frame).  Background places that legitimately
       match their own bank places still fail here: they are not the
       tracked subject's appearance.  Frame-border-strip candidates
       are likewise rejected when enough interior survivors remain
       (the runner's Z5 border-strip rule: camera pans drag edge
       tracks into coherent border chains that otherwise win
```

### caller `fixed_features/v4.py:17-45` (references `interior_field`)

```python
def _lens_anchor_res() -> bool:
    # [A3] live read: settings_digest() hashes P live, so an
    # import-time snapshot desynced behaviour from the digest
    # whenever a harness flipped the flag at runtime.
    return bool(getattr(P, "LENS_ANCHOR_RESOLUTION", False))
from contracts.place_key import salted_sig_hash
from contracts.hashing import _detection_sort_key, _node_signature_hash, clamp, hash_64, serialize_int, serialize_tuple, serialize_value
from contracts.quantize import _aang, _opens_toward, carrier_to_tangent
from contracts.types import Detection, EdgeType, TypedSignature
from contracts.registries import ABSENT, is_absent, POPULATION_SLOTS, get_population_axes, population_axis, population_for_bins, population_for_slot_value, population_from_named_vectors, population_from_values, population_slot_vector, quantise, slot_axes
from contracts.population import soft_bump_from_value
from contracts.slots import slot_slice, slot_value
from contours_ownership.contour_field import field_from_luminance  # noqa: F401
from contours_ownership.chain_flanks import planes_from_rgb
from enclosure.interior_field import interior_field_for, interior_weighted_sample
from fixed_features.rich import texture_richness
from contours_ownership.depth import (  # noqa: F401
    _extract_member_anchors,
    spatial_clustering,
)
from fixed_features.derived_common import CURVATURE_TEMPLATES, _canonical_curvature_sequence, _chamfer, _resample_closed, _image_area, polyline_shape_descriptor, contour_self_symmetry, match_templates, qi, qi_circ, sample_curvature_profile  # [C2/FF-23] _image_area single-sourced here (was a verbatim twin in v4)
from fixed_features._anchors import _typed_anchor_key as _member_anchor  # [C2/FF-23] single-sourced (was a verbatim twin in v4)
from fixed_features.derived_base import (  # noqa: F401
    HigherLens,
)

# [UNIT TABLE] The unit tables of the classes this module emits, looked up BY
# NAME, so the bins path and the graded population read the SAME declaration
# of every quantity (unit, span, level count, quantiser).
```

### caller `fixed_features/v4.py:330-358` (references `interior_weighted_sample`)

```python
    Returns None when there is no field/planes; a per-key None means that
    plane's weighted mean had no support (all weights vanished) and the caller
    keeps its own fallback -- never a fabricated zero.
    """
    if interior is None or not planes:
        return None
    enc = interior.get("interior") if isinstance(interior, dict) else interior
    if enc is None:
        return None

    def _s(key: str) -> Optional[float]:
        p = planes.get(key)
        if p is None:
            return None
        return interior_weighted_sample(p, enc, x, y, radius)

    lum = _s("lum")
    sat = _s("sat")
    tc = _s("hue_cos")
    ts = _s("hue_sin")
    tex = _s("tex")
    hue: Optional[float] = None
    # [B3] ACHROMATIC ABSTENTION: the hue is claimed only when the pooled
    # CHROMA itself is above the opponent planes' quantization-noise
    # floor (~0.01 in rg/by units, about 2.5 levels at 8 bits) and the
    # pooled opponent vector does not vanish.  Below the floor the
    # angle is atan2(noise) -- unmeasured, so hue stays None.
    if (tc is not None and ts is not None and sat is not None
            and sat > _POOLED_HUE_SAT_FLOOR
```

### caller `fixed_features/v4.py:373-401` (references `_chamfer`)

```python
    over the axes is below P.SYM_ISOTROPIC_SPREAD): there is no preferred
    axis, and the emitter's lookup key keeps the undefined sentinel.
    """
    R = _resample_closed(pts, P.SYM_RESAMPLE_N)
    if R is None:
        return 0.0, None
    R = R - R.mean(axis=0)
    rms = math.sqrt(float((R ** 2).sum(axis=1).mean())) + 1e-12
    tol = P.SYM_TAU * rms
    scores = []
    for k in range(P.SYM_N_AXES):
        phi = k * math.pi / P.SYM_N_AXES
        c2, s2 = math.cos(2 * phi), math.sin(2 * phi)
        M = np.array([[c2, s2], [s2, -c2]])
        scores.append(max(0.0, 1.0 - _chamfer(R @ M.T, R) / tol))
    best_k = int(np.argmax(scores))
    spread = max(scores) - min(scores)
    axis = (None if spread < P.SYM_ISOTROPIC_SPREAD
            else best_k * math.pi / P.SYM_N_AXES)
    return float(max(scores)), axis


def _region_shape_measurements(poly, observation, closed):
    """The CONTINUOUS measurements behind the REGION_SHAPE slots.

    polyline_shape_descriptor (fixed_features/derived_common.py) returns
    only the BINS; the graded code needs the pre-quantisation values, so
    they are recomputed here from the SAME polyline with the SAME formulas
    (the curvature histogram, the shoelace area and the elongation
```

## Pin tests (index only — bodies live in tests/)

- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_audit_fixes_i.py`: `test_f2_normalise_no_denominator_collapse`, `test_resolve_store_mask_policy`, `test_s6_eval_stamp_clip_real_layers`, `test_s6_runner_source_uses_cause_and_clipped_seeds`, `test_texture_ridge_chroma_dither_immune`
- `tests/test_build_a1_contracts.py`: `test_absent_is_not_clamped_to_zero_in_texture_contrast`, `test_build_graph_mints_nodes_without_binder_edges`, `test_carrier_to_tangent_matches_gabor_bar_axis`, `test_contour_peak_slot_order_and_endpoint_clamping`, `test_curve_complex_template_hits_skip_absent_sequence_slots`, `test_junction_lens_absent_gaps_are_sentinel_and_none`, `test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize`, `test_population_distance_soft_bumps_are_not_uniform_for_small_axes`, `test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius`, `test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys`, `test_wrapped_bin_distance_wraps_before_min`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_commit3_support_decoupling.py`: `test_gate_support_count_recorded`, `test_gate_support_union_widens_region_past_mover`, `test_provisional_fg_minority_unions_enclosure_strong_rows`, `test_provisional_fg_sufficient_stays_fg_only`
- `tests/test_commitA_audit_fixes.py`: `test_all_step_frame_drivers_wire_bg_tracked_ids`, `test_map_gates_tracked_cropped_shifted_region`, `test_panel_surface_labels_follow_surface_lum_only_mode`, `test_provisional_ranking_once_and_union_deduped`
- `tests/test_dorsal_seam_cut.py`: `test_hinge_link_overrides_seam_cut_for_that_pair_only`, `test_legacy_none_parity`, `test_seam_cut_stops_blind_merge_and_tags_provenance`, `test_seam_cut_validation`, `test_seam_keep_vote_cannot_create_or_remove_links`, `test_singleton_fragment_preserved_only_when_opted_in`, `test_spatial_singleton_fragment_tagged_under_preserve`
- `tests/test_f2_enclosure.py`: `test_f21_local_floor_clean_frame_unchanged`, `test_f21_local_floor_quiet_contour_earns_barrier`, `test_f22_downsample_speckle_vs_contour`, `test_f22_ring_interior_survives_pooling`, `test_f23_texture_ridge_flat_guard`, `test_f23_texture_ridge_isoluminant`, `test_f23_texture_ridge_luminance_no_regression`
- `tests/test_f3_growth.py`: `test_f3_s1_border_witness_depth_cap`, `test_f3_s4_proto_from_eroded_core`, `test_f3_s5a_depth_4conn_diagonal_chain`, `test_f3_s5b_grounded_reset_only`, `test_f3_wall_gate_disputed_only`
- `tests/test_f4_seeds.py`: `test_f4_border_witness_enc_exemption`, `test_f4_s2_lab_gate_trim_seed_connected`, `test_f4_s3_belief_presence_predicate`, `test_f4_s6_clip_seed_stamp`, `test_f4_s7_par_waiver_seed_connected_only`
- `tests/test_h3b_par_enclosure.py`: `test_exterior_par_ridge_still_seals_outside_enclosure`, `test_interior_par_blob_no_longer_stalls_growth_inside_enclosure`
- `tests/test_h3c_provisional_coverage.py`: `test_minority_union_fires_against_uncapped_strong_count`
- `tests/test_i1_strip_par_consistency.py`: `test_corroborated_ridge_blocks_growth_and_strip`, `test_hole_fill_par_px_inside_enclosure_retained`, `test_strip_agrees_with_waiver_growth_no_strip_inside_enclosure`
- `tests/test_i3_enclosure_barrier.py`: `test_clean_control_encloses`, `test_gap_arc_degrades_enclosure`, `test_gap_sector_barrier_is_weak`, `test_striped_closed_annulus_encloses`
- `tests/test_i4_provisional_dedup.py`: `test_fallback_return_has_no_duplicates`, `test_minority_trigger_uses_unique_strong_count`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m37_mission.py`: `test_b7b_colour_activity_sees_an_isoluminant_edge`, `test_d6_no_shipped_module_imports_the_harness`
- `tests/test_m38_b_fixes.py`: `test_an_isoluminant_boundary_is_a_wall`, `test_an_unmeasured_hue_is_a_flat_axis_not_bin_zero`, `test_the_field_reads_the_observation_colour`, `test_the_grey_is_bt709_on_linear_light`
- `tests/test_m53_part_a.py`: `test_a2_isoluminant_probe_chroma_vs_no_chroma`, `test_a4_surface_population_abstains_when_unmeasured`, `test_c3_texture_barrier_separates_orthogonal_gratings`
- `tests/test_m57_endstop_strength.py`: `test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin`, `test_the_strength_the_lens_reports_is_continuous`, `test_two_sharpnesses_give_different_endstopped_signatures`
- `tests/test_m57_polarity_split.py`: `test_the_on_and_off_halves_are_separated_and_reach_the_class`, `test_the_reading_is_taken_at_the_subpixel_position`, `test_the_two_sides_of_a_stripe_have_opposite_polarity`
- `tests/test_m57_scale_invariance.py`: `test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size`, `test_the_endstopped_flank_length_scales_with_the_frame`, `test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size`
- `tests/test_m57_surface_hue.py`: `test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues`, `test_the_flank_reports_its_own_hue_and_the_hue_step`, `test_the_surface_hue_population_follows_the_measured_hue`
- `tests/test_m57_texture_colour_roles.py`: `test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role`, `test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role`, `test_the_two_roles_carry_their_own_class_and_unit_table`
- `tests/test_m63_d14_elongation_arm.py`: `test_unmeasured_elongation_preserves_peak_with_absent_slot`
- `tests/test_m63_p0_chroma_wiring.py`: `test_chroma_credit_combined_with_luminance`
- `tests/test_m64_phase2_2_chroma_polarity.py`: `test_polarity_uses_rich_summary_before_field`
- `tests/test_m64c_c5_mask_isolation.py`: `test_no_production_module_reads_masks`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_phaseB_figure.py`: `test_b3_fallback_excludes_neutral_abstain`, `test_disputed_head_admitted_by_enclosure_witness`, `test_disputed_witness_border_abstain_is_neutral`, `test_enclosure_abstains_at_frame_borders`, `test_fb_consistency_abstains_motion`, `test_motion_valid_mask_distinguishes_abstain`, `test_periodic_suppression_synthetic_and_default_off`, `test_phaseD_white_skip_and_stats_flush`, `test_phaseD_xray_harness_titles_axes_white`, `test_thin_ridge_assign_no_isotropic_widening`, `test_wall_blocks_disputed_head`, `test_xray_figure_panel_renders_runner_region`
- `tests/test_postH_fixup.py`: `test_adjacency_scale_relative_threshold`, `test_boundary_reserves_contours_not_termination`, `test_cocircular_chord_guard_rejects_parallel_tangents`, `test_cocircular_mutual_arc_with_cues_present`, `test_cocircular_sameside_arc_needs_curvature_corroboration`, `test_flat_solid_colour_step_fires_flat_noise_silent`, `test_pipeline_containment_candidates_below_045`, `test_pipeline_solid_flat_colour_halves_step`, `test_reserve_loop_respects_used_neighbours`, `test_structure_enclosure_below_045_emits_containment`, `test_structure_typed_reserves_skip_used_neighbour`
- `tests/test_provisional_flood_gate.py`: `test_contained_legit_pop_passes`, `test_dense_seeds_huge_mask_trips_absolute_cap`, `test_small_mask_never_trips_and_empty_safe`, `test_sparse_cluster_big_mask_trips_joint_rule`, `test_white_like_big_object_spread_seeds_passes`
- `tests/test_provisional_starve_rescue.py`: `test_all_bg_tracks_rescued_by_enclosure`, `test_fg_enclosure_path_unchanged_when_sufficient`, `test_motion_branch_sufficient_unchanged`, `test_motion_enc_strong_subset_returned`, `test_motion_enc_weak_prefers_enclosure_rescue`, `test_no_enclosure_map_no_unranked_dump`
- `tests/test_remediationF25_F28.py`: `test_colour_step_floor_is_documented_minimum`, `test_containment_requires_actual_enclosure`, `test_contour_recall_preserved_on_chart_and_cat1`, `test_corner_junction_cues_survive_selection_on_chart`, `test_flat_grey_noise_emits_zero_edges`, `test_geometric_pair_also_emits_corner_and_junction_cues`, `test_long_range_tag_only_on_genuinely_far_pairs`, `test_mirror_axis_abstains_on_circular_cloud`, `test_pooled_tensor_absolute_energy_floor`, `test_surface_local_cap_mirrors_colour`, `test_unique_neighbour_selection_and_reserves`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_speed_step3.py`: `test_agr_row_slicing`, `test_dim_agreement_fast_path`, `test_downsample_pct50_variant`, `test_downsample_vectorized_percentile`, `test_extra_agreement_parity`, `test_greedy_place_assignment_parity`, `test_sample_area_parity`
- `tests/test_stage1_fixes.py`: `test_n1_par_strip_connected_removes_ridge_px`, `test_n2_completion_wall_includes_texture_only`, `test_n2_strong_typed_wall_reads_raw_typing`, `test_n4_trim_prototype_fallback`, `test_n7_strength_norm_is_parameterised`
- `tests/test_stage2_fixes.py`: `test_f21_local_floor_lowers_numerator_only`, `test_f23_ridge_exact_position_step_edge`, `test_f23_smooth_floor_no_cliff`, `test_n3_downsample_edge_speckle_not_self_coroborated`, `test_n3_local_floor_partial_block_valid_only`
- `tests/test_stage3_fixes.py`: `test_belief_lab_with_mask_still_gates`, `test_belief_lab_without_mask_does_not_gate`, `test_n5_provisional_union_uses_unique_fg_count`, `test_n6_f1_probe_gt_uses_source_index`, `test_n6_f1_probe_stride_matches_loader`
- `tests/test_stage4_fixes.py`: `test_deep_exemption_uses_seed_connected_mask`
- `tests/test_stageA_fixes.py`: `test_m1_corner_block_valid_only_when_rows_exact`, `test_m1_quiet_frame_floor_parity`, `test_m2res_cast_shadow_stamp_clipped`, `test_m2res_shadow_edge_is_typed_wall_for_stamp_clip`, `test_m3_stamp_wall_union_parallax_and_typed`, `test_m6_resolve_store_mask_returns_trim_itself`, `test_stats_metadata_fallback_and_recorded_keys`
- `tests/test_stageB_fixes.py`: `test_m4_1px_centre_does_not_bridge_wall`, `test_m4_centre_inside_pocket_still_anchors`, `test_m4_unclipped_connected_control`, `test_m5_deep_threshold_is_gte_085_everywhere`, `test_m7_deleted_raw_exemption_single_path`
- `tests/test_stageC_fixes.py`: `test_stageC_ds50_cuts_clutter_mass_vs_ds75`, `test_stageC_ds75_default_declared_after_revert`, `test_stageC_ds_toggle_not_stale_cached`
- `tests/test_stageE_contracts.py`: `test_e1_rank_cost_orders_by_gaussian_nll_not_proximity`, `test_e2_kernel_distance_bounded`, `test_e2_sigma_band_and_logdet_band`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z5_fixes.py`: `test_amodal_swallowed_legacy_fires_additive`, `test_bilateral_typed_suppresses_part_offset`, `test_colour_local_threshold_emits_steps`, `test_colour_local_threshold_uniform_view_stays_silent`, `test_colour_step_mode_validated`, `test_containment_typed_suppresses_part_offset`, `test_coverage_fill_reaches_low_texture_region`, `test_mem_coast_holds_when_memory_matches`, `test_mem_coast_relaxes_on_false_lock`, `test_mem_occlusion_relaxes_and_empty_abstains`, `test_mem_off_and_no_ref_abstain`, `test_mem_proposal_rejected_on_false_lock`, `test_mem_small_object_synthetic`, `test_structure_selection_reserves_typed_kinds`, `test_support_radius_pin_honored_and_validated`, `test_z5_flag_removed`
- `tests/test_z7c_reconcile.py`: `test_abstain_band_borderline_z7c`, `test_act_col_brown_on_blue_and_isoluminant`, `test_depth_order_near_is_not_figure`, `test_interior_field_dense_act_col_barrier`, `test_moving_head_still_torso_united_stripe_in_f_not_b`, `test_noncat_object_and_empty_scene_abstention`, `test_parallax_unobservable_and_invalid_inputs_abstain`, `test_shadow_hue_change_fails_part1`, `test_shadow_pure_cast_shadow_passes_both_parts`, `test_shadow_specular_highlight_and_flat`, `test_shadow_textured_dark_material_fails_part2`
- `tests/test_z7d_enclosure_seeding.py`: `test_filter_seed_points_appearance_gate_and_abstentions`, `test_filter_seed_points_enclosure_gate_stops_poisoned_belief`, `test_filter_seed_points_rejects_off_object_distractors`, `test_fuse_gain_no_flood_when_consistency_negative`, `test_fuse_gain_vectorised_matches_scalar_reference`, `test_near_not_figure_regression`, `test_shadow_two_part_regressions`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z7h_fixes.py`: `test_build_figure_precomputed_enclosure_bit_parity`, `test_colour_prototype_requires_two_valid_rows`, `test_runner_enclosure_exactly_once`, `test_screened_poisson_probe_table`, `test_temporal_validation_empty_clears_prob_and_ownership`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8b_phase2a.py`: `test_l2b_moving_disk_sealed_same_appearance`, `test_l2b_moving_tail_same_fur_not_sliced`, `test_l4_cast_shadow_allowance_crosses_when_lstd_ablated`, `test_l4_neutral_and_material_steps_stay_sealed`, `test_l4_smooth_ramp_walks_with_widened_drift`, `test_l5a_ramp_and_step_own_side_not_vetoed`, `test_l6a_ridge_flag_augments_without_flooding`, `test_l8_stays_unwired_after_flood_measurement`, `test_raw_specialist_maps_unmodified_by_build_figure`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
