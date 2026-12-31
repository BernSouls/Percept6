### caller `channels_placemap/placemap_frame.py:308-336` (references `load_view`)

```python
    ax = np.asarray([a[0] for a in acc_xy])
    ay = np.asarray([a[1] for a in acc_xy])
    d = np.min(np.hypot(active[:, None, 0] - ax[None, :],
                        active[:, None, 1] - ay[None, :]), axis=1)
    return d <= support_r


def active_anchors(path: str,
                   region: Optional[Sequence[float]] = None) -> np.ndarray:
    """The coverage population: in-core graph + dense-field anchors (no mask).

    ``region`` (fovea) filters the population exactly as ``build_place_map``
    does, so coverage at a ROI is measured only against in-ROI anchors.
    """
    from fixed_features.frontend import load_view

    view = load_view(path)
    g, field = view.graph, view.fields.dense
    anchors_u = getattr(g.subgraph, "anchor_of_node", {}) or {}
    graph_pts = np.asarray([(float(a[0]), float(a[1]))
                            for a in anchors_u.values()], dtype=np.float64)
    #: [Phase B/Addendum-2] mirror exclude proposals from the frame
    _b2_prop2 = getattr(g, "b2_proposers", None) or {}
    _b2_str2 = {str(k) for k in _b2_prop2}
    if _b2_str2 and len(graph_pts):
        _fm2 = np.array([str(u) not in _b2_str2 for u in anchors_u])
        frame_pts2 = (graph_pts[_fm2] if _fm2.any() else graph_pts)
    else:
        frame_pts2 = graph_pts
```

### caller `channels_placemap/placemap_readouts.py:97-125` (references `linear_grey`)

```python
#: normalizing pure noise to unit length / full direction.
F9_LUM_MEAN_MAG_MIN = 2e-3        #: mean |grad log-grey| (disk/ring)
F9_CHROMA_MEAN_MAG_MIN = 0.04     #: mean opponent grad mag (Lab units)
F9_CHROMA_HIST_MEAN_MIN = 5e-4    #: mean Di Zenzo mag_c (Lab/100 units)
F9_SHADE_Q_MIN = 2e-3             #: pooled shade-gradient magnitude
F9_RESID_VAR_MIN = 4e-4           #: mean resid^2 of detrended grey profile
F9_COLOUR_SHARE_DEN_MIN = 1.0     #: |dL| + dAB contrast (Lab units)
F9_E_LUM_MIN = 4e-6               #: lum energy density floor (log-ratio)
F9_E_CHR_MIN = 4e-4               #: logopp chroma energy density floor


def smoothed_grey_grad(img, support_r):
    """[Build F2] log-luminance Gaussian-smoothed at sigma = support_r/8.

    Computes log(linear_grey + eps) so multiplicative dimming/exposure
    changes become additive constants and gradients are exposure invariant.
    A shadow/clip SNR mask zeros gradients in ultra-dark or clipped pixels
    (no explosion of dark noise, no fake edges from clipped highlights).
    Returns ``(grey, log_sm, gx, gy, grad_mag)``.
    """
    from scipy.ndimage import gaussian_filter, binary_erosion
    from fixed_features.filters import linear_grey
    grey = np.asarray(linear_grey(np.asarray(img)), dtype=np.float64)
    #: [Commit B/F20] sigma floor: max(0.5, support_r/8) -- below
    #: support_r = 4 the floor binds and smoothing is wider than
    #: support_r/8 (documented, not hidden: pooling scale then
    #: exceeds the nominal support fraction).  Production supports
    #: (>= ~16px) are unaffected.
    sigma = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
```

### caller `channels_placemap/placemap_v2_precompute.py:61-89` (references `linear_grey`)

```python
SMOOTH_SIGMA_FRAC: float = 1.0 / 8.0
#: [Commit G2/F29] RADIAL_R_NORM_MAX (0.12) deleted: unused since the
#: Commit D smoothstep blend replaced the hard r_norm gate (the
#: RADIAL_BLEND_LO/HI band below carries the semantics now).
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
```

### caller `channels_placemap/placemap_v2_precompute.py:202-230` (references `srgb_to_linear`)

```python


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
        from fixed_features.filters import srgb_to_linear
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


```

### caller `channels_placemap/placemap_v2_precompute.py:287-315` (references `M_srgb_to_xyz`)

```python
    means = border.mean(axis=0)
    target = float(np.mean(means))
    if target <= V2_SHADOW_MIN or float(np.min(means)) <= V2_SHADOW_MIN:
        return np.ones(3, dtype=np.float64)
    return target / np.maximum(means, 1e-4)


def _lab_from_linear(lin: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIELAB (D65) from linear-light sRGB already in hand -- the
    conversion tail of `_rgb_to_lab`, split out so callers that
    already linearized (`colour_fields`, `_view_precompute`) do not
    re-linearize (and re-estimate gains) on the border-illuminant
    path."""
    from fixed_features.filters import M_srgb_to_xyz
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


def _illuminant_valid_mask(lin: np.ndarray) -> np.ndarray:
    """[S2.2-15] THE shared border-illuminant validity definition:
```

### caller `consensus/consensus.py:1-21` (references `coverage`)

```python
"""[Build Z7a→Z7b] Dense typed cross-channel boundary layer ``B(x,y)``.

A pure, read-only layer *above* extraction: it consumes dense
per-pixel measurements and types every strong physical discontinuity
by the independent physical cause(s) that produced it.  It never
feeds back into extraction (zero circular poisoning) and it never
biases the 150-place coverage sample, which deliberately protects
low-texture interiors for STRUCTURE annulus sectors.

Measurement reuse (verified in code): Z7a used raw ``sigma=1.0`` Lab
gradients and typified ``colour_only`` at only 0.7–1.7% of pixels.
Build Z7b instead wires the front end's own multi-scale
centre-surround contrast maps from ``perception.local_difference``
— ``activity_col_2/4`` (signed opponent-plane DoG ratios: isoluminant
sign flips fire, luminance-only blanket stripes stay dark) and
``activity_lum_2/4`` (pooled Gabor-energy DoG ratios) — replicating
their exact formulas (same planes via ``planes_from_rgb``, same
pool/centre/surround fractions, same local-Weber denominators; the
colour replica is bit-comparable to the enrollment maps, max diff
~2e-7 = float32 rounding).  The Gabor bank is built once per frame
scale and cached; responses cost ~0.15 s on a 128×228 frame, and the
```

### caller `consensus/consensus.py:70-98` (references `GaborBank`)

```python
the colour cue is ``None`` for single-channel (greyscale) input.
Invalid inputs raise typed ``TypeError``/``ValueError`` — no bare
``except`` anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from contours_ownership.chain_flanks import planes_from_rgb
from fixed_features.filters import GaborBank, compute_responses, opponent_channels
from fixed_features.local_difference import CENTRE_FRAC, DENOM_FLOOR_FRAC, POOL_FRAC, SURROUND_FRAC, bank_sigma

CAUSE_NONE = 0
CAUSE_LUMINANCE_ONLY = 1
CAUSE_COLOUR_ONLY = 2
CAUSE_TEXTURE_ONLY = 3
CAUSE_MOTION_ONLY = 4
CAUSE_MULTI = 5

CAUSE_NAMES: Dict[int, str] = {
    CAUSE_NONE: "none",
    CAUSE_LUMINANCE_ONLY: "luminance_only",
    CAUSE_COLOUR_ONLY: "colour_only",
    CAUSE_TEXTURE_ONLY: "texture_only",
```

### caller `consensus/consensus.py:106-134` (references `GaborBank`)

```python
# [-0.5, 0.5]); +-1 uint8 JPEG ripples on a neutral wall are
# ~0.003 in opponent units, and dividing that by the 1e-3 Weber
# floor lit up seamless neutral walls (white validation frame:
# colour_only frac 0.38 / multi 0.53 on wall pixels).  Measured
# candidates on synthetic independent-channel +-1-level wall
# ripple + faint isoluminant steps + cat1/cat5 frames (white/cat3
# are report-only validation, never calibrated on): floor 0.01
# left ripple colour_hi at 0.74, 0.015 at 0.11, 0.02 at 0.005
# (~0), while faint/isoluminant seam bands stay fully typed at
# every candidate (edge denominator magnitude >> floor) and cat5
# frames are unchanged; cat1 colour_hi falls 0.471 -> 0.383 at
# 0.02 (reported in findings).  Shipped: 0.02 opponent units
# (~5 uint8 levels of chroma).
_COL_DENOM_FLOOR = 0.02
_BANK_CACHE: Dict[float, GaborBank] = {}


@dataclass(frozen=True)
class ConsensusConfig:
    """All thresholds/scales of the B layer.  ``lum_thr``/``chroma_thr``
    are activity-ratio thresholds (defaults = the front end's own
    ``DENSE_TAU`` node threshold, not fitted to any video — cat3
    remains an untouched generalization check); texture is in L*
    local-std units per pixel; motion in (px/frame) per pixel."""
    activity_scales: Tuple[int, ...] = (2, 4)  # isf indices for col/lum cues
    texture_sigma: float = 2.0    # local texture window (px)
    texture_offset: int = 4       # two-sided sampling offset (px)
    motion_sigma: float = 1.0     # flow smoothing before gradient (px)
    lum_thr: float = 0.25         # activity_lum ratio (== DENSE_TAU)
```

### caller `contours_ownership/chain_flanks.py:124-152` (references `luminance_adapt`)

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
```

### caller `contours_ownership/chain_flanks.py:157-185` (references `compute_opponent_retinex`)

```python
        a = a.astype(np.float32) / 255.0
    from fixed_features.filters import luminance_adapt, opponent_channels
    opp = opponent_channels(a.astype(np.float32), linear_chroma=linear_chroma)
    lum = luminance_adapt(opp[..., 0])
    if np.asarray(lum).ndim != 2 or np.asarray(lum).size == 0:
        return None
    return {"lum": np.asarray(lum, dtype=np.float64),
            "rg": np.asarray(opp[..., 1], dtype=np.float64),
            "by": np.asarray(opp[..., 2], dtype=np.float64)}


class ChannelSampler:
    """Nearest-pixel sampling of the channels that already exist.

    `channels` is the dict from `compute_opponent_retinex`-style extraction:
    a luminance plane plus opponent planes. Sampling is nearest-pixel with
    strict bounds: outside the plane yields FLANK_OUT_OF_BOUNDS so the caller
    can skip the flank instead of reading a border pixel.
    """

    def __init__(self, channels: Optional[Dict[str, Any]],
                 image_shape: Optional[Tuple[int, int]] = None):
        self.lum = None
        self.opp = None
        self.h = self.w = 0
        if channels:
            # planes_from_rgb layout first (lum / rg / by); then the
            # compute_opponent_retinex layout (lum_comp / rg_comp / by_comp)
            # so an older caller still resolves.
```

### caller `contours_ownership/chain_flanks.py:263-291` (references `GaborBank`)

```python
# described by a direction (the energy-weighted axial mean of the two orientations that straddle
# that side) and a strength, which is exactly the pair a texture step is made of.

#: How many orientations each side owns: the four bins nearest its side of the boundary line.
_TB_ORIENT_SIDE = 4


def _tb_bank(image_shape: Tuple[int, int], wavelength_px: float):
    """A three-band quadrature bank centred on the boundary's own wavelength.

    The middle band is the front end's own band nearest `1 / wavelength_px`; its two neighbours
    give the side's scale a measured spread instead of a constant.  Returned with the whole
    bank's geometry so every caller reads the same `theta` and `sf` vectors.
    """
    from fixed_features.filters import GaborBank
    from fixed_features.observation_2d import _front_end_scale
    import numpy as _np
    h, w = int(image_shape[0]), int(image_shape[1])
    full = GaborBank.build_default(_front_end_scale(h, w))
    sf = 1.0 / max(float(wavelength_px), 1e-6)
    i = int(_np.argmin(_np.abs(_np.log(_np.maximum(full.sf, 1e-12) / sf))))
    lo = max(0, min(int(len(full.sf)) - 3, i - 1))
    hi = min(int(len(full.sf)), lo + 3)
    lo = max(0, hi - 3)
    return full, lo, hi


def _tb_orient_energy(lum_plane: np.ndarray, image_shape: Tuple[int, int],
                      wavelength_px: float):
```

### caller `contours_ownership/contour_field.py:57-85` (references `GaborBank`)

```python

from __future__ import annotations

import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import convolve as nd_convolve
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

import contracts._text as P
from fixed_features.filters import GaborBank


# =============================================================================
# Parameters
# =============================================================================

def _p(name: str, default):
    return getattr(P, name, default)


_FRONT_END_REF_DIAGONAL_PX = _p("FRONT_END_REF_DIAGONAL_PX",
                                362.0386719678744)

# [A5#6] The bank parameters are captured ONCE, here, and used by both the
```

### caller `contours_ownership/contour_field.py:270-298` (references `GaborBank`)

```python
        _FIELD_MIN_INTERIOR_FRAC, _ENDSTOP_MAX_RADIUS_FRAC,
        _CURVATURE_MAX_RADIUS_FRAC, _FFT_KERNEL_THRESHOLD,
        _PEAK_BORDER_MARGIN_PX, _RIDGE_NMS_EPS_FRACS,
        _FIELD_THREADS,
        float(_p("ENDSTOP_ENERGY_K", 3.0)),
        float(_p("ENDSTOP_EPS_Q", 0.00595069462503979)),
        # [T4/PART1] The sub-pixel peak-position flag changes the peak dict
        # (adds x_sub/y_sub), so it must fold into the cache key or a cached
        # field would return peaks without the refined positions.
        bool(_p("FE_SUBPIXEL_PEAK_POS", False)),
    )


# [BUG-03] Gabor bank cache keyed by (scale, parameter fingerprint)
_GABOR_BANK_CACHE: Dict[Tuple, GaborBank] = {}


def _check_field_bank(bank) -> None:
    """[A5#6] Verify the bank this module is about to read.

    `field_from_luminance` builds the spatial-frequency ladder from THIS
    module's constants and indexes it by the bank's channel axis, so a bank
    built with a different (n_theta, n_sf) would silently assign every
    wavelength to the wrong channel.  A non-square or even kernel would also
    break `_convolve_same`'s centred "same" contract.
    """
    nt, ns, nph = (int(v) for v in bank.kernels.shape[:3])
    kh, kw = int(bank.kernels.shape[-2]), int(bank.kernels.shape[-1])
    if (nt, ns) != (_GABOR_N_THETA, _GABOR_N_SF) or nph != 2:
```

### caller `contours_ownership/contour_field.py:406-434` (references `GaborBank`)

```python
    cap = int(0.5 * (1.0 - _FIELD_MIN_INTERIOR_FRAC) * min(int(h), int(w)))
    return max(0, min(raw, cap))












def _get_bank(scale: float, bank: Optional[GaborBank] = None):
    """[U25 C8] The Gabor bank for `scale`; caches the DEFAULT bank only."""
    if bank is not None:
        return bank
    # [BUG-03] Cache Gabor bank by (scale, parameter fingerprint)
    scale_key = (float(scale), _gabor_bank_fingerprint())
    cached = _GABOR_BANK_CACHE.get(scale_key)
    if cached is None:
        cached = GaborBank.build_default(scale=scale)
        _GABOR_BANK_CACHE[scale_key] = cached
    return cached


def v1_responses(
    lum: np.ndarray,
```

### caller `contours_ownership/contour_structure.py:7-35` (references `_angle_diff`)

```python
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy.ndimage import maximum_filter

import contracts._text as P
from contracts.hashing import (  # noqa: F401
    clamp,
)
from contours_ownership.polar import (  # noqa: F401
    _angle_diff,
    _axial_angle_diff,
    _axial_wrap_sf,
    signed_menger,
)


def _local_edge_at(lum, cy, cx):
    """(contrast, polarity, sharpness, orientation) at one pixel."""
    h, w = lum.shape

    def at(y, x):
        return lum[max(0, min(h - 1, y)), max(0, min(w - 1, x))]

    gx = (at(cy, cx + 1) - at(cy, cx - 1)) * 0.5
```

### caller `contours_ownership/contour_structure.py:211-239` (references `_angle_diff`)

```python
                    )
                    if dd < best_d:
                        best_d = dd
                        best_idx = k
                if best_d > max_gap:
                    continue
                lo = max(0, best_idx - 3)
                hi = min(len(poly_top) - 1, best_idx + 3)
                if hi - lo < 1:
                    continue
                p_lo, p_hi = poly_top[lo], poly_top[hi]
                tan_top = math.atan2(
                    p_hi[1] - p_lo[1], p_hi[0] - p_lo[0]
                )
                ang = abs(_angle_diff(tan_stem_out, tan_top))
                ang = min(ang, math.pi - ang)
                perp_dev = abs(ang - math.pi / 2.0)
                if perp_dev > P.T_JUNCTION_MAX_PERP_DEV:
                    continue
                gap_conf = 1.0 - best_d / max_gap
                perp_conf = 1.0 - perp_dev / P.T_JUNCTION_MAX_PERP_DEV
                len_conf = min(
                    1.0, top_arc / (2.0 * min_arc)
                )
                confidence = gap_conf * perp_conf * len_conf
                if confidence < P.OCCLUSION_MIN_CONFIDENCE:
                    continue
                contact_pt = (
                    (pt[0] + poly_top[best_idx][0]) / 2.0,
```

### caller `contours_ownership/contour_structure.py:567-595` (references `_axial_angle_diff`)

```python
            # of wandering along the bar or stopping one pixel short.
            contact = None

            for dx, dy in neighbor_offsets:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if used[ny, nx]:
                    if contact is None and \
                            strength_norm[ny, nx] >= (s_thresh * 0.4):
                        _sd = math.atan2(dy, dx)
                        _dh = abs((_sd - curr_heading + math.pi)
                                  % (2.0 * math.pi) - math.pi)
                        if _dh <= (math.pi / 2.0) and \
                                _axial_angle_diff(tangent_rad[ny, nx],
                                                  curr_heading) > math.pi / 4.0:
                            contact = (nx, ny)
                    continue
                if strength_norm[ny, nx] < (s_thresh * 0.4):
                    continue

                step_dist = math.hypot(dx, dy)
                step_dir = math.atan2(dy, dx)

                # Forward cone check: must step in forward hemisphere
                d_head = abs((step_dir - curr_heading + math.pi) % (2.0 * math.pi) - math.pi)
                if d_head > (math.pi / 2.0):
                    continue

```

### caller `contracts/m70_digests.py:1-22` (references `ROOT`)

```python
"""Source and settings provenance for M70 maps, geometries, and profiles."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from contracts.digests import settings_digest, source_digest
from fixed_features.cache import ROOT, frontend_source_digest
from fixed_features.recipe import ensure_recipe

_PACKAGE = Path(__file__).resolve().parent
_MAP_SOURCES = ("__init__.py", "contracts.py", "digests.py", "frontend.py", "placemap.py")
_GEOMS_SOURCES = _MAP_SOURCES + ("continuity.py", "graph_keys.py")


def m70_code_digest(root: Path | None = None) -> str:
    base = _PACKAGE if root is None else Path(root)
    return source_digest(base, (p.name for p in base.glob("*.py")))


def map_code_digest(root: Path | None = None) -> str:
    return source_digest(_PACKAGE if root is None else Path(root), _MAP_SOURCES)
```

### caller `contracts/m70_digests.py:23-50` (references `ensure_recipe`)

```python


def geoms_code_digest(root: Path | None = None) -> str:
    return source_digest(_PACKAGE if root is None else Path(root), _GEOMS_SOURCES)


def provenance(pkg_root: Path | None = None, kind: str = "code", *,
               repo_root: Path | None = None) -> dict[str, str]:
    """Stamp the graph input, live settings, and only the requested artifact kind."""
    key, digest = {
        "map": ("map_code_digest", map_code_digest),
        "geoms": ("geoms_code_digest", geoms_code_digest),
        "code": ("m70_code_digest", m70_code_digest),
    }[kind]
    ensure_recipe()
    return {"settings_digest": settings_digest(),
            "frontend_digest": frontend_source_digest(ROOT if repo_root is None else Path(repo_root)),
            key: digest(pkg_root)}


def verify(stored: Mapping[str, str], pkg_root: Path | None = None,
           kind: str = "code", *, repo_root: Path | None = None) -> None:
    """Reject missing, stale, or wrong-kind provenance."""
    expected = provenance(pkg_root, kind, repo_root=repo_root)
    if stored != expected:
        changed = sorted(key for key in stored.keys() | expected.keys()
                         if stored.get(key) != expected.get(key))
        raise ValueError(f"stale M70 {kind} provenance: {', '.join(changed)}")
```

### caller `diagnostics_eval/evaluation.py:424-452` (references `load_view`)

```python
            lines.append(f"{name:28s} {method:6s} {m['n_pos']:5d} {m['n_neg']:5d}"
                         f"  {m['abstain_pos']:7d} {m['abstain_neg']:7d}"
                         f"  {fmt(m['positive_mean'], '.4f'):>8s} {fmt(m['negative_mean'], '.4f'):>8s}"
                         f"  {fmt(m['margin'], '+.4f'):>7s}  {m['top1_accuracy']:.3f}")
    return "\n".join(lines)


@lru_cache(maxsize=160)
def _cached_view(root, label, vname, shape, pixels, target, edge_mode,
                 colour_constancy, surface_lum_only=True,
                 descriptor_version="v1"):
    from similarity_scoring.recognition import ViewGraph
    path = root / f"{label}_{vname}.png"
    Image.fromarray(np.frombuffer(pixels, dtype=np.uint8).reshape(shape)).save(path)
    view = frontend.load_view(path)
    pm = PM.build_place_map(str(path), view_id=f"{label}:{vname}",
                            object_id=f"obj/{label}", view_input=view, target=target,
                            colour_constancy=colour_constancy,
                            surface_lum_only=surface_lum_only,
                            descriptor_version=descriptor_version)
    return ViewGraph(pm, CON.build_channel_geometries(
        pm, str(path), edge_graph_mode=edge_mode, view_fields=view.fields))


def _build_vg(root: Path, label: str, vname: str, img: np.ndarray,
              colour_constancy: Optional[str] = None,
              surface_lum_only: bool = True,
              descriptor_version: str = "v1") -> Any:
    return _cached_view(root, label, vname, img.shape, img.tobytes(), PLACE_MIN,
```

### caller `enclosure/interior_field.py:449-477` (references `opponent_channels`)

```python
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
```

### caller `enclosure/interior_field.py:490-518` (references `luminance_adapt`)

```python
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
```

### caller `motion_ego_rigidity/tracking_view.py:4-32` (references `DenseField`)

```python
``tracked_view_input`` (incl. B1 capped borrowing/ego/stale-sidecar
propagation and B2 colour-continuity proposals via
``graph.b2_proposers``) out of ``p6ext.runner``; runner re-exports
both names so every import path stays stable.  Zero behaviour
change.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from fixed_features.local_difference import DenseField
import fixed_features.frontend as frontend


def _restrict_graph_nodes(graph: Any, keep_ids: Any) -> Any:
    """Prune a (deep-copied) ImageGraph to ``keep_ids`` nodes.

    [Build S] mirrors ``graph.build.without_classes``: the node set,
    edge set and every per-node/per-edge side dict are restricted
    together so no dangling edge or signature reference survives.
    Id matching is type-tolerant (graph node ids are ints; runner
    position maps may key them as str)."""
    from dataclasses import replace as _dc_rep
    keep = set(keep_ids) | {str(k) for k in keep_ids}

```

### caller `motion_ego_rigidity/tracking_view.py:52-80` (references `ViewInput`)

```python
                         anchor_of_node=restrict(sub.anchor_of_node, nodes),
                         signature_overrides=restrict(
                             sub.signature_overrides, nodes)),
        sigs=restrict(graph.sigs, nodes),
        node_anchor=restrict(graph.node_anchor, nodes),
        node_positions=restrict(graph.node_positions, nodes))


def tracked_view_input(prev_graph: Any, image: np.ndarray,
                       positions: Mapping[Any, Sequence[float]],
                       keep_ids: Any = None,
                       live_ids: Any = None,
                       support_radius: Any = None,
                       ego_sim: Any = None
                       ) -> frontend.ViewInput:
    """Zero-Gabor tracked snapshot: previous graph, moved anchors.

    The dense field is EMPTY (no Gabor bank is built); readouts are
    re-pooled from ``image`` at the moved anchor positions by
    `build_place_map`.  ``positions`` maps graph node id -> (x, y) in
    the new frame; nodes absent from the map keep their old anchor
    (the caller controls the tracked population).

    [Phase B/Addendum-1] position validity: measured updates
    landing out of frame are NEVER clipped -- the node is marked
    stale and removed.  Sidecar displacement borrowing is capped
    at 1 support radius (enrollment geometry); farther points
    take the ego similarity ``ego_sim`` ((s, R, t) from
    ``fit_similarity_2d`` on background tracks) instead of a
```

### caller `motion_ego_rigidity/tracking_view.py:447-463` (references `DenseField`)

```python
                if _live_new:
                    graph = _dc.replace(
                        graph, subgraph=_dc.replace(
                            graph.subgraph,
                            nodes=frozenset(set(_sub_nodes)
                                            | (_live_new & _keep)
                                            | (set(_sub_nodes) & _keep))))
                graph = _restrict_graph_nodes(graph, _keep)
            elif getattr(graph.subgraph, "nodes", None) is not None:
                # plain-namespace graphs (unit-test fakes are not
                # dataclasses): restrict the node set in place.
                graph.subgraph.nodes = frozenset(
                    n for n in (set(graph.subgraph.nodes) | _live_new)
                    if n in _keep or str(n) in _keep)
    empty_dense = DenseField(nodes=(), maps={}, stats={})
    return frontend.ViewInput(
        frontend.ViewFields(np.asarray(image), empty_dense), graph)
```

### caller `similarity_scoring/recognition.py:40-68` (references `load_view`)

```python
            raise ValueError(f"unknown colour_constancy {cc!r}")
        if self.edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
            raise ValueError(f"unknown edge_graph_mode {self.edge_graph_mode!r}")


@dataclass(frozen=True)
class ViewGraph:
    places: PlaceMap
    channels: dict[str, ChannelGeometry]


def build_view(path: str, *, view_id: str, object_id: str,
               config: ViewConfig = ViewConfig()) -> ViewGraph:
    """Build shared Places and their four separate channel geometries."""
    view = frontend.load_view(path)
    places = build_place_map(path, view_id=view_id, object_id=object_id,
                             colour_constancy=config.colour_constancy,
                             surface_lum_only=config.surface_lum_only,
                             descriptor_version=config.descriptor_version,
                             view_input=view)
    channels = build_channel_geometries(places, path,
                                        edge_graph_mode=config.edge_graph_mode,
                                        view_fields=view.fields)
    return ViewGraph(places, channels)


def match_views(query: ViewGraph, candidate: ViewGraph, *, vsim=None,
                motif_model=None, motif_weight: float = 0.25,
                query_weighting: bool = False,
```

## Pin tests (index only — bodies live in tests/)

- `tests/conftest.py`: (helpers)
- `tests/dense_harness.py`: (helpers)
- `tests/test_atoms_part1.py`: `test_axial_contrast_independent_of_polarity`, `test_boundary_aligned_to_patch_ang0_invariance`, `test_boundary_chroma_share_isoluminant`, `test_boundary_collapsed_raw_mag_nonconstant`, `test_colour_centre_surround_dims`, `test_empty_disk_no_fabrication`, `test_flat_colour_valid`, `test_form_contracts_and_radii`, `test_golden_precompute_bit_identity`, `test_isoluminant_boundary_valid`, `test_layout_ax_sector_centered_on_ridge`, `test_layout_logcontrast_and_polarity_dims`, `test_layout_separates_junctions`, `test_polar_smooth_cached_per_precompute`, `test_surface_band_ratios_present_and_gated`, `test_tier_agreement_blocks`, `test_two_sided_form_selection`, `test_valid_mask_partial_clipping`, `test_zero_cv2_in_atoms_package`
- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_atoms_part2_5a.py`: `test_artifact_roundtrip_and_guards`, `test_blob_layout_abstains_low_coherence`, `test_boundary_collapsed_survives_partial_occlusion`, `test_compute_globals_mean_spread_and_floor`, `test_fit_form_curve_gate_and_neutral_abstain`, `test_fit_kernel_temperature_bisection`, `test_fit_temperature_bisection`, `test_flat_patch_colour_pair_level_abstain`, `test_invariance_gate_exposure_and_rotation`, `test_old_artifact_schema_raises`, `test_raw_distance_mask_overlap_and_value`, `test_split_isolation_and_unlabelled_guards`, `test_textured_patch_layout_valid_small_radius`
- `tests/test_atoms_part2_5b.py`: `test_endpoint_cache_equivalence`, `test_full_mode_hygiene_fail_closed`, `test_full_mode_report_structure`, `test_variant_transforms_monotone_and_bounded`
- `tests/test_build_a1_contracts.py`: `test_absent_is_not_clamped_to_zero_in_texture_contrast`, `test_build_graph_mints_nodes_without_binder_edges`, `test_carrier_to_tangent_matches_gabor_bar_axis`, `test_contour_peak_slot_order_and_endpoint_clamping`, `test_curve_complex_template_hits_skip_absent_sequence_slots`, `test_junction_lens_absent_gaps_are_sentinel_and_none`, `test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize`, `test_population_distance_soft_bumps_are_not_uniform_for_small_axes`, `test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius`, `test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys`, `test_wrapped_bin_distance_wraps_before_min`
- `tests/test_build_a2_place.py`: `test_a2_canonical_frame_surface_and_colour_invariant_to_90deg`, `test_a2_cluttered_border_abstains_with_weight_one`, `test_a2_place_stability_under_rotation_and_brightness`, `test_a2_real_pipeline_place_stability`, `test_a2_uniform_border_soft_figure_weight_prefers_object`
- `tests/test_build_a3_edges_correspondence.py`: `test_a3_amodal_link_surface_fold_border_ownership_symmetry`, `test_a3_arc_with_20deg_tangents_emits_cocircular`, `test_a3_border_ownership_does_not_swallow_vertex_or_amodal_cues`, `test_a3_collinear_corner_junction_and_graded_single_flag`, `test_a3_default_is_hungarian_dustbin_occlusion`, `test_a3_figure_weight_modulates_edges_and_pair_score`, `test_a3_fit_block_sign_contract`, `test_a3_geometry_only_conf_is_rotation_tolerant_and_feature_independent`, `test_a3_local_consistency_beats_single_global_affine_on_piecewise_depth`, `test_a3_parallel_lines_emit_parallel_not_cocircular`, `test_a3_r_geom_drops_on_noisy_alignment_and_conf_is_independent`, `test_a3_sparse_long_range_edges_and_decoupled_geom_photo_fields`, `test_a3_structure_survives_90_degree_rotation`, `test_a3_t_junction_and_vertex_reach_place_flags_and_family`, `test_a3_termination_is_capped_and_part_offset_has_no_agr_gate`
- `tests/test_build_atoms_fit_smoke.py`: `test_build_atoms_fit_two_clip_smoke`, `test_make_negatives_restored_assignment`
- `tests/test_build_b1_variable_similarity.py`: `test_b1_conf_and_r_geom_do_not_depend_on_readout_weights`, `test_b1_fit_feature_and_edge_kind_sign_and_bounds`, `test_b1_structure_modulation_both_directions_and_support_shrink`
- `tests/test_build_b3_wiring_eval.py`: `test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts`, `test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline`, `test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills`, `test_eth80_builder_split_and_view_cache`
- `tests/test_build_c1_real_stability.py`: `test_graph_flags_reads_junction_sidecar_within_support`, `test_real_128_place_stability_and_scale_normalized_drift`, `test_real_scene_t_and_vertex_junction_signals`, `test_vertex_detector_emits_y_l_and_arrow_subtypes`
- `tests/test_build_c2_structure.py`: `test_canonical_readout_quarter_turn`, `test_explicit_query_weights_change_fusion_not_channel_scores`, `test_motif_score_counts_distinct_query_centers`, `test_structure_relations_coexist_and_cover_middle_gap`
- `tests/test_build_d_matching.py`: `test_evaluation_reports_abstentions_without_inventing_scores`, `test_motifs_require_the_correct_shared_pair`, `test_proposals_trim_one_channel_without_changing_evidence`
- `tests/test_build_e0_evaluation.py`: `test_auc_and_means_omit_abstentions_and_give_ties_half_credit`, `test_expanded_eth80_excludes_maps_and_freezes_fit`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_f_channel_independence.py`: `test_active_channels_gates_proposals_and_feature`, `test_build_place_map_v1_dims_and_gates`, `test_channel_independence_for_readouts_edges_and_repetition`, `test_collapsed_channel_does_not_collapse_default_proposals`, `test_colour_constancy_is_clutter_gated`, `test_descriptor_no_nan_on_flat_empty_and_tiny_patches`, `test_isoluminant_colour_stripes_do_not_change_non_colour_readouts`, `test_linear_fusion_keeps_dissenting_channel`, `test_match_pair_smoke_v1`, `test_retrieval_and_bag_work_for_v1`, `test_struct_floor_does_not_damp_other_channels_by_default`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_h.py`: `test_border_illuminant_applies_no_post_gain_clip`, `test_junction_grid_matches_bruteforce_including_borders`, `test_pose_known_invalid_views_fail_loudly_and_off_by_default`, `test_pose_known_orbit_still_abstains_on_degenerate_views`, `test_pose_known_restricts_candidates_upstream`, `test_query_weighting_prevents_corrupted_channel_dilution`
- `tests/test_build_i.py`: `test_bag_score_anchor_permutation_purity`, `test_canonical_frame_fusion_no_mixed_frames_overlap_inflation`, `test_chained_covariance_rotation_and_offdiagonals`, `test_depth_sign_resolved_by_depth_order_not_point_count`, `test_image_level_patch_permutation_bag_high_3d_rejects`, `test_orthographic_pose_det_plus_one_and_floors`, `test_place_bundle3d_separate_slots_and_summary`, `test_pose_known_llr_profile_no_out_of_band_leak`, `test_query_weights_agreement_scaled_all_collapse_abstains`, `test_query_weights_agreement_scaled_suppresses_babbling_channel`, `test_rigidity_split_hinged_two_part_splits`, `test_rigidity_split_rigid_object_no_split`, `test_verifier_rejects_descriptor_scrambled_correspondences`, `test_visibility_conditioned_dustbin_both_modes`
- `tests/test_build_j.py`: `test_channel_llr_curves_fit_dead_channel_flat`, `test_cloud_depth_order_edges_live_and_pose_transported`, `test_combo_weights_do_not_double_count_correlated_duplicate`, `test_condition_confidence_signed_llr_suppression`, `test_decide_channel_scales_all_channels_and_guard`, `test_llr_profile_roundtrip_and_legacy_backcompat`, `test_lm_refine_never_increases_robust_cost`, `test_part1a_coverage_cliff_flip_and_ablation`, `test_pipeline_unified_wiring_bypasses_knob`, `test_pose_floors_unchanged`, `test_ransac_recovers_at_matcher_noise_floor`, `test_ransac_recovers_pose_with_gross_outliers`, `test_stored_object_weights_enrollment_only_and_shrunk`, `test_unified_sum_formula_and_nonstacking`, `test_verify_accepts_correspondences_from_nonref_view`, `test_vsim_bad_dims_fail_loud`, `test_vsim_v1_bit_identical_and_roundtrip`, `test_vsim_v1_fit_and_eval`
- `tests/test_build_k.py`: `test_l3_mean_one_normalization_and_differentiation`, `test_l3_saturation_guard_and_counts_audit`, `test_l4_nonstacking_invariant_k3_modes`, `test_l4_reliability_only_and_smoothed_agreement`, `test_multiview_pool_parity_constants`, `test_smoothed_llr_monotone_bounded_and_ramped`, `test_smoothed_llr_zero_signal_neutral_and_legacy_default`
- `tests/test_build_l.py`: `test_chain_formation_type_hints_resolve`, `test_condition_confidence_finite_guards`, `test_decide_channel_scales_finite_filter`, `test_fit_channel_weights_default_mean_normalized`, `test_fit_combo_weights_bounded_lbfgsb`, `test_pose_known_diag_out_finite_and_efficient`, `test_query_self_weights_colour_view_guard`, `test_ring_order_cache_keys_link_order`, `test_run_query_single_pass_unified`, `test_unified_skips_coverage_multiply_and_modifiers`, `test_verify3d_planar_z0_recovers_and_depth_disambiguates`, `test_verify3d_rejects_nonfinite_cloud`, `test_verify3d_tilted_arbitrary_plane_recovers`
- `tests/test_build_m.py`: `test_camera_pose_validation`, `test_co3d_loader_dicts_and_gz`, `test_colmap_loader`, `test_end_to_end_synthetic_scene`, `test_filter_candidates_equivalence`, `test_frame_graph_band_and_determinism`, `test_fusion_gated_ranking_direction`, `test_fusion_helper_contract`, `test_hygiene_invariants`, `test_match_pair_pose_known_camera_pose_gate`, `test_normalize_scale_invariance`, `test_orbit_depth_equivalence_and_arbitrary_pose`, `test_resolve_camera_rejects_bad_inputs`, `test_tag_pose_equivalence_bundle3d`
- `tests/test_build_n.py`: `test_binder_module_deleted`, `test_cli_help_shows_build_n_defaults`, `test_cli_nochain_px_thresholds_scale_with_size`, `test_cli_nochain_summary_defaults_and_counters`, `test_co3d_focal_pair_and_principal_point`, `test_co3d_ndarray_R_T_records`, `test_co3d_pytorch3d_convention_exact`, `test_co3d_rejects_bad_focal_length`, `test_co3d_rejects_bad_principal_point`, `test_co3d_scalar_focal_expands_to_pair`, `test_co3d_unknown_convention_rejected`, `test_frame_graph_dot_clause_isolated_at_90deg`, `test_frame_graph_keeps_20_and_35deg_neighbors`, `test_frame_graph_rejects_150deg_flip`, `test_frame_graph_rejects_duplicate_and_keys_every_view`, `test_frame_graph_rejects_opposite_hemisphere_axes`, `test_frame_graph_rejects_roll_only_pair`, `test_lift_edge_obs_asserts_parent_frame`, `test_lift_edge_obs_parent_frame_exact_pins`, `test_member_anchor_three_view_overlapping_place_ids`, `test_structure_temperature_pinned`, `test_verify3d_is_tag_free`
- `tests/test_build_o.py`: `test_adapter_fit_view_pose_rotated_target`, `test_adapter_load_places_wires_geoms`, `test_chromatic_edge_opponent_signal_present`, `test_cohort_matrix_none_becomes_nan_rows_kept`, `test_colmap_txt_comments_blanks_nonmonotonic`, `test_colmap_txt_malformed_raises`, `test_fuse_chained_points_fallbacks`, `test_fuse_chained_points_information_form`, `test_mutual_feat_displacement_cap_rejects_far_identical`, `test_near_coherence_windowed_luminance`, `test_pooled_tensor_not_gated_by_flat_anchor_pixel`, `test_region_degenerate_fallback_keeps_matching_alive`, `test_region_mask_keeps_all_pairs_inside_disk`, `test_shading_continuity_abstains_on_zero_coherence`, `test_surface_edges_never_abstain`, `test_surface_step_floors_pinned_v1_only`, `test_tanh_enrollment_bounds_ordering_mean_one`, `test_tanh_enrollment_extreme_negative_gap_floored`, `test_verify3d_affine_tilt_candidates`, `test_verify3d_correct_and_empty_edges_never_reject`, `test_verify3d_gross_depth_inversion_rejected`, `test_view_precompute_surface_maps_masked_at_clipped_pixels`
- `tests/test_build_p.py`: `test_fit_view_pose_hint_beyond_30deg`, `test_load_view_resize_contract`, `test_match_pair_region_side_scoping`, `test_mutcap_refine_unit_affine_residual`, `test_mutcap_system_pan_survival`, `test_pipeline_no_correspondence_abstains_not_crashes`, `test_radial_relief_null_on_noise_and_shuffle`, `test_radial_relief_recovers_inverse_depth`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_r.py`: `test_abstention_observable_z_false`, `test_abstention_ortho_relief_exceeds_sigma`, `test_drop_part_observable_exactly_once`, `test_hinge_split_clean`, `test_part_hull_mask_lowers_structure_drift`, `test_residual_table_dense_vs_coarse`, `test_rigid_orbit_zero_false_splits`
- `tests/test_build_s.py`: `test_affine_scale_none_tilted_plane`, `test_drift_uses_anchor_predicted_residuals`, `test_estimator_recovers_twin_depth_order`, `test_fuse_chained_points_drops_sentinel_and_validates`, `test_global_scale_regions_independent`, `test_keyframe_track_id_snapshot`, `test_partgraph_calibrate_permutation_null`, `test_partgraph_dustbin_4_vs_6`, `test_partgraph_legs_vs_spokes`, `test_partgraph_polarity_abstains_isotropic_top`, `test_planar_twin_proper_and_involution`, `test_ptp_per_axis_ortho_scale`, `test_reference_cov_frozen_baseline_and_z_guard`, `test_reinit_clears_all_stage2_state`, `test_require_frame_rejects_stale_despite_consistency`, `test_reslice_child_prunes_and_fallback`, `test_score_uses_child_place_map`, `test_seam_band_margin_classification`, `test_stage3_non_stacking_and_abstention`, `test_stage3_top_unambiguous_only`, `test_verify_staged_recovers_proper_pose`, `test_verify_staged_twin_branch_never_mirror`
- `tests/test_build_t.py`: `test_lk_fb_filter_keeps_tracks_despite_patch_ssd`, `test_repeated_rejection_triggers_reinit`, `test_split_bg_moving_consensus_fallback`, `test_split_bg_static_consensus_preferred`, `test_stage3_scores_never_stack_into_evidence`, `test_track_gray_gain_invariance`, `test_verified_pose_det_positive`, `test_zero_crash_all_abstained_frames`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_v.py`: `test_articulated_hinge_stage3_end_to_end`, `test_causal_pair_selection`, `test_child_live_pose_and_per_part_parallax`, `test_deformgraph_metric_units_pairing`, `test_depth_order_dropped_past_80deg_nonplanar`, `test_enroll_stores_per_pin_covariance`, `test_epipolar_band_scale`, `test_grandchild_routing`, `test_meas_depth_uses_head_pid_vintage`, `test_mixed_baseline_pins_stay_rigid`, `test_perspective_relief_outlier_safe`, `test_phaseb_obs_lock_1to1`, `test_reslice_observable_places_nonempty`, `test_rotation_validation`, `test_score_never_stale_child_map`, `test_stage3_world_frame_unification`, `test_staged_accept_capped_with_outlier_pin`, `test_stale_map_guard_abstains`, `test_synth_map_b_centroid_unbiased`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_build_y.py`: `test_build_inputs_weak_perspective_feed`, `test_drift_abstention_honoured_in_assemble`
- `tests/test_calibration_ties.py`: `test_assign_splits_size_balanced`, `test_atomsfit_un_curved_fallback_and_score2`, `test_llr_curve_score2_breaks_top_bin_ties`, `test_tpr_at_fpr_heavy_ties_fast_and_exact`, `test_tpr_at_fpr_lexicographic_tie_break`
- `tests/test_closed_loop_z3.py`: `test_ablate_top_down_ego_only`, `test_internal_video_depth_build`, `test_ref2d_grace_hysteresis`, `test_split_2d_registers_parts_and_stage3`, `test_top_down_decay_within_3_frames`, `test_top_down_suppression_restores_ego`
- `tests/test_commitA_audit_fixes.py`: `test_all_step_frame_drivers_wire_bg_tracked_ids`, `test_map_gates_tracked_cropped_shifted_region`, `test_panel_surface_labels_follow_surface_lum_only_mode`, `test_provisional_ranking_once_and_union_deduped`
- `tests/test_commitB_selection_masks_scale.py`: `test_F10F23_form_cues_from_readout_slot_with_dedup`, `test_F13_fold_step_normal_agree_only_when_coherent`, `test_F14_per_place_scale_not_view_extent`, `test_F16_curvature_soft_saturation_and_floor`, `test_F1_ranked_selection_prefers_landmarks_and_dead_block_gone`, `test_F20_surface_activity_masked_background`, `test_F22_amodal_requires_tangent_chord_alignment`, `test_F2F3_masked_smoothing_no_shadow_bleed_clip_keeps_gradients`, `test_F4_emit_colour_valid_col_guard_and_abstain`, `test_F5_mirror_candidates_radius_filter_before_truncation`, `test_F6_single_border_gate_verdict`, `test_F7_parallel_both_endpoints_and_cocircular_chord_required`, `test_F8_guards_rgb_push_sample`
- `tests/test_commitC_slot_definitions.py`: `test_F11_lum_path_surface26_is_mean_activity_not_trace`, `test_F11_surface_meta_dims_retired_from_features`, `test_F12_pooled_chroma_both_paths_and_estimator_deleted`
- `tests/test_commitD_tracked_frames.py`: `test_F15_antipodal_midpoint_perpendicular_slerp`, `test_F15_directed_frame_continuous_in_coherence`, `test_F17_frame_prior_blends_and_provenance_reported`, `test_F17_objectness_excludes_dense_samples_on_cluttered_border`, `test_F24_border_gate_hysteresis_band`, `test_drift_cap_stales_teleporting_tracks`
- `tests/test_commitE_ownership_vectors.py`: `test_F21_chord_test_classifies_canonical_geometry`, `test_F21_figure_weight_vector_projection`, `test_F21_graph_flags_aggregates_owner_vector`, `test_F21_place_vec_roundtrip_and_legacy_fallback`, `test_F21_v2_emit_appends_owner_direction_slots`
- `tests/test_commitF_calibration.py`: `test_F_scale_table_invariants`, `test_F_scales_refit_values`, `test_F_temperatures_refit_values`, `test_F_uniform_view_emits_zero_step_edges`
- `tests/test_dorsal_seam_cut.py`: `test_hinge_link_overrides_seam_cut_for_that_pair_only`, `test_legacy_none_parity`, `test_seam_cut_stops_blind_merge_and_tags_provenance`, `test_seam_cut_validation`, `test_seam_keep_vote_cannot_create_or_remove_links`, `test_singleton_fragment_preserved_only_when_opted_in`, `test_spatial_singleton_fragment_tagged_under_preserve`
- `tests/test_extended_representations.py`: `test_append_only_old_slots_bit_identical`, `test_boundary_extended_coverage_abstention`, `test_boundary_extended_gabor_tied_to_support`, `test_boundary_extended_log_ratio_scale_invariant`, `test_boundary_extended_valid_col_gates_chroma_slots`, `test_boundary_log_ratio_matched_logopp_units`, `test_chroma_only_vs_lum_only_edge`, `test_chroma_share_material_vs_shadow`, `test_colour_axial_triple_fires_zero_gabor`, `test_colour_centre_surround_gated_by_valid_col`, `test_colour_dab_is_vector_norm_hue_rotation_counts`, `test_colour_edge_sided_contrast_slot60`, `test_colour_slot60_isoluminant_edge_fires`, `test_colour_slot60_lab_fallback_scaled`, `test_curvature_circle_vs_straight_edge`, `test_extended_slot_scale_floors`, `test_gabor_wavelengths_scale_below_r10`, `test_pooled_chroma_orientation_gates_invalid_sites`, `test_structure_annulus_valid_fraction_through_readouts_for`, `test_structure_extended_annulus_valid_fraction_counts_valid`, `test_structure_extended_histograms_sum_to_one`, `test_structure_extended_ring_landmark_floor`, `test_structure_extended_valid_col_gates_chroma_hists`, `test_structure_lum_hist_gates_by_valid`, `test_texture_phase_stripes_vs_ramp`
- `tests/test_graph_cache.py`: `test_graph_cache_normalizes_strided_pixels`, `test_graph_cache_reuses_identical_pixels_and_invalidates_inputs`, `test_graph_source_identity_ignores_matching_code`
- `tests/test_inspect_channels_truth.py`: `test_boundary_panel_draws_all_rings_at_sector_centers`, `test_panels_render_on_synthetic_pm`, `test_production_geometry_is_3_rings_8_sectors_at_centers`, `test_surface_panel_labels_actual_v1_slots`, `test_surface_readout_slot_mapping_anchor`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l13_amodal_metadata_only_and_gates`, `test_l13_flank_grade_dim0_is_luminance`, `test_l13_flank_tip_dim0_is_luminance_arithmetic_mean`, `test_l13_flank_tip_incoherent_values_do_not_abstain`, `test_l13_flank_tip_skipped_tip_member_keeps_all`, `test_l13_flank_tip_steps_back_one_member`, `test_l13_flat_flank_abstains_never_grade_one`, `test_l13_tangent_mismatch_rejects`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m36_audit_fixes.py`: `test_anchor_bands_are_disjoint_and_the_lookups_missed`, `test_anchor_bytes_numpy_scalar_is_the_same_bytes`, `test_chain_and_region_anchors_resolve_through_their_producer`, `test_circularity_moves_with_shape`, `test_endstopped_claims_mask_low_energy_channels`, `test_filters_handle_grayscale_and_rgba_shapes`, `test_identical_population_scores_one`, `test_image_area_comes_from_the_frame_shape`, `test_keypoint_variances_are_the_two_axes`, `test_observation_and_dense_field_accept_grayscale`, `test_regularity_is_periodicity_not_brightness_or_smoothness`, `test_roughness_is_normalised_entropy_not_var_times_100`, `test_texture_contrast_is_not_a_two_valued_slot`, `test_texture_richness_guards_absent_and_nonfinite_slots`
- `tests/test_m36_dense.py`: `test_b4_content_driven_on_fixtures`, `test_d3_class_is_registered_everywhere`, `test_d5_determinism_at_1_2_4_workers`, `test_textured_region_beats_smooth_in_one_image`
- `tests/test_m37_mission.py`: `test_b7b_colour_activity_sees_an_isoluminant_edge`, `test_d6_no_shipped_module_imports_the_harness`
- `tests/test_m37_populations.py`: `test_each_emitted_payload_satisfies_the_contract`, `test_each_layout_pairs_a_slot_with_an_axis_of_the_same_name`, `test_the_log_slot_names_the_emitters_own_bin`, `test_the_orientation_axis_is_the_registered_cycle`
- `tests/test_m38_b_fixes.py`: `test_an_isoluminant_boundary_is_a_wall`, `test_an_unmeasured_hue_is_a_flat_axis_not_bin_zero`, `test_the_field_reads_the_observation_colour`, `test_the_grey_is_bt709_on_linear_light`
- `tests/test_m38_f6_keypoints.py`: `test_a_blank_frame_emits_nothing`, `test_across_the_edge_is_tighter_than_along_it`, `test_the_floor_does_not_cost_a_real_image_a_keypoint`, `test_the_pair_is_two_numbers`, `test_the_variance_is_not_the_clip_and_has_more_than_one_value`
- `tests/test_m39b_fixes.py`: `test_2_a_self_comparison_is_one_whenever_one_axis_is_informative`, `test_2_an_all_flat_population_is_undefined_not_zero_and_not_one`, `test_2_every_caller_handles_undefined`, `test_6a_the_blob_scale_is_the_detection_scale`, `test_6c_the_grey_switch_defaults_to_linear_and_is_not_run`
- `tests/test_m40_fixes.py`: `test_6_axial_features_keeps_coherence`
- `tests/test_m42_node_rule.py`: `test_the_rule_charges_the_candidate_through_its_weak_side`
- `tests/test_m47_dense_vector.py`: `test_bin_index_average_would_have_said_the_opposite`
- `tests/test_m47_pooling.py`: `test_place_pool_is_registered_in_all_four_tables`, `test_population_builds_and_is_round_trippable`, `test_unregistered_class_is_not_compared`
- `tests/test_m48_illuminant.py`: `test_illuminant_selects_linear_light_not_encoded_luma`
- `tests/test_m53_part_a.py`: `test_a2_isoluminant_probe_chroma_vs_no_chroma`, `test_a4_surface_population_abstains_when_unmeasured`, `test_c3_texture_barrier_separates_orthogonal_gratings`
- `tests/test_m57_content_windows.py`: `test_the_dense_tier_emits_nothing_where_there_is_no_content`, `test_the_nodes_carry_their_own_windows_and_kinds`, `test_the_observation_has_no_lattice_nodes_and_no_unmeasured_boundary`, `test_the_texture_population_is_weighted_to_the_node`, `test_the_window_is_measured_from_the_content`
- `tests/test_m57_divisive_selective.py`: `test_an_orthogonal_orientation_barely_suppresses_an_isotropic_pool_suppresses_it_fully`, `test_the_divisor_at_a_channel_depends_on_where_the_activity_sits`, `test_the_scaling_of_the_response_depends_on_the_pool`, `test_the_two_arms_are_different_fields`, `test_the_two_arms_respond_differently_to_a_contrast_range`
- `tests/test_m57_endstop_strength.py`: `test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin`, `test_the_strength_the_lens_reports_is_continuous`, `test_two_sharpnesses_give_different_endstopped_signatures`
- `tests/test_m57_no_lattice.py`: `test_no_node_sits_on_the_lattice_at_any_frame_size`, `test_the_content_nodes_still_carry_colour_texture_and_boundary`, `test_the_lattice_and_its_constants_are_gone`, `test_the_node_count_follows_the_content_not_the_frame`
- `tests/test_m57_polarity_split.py`: `test_the_on_and_off_halves_are_separated_and_reach_the_class`, `test_the_reading_is_taken_at_the_subpixel_position`, `test_the_two_sides_of_a_stripe_have_opposite_polarity`
- `tests/test_m57_scale_invariance.py`: `test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size`, `test_the_endstopped_flank_length_scales_with_the_frame`, `test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size`
- `tests/test_m57_surface_hue.py`: `test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues`, `test_the_flank_reports_its_own_hue_and_the_hue_step`, `test_the_surface_hue_population_follows_the_measured_hue`
- `tests/test_m57_texture_colour_roles.py`: `test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role`, `test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role`, `test_the_two_roles_carry_their_own_class_and_unit_table`
- `tests/test_m58_chromatic_field.py`: `test_chroma_class_is_registered_separately`, `test_dense_field_arity_is_unchanged`
- `tests/test_m58_dead_slots.py`: `test_dlogsf_slot_is_signed_on_paper`, `test_dtheta_is_written_in_its_registered_span`, `test_the_emitter_writes_the_sign_the_slot_admits`, `test_the_slot_helper_can_produce_a_negative_value`
- `tests/test_m58_no_lattice.py`: `test_a_constant_frame_emits_no_dense_nodes`, `test_no_grid_arange_is_used_for_seeding`, `test_the_lattice_parameter_has_no_live_consumer`
- `tests/test_m60_p7_chroma.py`: `test_the_class_is_registered_with_the_kernel_it_will_be_compared_by`
- `tests/test_m60_part2b_orientation_family.py`: `test_a_lens_that_runs_and_emits_nothing_is_not_silently_healthy`, `test_a_segment_detection_yields_a_representative`, `test_representatives_are_one_per_anchor_and_prefer_the_polarised_family`, `test_segment_admission_is_not_a_blanket_acceptance`, `test_the_orientation_family_admits_every_class_the_lens_emits`, `test_the_ran_empty_record_names_the_kind_and_the_input_counts`
- `tests/test_m60c_c4_abstain.py`: `test_a_real_turn_is_still_measured`, `test_an_empty_turn_is_absent_not_the_median_level`, `test_the_slot_count_is_unchanged`
- `tests/test_m60c_c5_curvecomplex.py`: `test_the_anchor_is_unwrapped_from_the_role_tuple`
- `tests/test_m60c_contour_units.py`: `test_a_half_cycle_jump_is_not_a_corner`, `test_a_sharp_corner_is_counted`, `test_a_straight_chain_records_no_corner`, `test_the_corner_count_varies_with_shape`, `test_the_threshold_is_a_fraction_of_pi_not_a_fraction_of_a_count`
- `tests/test_m62_absent.py`: `test_canonical_curvature_allzero_splats_absent`, `test_canonical_curvature_empty_returns_absent`, `test_canonical_curvature_measured_slot_is_not_absent`, `test_null_reader_skips_absent_slots`
- `tests/test_m62_r1g_reader.py`: `test_absent_slots_are_skipped`, `test_circular_wrap_reduces_distance`, `test_pair_null_handles_different_node_counts`, `test_range_normalisation_widens_tolerance`, `test_reader_matches_kernel_formula`
- `tests/test_m63_audit_defects.py`: `test_m4_paired_ci_sign_convention`
- `tests/test_m63_d14_elongation_arm.py`: `test_unmeasured_elongation_preserves_peak_with_absent_slot`
- `tests/test_m63_d15_curve_edge_strength.py`: `test_fresh_edge_with_pending_signal_links_the_chain`
- `tests/test_m63_d16_illusory_class.py`: `test_endstopped_and_illusory_theta_share_slot_index_today`, `test_illusory_pairing_reads_endstopped_class_for_input_theta`
- `tests/test_m63_d17_polarity.py`: `test_mixed_type_anchor_keys_do_not_raise`, `test_no_duplicate_anchor_polarity_call`
- `tests/test_m63_d1_paired_ci.py`: `test_paired_ci_is_mean_b_minus_a`, `test_rule1_place_effect_direction`, `test_rule2_clique_effect_positive_when_clique_wins`
- `tests/test_m63_d21_chromatic_winner.py`: `test_symmetric_mask_selects_correct_winner`
- `tests/test_m63_p0_chroma_wiring.py`: `test_chroma_credit_combined_with_luminance`
- `tests/test_m64_phase2_2_chroma_polarity.py`: `test_polarity_uses_rich_summary_before_field`
- `tests/test_m64_phase2_3_edge_slots_curve.py`: `test_curvature_chord_none_when_same_point`, `test_curve_complex_absent_members_excluded`, `test_curve_complex_all_absent_position_abstains`, `test_curve_complex_source_excludes_absent_in_max`, `test_derived_circular_radian_range_keeps_radians`, `test_derived_circular_slot_bin_count_metadata`, `test_derived_slots_quantise_correctly`, `test_derived_slots_registered_from_constitutional_ranges`, `test_orientation_texture_rich_left_unregistered`
- `tests/test_m64c_c5_mask_isolation.py`: `test_no_production_module_reads_masks`
- `tests/test_m70_audit_fixes.py`: `test_aniso_params_rejects_bool_components`, `test_batch3_bag_channel_weights`, `test_batch3_boundary_upgrades`, `test_batch3_build_place_map_hooks`, `test_batch3_continuity_and_correspondence_hooks`, `test_batch3_continuity_knn_and_missing_edges`, `test_batch3_retrieval_and_pooling`, `test_border_ownership_edge_emits_opposite_signs_only`, `test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance`, `test_dense_field_cache_invalidates_same_path_rewrite`, `test_depth_frame_roundtrip_and_mixed_frame_rejection`, `test_epipolar_band_width_scales_to_map_b_pixels`, `test_estimate_orthographic_pose_tilted_planar_regression`, `test_estimate_orthographic_pose_vertical_plane_regression`, `test_extra_agreement_dtheta_wrap_and_signed_border_own`, `test_extract_motifs_frame_aligned_bearings`, `test_fit_evidence_drops_nonfinite_rows`, `test_item2_hungarian_c_out_validation_and_no_drop`, `test_item2_rel_holdout_guard`, `test_item4_continuity_knn_duplicate_anchors_zero_self_loops`, `test_item6_surface_lum_only_dark_background_guard`, `test_modulation_rejects_nonfinite_confidence`, `test_parallax_parallel_flow_admits_near_zero_negative_rho`, `test_place_bool_and_observable_depth_contract`, `test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts`, `test_place_channel_scores_and_discrimination_run`, `test_refine_stable_ties_and_edge_denominators`, `test_reliability_rejects_nonfinite_auc`, `test_reliability_requires_every_channel`, `test_score_colour_query_weights_sliced_to_features`, `test_score_zero_agreement_edge_counts_evaluated`, `test_structure_mirror_sector_reflection_mapping`, `test_veto_weights_preserve_mean_and_all_veto_abstains`
- `tests/test_m70_calibration.py`: `test_loo_fit_excludes_held_out_pairs`, `test_loo_over_all_21_produces_curves_for_each`, `test_nonzero_chance_is_rejected_at_construction`, `test_pure_tail_bins_keep_smoothed_log_odds`, `test_score_is_non_decreasing_on_dense_grid`, `test_signal_fit_keeps_chance_exactly_zero`, `test_stale_code_digest_refuses_load`, `test_support_is_audit_only_and_score_never_floors`, `test_support_is_recorded_per_bin_and_curve_has_signal`, `test_zero_signal_same_only_is_exact_neutral`
- `tests/test_m70_continuity.py`: `test_kind_vocabularies_are_pairwise_disjoint`
- `tests/test_m70_contracts.py`: `test_channel_geometry_rejects_foreign_place_ids_and_channels`, `test_contract_round_trips_through_dict_and_json`, `test_contracts_are_frozen`, `test_evidence_contract_and_calibration_floor`, `test_geometry_edge_applies_the_directed_frame_rule_to_bearing`, `test_m70_code_digest_moves_with_package_bytes`, `test_map_provenance_is_narrow_and_kind_checked`, `test_place_normalizes_angles_without_folding_to_undirected_pi`, `test_provenance_carries_source_and_settings_digests_and_verify_refuses_stale`, `test_readouts_keep_four_separable_slots`, `test_schema_mismatch_is_refused`, `test_shared_alignment_contract`, `test_shared_place_ids_gate_accepts_identical_sets_and_names_the_diff`
- `tests/test_m70_correspondence.py`: `test_absolute_colour_shift_preserves_ranking`, `test_bearing_agreement_wraps_at_the_2pi_seam`, `test_coverage_penalty_caps_lucky_pairs`, `test_struct_floor_damps_the_collapse_but_not_a_mid_value`, `test_typed_edge_agreement_rules`
- `tests/test_m70_frontend_isolation.py`: `test_constancy_is_stored_and_used_by_colour_edges`, `test_dense_cache_keys_only_dense_settings`, `test_dense_frontend_uses_linear_opponents_and_reflected_borders`, `test_grey_world_keeps_linear_channel_ratios_at_highlights`, `test_image_to_segregated_structural_match_in_clean_process`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_m70_pack1.py`: `test_abstentions`, `test_affine_report_roundtrip_edge`, `test_affine_shear`, `test_affine_twist`, `test_bundle`, `test_capped_weights`, `test_contours`, `test_contracts`, `test_depths`, `test_distinct_objects`, `test_dorsal_fixes`, `test_ior_firewall_and_local_geometry`, `test_knob`, `test_projection`, `test_proposals_and_fallback`, `test_small_gallery`, `test_socket`, `test_stage1_metric`
- `tests/test_m70_pack1_upgrades.py`: `test_conf_bit_identical_under_recomputed_readout_weights`, `test_conf_independent_of_edge_weight_mode`, `test_conf_neutral_without_edges`, `test_lift_sets_observable_z_only_when_measured`, `test_match_pair_conf_geometry_is_readout_independent_on_fixed_correspondence`, `test_match_pair_exports_raw_affine_and_uniqueness_margin`, `test_match_pair_rejects_bad_rel_knob_values`, `test_orbit_depth_alignment_scale_is_informational_only`, `test_orbit_depth_planar_foreshortening_adds_no_false_error`, `test_orbit_depth_rigidity_drift_widens_sigma_z`, `test_orbit_depth_sigma_z_uses_hypot_over_s_not_s_squared`, `test_place_observable_z_default_and_backward_roundtrip`, `test_query_weights_same_scheme_reliabilities_accepted`, `test_query_weights_uniform_reliability_isolates_spread`, `test_query_weights_veto_below_chance_is_experimental`, `test_relational_term_default_uses_full_pair_set`, `test_relational_term_pools_mean_trimmed_median`, `test_relational_term_use_warp_toggle`, `test_struct_floor_toggle`
- `tests/test_m70_part2c.py`: `test_agreement_matrices_metadata_never_enters_distance`, `test_bearing_tol_tightened`, `test_pair_topology_per_channel_averaging`, `test_place_channel_scores_and_place_feature_ignore_metadata`, `test_pooled_tensor_coherent_field`, `test_pooled_tensor_isotropic_noise_low_coherence`, `test_pooled_tensor_zero_field_and_edge_window`, `test_query_self_edge_weights_use_breadth_not_count`, `test_query_self_feat_weights_stop_rewarding_jitter_dims`, `test_query_self_weights_coherence_gate`, `test_slice_feature_rows_widths`, `test_typed_structure_is_continuity_only`, `test_vs_channel_similarity_ignores_metadata_slots`
- `tests/test_m70_placemap.py`: `test_bilinear_sample_is_exact_on_ramps_and_constants`, `test_border_illuminant_mask_excludes_saturated_dark`, `test_chroma_and_fold_slots_are_circularly_encoded`, `test_constancy_unified_m70_v3_clipped_border_robust`, `test_coverage_and_count_variation_math`, `test_directed_frame_is_radial_and_never_mod_pi`, `test_directed_frame_prefers_coherent_polarity_near_the_centroid`, `test_object_frame_is_median_based_and_robust`, `test_polar_offsets_are_rings_by_sectors_in_the_directed_frame`, `test_readout_dims_and_scales_are_pinned`, `test_rgb_to_lab_known_values`
- `tests/test_m70_retrieval.py`: `test_divisive_normalize_is_order_preserving_and_cohort_relative`, `test_pre_gate_ranks_the_true_candidate_first`, `test_soft_pool_is_a_smooth_max_not_a_linear_graph_average`
- `tests/test_m70_stress_clutter.py`: `test_bundle_fixed_summary_and_frames`, `test_bundle_freshness_and_views`, `test_centroid_shift_miss_rate`, `test_common_fate_socket_cases`, `test_diagnostics_affine_differential`, `test_diagnostics_pre_gate_differential`, `test_extreme_aspect_ratio`, `test_heavy_clutter_centroid`, `test_illumination_gradient_and_occlusion`, `test_ior_distractor_loop_and_firewall`, `test_knob_adversarial_and_stack_guard`, `test_metrics_summary`, `test_outlier_depth_sensitivity_and_guard`, `test_query_cohort_scaling`, `test_query_view_imbalance_and_extremes`, `test_query_weight_fuzz_1000`, `test_robustness_determinism_and_speed`, `test_salience_targeted_fixes`, `test_speckle_does_not_steal_slots`
- `tests/test_m70_v23_synthetic.py`: `test_block_a_fitted_scale_literals_survive_floor_application`, `test_block_d_displaced_counterpart_found_by_union_best_not_local`, `test_block_d_match_pair_exposes_assignment_diagnostics`, `test_block_e_coverage_aware_stats_and_relational_without_edges`, `test_block_f_adjacent_pose_bins_agree_and_disjoint_conflict`, `test_block_f_unpruned_proposals_reach_per_channel_diagnostic`
- `tests/test_m70_v2_e2e_synthetic.py`: `test_e2e_synthetic_image_chain`
- `tests/test_m70_v2_synthetic.py`: `test_border_ownership_opposite_detections_cancel_to_zero`, `test_channel_similarity_and_modulation_are_bounded_and_monotone`, `test_coarse_gate_region_restricts_query_places`, `test_coarse_gate_ties_are_deterministic`, `test_continuity_emit_mode_validates_and_hard_is_default`, `test_edge_similarity_weights_and_co_present_signal`, `test_edge_terms_are_real_four_component_dict_not_composite_label`, `test_every_m70_module_is_covered_by_the_code_digest`, `test_explicit_vsim_mode_overrides_learned_static_profile_mode`, `test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object`, `test_fit_edge_parameters_prefers_discriminative_term`, `test_fit_edge_parameters_zero_signal_and_low_support_uniform`, `test_fovea_region_isolates_frame_scale_and_summary`, `test_geometry_only_edge_weights_and_co_presence_are_selectable`, `test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts`, `test_independent_per_channel_vote_unaffected_by_vetoing_channels`, `test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic`, `test_missing_edge_rows_do_not_poison_geometric_edge_terms`, `test_per_channel_voting_converges_to_one_shared_alignment`, `test_readouts_for_rejects_mismatched_nodes_and_dense_pts`, `test_refine_rollback_keeps_pairs_and_affine_in_sync`, `test_robust_affine_downweights_outliers_and_bounds_reject`, `test_signed_border_ownership_flips_with_figure_side`, `test_soft_edge_kind_compat_and_modes`, `test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact`, `test_variable_similarity_is_bounded_and_shrinks_toward_uniform`, `test_variable_similarity_low_support_and_zero_signal_return_uniform`, `test_vote_conflict_metric_behaves_sensibly`, `test_vsim_outputs_exposed_separately_and_raw_node_untouched`
- `tests/test_m70_v2_v21_synthetic.py`: `test_bilateral_symmetry_fires_on_mirrored_points`, `test_chamfer_distance_per_dim_kernel_and_legacy_selectable`, `test_cocircular_curvature_sign_separates_c_and_s_curves`, `test_collinear_requires_both_endpoints_aligned`, `test_flat_patch_emits_no_spurious_boundary_edges`, `test_geometry_only_weight_corner_turn_keeps_half_weight_at_90deg`, `test_isophote_curvature_distinguishes_curved_contour_and_flat_ramp`, `test_opponent_deadband_and_part_offset_survival`, `test_roughness_floor_and_count_one_isotropy_shrink`, `test_single_outlier_dim_does_not_collapse_channel`, `test_uniform_tiny_noise_emits_zero_step_kinds`
- `tests/test_m70_v2_v21_upgrades_synthetic.py`: `test_bend_sign_zero_is_neutral_not_c_curve`, `test_coarse_colour_dims_are_written_for_low_frequency_stability`, `test_colour_anchor_lab_slice_excludes_coarse_dims`, `test_comb_geometric_mean_vetoes_one_collapsed_channel`, `test_edge_reciprocity_cue_is_soft_in_extra_agreement`, `test_frame_angle_blend_has_no_180_degree_jump_at_r_norm_012`, `test_junction_type_split_distinguishes_T_from_3d_vertices`
- `tests/test_m70_v2_v22_synthetic.py`: `test_bilateral_symmetry_accepts_mirror_and_rejects_point_reflection`, `test_channel_distinct_selection_priorities_and_jaccard_diagnostic`, `test_collinear_emitter_weight_matches_geometry_only_weight`, `test_curvature_is_gated_by_gradient_magnitude_floor`, `test_estimate_mirror_axis_prefers_vertical_on_wide_bilateral_shape`, `test_estimated_mirror_axis_reflects_principal_orientation`, `test_flags_use_saturated_presence_not_fraction_of_all_nodes`, `test_long_range_part_offset_survives_weight_floor_and_structure_bands`, `test_oriented_energy_histogram_bins_and_slots`, `test_sidecar_detections_feed_flags_in_readouts`, `test_sidecar_positions_are_read_without_touching_anchor_of_node`, `test_stale_sidecar_ids_without_signature_are_skipped`, `test_step_weights_use_strength_and_gap_not_endpoint_agreement`, `test_structure_slot3_is_local_landmark_density_not_local_extent`, `test_surface_shading_gradient_magnitude_and_directed_frame`, `test_termination_kind_is_in_disjoint_vocabulary_and_weight`, `test_v_shape_is_rejected_by_mutual_tangent_alignment`
- `tests/test_m70_wiring_smoke.py`: `test_adapter_foveated_center_and_channel_mask`, `test_dorsal_geometry_edge_schema_matches_repo`, `test_pack1_end_to_end_smoke`
- `tests/test_new_cues.py`: `test_build_2d`, `test_common_fate_pause_holds`, `test_ego_gate_unblocks_parallax_map_build`, `test_ego_regimes`, `test_form_cues_segregated`, `test_fusion_conflict_and_ablation`, `test_looming`, `test_occlusion_and_accretion`, `test_ordinal_pairs_populated_and_ablated`, `test_parallax_order_and_yaw_ambiguity`, `test_ref2d_refresh_on_overlap_drop`, `test_rigidity_2d`, `test_track_mask_and_split`
- `tests/test_p6ext.py`: `test_ego_static`, `test_lifecycle_and_liveness`, `test_polarity_separates_legs_from_spokes`, `test_pose_fit_recovers_rotation`, `test_rigid_vs_hinge`, `test_sparse_deformation_follows_translation`, `test_stage0b_recovers_known_slope`, `test_static_camera_moving_lid_reaches_l5`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_periodic_wall_separation.py`: `test_default_off_exports_none_and_bitidentical`, `test_figure_mask_identical_with_suppression_separated`, `test_isolated_step_untouched`, `test_legacy_layers_without_raw_fallback`, `test_suppressed_exports_raw_bitidentical_to_off`, `test_wall_evidence_raw_equals_off_typed_demoted`
- `tests/test_phaseB_figure.py`: `test_b3_fallback_excludes_neutral_abstain`, `test_disputed_head_admitted_by_enclosure_witness`, `test_disputed_witness_border_abstain_is_neutral`, `test_enclosure_abstains_at_frame_borders`, `test_fb_consistency_abstains_motion`, `test_motion_valid_mask_distinguishes_abstain`, `test_periodic_suppression_synthetic_and_default_off`, `test_phaseD_white_skip_and_stats_flush`, `test_phaseD_xray_harness_titles_axes_white`, `test_thin_ridge_assign_no_isotropic_widening`, `test_wall_blocks_disputed_head`, `test_xray_figure_panel_renders_runner_region`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_phaseE_bootstrap.py`: `test_bc_option_a_ratio_separates_shape_over_scale`, `test_bc_option_b_floor_abstains_dim_pairs`, `test_bc_ratio_basics`, `test_exact_budget_large_n_matches_quantile_approx`, `test_exact_budget_small_n_reconciles_test_boundary`, `test_option_b_at_least_as_wide_as_a`, `test_stem_prefixed_rec_keys_distinct`
- `tests/test_postH_fixup.py`: `test_adjacency_scale_relative_threshold`, `test_boundary_reserves_contours_not_termination`, `test_cocircular_chord_guard_rejects_parallel_tangents`, `test_cocircular_mutual_arc_with_cues_present`, `test_cocircular_sameside_arc_needs_curvature_corroboration`, `test_flat_solid_colour_step_fires_flat_noise_silent`, `test_pipeline_containment_candidates_below_045`, `test_pipeline_solid_flat_colour_halves_step`, `test_reserve_loop_respects_used_neighbours`, `test_structure_enclosure_below_045_emits_containment`, `test_structure_typed_reserves_skip_used_neighbour`
- `tests/test_remediationCfold_gate.py`: `test_flat_view_emits_zero_fold_edges`, `test_fold_emission_is_gated_far_below_raw_activity_rate`
- `tests/test_remediationF25_F28.py`: `test_colour_step_floor_is_documented_minimum`, `test_containment_requires_actual_enclosure`, `test_contour_recall_preserved_on_chart_and_cat1`, `test_corner_junction_cues_survive_selection_on_chart`, `test_flat_grey_noise_emits_zero_edges`, `test_geometric_pair_also_emits_corner_and_junction_cues`, `test_long_range_tag_only_on_genuinely_far_pairs`, `test_mirror_axis_abstains_on_circular_cloud`, `test_pooled_tensor_absolute_energy_floor`, `test_surface_local_cap_mirrors_colour`, `test_unique_neighbour_selection_and_reserves`
- `tests/test_remediationF9_validity.py`: `test_agr_all_invalid_rows_abstain_gap2`, `test_all_invalid_pair_no_photo_agreement_gap2`, `test_dim_agreement_below_coverage_floor_abstains`, `test_dim_agreement_disjoint_masks_abstain`, `test_dim_agreement_joint_dims_only`, `test_dim_agreement_legacy_bit_identical_without_masks`, `test_flat_noise_slots_abstain_e2e`, `test_readout_valid_masks_roundtrip_and_legacy`, `test_textured_slots_stay_alive_e2e`
- `tests/test_remediationG2_cleanup.py`: `test_coverage_fill_param_removed`, `test_dead_symbols_gone`, `test_geometry_aliases_are_the_promoted_bodies`, `test_in_region_disk_semantics`, `test_normalize_once_matches_per_pair_scores`, `test_pooled_tensor_uses_shared_tail`, `test_structure_tensor_stats_array_parity`, `test_structure_tensor_stats_scalar_parity`, `test_wrap_semantics_preserved`
- `tests/test_remediationR1_readouts.py`: `test_R1_F15_sweep_continuous_antipodal_and_generic`, `test_R1_F16_den_floor_rejects_flat_noise`, `test_R1_F16_slot51_sign_matches_slot27_both_contrasts`, `test_R1_F23_graph_flags_dedup_signature_sidecar`
- `tests/test_remediationR2_f21_serial.py`: `test_R2_chord_test_symmetric_no_orthogonal_false_fire`, `test_R2_continuity_dist_extent_gapn_support`, `test_R2_graph_flags_vec_denominator_vec_only`, `test_R2_place_figure_weight_uniform_clip_and_abstain`, `test_R2_placemap_serialization_roundtrip`, `test_R2_v2_zero_signed_emits_zero_vector`
- `tests/test_remediationR3_validity_flags.py`: `test_f10_dorsal_occlusion_reads_readout_slots`, `test_f10_inspect_flags_from_readout_slots`, `test_f20_coarse_chroma_masked`, `test_f20_shade_gradient_abstains_deep_invalid`, `test_f6_border_inlier_abstains_without_valid_pixels`, `test_f6_figure_weight_map_valid_only_border`
- `tests/test_remediationU4_pool_soft.py`: `test_defaults_are_area_and_soft`, `test_sample_area_is_circular_disk_not_box`, `test_soft_binning_continuous_across_bin_edge`, `test_soft_binning_wraps_at_seam`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_tracking_identity_commit2.py`: `test_bg_identity_kd_fallback_degrades_with_drift`, `test_bg_identity_persistent_ids_exact`, `test_lktracks_cap_raised_to_enrollment`, `test_runner_bg_ids_contract_and_glue`
- `tests/test_upgrade3_tensor_frame_decision.py`: `test_shipped_frame_has_no_tensor_slot`, `test_tensor_frame_modes_do_not_exist`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z4_flags.py`: `test_cf_smoothing_pulls_isolated_mover`, `test_local_ordinal_locality_gate`, `test_motion_gate_off_is_legacy_passthrough`, `test_motion_gate_region_and_disjoint_rejection`, `test_ref2d_population_admits_new_tracks_without_refresh`, `test_ref2d_population_retires_stale_tracks`, `test_robust_fg_keep_dominant_cluster`, `test_robust_fg_keep_small_or_connected`, `test_z4_flags_default_off`, `test_z4_flags_opt_in`
- `tests/test_z5_fixes.py`: `test_amodal_swallowed_legacy_fires_additive`, `test_bilateral_typed_suppresses_part_offset`, `test_colour_local_threshold_emits_steps`, `test_colour_local_threshold_uniform_view_stays_silent`, `test_colour_step_mode_validated`, `test_containment_typed_suppresses_part_offset`, `test_coverage_fill_reaches_low_texture_region`, `test_mem_coast_holds_when_memory_matches`, `test_mem_coast_relaxes_on_false_lock`, `test_mem_occlusion_relaxes_and_empty_abstains`, `test_mem_off_and_no_ref_abstain`, `test_mem_proposal_rejected_on_false_lock`, `test_mem_small_object_synthetic`, `test_structure_selection_reserves_typed_kinds`, `test_support_radius_pin_honored_and_validated`, `test_z5_flag_removed`
- `tests/test_z6_attention.py`: `test_common_fate_border_outlier_cluster_split`, `test_config_carries_all_thresholds`, `test_false_lock_rejection_margin_and_antipoison`, `test_noncat_synthetic_object`, `test_occlusion_and_departure_honest`, `test_pause_hold_multicue_with_one_cue_abstention`, `test_pose_keyframe_admitted_then_holds`, `test_runner_memory_expansion_widens_seed_region`, `test_single_cue_corruption_cannot_flip_decision`
- `tests/test_z7a_consensus.py`: `test_consensus_bitwise_deterministic`, `test_eval_script_pins_cv2_single_thread`, `test_flat_frame_is_honest_zero`, `test_greyscale_abstains_on_colour`, `test_interior_reflectance_stripe_preserved_in_B`, `test_isoluminant_colour_only_preserved`, `test_motion_only_observable_and_honest_abstention`, `test_multi_cue_stronger_than_single_cue`, `test_shadow_not_upgraded_at_centreline`, `test_texture_only_at_matched_mean_and_hue`, `test_typed_errors_only`, `test_unscorable_anchor_weak_keyframe_abstains_not_relaxes`, `test_unseen_object_typed_ring_empty_interior`
- `tests/test_z7b_figure.py`: `test_abstain_band_borderline_and_default_off`, `test_activity_col_isoluminant_centreline`, `test_brown_on_blue_silhouette_typed_at_centreline`, `test_figure_unites_moving_head_still_torso`, `test_flat_empty_honest_abstention_and_typed_errors`, `test_flat_field_all_none_and_motion_abstains`, `test_greyscale_figure_seals_step`, `test_interior_stripe_filled_in_f_preserved_in_b`, `test_parallax_seals_and_abstains_honestly`, `test_place_capture_and_bbox`, `test_same_colour_different_texture_separates`, `test_shadow_centreline_is_luminance_only`
- `tests/test_z7c_reconcile.py`: `test_abstain_band_borderline_z7c`, `test_act_col_brown_on_blue_and_isoluminant`, `test_depth_order_near_is_not_figure`, `test_interior_field_dense_act_col_barrier`, `test_moving_head_still_torso_united_stripe_in_f_not_b`, `test_noncat_object_and_empty_scene_abstention`, `test_parallax_unobservable_and_invalid_inputs_abstain`, `test_shadow_hue_change_fails_part1`, `test_shadow_pure_cast_shadow_passes_both_parts`, `test_shadow_specular_highlight_and_flat`, `test_shadow_textured_dark_material_fails_part2`
- `tests/test_z7d_enclosure_seeding.py`: `test_filter_seed_points_appearance_gate_and_abstentions`, `test_filter_seed_points_enclosure_gate_stops_poisoned_belief`, `test_filter_seed_points_rejects_off_object_distractors`, `test_fuse_gain_no_flood_when_consistency_negative`, `test_fuse_gain_vectorised_matches_scalar_reference`, `test_near_not_figure_regression`, `test_shadow_two_part_regressions`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z7h_fixes.py`: `test_build_figure_precomputed_enclosure_bit_parity`, `test_colour_prototype_requires_two_valid_rows`, `test_runner_enclosure_exactly_once`, `test_screened_poisson_probe_table`, `test_temporal_validation_empty_clears_prob_and_ownership`
- `tests/test_z8a1_fixes.py`: `test_z8a1_1_gyro_witness_recovers_correct_edges`, `test_z8a1_1_parallel_flow_abstains_without_gyro_witness`, `test_z8a1_1_translate_plus_yaw_centred_near_never_inverts`, `test_z8a1_2_common_fate_not_gated_on_drift_valid`, `test_z8a1_3_place_matching_uses_cur_xy`, `test_z8a1_4_visibility_nan_clamps_zero_and_stays_finite`, `test_z8a1_4_visibility_never_reduces_positive_llr`, `test_z8a1_6_border_app_absent_without_modes`, `test_z8a1_6_border_app_abstains_subject_fills_frame`, `test_z8a1_6_border_app_applies_at_plurality_share`, `test_z8a1_6_border_app_fallback_keeps_all_matching_subject`, `test_z8a1_6_border_app_rejects_dominant_border_seeds`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8b_phase2a.py`: `test_l2b_moving_disk_sealed_same_appearance`, `test_l2b_moving_tail_same_fur_not_sliced`, `test_l4_cast_shadow_allowance_crosses_when_lstd_ablated`, `test_l4_neutral_and_material_steps_stay_sealed`, `test_l4_smooth_ramp_walks_with_widened_drift`, `test_l5a_ramp_and_step_own_side_not_vetoed`, `test_l6a_ridge_flag_augments_without_flooding`, `test_l8_stays_unwired_after_flood_measurement`, `test_raw_specialist_maps_unmodified_by_build_figure`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint1.py`: `test_f11_abstained_colour_rows_do_not_inflate_richness`, `test_f11_all_abstained_colour_term_zero`, `test_f14_cf_weights_keyed_by_track_id_bounded`, `test_f1_collision_nearest_wins_loser_unassigned`, `test_f1_far_tracks_never_claim_cat_places`, `test_f2_no_live_ids_legacy_update_only`, `test_f2_prune_floored_at_place_min`, `test_f2_replenished_added_dead_pruned`, `test_f4_hold_still_expands`, `test_f4_veto_relax_abstain_never_expand`, `test_f7_2d_only_valid_map_is_liveness`, `test_f7_reinit_clears_session_state`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
- `tests/test_z95_checkpoint4.py`: `test_f15_winsorize_bounds_gross_outliers`, `test_f15_winsorize_preserves_hinge_power`, `test_founding_cohort_restriction`, `test_stage2_enroll_records_epoch`, `test_stage2_test_part_uses_founding_cohort_and_sigma_floor`
- `tests/test_z95_phaseA_cohort.py`: `test_founding_cohort_fold_cap`, `test_founding_cohort_numeric_epoch_order`, `test_full_coverage_cohort_not_extended`, `test_one_sided_founding_cohort_expands_for_coverage`
- `tests/test_z95_phaseA_sigma.py`: `test_reference_cov_uses_frozen_floor_not_live_sigma`, `test_sigma_floor_constant_value`
- `tests/test_z95_phaseA_widths.py`: `test_boundary17_legacy_weighting_unchanged`, `test_boundary58_flat_noise_jitter_suppressed`, `test_boundary58_structured_stays_rich`, `test_colour_pair_valid_v1_width_passes_all`, `test_colour_pair_valid_v2_stub_still_filters`, `test_colour_stripped_and_prototype_v1_identity`
- `tests/test_z9_phase2.py`: `test_ambiguous_split_abstains_empty_fg`, `test_featureless_border_refuses_promotion_new_module`, `test_reexport_identity`, `test_shaken_camera_twelve_still_points_dominant_wins`, `test_still_camera_keeps_strict_witnesses`, `test_z95_age1_pan_tracks_classified_bg_under_dominant`, `test_z95_age1_static_tracks_classified_bg`, `test_z95_ambiguous_abstains_empty_bg_contract`, `test_z95_fourteen_still_hundred_pan_dominant_bg`
- `tests/test_z9_phase3.py`: `test_fg_mask_from_box_clips_and_half_open`, `test_gate_caller_mask_gates_and_arms_seed`, `test_gate_caller_mask_gates_even_without_motion_flag`, `test_gate_no_mask_flag_off_legacy`, `test_prompted_box_converts_at_enrollment`, `test_prompted_mask_gates_build_and_freezes_inside_mask`, `test_unprompted_freeze_waits_for_fg_witness`
