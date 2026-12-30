### `matching/m70/salience.py:1-293`

```python
"""Spatial scheduling only. Accepts duck-typed PlaceMap and dorsal.Scene."""
from dataclasses import dataclass, replace
from math import hypot, isfinite
from types import MappingProxyType
from typing import Mapping
import numpy as np


def _layer(values, shape):
    a = np.array(values, float, copy=True)
    if a.shape != shape or not np.all((a >= 0) & (a <= 1)):
        raise ValueError('expected H x W values in [0,1]')
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class SoftSalienceMap:
    height: int
    width: int
    values: np.ndarray
    cue_layers: Mapping
    version: int = 1

    def __post_init__(self):
        shape = self.height, self.width
        if min(shape) < 1:
            raise ValueError('empty frame')
        object.__setattr__(self, 'values', _layer(self.values, shape))
        cues = {k: _layer(v, shape) for k, v in self.cue_layers.items()}
        object.__setattr__(self, 'cue_layers', MappingProxyType(cues))


def _blur(a, r):
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        s = np.pad(a, pad, mode='edge').cumsum(axis)
        pad[axis] = (1, 0)
        s = np.moveaxis(np.pad(s, pad), axis, 0)
        k = 2*r + 1
        a = np.moveaxis((s[k:] - s[:-k])/k, 0, axis)
    return a


def build_salience_map(image=None, *, cue_layers=None):
    """RGB or gray in [0,1] or [0,255]; alternatively normalized cues."""
    if (image is None) == (cue_layers is None):
        raise ValueError('provide either an image or contrast and contour maps')
    if image is not None:
        raw = np.asarray(image)
        if not np.issubdtype(raw.dtype, np.number):
            raise ValueError('invalid image')
        a = raw.astype(float)
        if not np.all((a >= 0) & (a <= 255)) or not a.size:
            raise ValueError('invalid image')
        # Integer images are always 0..255, even when max == 1 (dark uint8).
        if np.issubdtype(raw.dtype, np.integer) or a.max() > 1:
            a = a/255
        rgb = a.ndim == 3 and a.shape[-1] == 3
        if rgb:
            lin = np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)
            lum = lin @ [.2126, .7152, .0722]
            rg = lin[..., 0] - lin[..., 1]
            by = .5*(lin[..., 0] + lin[..., 1]) - lin[..., 2]
        elif a.ndim == 2:
            lum = a
        else:
            raise ValueError('expected gray or RGB')
        a = lum
        r = max(2, min(a.shape)//32)
        contrast = np.abs(a - _blur(a, 2*r))
        # Local edge density, biased toward the more conspicuous side.
        edge = np.hypot(np.diff(a, axis=0, prepend=a[:1]),
                        np.diff(a, axis=1, prepend=a[:, :1]))
        extra_cues = {}
        if rgb:
            rg_c = np.abs(rg - _blur(rg, 2*r))
            by_c = np.abs(by - _blur(by, 2*r))
            opp = np.hypot(rg_c, by_c)
            contrast = .5*contrast + .75*opp
            edge_opp = np.hypot(
                np.hypot(np.diff(rg, axis=0, prepend=rg[:1]),
                         np.diff(rg, axis=1, prepend=rg[:, :1])),
                np.hypot(np.diff(by, axis=0, prepend=by[:1]),
                         np.diff(by, axis=1, prepend=by[:, :1])))
            edge = np.hypot(edge, .75*edge_opp)
            extra_cues = dict(red_green=rg_c, blue_yellow=by_c)
        contour = _blur(edge, r) * (.5 + contrast)
        def unit(v):
            return np.clip(v/max(float(v.max()), .05), 0, 1)
        cue_layers = dict(contrast=unit(contrast), contour=unit(contour))
        for key, value in extra_cues.items():
            cue_layers[key] = unit(value)
    c, e = (np.asarray(cue_layers[k], float) for k in ('contrast', 'contour'))
    if c.ndim != 2 or c.shape != e.shape:
        raise ValueError('mismatched cues')
    return SoftSalienceMap(*c.shape, .4*c + .6*e, cue_layers)


@dataclass(frozen=True)
class AttentionCircle:
    circle_id: int
    center: tuple
    radius: float
    extent: float
    score: float
    cues: Mapping
    region: tuple
    fallback: bool


def _groups(mask):
    # Eight-connected support seeds; no image data are cropped.
    h, w = mask.shape
    flat = np.asarray(mask, bool).ravel().copy()
    for start in np.flatnonzero(flat):
        if not flat[start]:
            continue
        flat[start] = False
        stack = [int(start)]
        group = []
        while stack:
            k = stack.pop()
            group.append(k)
            y, x = divmod(k, w)
            for v in range(max(0, y-1), min(h, y+2)):
                base = v*w
                for u in range(max(0, x-1), min(w, x+2)):
                    idx = base + u
                    if flat[idx]:
                        flat[idx] = False
                        stack.append(idx)
        g = np.asarray(group, int)
        yield np.stack((g // w, g % w))


def propose_circles(smap, *, ior=None, max_circles=3, radius_scale=1.3,
                    min_sep_frac=.6, threshold=.2, min_area=5,
                    max_radius_frac=.5):
    """Extent is diameter. Radius is the weighted 95th-percentile support
    radius (matching ``circle_geometry``) times ``radius_scale``, with the
    final radius capped at ``max_radius_frac`` of ``hypot(H, W) / 2`` so one
    merged clutter blob cannot suppress others.

    Components smaller than ``min_area`` pixels are ignored (isolated speckle
    rejection; pass 0 to disable).  Optional ``ior`` reorders proposals by
    scoring on the damped map, while threshold/support stay on the undamped
    map so inhibited candidates are not erased.
    """
    if not (isinstance(max_circles, int) and 2 <= max_circles <= 5 and
            isfinite(radius_scale) and radius_scale > 0 and
            0 <= min_sep_frac <= 1 and 0 <= threshold <= 1 and
            isinstance(min_area, int) and min_area >= 0 and
            isfinite(max_radius_frac) and max_radius_frac > 0):
        raise ValueError('invalid circle settings')
    a = smap.values
    score_values = ior.apply(smap).values if ior is not None else a
    cap = max_radius_frac * hypot(smap.height, smap.width) / 2
    proposals = []
    for y, x in _groups((a >= threshold) & (a > 0)):
        if x.size < min_area:
            continue
        w = a[y, x]
        cx, cy = (float(np.average(t, weights=w)) for t in (x, y))
        d = np.hypot(x - cx, y - cy)
        order = d.argsort(kind='stable')
        sums = np.cumsum(w[order])
        idx = min(int(np.searchsorted(sums, .95*sums[-1])), len(order)-1)
        r = float(d[order[idx]])
        radius = min(radius_scale * r, float(cap))
        cues = {k: float(np.average(v[y, x], weights=w)) for k, v in smap.cue_layers.items()}
        cues['estimated_object_radius'] = r
        sw = score_values[y, x]
        score = float(.6*sw.max() + .4*np.average(sw, weights=w))
        proposals.append((-score, cy, cx, radius, cues))
    out = []
    for neg, y, x, r, cues in sorted(proposals, key=lambda t: t[:4]):
        if any(hypot(x-p.center[0], y-p.center[1]) < min_sep_frac*(r+p.radius)
               for p in out):
            continue
        out.append(AttentionCircle(len(out), (x, y), r, 2*r, -neg, cues, (x, y, 2*r), False))
        if len(out) == max_circles:
            break
    if not out:
        center = ((smap.width-1)/2, (smap.height-1)/2)
        d = hypot(smap.width, smap.height)
        out.append(AttentionCircle(0, center, d/2, d, float(a.max()), {}, (*center, d), True))
    return tuple(out)


@dataclass(frozen=True)
class IORState:
    """Explicit immutable cooldown. state = state.damp(smap, circle)."""
    factors: object = None

    def __post_init__(self):
        if self.factors is not None:
            a = np.asarray(self.factors)
            if a.ndim != 2 or np.any(a <= 0):
                raise ValueError('invalid cooldown')
            object.__setattr__(self, 'factors', _layer(a, a.shape))

    def _map(self, smap):
        if self.factors is None:
            return np.ones_like(smap.values)
        if self.factors.shape != smap.values.shape:
            raise ValueError('frame shape changed')
        return self.factors

    def damp(self, smap, circle, factor=.25):
        if not 0 < factor <= 1:
            raise ValueError('invalid inhibition')
        y, x = np.ogrid[:smap.height, :smap.width]
        cx, cy = circle.center
        mask = (x-cx)**2 + (y-cy)**2 <= circle.radius**2
        return IORState(np.maximum(np.finfo(float).tiny, self._map(smap)*np.where(mask, factor, 1.)))

    def recover(self, rate=.2):
        if not 0 < rate <= 1:
            raise ValueError('invalid recovery')
        return self if self.factors is None else IORState(self.factors + rate*(1-self.factors))

    def apply(self, smap):
        return replace(smap, values=smap.values*self._map(smap))


@dataclass(frozen=True)
class CircleGeometry:
    centroid: object
    extent: object
    support_radius: object
    member_place_ids: tuple
    observable: bool
    reason: str


def circle_geometry(pm, circle, smap=None):
    """Gaussian spatial taper, RMS support, weighted 95th-percentile diameter."""
    rows = []
    for p in pm.places:
        x, y = p.anchor
        d = hypot(x-circle.center[0], y-circle.center[1])
        if d > circle.radius:
            continue
        w = np.exp(-2*(d/circle.radius)**2)
        if smap is not None and not circle.fallback:
            i, j = round(y), round(x)
            if not (0 <= i < smap.height and 0 <= j < smap.width):
                continue
            w *= smap.values[i, j]
        if w > 0:
            rows.append((p.place_id, (x, y), w))
    if not rows:
        return CircleGeometry(None, None, None, (), False, 'no_support')
    ids, points, w = zip(*rows)
    center = np.average(points, axis=0, weights=w)
    d = np.linalg.norm(points-center, axis=1)
    order = d.argsort(kind='stable')
    sums = np.cumsum(np.asarray(w)[order])
    radius = d[order[np.searchsorted(sums, .95*sums[-1])]]
    if radius <= 0:
        return CircleGeometry(tuple(center), None, None, ids, False, 'degenerate_support')
    return CircleGeometry(tuple(center), float(2*radius), float(np.sqrt(np.average(d*d, weights=w))),
                          ids, True, 'ok')


def should_stop_early(verified_score, margin, *, pass_threshold, min_margin):
    return (all(v is not None and isfinite(v) for v in
                (verified_score, margin, pass_threshold, min_margin)) and
            verified_score >= pass_threshold and margin >= min_margin and margin > 0)


@dataclass(frozen=True)
class CommonFateSocket:
    place_ids: tuple
    flow_observable: bool
    coherence_by_id: Mapping
    hinge_place_ids: tuple
    reason: str

    @classmethod
    def from_scene(cls, scene=None):
        if scene is None:
            return cls((), False, MappingProxyType({}), (), 'static_no_motion')
        flows = scene.field.samples
        valid = {f.place_id: f.coherence for f in flows if f.state == 'measured'
                 and f.confidence > 0 and isfinite(f.coherence)}
        # Opposition endpoints are hinge candidates, not inferred joints.
        hinges = {i for e in scene.geometry.edges if e.kind == 'motion_opposition'
                  and e.a in valid and e.b in valid for i in (e.a, e.b)}
        return cls(tuple(f.place_id for f in flows), bool(valid), MappingProxyType(valid),
                   tuple(sorted(hinges)), 'ok' if valid else 'unobservable_flow')

```

### `matching/m70/variable_similarity.py:1-855`

```python
"""[M70 v2 / Requirements 5 & 6] Per-feature variable similarity.

Replaces the single fixed READOUT_SCALES / READOUT_TEMPERATURE pair and the
four crude raw-mean channel weights with a transparent, bounded, pure-NumPy
model:

* per-readout-dimension WEIGHT (non-negative, bounded) and TOLERANCE
  (positive, bounded) for all four channels (BOUNDARY 58, COLOUR 61,
  SURFACE 33, STRUCTURE 29; 181 total) and for the edge-geometry terms
  (``bearing``, ``distance_ratio``, ``co_present_frac``, ``extra``);
* regularized, dispersion-aware fitting (smoothed Cohen's d, shrunk toward
  uniform when support is low) -- fit ONLY on fit32 labelled pairs, with an
  object-level LOO-21 helper;
* zero-signal neutrality: too few objects, no same pairs, or no cross pairs
  returns the exact UNIFORM model;
* an explicit opt-in GLOBAL-STRUCTURE MODULATION whose scale is strictly
  bounded to ``[min_scale, max_scale]`` (default mode ``fixed`` leaves
  similarities untouched);
* reliability-aware, outlier-resistant channel fusion derived from fit32
  calibration statistics (never a hardcoded channel exemption).

This module is pure math + data: no images, no ETH-80 reads, no learning of
edge-kind classifiers, no per-view centering.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import CHANNELS
from matching.m70 import contracts as CT
from matching.m70.contracts import READOUT_DIMS, READOUT_TEMPERATURE

#: [Build F2] Fitted vsim profiles are versioned: a profile fitted on v1
#: dims must never silently read across versions.
#: [Build J / L1] validation is descriptor-version-aware: dims must match
#: the model's declared version EXACTLY (v1 58/60/33/29; the v2
#: descriptor is deleted); a bad length raises ValueError.
def _check_dims(channel: str, length: int, version: str) -> None:
    dims = CT.readout_dims_for(version)          # raises on unknown version
    if length == dims[channel]:
        return
    #: [1B.1] a feature-sliced vector (contracts.feature_dims) is
    #: also a valid input: metadata dims are excluded before the
    #: distance, never leaked into it.
    if version == "v1" and length == len(CT.feature_dims(channel)):
        return
    #: [1B.3] the cross-version ("v2") branch is deleted: only v1
    #: exists, and CT.readout_dims_for("v2") itself raises -- the old
    #: friendly message could never fire.  One mismatch error now.
    raise ValueError(
        "vsim %s length mismatch: got %d, expected %s (full) or %d "
        "(feature-sliced)" % (channel, length, dims[channel],
                              len(CT.feature_dims(channel))))


def _check_v1_dims(channel: str, length: int) -> None:
    _check_dims(channel, length, "v1")

__all__ = [
    "EDGE_TERMS", "FEATURE_LAYOUT", "VariableSimilarity", "default_params",
    "fit_variable_similarity", "fit_loo_variable_similarity",
    "channel_similarity", "similarity_from_mse", "edge_similarity",
    "modulation_scale",
    "modulate_similarity", "reliability_from_auc", "robust_fuse_channels",
    "fit_edge_kind_parameters", "fit_m70_similarity", "active_params",
    "EDGE_KINDS", "VSIM_MODES", "ACTIVE_VSIM_MODE", "VALID",
]

#: Edge-geometry terms with learned weight + tolerance.
EDGE_TERMS: Tuple[str, ...] = ("bearing", "distance_ratio", "co_present_frac",
                               "extra")
#: Canonical typed edge kinds from all four channel graphs.  A fitted model
#: may carry per-kind weights/tolerances; unknown kinds remain neutral 1.0.
EDGE_KINDS: Tuple[str, ...] = (
    "contour_collinear", "contour_cocircular", "parallel_edge",
    "corner_turn", "junction_link", "termination", "amodal_link",
    "border_ownership", "surface_fold", "adjacency", "containment",
    "part_offset", "bilateral_symmetry", "colour_smooth",
    "texture_consistent", "radial_layout",
)
#: Flat feature layout: stable names per dimension across all channels.
FEATURE_LAYOUT: Tuple[str, ...] = tuple(
    "%s:%d" % (ch, k) for ch in CHANNELS for k in range(READOUT_DIMS[ch])
)


def feature_layout_for(version: str = "v1") -> Tuple[str, ...]:
    """Flat per-dimension layout for one descriptor version [Build J/L1]."""
    dims = CT.readout_dims_for(version)
    return tuple("%s:%d" % (ch, k) for ch in CHANNELS
                 for k in range(dims[ch]))

#: Selectable similarity modes.  ``fixed`` is the shipped uniform/default
#: model; ``learned_static`` uses fitted weights/tolerances; ``structure_modulated``
#: multiplies by a bounded global-structure confidence scale.
VSIM_MODES: Tuple[str, ...] = ("fixed", "learned_static", "structure_modulated")
#: Active M70 path when a fitted profile is supplied: tolerance modulation
#: uses the independent geometry-only structural confidence.
ACTIVE_VSIM_MODE = "structure_modulated"
#: Support pseudo-count for smooth shrinkage of modulation toward scale 1.0.
MOD_SUPPORT_K: float = 8.0

#: Bounds that keep every learned quantity finite and interpretable.
WEIGHT_MIN = 0.0
WEIGHT_MAX = 4.0
TOL_MIN = 0.25
TOL_MAX = 4.0
CHANNEL_WEIGHT_MIN = 0.0
CHANNEL_WEIGHT_MAX = 4.0
#: Additive pseudo-count shrinkage of Cohen's d toward 0 (uniform prior).
SHRINK: float = 8.0
MIN_SUPPORT: int = 8
#: Bounded global-structure modulation window.
MOD_MIN_SCALE = 0.75
MOD_MAX_SCALE = 1.25


@dataclass(frozen=True)
class VariableSimilarity:
    """Bounded per-feature weights/tolerances + fusion + modulation knobs."""
    weights: Dict[str, Tuple[float, ...]]
    tolerances: Dict[str, Tuple[float, ...]]
    edge_weights: Tuple[float, ...]
    edge_tolerances: Tuple[float, ...]
    channel_weights: Dict[str, float]
    mode: str = "fixed"
    structure_gain: float = 0.0
    min_scale: float = MOD_MIN_SCALE
    max_scale: float = MOD_MAX_SCALE
    edge_kind_weights: Dict[str, float] = field(default_factory=dict)
    edge_kind_tolerances: Dict[str, float] = field(default_factory=dict)
    modulation_support_k: float = MOD_SUPPORT_K
    #: [Build J / L1] descriptor version this profile was fitted for.
    #: Default "v1" keeps every pre-J profile bit-identical.
    descriptor_version: str = "v1"

    def __post_init__(self) -> None:
        if self.mode not in VSIM_MODES:
            raise ValueError("vsim mode %r not in %r" % (self.mode, VSIM_MODES))
        object.__setattr__(self, "descriptor_version",
                           str(self.descriptor_version))
        CT.readout_dims_for(self.descriptor_version)   # fail loud if unknown
        for ch in CHANNELS:
            w = tuple(float(x) for x in self.weights[ch])
            t = tuple(float(x) for x in self.tolerances[ch])
            _check_dims(ch, len(w), self.descriptor_version)
            _check_dims(ch, len(t), self.descriptor_version)
            if any((not math.isfinite(x)) or x < WEIGHT_MIN or x > WEIGHT_MAX
                   for x in w) or any(
                       (not math.isfinite(x)) or x < TOL_MIN or x > TOL_MAX
                       for x in t):
                raise ValueError("vsim %s weights/tolerances out of bounds" % ch)
            object.__setattr__(self, "weights",
                               {**self.weights, ch: w})
            object.__setattr__(self, "tolerances",
                               {**self.tolerances, ch: t})
        ew = tuple(float(x) for x in self.edge_weights)
        et = tuple(float(x) for x in self.edge_tolerances)
        if len(ew) != len(EDGE_TERMS) or len(et) != len(EDGE_TERMS):
            raise ValueError("vsim edge vectors need %d terms"
                             % len(EDGE_TERMS))
        if any((not math.isfinite(x)) or x < WEIGHT_MIN or x > WEIGHT_MAX
               for x in ew) or any(
                   (not math.isfinite(x)) or x < TOL_MIN or x > TOL_MAX
                   for x in et):
            raise ValueError("vsim edge weights/tolerances out of bounds")
        object.__setattr__(self, "edge_weights", ew)
        object.__setattr__(self, "edge_tolerances", et)
        for ch in CHANNELS:
            v = float(self.channel_weights.get(ch, 1.0))
            if not math.isfinite(v) or not (
                    CHANNEL_WEIGHT_MIN <= v <= CHANNEL_WEIGHT_MAX):
                raise ValueError("vsim channel weight %s out of bounds" % ch)
        if not (0.0 < self.min_scale <= 1.0 <= self.max_scale):
            raise ValueError("vsim modulation bounds must bracket 1.0")
        ew_k = {str(k): float(v) for k, v in self.edge_kind_weights.items()}
        et_k = {str(k): float(v) for k, v in self.edge_kind_tolerances.items()}
        for name, table, lo, hi in (
                ("edge kind weight", ew_k, WEIGHT_MIN, WEIGHT_MAX),
                ("edge kind tolerance", et_k, TOL_MIN, TOL_MAX)):
            for k, v in table.items():
                if not k or (not math.isfinite(v)) or v < lo or v > hi:
                    raise ValueError("vsim %s %s out of bounds" % (name, k))
        if not math.isfinite(float(self.modulation_support_k)) or self.modulation_support_k < 0.0:
            raise ValueError("vsim modulation_support_k must be finite >= 0")
        object.__setattr__(self, "edge_kind_weights", ew_k)
        object.__setattr__(self, "edge_kind_tolerances", et_k)
        object.__setattr__(self, "modulation_support_k", float(self.modulation_support_k))

    def as_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "weights": {ch: list(self.weights[ch]) for ch in CHANNELS},
            "tolerances": {ch: list(self.tolerances[ch]) for ch in CHANNELS},
            "edge_weights": list(self.edge_weights),
            "edge_tolerances": list(self.edge_tolerances),
            "channel_weights": {ch: float(self.channel_weights[ch])
                                for ch in CHANNELS},
            "structure_gain": float(self.structure_gain),
            "min_scale": float(self.min_scale),
            "max_scale": float(self.max_scale),
            "edge_kind_weights": {str(k): float(v)
                                  for k, v in self.edge_kind_weights.items()},
            "edge_kind_tolerances": {str(k): float(v)
                                     for k, v in self.edge_kind_tolerances.items()},
            "modulation_support_k": float(self.modulation_support_k),
            "descriptor_version": str(self.descriptor_version),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "VariableSimilarity":
        return cls(
            weights={ch: tuple(float(x) for x in d["weights"][ch])
                     for ch in CHANNELS},           # type: ignore[index]
            tolerances={ch: tuple(float(x) for x in d["tolerances"][ch])
                        for ch in CHANNELS},        # type: ignore[index]
            edge_weights=tuple(float(x) for x in d["edge_weights"]),  # type: ignore[arg-type]
            edge_tolerances=tuple(float(x) for x in d["edge_tolerances"]),  # type: ignore[arg-type]
            channel_weights={ch: float(d["channel_weights"][ch])  # type: ignore[index]
                             for ch in CHANNELS},
            mode=str(d.get("mode", "fixed")),
            structure_gain=float(d.get("structure_gain", 0.0)),
            min_scale=float(d.get("min_scale", MOD_MIN_SCALE)),
            max_scale=float(d.get("max_scale", MOD_MAX_SCALE)),
            edge_kind_weights={str(k): float(v)
                               for k, v in dict(d.get("edge_kind_weights", {})).items()},
            edge_kind_tolerances={str(k): float(v)
                                  for k, v in dict(d.get("edge_kind_tolerances", {})).items()},
            modulation_support_k=float(d.get("modulation_support_k", MOD_SUPPORT_K)),
            descriptor_version=str(d.get("descriptor_version", "v1")),
        )


def default_params(descriptor_version: str = "v1") -> VariableSimilarity:
    """The uniform, neutral baseline (every weight 1, tolerance 1).

    [Build J / L1] version-parameterised (v1 dims since [Part 3];
    the v2 dims died with the v2 descriptor)."""
    dims = CT.readout_dims_for(descriptor_version)
    return VariableSimilarity(
        weights={ch: (1.0,) * dims[ch] for ch in CHANNELS},
        tolerances={ch: (1.0,) * dims[ch] for ch in CHANNELS},
        edge_weights=(1.0,) * len(EDGE_TERMS),
        edge_tolerances=(1.0,) * len(EDGE_TERMS),
        channel_weights={ch: 1.0 for ch in CHANNELS},
        descriptor_version=str(descriptor_version),
    )


def validity_mask(*, same: int, cross: int, n_objects: int,
                  min_support: int = MIN_SUPPORT) -> bool:
    """Zero-signal contract: both classes present + enough distinct objects."""
    return same > 0 and cross > 0 and n_objects >= int(min_support)


def _fit_block(x: np.ndarray, labels: np.ndarray, shrink: float,
               *, higher_is_more_similar: bool = True,
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothed Cohen's d per column -> bounded weights & tolerances.

    SIGN CONTRACT (asserted): the default input must be HIGHER-IS-MORE-
    SIMILAR (readout values / similarity scores).  A distance matrix such as
    ``feature_mse`` (LOWER same-pair value is more similar) MUST be passed
    with ``higher_is_more_similar=False``; otherwise informative distance
    columns would get low weights (silently inverted).  This is enforced
    explicitly, never guessed from values.

    d_j = (mean_same - mean_cross) / (pooled_std + eps), then shrunk by
    n_total / (n_total + shrink) so low-support columns stay near uniform.
    Weight = clip(1 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX) (zero when a feature
    separates the WRONG way); tolerance = clip(1 / (1 + max(d,0)), TOL_MIN,
    TOL_MAX): more discriminative features become less tolerant, never sharp
    beyond TOL_MIN.  Weights are normalised to mean 1 (uniform when all 0).
    """
    if not isinstance(higher_is_more_similar, bool):
        raise TypeError("higher_is_more_similar must be an explicit bool")
    s = x[labels]
    c = x[~labels]
    ms = s.mean(axis=0)
    mc = c.mean(axis=0)
    vs = s.var(axis=0)
    vc = c.var(axis=0)
    pooled = np.sqrt(0.5 * (vs + vc)) + 1e-6
    #: same pairs must score HIGHER on a similarity feature; for a distance
    #: matrix the sign is reversed explicitly by the caller.
    d = ((ms - mc) if higher_is_more_similar else (mc - ms)) / pooled
    n_tot = float(len(labels))
    d_shrunk = d * (n_tot / (n_tot + float(shrink)))
    w = np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX)
    tot = float(w.sum())
    if tot <= 1e-12:
        w = np.ones_like(w)
    else:
        #: [v2 fix] renormalize AFTER clipping, then rescale downward if the
        #: normalized vector exceeds WEIGHT_MAX -- relative weights survive
        #: and every entry stays inside [WEIGHT_MIN, WEIGHT_MAX].
        w = w * (w.size / tot)
        hi = float(w.max())
        if hi > WEIGHT_MAX:
            w = w * (WEIGHT_MAX / hi)
        w = np.clip(w, WEIGHT_MIN, WEIGHT_MAX)
    tol = np.clip(1.0 / (1.0 + np.maximum(d_shrunk, 0.0)),
                  TOL_MIN, TOL_MAX)
    return w, tol


def _infer_version_from_width(width: int,
                              descriptor_version: Optional[str]) -> str:
    """[Build J / L1] resolve the descriptor version for a feature matrix.

    Explicit version wins (and is validated against the width); otherwise
    the width must match exactly one version's total dim (v1: 134,
    v2: 59) -- ambiguous/bad widths raise ValueError, never guessed."""
    totals = {v: sum(CT.readout_dims_for(v).values())
              for v in CT.DESCRIPTOR_VERSIONS}
    if descriptor_version is not None:
        v = str(descriptor_version)
        if v not in totals:
            raise ValueError("unknown descriptor_version %r" % (v,))
        if int(width) != totals[v]:
            raise ValueError(
                "feature_matrix width %d != %s total %d"
                % (int(width), v, totals[v]))
        return v
    hits = [v for v, tot in totals.items() if int(width) == tot]
    if len(hits) != 1:
        raise ValueError(
            "feature_matrix width %d matches no descriptor version %r; "
            "pass descriptor_version explicitly" % (int(width), totals))
    return hits[0]


def fit_variable_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
        mode: str = "learned_static",
        channel_weights: Mapping[str, float] | None = None,
        structure_gain: float = 0.0,
        higher_is_more_similar: bool = True,
        descriptor_version: Optional[str] = None,
) -> VariableSimilarity:
    """Fit bounded per-feature weights/tolerances on labelled pairs.

    ``feature_matrix`` is (n_pairs, len(feature_layout_for(version))) and
    must follow the HIGHER-IS-MORE-SIMILAR sign contract; for a distance
    matrix like ``feature_mse`` pass ``higher_is_more_similar=False``
    explicitly.  Zero-signal / low-support input returns the exact
    default model FOR THAT VERSION.

    [Build J / L1] v1 input (136) fits by width inference or explicit
    ``descriptor_version="v1"`` ([Part 3]: the v2 width-59 path was
    deleted with v2).  The fit uses smoothed Cohen's d shrunk toward
    uniform.
    Callers fitting on FIT must supply same-instance positives and
    same-category-different-object (+ cross-category) negatives.
    """
    X = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float64))
    y = np.asarray(labels, dtype=bool)
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("feature_matrix shape %r incompatible with %d labels"
                         % (X.shape, y.size))
    version = _infer_version_from_width(int(X.shape[1]), descriptor_version)
    dims = CT.readout_dims_for(version)
    if y.size == 0 or not np.isfinite(X).all():
        return default_params(version)
    n_obj = len(set(objects))
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=n_obj, min_support=min_support):
        return default_params(version)
    weights: Dict[str, Tuple[float, ...]] = {}
    tol: Dict[str, Tuple[float, ...]] = {}
    off = 0
    for ch in CHANNELS:
        dim = dims[ch]
        w, t = _fit_block(X[:, off:off + dim], y, shrink,
                          higher_is_more_similar=higher_is_more_similar)
        #: [Part 3] the v2 COLOUR [6, 7] metadata zeroing died with
        #: the v2 descriptor (v1 fits all dims; profiles validate the
        #: version fail-closed, so no v2 profile can exist).
        weights[ch] = tuple(float(v) for v in w)
        tol[ch] = tuple(float(v) for v in t)
        off += dim
    if channel_weights is None:
        chw = {ch: 1.0 for ch in CHANNELS}
    else:
        chw = {ch: float(channel_weights.get(ch, 1.0)) for ch in CHANNELS}
    gain = float(np.clip(structure_gain, 0.0, 0.5))
    return VariableSimilarity(
        weights=weights, tolerances=tol,
        edge_weights=(1.0,) * len(EDGE_TERMS),
        edge_tolerances=(1.0,) * len(EDGE_TERMS),
        channel_weights=chw, mode=mode, structure_gain=gain,
        descriptor_version=version)


def fit_edge_parameters(
        edge_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Fit bounded edge-term weights & tolerances from per-pair edge terms.

    ``edge_matrix`` is ``(n_pairs, len(CHANNELS), len(EDGE_TERMS))`` with
    each term a similarity in [0, 1] (a 2-D ``(n_pairs, len(EDGE_TERMS))``
    input is accepted as one pooled channel).  Same rule as the node fitter:
    smoothed Cohen's d shrunk by ``n/(n+shrink)``, bounded weights/tolerances,
    and the EXACT uniform ``(1.0, ...)`` when there are no positives, no
    negatives, or fewer than ``min_support`` distinct objects.

    Missing-edge handling (explicit): a pair-channel row with
    ``co_present_frac == 0`` has no evaluated A-edge (the geometric terms are
    placeholder zeros).  Geometric terms (``bearing``, ``distance_ratio``,
    ``extra``) are therefore fitted ONLY on rows with ``co_present_frac > 0``
    so absent edges never bias them.  ``co_present_frac`` itself is fitted on
    ALL rows because 0 is its real missing-edge value.  A term with no
    usable same/cross observations gets d = 0 (uniform 1.0).
    """
    E = np.asarray(edge_matrix, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    T = len(EDGE_TERMS)
    if E.ndim == 2:
        E = E[:, None, :]
    if E.ndim != 3 or E.shape[2] != T or E.shape[0] != y.size:
        raise ValueError("edge_matrix shape %r incompatible with %d labels "
                         "/ %d edge terms" % (E.shape, y.size, T))
    ones = (1.0,) * T
    if y.size == 0 or not np.isfinite(E).all():
        return ones, ones
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=len(set(objects)), min_support=min_support):
        return ones, ones
    E = np.clip(E, 0.0, 1.0)
    d = np.zeros(T, dtype=np.float64)
    for t, name in enumerate(EDGE_TERMS):
        vals = E[:, :, t]
        if name == "co_present_frac":
            mask = np.ones_like(vals, dtype=bool)
        else:
            mask = E[:, :, EDGE_TERMS.index("co_present_frac")] > 0.0
        #: need at least one same and one cross observation for this term
        ms_mask = mask & y[:, None]
        mc_mask = mask & (~y)[:, None]
        if not ms_mask.any() or not mc_mask.any():
            d[t] = 0.0
            continue
        s = vals[ms_mask]
        c = vals[mc_mask]
        pooled = math.sqrt(0.5 * (float(s.var()) + float(c.var()))) + 1e-6
        d[t] = (float(s.mean()) - float(c.mean())) / pooled
    n_obs = max(float(E.shape[0] * E.shape[1]), 1.0)
    d_shrunk = d * (n_obs / (n_obs + float(shrink)))
    w = np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX)
    tot = float(w.sum())
    if tot <= 1e-12:
        w = np.ones(T, dtype=np.float64)
    else:
        w = w * (T / tot)
        hi = float(w.max())
        if hi > WEIGHT_MAX:
            w = w * (WEIGHT_MAX / hi)
        w = np.clip(w, WEIGHT_MIN, WEIGHT_MAX)
    tol = np.clip(1.0 / (1.0 + np.maximum(d_shrunk, 0.0)),
                  TOL_MIN, TOL_MAX)
    return (tuple(float(v) for v in w),
            tuple(float(v) for v in tol))


def fit_edge_kind_parameters(
        kind_matrix: np.ndarray,
        kinds: Sequence[str],
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Fit bounded per-edge-kind weight and tolerance from fit-split pairs.

    ``kind_matrix`` is ``(n_pairs, len(kinds))`` with each column a
    same-is-higher similarity in [0, 1] (e.g. per-pair compatibility of a
    typed edge kind).  Missing/constant columns get neutral weight 1.0 and
    tolerance 1.0.  Zero-signal or low-support input returns all ones.
    """
    K = tuple(str(k) for k in kinds)
    if not K or len(set(K)) != len(K):
        raise ValueError("kinds must be non-empty and unique")
    A = np.asarray(kind_matrix, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    if A.ndim != 2 or A.shape[1] != len(K) or A.shape[0] != y.size:
        raise ValueError("kind_matrix shape %r incompatible with %d kinds / %d labels"
                         % (A.shape, len(K), y.size))
    neutral_w = {k: 1.0 for k in K}
    neutral_t = {k: 1.0 for k in K}
    if y.size == 0 or not np.isfinite(A).all():
        return neutral_w, neutral_t
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=len(set(objects)), min_support=min_support):
        return neutral_w, neutral_t
    A = np.clip(A, 0.0, 1.0)
    n_tot = float(len(y))
    sh = n_tot / (n_tot + float(shrink))
    weights: Dict[str, float] = {}
    tol: Dict[str, float] = {}
    for j, name in enumerate(K):
        col = A[:, j]
        s, c = col[y], col[~y]
        if s.size == 0 or c.size == 0:
            weights[name], tol[name] = 1.0, 1.0
            continue
        pooled = math.sqrt(0.5 * (float(s.var()) + float(c.var()))) + 1e-6
        d = (float(s.mean()) - float(c.mean())) / pooled
        d_shrunk = d * sh
        weights[name] = float(np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX))
        tol[name] = float(np.clip(1.0 / (1.0 + max(d_shrunk, 0.0)),
                                  TOL_MIN, TOL_MAX))
    return weights, tol


def fit_m70_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        edge_matrix: Optional[np.ndarray] = None,
        edge_kind_matrix: Optional[np.ndarray] = None,
        edge_kinds: Optional[Sequence[str]] = None,
        channel_weights: Optional[Mapping[str, float]] = None,
        structure_gain: float = 0.25,
        mode: str = ACTIVE_VSIM_MODE,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
        higher_is_more_similar: bool = True,
        descriptor_version: Optional[str] = None,
) -> VariableSimilarity:
    """The active fitted M70 profile: node + edge + edge-kind parameters.

    Fits on the fit split only (caller supplies fit-split pairs).  The
    returned profile defaults to ``structure_modulated`` so a fitted model
    can be passed directly to ``match_pair(..., vsim=profile)``.  Object
    splitting and the untouched confirm split are the caller's contract; no
    object ids are accepted from or leaked to candidates here.
    [Build J / L1] ``descriptor_version`` forwards to the node fitter
    (default: inferred from the matrix width, v1 or v2).
    """
    base = fit_variable_similarity(
        feature_matrix, labels, objects, shrink=shrink,
        min_support=min_support, mode=mode,
        channel_weights=channel_weights, structure_gain=structure_gain,
        higher_is_more_similar=higher_is_more_similar,
        descriptor_version=descriptor_version)
    ew, et = base.edge_weights, base.edge_tolerances
    if edge_matrix is not None:
        ew, et = fit_edge_parameters(edge_matrix, labels, objects,
                                     shrink=shrink, min_support=min_support)
    kw, kt = {}, {}
    if edge_kind_matrix is not None:
        if edge_kinds is None:
            K = EDGE_KINDS
        else:
            K = tuple(str(k) for k in edge_kinds)
        kw, kt = fit_edge_kind_parameters(edge_kind_matrix, K, labels, objects,
                                          shrink=shrink, min_support=min_support)
    return VariableSimilarity(
        weights=base.weights, tolerances=base.tolerances,
        edge_weights=ew, edge_tolerances=et,
        channel_weights=base.channel_weights, mode=mode,
        structure_gain=base.structure_gain, min_scale=base.min_scale,
        max_scale=base.max_scale, edge_kind_weights=kw,
        edge_kind_tolerances=kt, modulation_support_k=base.modulation_support_k,
        descriptor_version=base.descriptor_version)


def active_params(descriptor_version: str = "v1") -> VariableSimilarity:
    """Neutral but ACTIVE M70 path (structure_modulated, bounded gain).

    ``default_params()`` stays ``fixed`` for old callers; this helper lets a
    new M70 caller opt into the active tolerance-modulation path before a
    fitted profile is available (gain 0.25 with uniform tolerances).
    [Build J / L1] version-parameterised (v1 since [Part 3]).
    """
    p = default_params(descriptor_version)
    return VariableSimilarity(
        weights=p.weights, tolerances=p.tolerances,
        edge_weights=p.edge_weights, edge_tolerances=p.edge_tolerances,
        channel_weights=p.channel_weights, mode=ACTIVE_VSIM_MODE,
        structure_gain=0.25, min_scale=MOD_MIN_SCALE, max_scale=MOD_MAX_SCALE,
        descriptor_version=p.descriptor_version)


def fit_loo_variable_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects_a: Sequence[str],
        objects_b: Sequence[str],
        held_out: str,
        **kwargs: object,
) -> VariableSimilarity:
    """Object-level LOO: refit with every pair touching ``held_out`` removed."""
    keep = [i for i, (a, b) in enumerate(zip(objects_a, objects_b))
            if held_out not in (a, b)]
    X = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float64))[keep]
    y = [labels[i] for i in keep]
    objs = [objects_a[i] for i in keep] + [objects_b[i] for i in keep]
    return fit_variable_similarity(X, y, objs, **kwargs)  # type: ignore[arg-type]


def _dim_scale(params: VariableSimilarity, channel: str,
               confidence: Optional[float] = None,
               support: Optional[float] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
    """(weights, effective tolerances) for one feature-group channel.

    Effective scale per dim = READOUT_TEMPERATURE[ch] * tol**2, so the
    uniform/default model (w=1, tol=1) reproduces the shipped fixed kernel
    exp(-mean(mse) / T_ch) EXACTLY.  In ``structure_modulated`` mode an
    optional independent confidence multiplies the TOLERANCE by the bounded
    modulation scale (inside [min_scale, max_scale]) for the whole feature
    group; ``support`` shrinks that change smoothly toward 1.0 when low.
    Similarity is never multiplied directly, so high matches are never
    clipped to 1.0.
    """
    w = np.asarray(params.weights[channel], dtype=np.float64)
    t = np.asarray(params.tolerances[channel], dtype=np.float64)
    if confidence is not None and params.mode == "structure_modulated":
        s = modulation_scale(confidence, params, support=support)
        #: B1 contract: high structural agreement returns s > 1 and NARROWS
        #: (sharpens) tolerance by dividing; low agreement returns s < 1 and
        #: WIDENS tolerance.  Neutral s == 1 leaves tolerances unchanged.
        t = np.clip(t / max(s, 1e-6), TOL_MIN, TOL_MAX)
    return w, t


def _eval_mse(mse: np.ndarray, params: VariableSimilarity, channel: str,
              confidence: Optional[float] = None,
              support: Optional[float] = None) -> float:
    """Weighted mean of exp(-mse_d / (T_ch * t_eff_d^2)) in [0, 1].

    [Build J / L1] the temperature is the PROFILE's descriptor version
    (``readout_temperature_for`` returns the v1 dict itself for v1
    profiles, so the v1 kernel stays bit-identical).

    [Part 3] the v2 COLOUR [6, 7] metadata mask died with the v2
    descriptor (no v2 profile can be constructed any more).

    [1B.1] FEATURE_META_DIMS slicing at the VS choke point: a
    full-width mse (and full-width stored weights/tolerances) is
    restricted to contracts.feature_dims(channel) HERE, so metadata
    slots can never enter any VS distance (correspondence vnode /
    structure-modulated means, motifs, the fitter objective) and
    FEATURE_META_DIMS_V1 ablation is honoured by construction."""
    w, t = _dim_scale(params, channel, confidence, support=support)
    _full = int(CT.READOUT_DIMS_V1[channel])
    _fd = CT.feature_dims(channel)
    if len(_fd) != _full:
        if mse.shape[0] == _full:
            mse = mse[list(_fd)]
        if w.shape[0] == _full:
            w = w[list(_fd)]
            t = t[list(_fd)]
    scale = float(CT.readout_temperature_for(
        params.descriptor_version)[channel]) * (t ** 2)
    sub = np.exp(-np.maximum(mse, 0.0) / scale)
    tot = float(w.sum())
    if tot <= 1e-12:
        return float(np.mean(sub))
    return float(np.clip(np.dot(w, sub) / tot, 0.0, 1.0))


def channel_similarity(x_a: Sequence[float], x_b: Sequence[float],
                       params: VariableSimilarity, channel: str,
                       confidence: Optional[float] = None,
                       support: Optional[float] = None) -> float:
    """Weighted, tolerance-scaled readout agreement in [0, 1].

    Per dimension: exp(-(x_a - x_b)^2 / (T_ch * tol_eff^2)), weighted mean
    by bounded non-negative per-dim weights (uniform mean when all 0).
    With default params this equals the fixed temperature kernel.  All dims
    in one channel are one feature group and share the same modulation
    tolerance; ``support`` shrinks modulation toward neutral 1.0.
    """
    a = np.asarray(x_a, dtype=np.float64)
    b = np.asarray(x_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("vsim %s vector shape mismatch" % channel)
    _check_dims(channel, int(a.shape[0]), params.descriptor_version)
    return _eval_mse((a - b) ** 2, params, channel, confidence,
                     support=support)


def similarity_from_mse(mse: Sequence[float], params: VariableSimilarity,
                        channel: str,
                        confidence: Optional[float] = None,
                        support: Optional[float] = None) -> float:
    """Same kernel applied to a per-dimension mean squared difference
    vector (the fitter's ``feature_mse``).  Shared by the fitter and any
    evaluation so both use ONE formula and ONE temperature convention."""
    m = np.asarray(mse, dtype=np.float64)
    _check_dims(channel, int(m.shape[0]), params.descriptor_version)
    return _eval_mse(m, params, channel, confidence, support=support)


def edge_similarity(terms: Mapping[str, float],
                    params: VariableSimilarity,
                    *, kind: Optional[str] = None) -> float:
    """Weighted agreement of the edge-geometry terms (ONE dict input).

    Each term is a normalized similarity in [0, 1] supplied by the caller:
    ``bearing`` (wrapped angular agreement), ``distance_ratio`` (ratio
    agreement), ``co_present_frac`` (explicit missing-edge relation signal)
    and ``extra`` (extra-structure agreement).  Tolerance is applied as a
    sharpening exponent: sim ** (1 / tolerance), clipped to [0, 1].  When
    ``kind`` is supplied and the profile has fitted kind parameters, the
    kind tolerance sharpens and its bounded weight multiplies confidence.
    """
    vals: list[float] = []
    wts: list[float] = []
    for k, name in enumerate(EDGE_TERMS):
        if name not in terms:
            continue
        s = min(1.0, max(0.0, float(terms[name])))
        t = float(params.edge_tolerances[k])
        vals.append(s ** (1.0 / max(t, 1e-6)))
        wts.append(float(params.edge_weights[k]))
    if not vals:
        return 0.0
    tot = float(sum(wts))
    base = (float(np.mean(vals)) if tot <= 1e-12
            else float(sum(w * v for w, v in zip(wts, vals)) / tot))
    if kind is not None and kind in params.edge_kind_tolerances:
        kt = max(float(params.edge_kind_tolerances[kind]), 1e-6)
        kw = max(0.0, float(params.edge_kind_weights.get(kind, 1.0)))
        base = (max(0.0, min(1.0, base)) ** (1.0 / kt)) * kw
    return float(np.clip(base, 0.0, 1.0))


def modulation_scale(confidence: float, params: VariableSimilarity,
                     *, support: Optional[float] = None) -> float:
    """Bounded global-structure tightening factor, always inside [min, max].

    confidence in [0, 1] (e.g. independent geometry-only structural
    agreement).  Values > 1 mean higher agreement and tighten (narrow)
    tolerance; values < 1 mean lower agreement and widen tolerance.  With
    gain 0, or mode != structure_modulated, it is exactly 1.0.  When
    ``support`` is given, the departure from 1.0 shrinks smoothly by
    support/(support+k) so under-supported feature groups stay near neutral
    1.0.
    """
    if params.mode != "structure_modulated" or params.structure_gain <= 0.0:
        return 1.0
    c = float(confidence)
    if not math.isfinite(c):
        raise ValueError("confidence must be finite")
    c = float(np.clip(c, 0.0, 1.0))
    #: sign is intentional: keep 2*c - 1 (do NOT flip it)
    raw = 1.0 + float(params.structure_gain) * (2.0 * c - 1.0)
    raw = float(np.clip(raw, params.min_scale, params.max_scale))
    if support is not None:
        sup = float(support)
        if not math.isfinite(sup) or sup < 0.0:
            raise ValueError("support must be finite and >= 0")
        k = float(params.modulation_support_k)
        w_sup = 1.0 if k <= 1e-12 else sup / (sup + k)
        raw = 1.0 + (raw - 1.0) * w_sup
    return float(np.clip(raw, params.min_scale, params.max_scale))


def modulate_similarity(similarity: float, confidence: float,
                        params: VariableSimilarity) -> float:
    """Legacy helper: scale a similarity by the bounded modulation scale.

    Kept for bound tests only.  ``correspondence._score`` does NOT use it:
    structure modulation now widens/narrows the TOLERANCE (see
    ``channel_similarity(..., confidence=...)``), so high similarities are
    never clipped at 1.0 and raw node scores stay untouched for LLR.
    """
    s = float(np.clip(similarity, 0.0, 1.0))
    return float(np.clip(s * modulation_scale(confidence, params), 0.0, 1.0))


def reliability_from_auc(loo_aucs: Mapping[str, float], *,
                         floor: float = 0.05) -> Dict[str, float]:
    """Fit32-derived channel reliabilities from LOO AUCs (bounded).

    reliability_ch = clip(2 * (auc_ch - 0.5), floor, 1.0), normalised to
    mean 1.  A channel at chance (AUC 0.5) gets the floor, not a veto; a
    strongly calibrated channel gets more say.  Pure function of measured
    fit32 statistics -- no hardcoded channel exemption.
    """
    missing = set(CHANNELS) - set(loo_aucs)
    if missing:
        raise ValueError("missing AUC channels: %s" % sorted(missing))
    r = {}
    for ch in CHANNELS:
        a = float(loo_aucs[ch])
        if not math.isfinite(a):
            raise ValueError("AUC for %s must be finite" % ch)
        r[ch] = max(floor, min(1.0, 2.0 * (a - 0.5)))
    mean = sum(r.values()) / max(len(r), 1)
    if mean <= 1e-12:
        return {ch: 1.0 for ch in CHANNELS}
    return {ch: float(min(CHANNEL_WEIGHT_MAX, max(CHANNEL_WEIGHT_MIN,
                                                   r[ch] / mean)))
            for ch in CHANNELS}


def robust_fuse_channels(scores: Mapping[str, float],
                         reliabilities: Mapping[str, float],
                         *, c: float = 2.0,
                         channel_fuse_mode: str = "linear") -> float:
    """Reliability-weighted fusion of channel scores.

    [Build F] Default is ``"linear"``: the plain reliability-weighted
    arithmetic mean.  The old default ``"tukey"`` silently discarded a single
    dissenting channel (e.g. [.70,.20,.71,.69] -> ~.698 instead of .575),
    which is channel contamination of the fused evidence.  ``"tukey"`` stays
    only as an explicit opt-in ablation; it is no longer used by default.
    """
    if channel_fuse_mode not in ("tukey", "linear"):
        raise ValueError("unknown channel_fuse_mode %r" % (channel_fuse_mode,))
    channels = tuple(ch for ch in CHANNELS if ch in scores)
    if not channels:
        raise ValueError("at least one channel score is required")
    vals = np.asarray([float(scores[ch]) for ch in channels], dtype=np.float64)
    rel = np.asarray([max(0.0, float(reliabilities.get(ch, 1.0)))
                      for ch in channels], dtype=np.float64)
    if float(rel.sum()) <= 1e-12:
        rel = np.ones_like(rel)
    if channel_fuse_mode == "linear":
        return float(np.clip(np.dot(rel, vals) / float(rel.sum()), 0.0, 1.0))
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad
    if scale <= 1e-9:
        w = rel
    else:
        u = (vals - med) / (float(c) * scale)
        tukey = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        w = rel * tukey
        if float(w.sum()) <= 1e-12:          # every channel far out: no trim
            w = rel
    return float(np.clip(np.dot(w, vals) / float(w.sum()), 0.0, 1.0))


VALID = validity_mask

```

### `matching/m70/__init__.py:3-3` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
```

### `matching/m70/continuity.py:94-107` — const `KIND_FAMILY`

```python
KIND_FAMILY: Dict[str, str] = {
    "contour_collinear": "contour", "contour_cocircular": "contour",
    "parallel_edge": "contour", "termination": "contour",
    "amodal_link": "occlusion", "border_ownership": "ownership",
    "corner_turn": "vertex", "junction_link": "vertex",
    "colour_smooth": "uniform", "colour_continues": "uniform",
    "contrast_step": "step",
    "texture_consistent": "planar", "shading_continuity": "planar",
    "fold_step": "discontinuity", "texture_boundary": "discontinuity",
    "surface_fold": "discontinuity",
    "radial_layout": "layout", "part_offset": "layout",
    "adjacency": "layout", "containment": "layout",
    "bilateral_symmetry": "mirror",
}
```

### `matching/m70/continuity.py:139-139` — const `W_MIN`

```python
W_MIN: float = 0.05
```

### `matching/m70/continuity.py:213-235` — def `_normed`

```python
def _normed(readouts: Sequence[PlaceReadouts], channel: str,
            descriptor_version: Optional[str] = None) -> np.ndarray:
    """[AUDIT 2] FIXED physical-scale normalization: division by
    contracts.READOUT_SCALES only.  NO per-view mean/std subtraction -- each
    view's own centering erases absolute colour/texture identity across
    images (red vs green becomes "both average") and would make cross-image
    readout vectors incomparable.  The same units apply to every view/object,
    so absolute L*, a*, b*, roughness, contrast and curvature survive.

    [Build F] descriptor version is detected from the readout dims; v1 and
    v2 have separate FIT-only scale tables (never shared across versions).
    """
    from matching.m70 import contracts as CT
    version = (descriptor_version if descriptor_version is not None
               else CT.descriptor_version_of_readouts(readouts))
    mat = np.asarray([getattr(r, channel.lower()) for r in readouts],
                     dtype=np.float64)
    #: [Part 2C-IND] _normed keeps the FULL schema width (downstream
    #: vsim/profile validation needs the schema dims); feature
    #: slicing happens at the DISTANCE consumers, which must run
    #: over contracts.feature_dims(channel, version) only.
    return mat / np.asarray(CT.readout_scales_for(version)[channel],
                            dtype=np.float64)
```

### `matching/m70/continuity.py:153-154` — def `_wrap`

```python
def _wrap(a: float) -> float:
    return a % TWO_PI
```

### `matching/m70/continuity.py:163-165` — def `_wrap_signed_pi`

```python
def _wrap_signed_pi(a: float, b: float) -> float:
    """Signed (b - a) folded to (-pi, pi]."""
    return (b - a + math.pi) % TWO_PI - math.pi
```

### `matching/m70/continuity.py:302-783` — def `build_channel_geometries`

```python
def build_channel_geometries(pm: PlaceMap, path: str, *,
                             top_k: int = TOP_K,
                             kernel_mode: str = KERNEL_MODE,
                             edge_graph_mode: str = "hybrid",
                             view_fields: Optional[frontend.ViewFields] = None
                             ) -> Dict[str, ChannelGeometry]:
    """The four typed continuity graphs for one view.

    [Part 4] ``emit_mode="top2"`` DELETED: each source Place keeps its
    ``top_k`` strongest edges (``"hard"`` sole path; the top-2-per-kind
    variant was never passed by the runner and only densified graphs).
    ``kernel_mode`` (default ``per_dim``) selects the agreement kernel.
    ``edge_graph_mode`` (default ``"hybrid"``): dense local spatial
    neighbours (LOCAL_K) plus sparse typed long-range links to feature-similar
    Places (LONG_RANGE_K); ``"all_pairs"`` scans every pair O(n^2) and
    ``"knn"`` restricts candidates to k=8 nearest spatial neighbors.
    [Part 4] STRUCTURE typing, additive-first BOUNDARY cue order and
    the local colour-step threshold are the SOLE path (the opt-in
    params and legacy fallbacks were deleted): typed STRUCTURE
    candidate enumeration + per-kind reserves, border_ownership /
    amodal_link evaluated before the collinear/parallel/cocircular
    early returns, contrast_step threshold capped at
    ``max(5.0, 3 * local-neighbour median dE)``.
    """
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
        raise ValueError("unknown edge_graph_mode %r" % (edge_graph_mode,))
    from matching.m70.placemap import (_polarity_and_coherence, _view_precompute,
                                       colour_fields, smoothed_grey_grad)

    fields = frontend.load_fields(path) if view_fields is None else view_fields
    img, field = fields.image, fields.dense
    #: [1A.2] DenseNode positions/theta no longer feed near_th/near_coh
    #: (chromatic-contaminated); the log-lum pair below replaces them.

    #: [AUDIT 3] tangents read the SAME scale-proportional smoothed grey the
    #: map builder's gradients/Hessians use (no 1-px noise).
    grey, _sm, gx, gy, _mag = smoothed_grey_grad(img, pm.support_radius)
    L_map, A_map, B_map = colour_fields(img, pm.colour_constancy)

    n = len(pm.places)
    ids = pm.place_ids
    anchors = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
    extents = pm.extent
    supports = pm.support_radius
    frames = np.asarray([p.frame_angle for p in pm.places])
    rs = np.asarray([p.r_norm for p in pm.places])
    thetas = np.asarray([p.theta for p in pm.places])
    fams = [p.landmark for p in pm.places]

    #: per-place axial TANGENT: the image gradient at the anchor is the edge
    #: normal; its perpendicular is the tangent (axial [0, pi)).
    tang = np.zeros(n)
    gh, gw = grey.shape
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        normal_ax = math.atan2(float(gy[iy, ix]), float(gx[iy, ix])) % math.pi
        tang[i] = (normal_ax + math.pi / 2.0) % math.pi

    #: [v2.1] per-Place gradient coherence + signed isophote curvature
    #: (from the Place contract) gate flat-patch tangents and tell a
    #: C-curve (same curvature sign) from an S-curve (opposite sign).
    coh_place = np.zeros(n)
    for i, (x, y) in enumerate(anchors):
        _pol, _coh = _polarity_and_coherence(gx, gy, float(x), float(y),
                                             supports)
        coh_place[i] = float(_coh)
    curv = np.asarray([float(p.curvature_norm) for p in pm.places],
                      dtype=np.float64)

    #: [1A.2 restore of 3290bcd's Part 2C-GEO] orientation sources are
    #: the per-view precompute fields: BOUNDARY tangents/coherence
    #: derive from the pooled support-disk Di Zenzo tensor over the
    #: log-luminance + log-opponent gradients (multi-channel
    #: outer-product sums), and near_th/near_coh are a matched
    #: LUMINANCE pair (direction from the log-lum gradient at the
    #: anchor, coherence windowed over the Place support).
    #: DenseNode theta/coh are NOT used: node theta still carries the
    #: chromatic bank contribution and is not luminance shading
    #: evidence (the old chromatic fallback is deleted).  The
    #: single-pixel grey values above remain only as the zero-signal
    #: fallback when the pooled gate finds no energy.
    near_th = np.zeros(n)
    near_coh = np.zeros(n)
    _pc = _view_precompute(grey, img, supports)
    _gx_lg, _gy_lg = _pc["gx_lg"], _pc["gy_lg"]
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        gxv, gyv = float(_gx_lg[iy, ix]), float(_gy_lg[iy, ix])
        mag2_lum = gxv * gxv + gyv * gyv
        #: [Part 2C-GEO] pooled support-disk Di Zenzo tensor --
        #: replaces the single-pixel rank-1 tensor whose
        #: coherence was identically ~1 and whose tangent
        #: followed whichever channel dominated the anchor
        #: pixel.
        #: [S2.2-9] pooling is UNCONDITIONAL: the former
        #: single-pixel any-channel energy gate skipped pooling
        #: whenever the anchor pixel alone was flat, discarding
        #: valid disk structure (an edge beside the anchor).  The
        #: helper's own pooled-energy floor abstains instead.
        _pt, _pc_oh, _pe = _pooled_tensor_coherence(
            _gx_lg, _gy_lg, _pc["gx_o1"], _pc["gy_o1"],
            _pc["gx_o2"], _pc["gy_o2"], float(x), float(y),
            supports)
        if _pe > 1e-12:
            tang[i] = _pt
            coh_place[i] = _pc_oh
        #: [Build O] near_th/near_coh are a matched LUMINANCE pair:
        #: direction from the log-lum gradient, coherence windowed
        #: over the Place support.  The single-pixel Di Zenzo
        #: coherence is rank-1-degenerate for one gradient (== 1
        #: identically) and must not feed near_coh; the
        #: multi-channel coherence stays in coh_place (BOUNDARY).
        #: [S2.2-9] on a flat anchor pixel the direction falls back
        #: to the pooled window polarity (axial) instead of the
        #: fabricated 0.0 default, so a coherent window beside a
        #: flat anchor still carries its true normal.
        _pol_i, _coh_i = _polarity_and_coherence(
            _gx_lg, _gy_lg, float(x), float(y), supports)
        if mag2_lum > 1e-12:
            near_th[i] = math.atan2(gyv, gxv) % math.pi
        elif _pol_i is not None:
            near_th[i] = float(_pol_i) % math.pi
        near_coh[i] = float(_coh_i)

    from matching.m70 import contracts as CT
    descriptor_version = CT.descriptor_version_of_readouts(pm.readouts)
    #: [Part 3] v1-only: descriptor_version is validated by
    #: descriptor_version_of_readouts (v2 readouts now raise there).
    z_bnd = _normed(pm.readouts, "BOUNDARY", descriptor_version)
    z_col = _normed(pm.readouts, "COLOUR", descriptor_version)
    z_srf = _normed(pm.readouts, "SURFACE", descriptor_version)
    z_str = _normed(pm.readouts, "STRUCTURE", descriptor_version)
    #: [Part 3] v1-only: there is no COLOUR abstention (that was a v2
    #: mechanism); every Place carries colour.  `abst` stays as the
    #: all-False guard downstream consumers already accept.
    abst = np.zeros(n, dtype=bool)
    #: anchor Lab is [n48+3 : n48+6] = [51:54]; see _COLOUR_ANCHOR.
    labs = np.asarray([r.colour[_COLOUR_ANCHOR] for r in pm.readouts],
                      dtype=np.float64)
    #: [Part 2C-SRF] v1 SURFACE layout (contracts): 24 sector
    #: cells, then 24=roughness, 25=isotropy, 26=mean activity.
    rough = np.asarray([r.surface[24] for r in pm.readouts])
    act = np.asarray([r.surface[26] for r in pm.readouts])
    corner = np.asarray([r.boundary[24] for r in pm.readouts])
    junc = np.asarray([r.boundary[25] for r in pm.readouts])
    border_own = np.asarray([r.boundary[26] for r in pm.readouts],
                            dtype=np.float64)
    t_junc = np.asarray([r.boundary[28] if len(r.boundary) > 28 else 0.0
                         for r in pm.readouts], dtype=np.float64)
    vertex_junc = np.asarray([r.boundary[29] if len(r.boundary) > 29 else 0.0
                              for r in pm.readouts], dtype=np.float64)
    term = np.asarray([r.boundary[30] if len(r.boundary) > 30 else 0.0
                       for r in pm.readouts], dtype=np.float64)
    z_by_ch = {"BOUNDARY": z_bnd, "COLOUR": z_col,
                "SURFACE": z_srf, "STRUCTURE": z_str}
    #: [v2.2] true bilateral mirror axis of the view (principal axis of the
    #: object-centered Place cloud); used by STRUCTURE bilateral_symmetry.
    mirror_alpha = _estimate_mirror_axis(anchors, pm.centroid)

    #: [v2.1] step-branch thresholds: ABSOLUTE physical/noise-floor minimums
    #: (the view-internal 75th percentile is only an adaptive upper part).
    #: A uniform image therefore emits ZERO contrast_step / texture_boundary
    #: / fold_step edges instead of turning noise into ~25% of all pairs.
    pair_i, pair_j = np.triu_indices(n, k=1)
    if len(pair_i):
        #: [Part 3] v1 has no COLOUR abstention: every pair enters the
        #: percentile denominator (the v2 NaN-lab exclusion died with v2).
        dE = np.linalg.norm(labs[pair_i] - labs[pair_j], axis=1)
        med_dE = max(COLOUR_STEP_MIN_LAB,
                     float(np.percentile(dE, STEP_PERCENTILE))
                     if dE.size else COLOUR_STEP_MIN_LAB)
        rgh = np.abs(rough[pair_i] - rough[pair_j])
        acd = np.abs(act[pair_i] - act[pair_j])
        med_rgh = max(SURFACE_ROUGH_STEP_MIN,
                      float(np.percentile(rgh, STEP_PERCENTILE)))
        med_acd = max(SURFACE_ACT_STEP_MIN,
                      float(np.percentile(acd, STEP_PERCENTILE)))
    else:                                                     # pragma: no cover
        med_dE, med_rgh, med_acd = (COLOUR_STEP_MIN_LAB,
                                    SURFACE_ROUGH_STEP_MIN,
                                    SURFACE_ACT_STEP_MIN)
    if n > 1 and len(labs) == n:  # [Part 4] local threshold sole path
        #: [Build Z5] the legacy threshold is the view-global p75 of ALL
        #: pairwise chroma distances, but candidate pairs are local /
        #: feature-similar by construction, so genuine material steps
        #: (local dE ~5) sit far below it.  Cap the threshold at a
        #: LOCAL scale: 3x the median dE of spatial-neighbour pairs,
        #: floored at 5.0 (a clearly visible chroma shift; uniform
        #: views have local medians ~0 and still emit zero steps).
        _loc_d = []
        for _i in range(n):
            if len(abst) == n and bool(abst[_i]):
                continue
            _d = np.hypot(anchors[:, 0] - anchors[_i, 0],
                          anchors[:, 1] - anchors[_i, 1])
            for _j in np.argsort(_d, kind="stable")[1:1 + LOCAL_K]:
                _j = int(_j)
                if len(abst) == n and bool(abst[_j]):
                    continue
                _loc_d.append(float(np.linalg.norm(labs[_i] - labs[_j])))
        if _loc_d:
            med_dE = float(min(med_dE, max(5.0,
                                           3.0 * float(np.median(_loc_d)))))

    #: [Build A3 / Build F] sparse long-range feature-similar neighbours,
    #: computed INDEPENDENTLY PER CHANNEL from only that channel's normalized
    #: readouts (plus the shared spatial distance).  Concatenating all four
    #: channels here made shuffling COLOUR change STRUCTURE/SURFACE/BOUNDARY
    #: edges.  Each channel now has its own neighbour lists and its own
    #: long_range markers.
    feat_long: Dict[str, List[List[int]]] = {
        ch: [[] for _ in range(n)] for ch in CHANNELS}
    long_pairs_by_ch: Dict[str, set] = {ch: set() for ch in CHANNELS}
    if edge_graph_mode == "hybrid" and n > 1:
        d_xy = np.hypot(anchors[:, None, 0] - anchors[None, :, 0],
                        anchors[:, None, 1] - anchors[None, :, 1])
        for ch in CHANNELS:
            #: [1B.1] feature-dim slicing: metadata slots (BOUNDARY
            #: strength gate, COLOUR anchor/coarse) never enter the
            #: long-range feature distances.
            fv = _slice_feature_rows(
                np.asarray(z_by_ch[ch], dtype=np.float64))
            d_feat = np.sqrt(np.maximum(
                ((fv[:, None, :] - fv[None, :, :]) ** 2).sum(axis=2), 0.0))
            #: [Part 2C-IND] abstained COLOUR rows carry NO colour
            #: measurement: they must not enter the COLOUR long-range
            #: pool at all (neither as sources nor as neighbours --
            #: their zero rows would look like the perfect match).
            _ch_abst = abst if ch == "COLOUR" else None
            for ii in range(n):
                if _ch_abst is not None and len(_ch_abst) > ii \
                        and bool(_ch_abst[ii]):
                    feat_long[ch][ii] = []
                    continue
                order = np.argsort(d_feat[ii], kind="stable")
                picked: List[int] = []
                def _ok(j):
                    return _ch_abst is None or len(_ch_abst) <= j \
                        or not bool(_ch_abst[j])
                for jj in order:
                    j = int(jj)
                    if j == ii or not _ok(j):
                        continue
                    if d_xy[ii, j] >= supports:
                        picked.append(j)
                        if len(picked) >= LONG_RANGE_K:
                            break
                if len(picked) < LONG_RANGE_K:
                    for jj in order:
                        j = int(jj)
                        if j != ii and j not in picked and _ok(j):
                            picked.append(j)
                            if len(picked) >= LONG_RANGE_K:
                                break
                feat_long[ch][ii] = picked
                for j in picked:
                    long_pairs_by_ch[ch].add((ii, j))

    #: [Build Z5] typed STRUCTURE candidates (opt-in): containment pairs
    #: (centre place -> same-ray outer place) and bilateral mirror
    #: partners are far apart and feature-DISSIMILAR, so neither the
    #: local-KNN nor the feature-similar long-range lists ever contain
    #: them (measured 0/144 and 0/76 qualifying directed pairs in
    #: hybrid candidates).  Add bounded same-ray outward + mirror
    #: candidates per source for the STRUCTURE channel only.
    ray_cands: Optional[List[List[int]]] = None
    mirror_cands: Optional[List[List[int]]] = None
    if edge_graph_mode == "hybrid" and n > 1:  # [Part 4] typed sole path
        ray_cands = [[] for _ in range(n)]
        mirror_cands = [[] for _ in range(n)]
        for _i in range(n):
            _ray_far = []
            _ray_near = []
            _mir = []
            for _j in range(n):
                if _j == _i:
                    continue
                _dth = abs(_wrap_signed_pi(float(thetas[_i]),
                                           float(thetas[_j])))
                if _dth <= math.pi / 3.0 \
                        and float(rs[_j]) >= float(rs[_i]) + 0.25:
                    _ray_near.append((float(rs[_j]) - float(rs[_i]), _j))
                    if float(rs[_j]) >= 0.45:
                        #: far-outward same-ray: containment needs the
                        #: OUTER place at r >= 0.45, so nearest-outward
                        #: alone (r ~ 0.36) never qualifies.
                        _ray_far.append((_dth, float(rs[_j]) - float(rs[_i]),
                                         _j))
                _me = abs((float(thetas[_i]) + float(thetas[_j])
                           - 2.0 * float(mirror_alpha) + math.pi)
                          % TWO_PI - math.pi)
                if _me <= math.pi / 6.0:
                    _mir.append((_me, _j))
            _ray_far.sort()
            _ray_near.sort()
            _mir.sort()
            _picks = [j for _t, _d, j in _ray_far[:3]]
            for _d, j in _ray_near[:1]:
                if j not in _picks:
                    _picks.append(j)
            ray_cands[_i] = _picks
            mirror_cands[_i] = [j for _d, j in _mir[:3]]

    #: raw directed tuples per channel: (w, i, j, kind, bearing, dist, extra)
    out: Dict[str, List[Tuple[float, int, int, str, float, float,
                              Tuple[Tuple[str, float], ...]]]] = {
        ch: [] for ch in CHANNELS}
    for i in range(n):
        xi, yi = anchors[i]
        if edge_graph_mode == "knn":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            base_cands = [int(j) for j in np.argsort(dists_i, kind="stable")
                          if int(j) != i][:8]
            hybrid_local = None
        elif edge_graph_mode == "hybrid":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            hybrid_local = [int(j) for j in np.argsort(dists_i, kind="stable")
                            if int(j) != i][:LOCAL_K]
            base_cands = None
        else:
            base_cands = [j for j in range(n) if i != j]
            hybrid_local = None
        for ch in CHANNELS:
            if hybrid_local is not None:
                cands_j = sorted(set(hybrid_local) | set(feat_long[ch][i]))
                if ch == "STRUCTURE" and ray_cands is not None:
                    cands_j = sorted(set(cands_j) | set(ray_cands[i])
                                     | set(mirror_cands[i]))
            else:
                cands_j = base_cands
            for j in cands_j:
                xj, yj = anchors[j]
                dx, dy = xj - xi, yj - yi
                gap_px = math.hypot(dx, dy)
                if gap_px <= 0.0:                           # pragma: no cover
                    continue
                bearing = _wrap(math.atan2(dy, dx) - frames[i])
                dist = gap_px / extents
                gap_n = gap_px / supports
                chord = math.atan2(dy, dx)
                if ch == "BOUNDARY":
                    _emit_boundary(out[ch], i, j, gap_n, bearing, dist,
                                   chord, tang, coh_place, corner, junc, curv,
                                   z_bnd, kernel_mode, term=term, t_junc=t_junc,
                                   vertex_junc=vertex_junc,
                                   border_own=border_own)
                elif ch == "COLOUR":
                    _emit_colour(out[ch], i, j, gap_n, bearing, dist, anchors,
                                 labs, L_map, A_map, B_map, z_col, med_dE,
                                 kernel_mode, abstain=abst)
                elif ch == "SURFACE":
                    #: [Build O] NO abstain= here: `abst` is COLOUR's
                    #: mask (COLOUR slot 7) and must never suppress
                    #: SURFACE edges when RGB clips.  SURFACE abstains
                    #: only on its own non-finite readout data (_agr).
                    _emit_surface(out[ch], i, j, gap_n, bearing, dist, z_srf,
                                  rough, act, near_th, near_coh, med_rgh,
                                  med_acd, kernel_mode)
                else:
                    _emit_structure(out[ch], i, j, gap_n, bearing, dist, rs,
                                    thetas, z_str, kernel_mode,
                                    mirror_alpha=mirror_alpha,
                                    typed=True)

    #: [Build A3] store geometric continuity and photometric continuity
    #: SEPARATELY on every edge (extra fields), never only as one coupled
    #: weight.  The legacy ``weight`` remains for backward compatibility.
    for ch in CHANNELS:
        rows2 = []
        for w, i, j, kind, bearing, dist, extra in out[ch]:
            tmp_edge = GeometryEdge(a=ids[i], b=ids[j], kind=kind, weight=w,
                                    bearing=bearing, distance=dist, extra=extra)
            geom_c = geometry_only_weight(tmp_edge)
            photo_c = _agr(z_by_ch[ch], i, j,
                           READOUT_TEMPERATURE[ch], kernel_mode,
                           abstain=abst if ch == "COLOUR" else None)
            ex = tuple((k, v) for k, v in extra
                       if k not in ("geom_continuity", "photo_continuity",
                                    "long_range", "figure_weight"))
            #: [Build A3-patch] soft figure weight is stored separately as
            #: edge metadata.  [Build F] It NEVER overwrites the raw
            #: structural/geometric edge weight: colour-derived figure
            #: weighting is applied explicitly only by the pooling/scoring
            #: stages that opt in.
            fw_i = float(getattr(pm.places[i], "figure_weight", 1.0))
            fw_j = float(getattr(pm.places[j], "figure_weight", 1.0))
            fw_pair = min(max(fw_i, 0.0), max(fw_j, 0.0))
            ex = ex + (("figure_weight", fw_pair),)
            if (i, j) in long_pairs_by_ch[ch]:
                ex = ex + (("long_range", 1.0),)
            #: [Part 3] the v2-only BOUNDARY flag side-car extras died
            #: with the v2 descriptor (v1 flags live in the readouts).
            rows2.append((float(w), i, j, kind, bearing, dist,
                          ex + (("geom_continuity", float(geom_c)),
                                ("photo_continuity", float(photo_c)))))
        out[ch] = rows2

    geoms: Dict[str, ChannelGeometry] = {}
    for ch in CHANNELS:
        by_src: Dict[int, List[Tuple[float, int, int, str, float, float,
                                     Tuple[Tuple[str, float], ...]]]] = {}
        for row in out[ch]:
            if row[0] >= W_MIN:
                by_src.setdefault(row[1], []).append(row)
        kept: List[GeometryEdge] = []
        for a in sorted(by_src):
            #: [v2.2] channel-distinct neighbour priority: BOUNDARY prefers
            #: low-turn contour chains, COLOUR low-dE region links plus strong
            #: steps, SURFACE normal-consistent shading plus texture steps.
            rows = sorted(by_src[a],
                          key=lambda t: (-_row_priority(ch, t), -t[0],
                                         t[2], t[3]))
            if ch == "BOUNDARY":
                #: [Build A3] termination is a node property first: at most
                #: one termination edge per source, never a 45-78% swamp.
                term_seen = 0
                filtered = []
                for t in rows:
                    if t[3] == "termination":
                        if term_seen >= 1:
                            continue
                        term_seen += 1
                    filtered.append(t)
                rows = filtered
            cap = max(int(top_k), 1)
            #: [Build A3] reserve at most ONE sparse typed long-range link
            #: per source so feature-similar distant Places are not starved
            #: by dense local adjacency rows.
            long_rows = [r for r in rows
                         if dict(r[6]).get("long_range", 0.0) > 0.5]
            if long_rows:
                first_long = long_rows[0]
                rest = [r for r in rows if r is not first_long]
                if ch == "STRUCTURE":
                    rows = [first_long] + _select_structure_rows(
                        rest, cap - 1, typed=True)
                else:
                    rows = ([first_long] + rest[:max(cap - 1, 0)])
            elif ch == "STRUCTURE":
                rows = _select_structure_rows(rows, cap,
                                              typed=True)
            else:
                rows = rows[:cap]
            for w, ia, ib, kind, bearing, dist, extra in rows:
                kept.append(GeometryEdge(
                    a=ids[ia], b=ids[ib], kind=kind, weight=w, bearing=bearing,
                    distance=dist, extra=extra))
        if ch == "BOUNDARY" and kept:
            #: global cap: termination <= 15% of BOUNDARY edges (min 1).
            term_edges = [e for e in kept if e.kind == "termination"]
            max_term = max(1, int(0.15 * len(kept)))
            if len(term_edges) > max_term:
                term_edges.sort(key=lambda e: (-e.weight, e.a, e.b))
                drop = {id(e) for e in term_edges[max_term:]}
                kept = [e for e in kept if id(e) not in drop]
        kept.sort(key=lambda e: (e.a, e.b, e.kind))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(kept))
    #: [v2.1] edge reciprocity flag: extra["reciprocal"] = 1.0 when the
    #: reverse edge b -> a (SAME channel and SAME kind) also survives, else
    #: 0.0.  Edges stay directed (frame-relative bearings); correspondence
    #: gets a clean reciprocity cue from the stored extra.
    for ch in CHANNELS:
        g = geoms[ch]
        present = {(e.b, e.a, e.kind) for e in g.edges}
        new_edges = []
        for e in g.edges:
            if any(k == "reciprocal" for k, _v in e.extra):
                new_edges.append(e)
                continue
            recip = 1.0 if (e.a, e.b, e.kind) in present else 0.0
            new_edges.append(GeometryEdge(
                a=e.a, b=e.b, kind=e.kind, weight=e.weight,
                bearing=e.bearing, distance=e.distance,
                extra=tuple(e.extra) + (("reciprocal", recip),)))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(new_edges))
    return geoms
```

### `matching/m70/continuity.py:285-299` — def `dim_agreement`

```python
def dim_agreement(a, b, temp: float = 1.0,
                  kernel_mode: str = KERNEL_MODE) -> float:
    """[v2.1] ONE agreement kernel for vectors ``a``, ``b`` (already
    scale-normalized).  ``per_dim``: bounded mean of per-dimension
    Gaussians ``mean_d exp(-dz_d^2 / T)``.  ``legacy``: the old
    ``exp(-mean_d dz_d^2 / T)``."""
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d2 = (aa - bb) ** 2
    t = float(temp)
    if kernel_mode == "legacy":
        return float(math.exp(-float(np.mean(d2)) / t))
    return float(np.mean(np.exp(-d2 / t)))
```

### `matching/m70/continuity.py:888-933` — def `geometry_only_weight`

```python
def geometry_only_weight(edge: GeometryEdge) -> float:
    """[v2 Batch3 / v2.1] Edge weight from GEOMETRY ONLY (zero readout
    affinity).  Uses only GeometryEdge geometry/extra fields -- never
    ``edge.weight``.

    Kind-specific geometry (matches the emitter):
      * contour_collinear / contour_cocircular -> exp(-gap_n) * cos(turn)^2
      * corner_turn  -> exp(-gap_n) * (1 - 0.5 * min(turn, pi/2)/(pi/2))
                      (a 90-degree corner keeps weight ~0.5, never 0)
      * parallel_edge -> exp(-gap_n) * sin_chord^2  (sin_chord in extra)
      * junction_link -> exp(-gap_n) * 0.7
      * other kinds  -> exp(-gap_n) * normal_agree factor when present.
    Bounded in [0, 1].
    """
    extra = dict(edge.extra)
    gap = float(extra.get("gap_n", edge.distance))
    decay = math.exp(-max(gap, 0.0))
    kind = edge.kind
    out = 1.0
    if kind in ("contour_collinear", "contour_cocircular"):
        if "turn_rad" in extra:
            out *= max(0.0, math.cos(abs(float(extra["turn_rad"])))) ** 2
    elif kind == "corner_turn":
        turn = abs(float(extra.get("turn_rad", 0.0)))
        turn = min(turn, math.pi / 2.0)
        out *= 1.0 - 0.5 * turn / (math.pi / 2.0)
    elif kind == "parallel_edge":
        sc = min(1.0, max(0.0, float(extra.get("sin_chord", 1.0))))
        out *= sc * sc
    elif kind == "junction_link":
        out *= 0.7
    elif kind == "termination":
        out *= 0.7
    elif kind == "amodal_link":
        own = abs(float(extra.get("border_own_mean", 1.0)))
        out *= 0.6 + 0.4 * min(1.0, own)
    elif kind == "border_ownership":
        own = min(1.0, abs(float(extra.get("border_own_mean", 1.0))))
        out *= 0.6 + 0.4 * own
    elif kind in ("surface_fold", "texture_boundary", "fold_step"):
        ss = min(1.0, max(0.0, float(extra.get("step_strength", 1.0))))
        out *= 0.5 + 0.5 * ss
    elif "normal_agree" in extra:
        na = min(1.0, max(0.0, float(extra["normal_agree"])))
        out *= 0.5 + 0.5 * na
    return float(max(0.0, min(1.0, decay * out)))
```

### `matching/m70/continuity.py:124-134` — def `kind_affinity`

```python
def kind_affinity(kind_a: str, kind_b: str) -> float:
    """Graded physical compatibility of two typed edge kinds, [0, 1]."""
    if kind_a == kind_b:
        return 1.0
    fa, fb = KIND_FAMILY.get(kind_a), KIND_FAMILY.get(kind_b)
    if fa is None or fb is None:
        return 0.0
    if fa == fb:
        return KIND_SOFT_SAME_FAMILY
    return float(_FAMILY_AFFINITY.get((fa, fb),
                                      _FAMILY_AFFINITY.get((fb, fa), 0.0)))
```

### `matching/m70/contracts.py:38-38` — const `COLOUR_CONSTANCY_MODES`

```python
COLOUR_CONSTANCY_MODES = ("none", "grey_world", "retinex", "border_illuminant")
```

### `matching/m70/contracts.py:556-602` — class `ChannelGeometry`

```python
class ChannelGeometry:
    """One channel's continuity graph over a view's shared Place IDs.

    The four graphs built for a view MUST carry byte-identical ``place_ids``
    sets (the Item-3 gate -- see :func:`assert_shared_place_ids`) while keeping
    distinct typed edges.
    """
    channel: str
    view_id: str
    place_ids: Tuple[str, ...]      # canonical: sorted, unique
    edges: Tuple[GeometryEdge, ...]

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        if not isinstance(self.view_id, str) or not self.view_id:
            raise ValueError("view_id must be a non-empty string")
        ids = tuple(sorted(set(self.place_ids)))
        if not ids:
            raise ValueError("place_ids must be non-empty")
        object.__setattr__(self, "place_ids", ids)
        edges = tuple(self.edges)
        known = set(ids)
        for e in edges:
            if not isinstance(e, GeometryEdge):
                raise ValueError("edges must be GeometryEdge instances: %r" % (e,))
            if e.a not in known or e.b not in known:
                raise ValueError(
                    "edge %s->%s references a Place outside place_ids (%s)"
                    % (e.a, e.b, self.channel))
        object.__setattr__(self, "edges", edges)

    @property
    def edge_types(self) -> Tuple[str, ...]:
        return tuple(sorted({e.kind for e in self.edges}))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_GEOMETRY, "channel": self.channel,
                "view_id": self.view_id, "place_ids": list(self.place_ids),
                "edges": [e.to_dict() for e in self.edges]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ChannelGeometry":
        _schema(d, SCHEMA_GEOMETRY)
        return cls(channel=d["channel"], view_id=d["view_id"],
                   place_ids=tuple(d["place_ids"]),
                   edges=tuple(GeometryEdge.from_dict(e) for e in d.get("edges", ())))
```

### `matching/m70/contracts.py:502-552` — class `GeometryEdge`

```python
class GeometryEdge:
    """One typed continuity relation between two Places of the SAME view.

    All frame-to-frame quantities obey the Directed Frame Rule: ``bearing`` is
    the signed mod-2pi bearing of ``b`` measured in ``a``'s directed frame
    (canonical [0, 2*pi)), ``distance`` is a continuous normalized length
    (r/extent, never floored).  [M3] ``scale_ratio`` was removed (schema v2):
    within a single view's map it could only ever be the dead constant 0.0.
    """
    a: str
    b: str
    kind: str                      # channel-specific typed relation (see ChannelGeometry)
    weight: float                  # graded, continuous in [0, 1]
    bearing: float                 # signed mod-2pi bearing of b in a's frame
    distance: float                # continuous normalized distance, >= 0
    extra: Tuple[Tuple[str, float], ...] = ()   # kind-specific scalars

    def __post_init__(self) -> None:
        for name in ("a", "b", "kind"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        w = _finite(self.weight, "weight")
        if not (0.0 <= w <= 1.0):
            raise ValueError("weight must be in [0, 1], got %r" % (w,))
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "bearing", _mod2pi(self.bearing, "bearing"))
        d = _finite(self.distance, "distance")
        if d < 0.0:
            raise ValueError("distance must be >= 0, got %r" % (d,))
        object.__setattr__(self, "distance", d)
        extra = tuple(self.extra or ())
        for pair in extra:
            if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
                raise ValueError("extra entries must be (name, float): %r" % (pair,))
        object.__setattr__(self, "extra",
                           tuple((str(k), _finite(v, "extra.%s" % k))
                                 for k, v in extra))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EDGE, "a": self.a, "b": self.b, "kind": self.kind,
                "weight": self.weight, "bearing": self.bearing,
                "distance": self.distance,
                "extra": [list(p) for p in self.extra]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GeometryEdge":
        _schema(d, SCHEMA_EDGE)
        return cls(a=d["a"], b=d["b"], kind=d["kind"], weight=d["weight"],
                   bearing=d["bearing"], distance=d["distance"],
                   extra=tuple(tuple(p) for p in d.get("extra", ())))
```

### `matching/m70/contracts.py:46-46` — const `KERNEL_MODE`

```python
KERNEL_MODE: str = "per_dim"
```

### `matching/m70/contracts.py:45-45` — const `KERNEL_MODES`

```python
KERNEL_MODES: Tuple[str, ...] = ("per_dim", "legacy")
```

### `matching/m70/contracts.py:770-856` — class `PlaceMap`

```python
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"))
```

### `matching/m70/contracts.py:86-86` — const `READOUT_DIMS`

```python
READOUT_DIMS: Dict[str, int] = READOUT_DIMS_V1
```

### `matching/m70/contracts.py:138-158` — const `READOUT_SCALES`

```python
READOUT_SCALES: Dict[str, Tuple[float, ...]] = {
    "BOUNDARY": (3.0225, 3.1227, 3.2103, 3.1160, 3.1035, 3.2569, 3.1990, 3.0398, 2.6903, 2.8058, 3.1060, 3.1409, 3.1485, 2.9468, 2.8301, 2.6746, 2.4508, 2.7018, 3.0929, 3.0245, 3.0318, 2.9292, 2.6527, 2.4884, 0.4236, 0.2500, 0.5000, 3.2047, 0.2500, 0.2500, 0.3850, 0.1924, 0.1446, 0.1202, 0.1000, 0.1000, 0.1093, 0.1374, 0.1867,
                 # [Part 4 extended] chroma hist8 (mirror lum scales) +
                 # logratio + curv moments + entropy/harmonic/polarity/phase
                 0.1924, 0.1446, 0.1202, 0.1000, 0.1000, 0.1093, 0.1374, 0.1867,
                 1.5000, 1.0000, 1.0000, 0.3000, 0.5000, 0.3000, 0.3000, 0.5000,
                 0.5000, 0.3000, 0.3000),
    "COLOUR": (10.5757, 31.4048, 10.8016, 31.7852, 11.0854, 32.0053, 11.3244, 32.2710, 11.3134, 32.2936, 11.0832, 32.1008, 10.7801, 31.7388, 10.5747, 31.4446, 9.9114, 29.8215, 10.4476, 31.1431, 11.2544, 32.3077, 11.7540, 32.5747, 11.7584, 32.4949, 11.2555, 32.3811, 10.4891, 31.2150, 9.9223, 29.8360, 9.1524, 27.8330, 10.0004, 30.1981, 11.3341, 32.4618, 11.9238, 32.3677, 11.9847, 32.4305, 11.3668, 32.6364, 10.0201, 30.1758, 9.1770, 27.8555, 0.7597, 0.6429, 0.1875, 19.8634, 10.6459, 31.2522, 13.6293, 3.5860, 10.5508,
                 # [Part 4 extended + 1D.5a] ΔL/100, Δchroma/100,
                 # chroma_share, edge-sided dAB/100 (placeholder)
                 0.0800, 0.0500, 0.2500, 0.0500),
    "SURFACE": (0.1594, 0.1616, 0.1662, 0.1674, 0.1675, 0.1659, 0.1628, 0.1585, 0.1554, 0.1591, 0.1635, 0.1586, 0.1612, 0.1618, 0.1582, 0.1551, 0.1492, 0.1573, 0.1639, 0.1628, 0.1619, 0.1623, 0.1568, 0.1480, 0.1529, 0.2191, 0.2500, 0.0973, 0.4754, 0.3674, 69.7800, 0.7782, 0.5497),
    # C4 ETH-80 FIT-only calibration; see docs/wiring.md.
    "STRUCTURE": (0.13844090283475205, 0.6984584516640034, 0.7086894911514621,
                  0.25, 0.2960763470099562, 0.2574040960566302, 0.23846152741417245,
                  # [Part 4 extended] tangent hist 3x4 + chroma contour 4+4
                  # + annulus valid frac + annulus energy
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000,
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000,
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 3.0000),
}
```

### `matching/m70/contracts.py:232-234` — const `READOUT_TEMPERATURE`

```python
READOUT_TEMPERATURE: Dict[str, float] = {
    "BOUNDARY": 0.0771, "COLOUR": 0.1695, "SURFACE": 0.4415, "STRUCTURE": 0.3593578805181601,
}
```

### `matching/m70/contracts.py:627-711` — class `SharedAlignment`

```python
class SharedAlignment:
    """THE one shared Place A -> Place B correspondence for a view pair.

    Pose carries anisotropic x/y scale and bounded tilt so 45-90 degree
    out-of-plane ETH-80 views are representable without a rigid-2D rejection.
    ``channel_scores`` are evaluated at THIS SAME pair (per channel, no
    per-channel re-alignment).
    """
    query_view: str
    stored_view: str
    pairs: Tuple[Tuple[str, str], ...]      # (place_a, place_b), sorted by a, one-to-one
    rotation: float                         # canonical [0, 2*pi)
    scale_x: float                          # > 0
    scale_y: float                          # > 0
    translation: Tuple[float, float]
    tilt_deg: float                         # out-of-plane tilt, [-90, 90]
    combined_score: float                   # shared-reference score, finite
    channel_scores: Tuple[Tuple[str, float], ...]   # sorted by channel, finite

    def __post_init__(self) -> None:
        for name in ("query_view", "stored_view"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        pairs = tuple(tuple(p) for p in self.pairs)
        seen = set()
        seen_b = set()
        last = None
        for p in pairs:
            if len(p) != 2 or not all(isinstance(s, str) and s for s in p):
                raise ValueError("pairs entries must be (place_id, place_id): %r" % (p,))
            if p[0] in seen:
                raise ValueError("duplicate query place in shared pairs: %r" % (p[0],))
            #: [Finding A] one-to-one means BOTH sides: a duplicate stored
            #: place would silently alias two query Places onto one target.
            if p[1] in seen_b:
                raise ValueError("duplicate stored place in shared pairs: %r" % (p[1],))
            seen.add(p[0])
            seen_b.add(p[1])
            if last is not None and p[0] < last:
                raise ValueError("pairs must be sorted by query place")
            last = p[0]
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "rotation", _mod2pi(self.rotation, "rotation"))
        for name in ("scale_x", "scale_y"):
            s = _finite(getattr(self, name), name)
            if s <= 0.0:
                raise ValueError("%s must be > 0, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, s)
        object.__setattr__(self, "translation", _f2(self.translation, "translation"))
        tilt = _finite(self.tilt_deg, "tilt_deg")
        if not (-90.0 <= tilt <= 90.0):
            raise ValueError("tilt_deg must be in [-90, 90], got %r" % (tilt,))
        object.__setattr__(self, "tilt_deg", tilt)
        object.__setattr__(self, "combined_score", _finite(self.combined_score,
                                                           "combined_score"))
        scores = tuple((str(c), _finite(s, "channel_score")) for c, s in
                       tuple(self.channel_scores or ()))
        got = [c for c, _ in scores]
        if len(set(got)) != len(got) or any(c not in CHANNELS for c in got):
            raise ValueError("channel_scores must be unique M70 channels: %r" % (got,))
        object.__setattr__(self, "channel_scores", tuple(sorted(scores)))

    @property
    def place_pairs(self) -> Tuple[Tuple[str, str], ...]:
        return self.pairs

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_ALIGNMENT, "query_view": self.query_view,
                "stored_view": self.stored_view,
                "pairs": [list(p) for p in self.pairs],
                "rotation": self.rotation, "scale_x": self.scale_x,
                "scale_y": self.scale_y, "translation": list(self.translation),
                "tilt_deg": self.tilt_deg, "combined_score": self.combined_score,
                "channel_scores": [list(s) for s in self.channel_scores]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SharedAlignment":
        _schema(d, SCHEMA_ALIGNMENT)
        return cls(query_view=d["query_view"], stored_view=d["stored_view"],
                   pairs=tuple(tuple(p) for p in d["pairs"]),
                   rotation=d["rotation"], scale_x=d["scale_x"], scale_y=d["scale_y"],
                   translation=tuple(d["translation"]), tilt_deg=d["tilt_deg"],
                   combined_score=d["combined_score"],
                   channel_scores=tuple(tuple(s) for s in d.get("channel_scores", ())))
```

### `matching/m70/placemap.py:437-454` — def `_in_region`

```python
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
```
