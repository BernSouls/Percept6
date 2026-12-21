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
