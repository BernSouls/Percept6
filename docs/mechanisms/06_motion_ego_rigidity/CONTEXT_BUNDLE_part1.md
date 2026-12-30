# CONTEXT BUNDLE — 06_motion_ego_rigidity

HEAD: 0da90bde12b79d5f23a761b65650628fc5431a15  (commit date 2026-12-30)

## Owned files (primary ownership)

- `matching/m70/dorsal.py` (1430 lines)
- `p6ext/accumulate.py` (57 lines)
- `p6ext/deform.py` (397 lines)
- `p6ext/ego.py` (299 lines)
- `p6ext/fg_split.py` (183 lines)
- `p6ext/keyframe.py` (269 lines)
- `p6ext/projectors.py` (112 lines)
- `p6ext/rigidity.py` (337 lines)
- `p6ext/stage0b.py` (54 lines)
- `p6ext/views.py` (107 lines)
- slice `p6ext/runner.py:183-552` — tracked_view_input incl. B2 colour-continuity proposals
- slice `p6ext/runner.py:589-603` — _ego_similarity_2d
- slice `p6ext/runner.py:848-890` — _founding_cohort

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:matching/m70/dorsal.py`
- block 3: `owned:p6ext/accumulate.py`
- block 4: `owned:p6ext/deform.py`
- block 5: `owned:p6ext/ego.py`
- block 6: `owned:p6ext/fg_split.py`
- block 7: `owned:p6ext/keyframe.py`
- block 8: `owned:p6ext/projectors.py`
- block 9: `owned:p6ext/rigidity.py`
- block 10: `owned:p6ext/stage0b.py`
- block 11: `owned:p6ext/views.py`
- block 12: `slice:p6ext/runner.py:183`
- block 13: `slice:p6ext/runner.py:589`
- block 14: `slice:p6ext/runner.py:848`
- block 15: `ext:matching/m70/camera_adapter.py:CameraPose`
- block 16: `ext:matching/m70/camera_adapter.py:validate_rotation`
- block 17: `ext:matching/m70/contracts.py:GeometryEdge`
- block 18: `ext:matching/m70/contracts.py:Place`
- block 19: `ext:matching/m70/contracts.py:PlaceMap`
- block 20: `ext:matching/m70/contracts.py:PlaceReadouts`
- block 21: `ext:matching/m70/contracts.py:SharedAlignment`
- block 22: `ext:matching/m70/geometry_ops.py:size_ratio`
- block 23: `ext:matching/m70/salience.py:CommonFateSocket`
- block 24: `caller:p6ext/runner.py:1`
- block 25: `caller:p6ext/runner.py:21`
- block 26: `caller:p6ext/runner.py:82`
- block 27: `caller:scripts/inspect_channels.py:147`
- block 28: `caller:scripts/inspect_memory.py:1`
- block 29: `caller:scripts/inspect_memory.py:49`
- block 30: `caller:scripts/inspect_memory.py:1624`
- block 31: `caller:scripts/make_traces_z8b.py:6`
- block 32: `caller:scripts/make_traces_z8b.py:35`
- block 33: `caller:scripts/make_traces_z95.py:20`
- block 34: `caller:scripts/make_traces_z95.py:98`
- block 35: `caller:scripts/make_xray_z8b.py:284`
- block 36: `caller:scripts/make_xray_z8b.py:326`
- block 37: `caller:scripts/pc_eval_cues_video.py:7`
- block 38: `caller:scripts/pc_eval_cues_video.py:37`
- block 39: `caller:scripts/pc_eval_cues_video.py:88`
- block 40: `caller:scripts/pc_eval_video.py:45`
- block 41: `caller:scripts/pc_eval_video.py:574`
- block 42: `caller:scripts/pc_eval_video.py:666`
- block 43: `caller:scripts/pc_eval_w_trackA_bonn.py:477`
- block 44: `caller:scripts/pc_eval_w_trackA_bonn.py:584`
- block 45: `caller:p6ext/adapters.py:1`
- block 46: `caller:p6ext/adapters.py:23`
- block 47: `__PINS__`

### `matching/m70/dorsal.py:1-1430`

```python
"""Stateless dorsal perception. Image x right, y down; time in frames."""
from __future__ import annotations
from dataclasses import dataclass, replace
from math import atan2, hypot, tau, isfinite, radians, sin, cos
from typing import Tuple
import numpy as np

Point = Tuple[float, float]
TOP_K = 8


def angle(y, x, frame=0.):
    return ((atan2(y, x)-frame) % tau) % tau


def _clip(c):
    if not isfinite(c):
        raise ValueError('nonfinite confidence')
    return max(0., min(1., float(c)))


try:
    from matching.m70.contracts import (CHANNELS, GeometryEdge, Place, PlaceMap,
                                        PlaceReadouts, SharedAlignment)
    if not hasattr(GeometryEdge, 'schema'):
        from matching.m70 import contracts as _contracts
        GeometryEdge.schema = _contracts.SCHEMA_EDGE
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.contracts'):
        raise
    CHANNELS = ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')

    @dataclass(frozen=True)
    class Place:
        place_id: str
        view_id: str
        object_id: str
        landmark: str
        anchor: Point
        centroid: Point
        extent: float
        frame_angle: float
        r_norm: float
        theta: float
        curvature_norm: float
        n_rings: int
        n_sectors: int
        z: float = 0.
        sigma_z: float = 0.
        observable_z: bool = False

        def __post_init__(self):
            if not (self.extent > 0 and self.r_norm >= 0 and 0 <= self.theta < tau
                    and 0 <= self.frame_angle < tau):
                raise ValueError('invalid Place geometry')
            object.__setattr__(self, 'observable_z', bool(self.observable_z))

        def to_dict(self):
            return vars(self).copy()

        @classmethod
        def from_dict(cls, d):
            return cls(**dict(d, anchor=tuple(d['anchor']), centroid=tuple(d['centroid'])))

    #: [Build F2 + 1B.3] v1-only fallback dims, mirroring
    #: contracts.READOUT_DIMS_V1 (extended 58/61/33/29); the deleted
    #: v2 descriptor's atomic dims (17/8/10/24) are gone for good.
    READOUT_DIMS = {'BOUNDARY': 58, 'COLOUR': 61, 'SURFACE': 33, 'STRUCTURE': 29}

    @dataclass(frozen=True)
    class PlaceReadouts:
        place_id: str
        boundary: tuple = ()
        colour: tuple = ()
        surface: tuple = ()
        structure: tuple = ()
        schema = 'm70-readouts-v7'  # [1D.5a] bumped with contracts.SCHEMA_READOUTS

        def __post_init__(self):
            if not isinstance(self.place_id, str) or not self.place_id:
                raise ValueError('place_id must be a non-empty string')
            for ch, dim in READOUT_DIMS.items():
                name = ch.lower()
                v = tuple(map(float, getattr(self, name)))
                if len(v) != dim:
                    raise ValueError(
                        'invalid readout: ' + ch + ' (dorsal fallback is '
                        'v1-only: expected %d dims, got %d; use contracts '
                        'for descriptor v2)' % (dim, len(v)))
                if not all(map(isfinite, v)):
                    raise ValueError('invalid readout: ' + ch)
                object.__setattr__(self, name, v)

        def channel(self, name):
            if name not in READOUT_DIMS:
                raise KeyError('unknown channel %r' % (name,))
            return getattr(self, name.lower())

        def to_dict(self):
            return dict(vars(self), schema=self.schema)

        @classmethod
        def from_dict(cls, d):
            data = dict(d)
            if data.pop('schema', None) != cls.schema:
                raise ValueError('wrong readout schema')
            return cls(**data)

    @dataclass(frozen=True)
    class PlaceMap:
        view_id: str
        object_id: str
        centroid: Point
        extent: float
        support_radius: float
        places: Tuple[Place, ...]
        readouts: Tuple[PlaceReadouts, ...]

        def __post_init__(self):
            if self.place_ids != tuple(sorted(set(self.place_ids))) or self.place_ids != tuple(
                    r.place_id for r in self.readouts):
                raise ValueError('expected sorted unique IDs and parallel readouts')

        @property
        def place_ids(self):
            return tuple(p.place_id for p in self.places)

        @property
        def by_id(self):
            return {p.place_id: p for p in self.places}

        def readout_by_id(self):
            return {r.place_id: r for r in self.readouts}

        def to_dict(self):
            return dict(vars(self), places=[p.to_dict() for p in self.places],
                        readouts=[r.to_dict() for r in self.readouts])

        @classmethod
        def from_dict(cls, d):
            return cls(**dict(d, centroid=tuple(d['centroid']),
                              places=tuple(map(Place.from_dict, d['places'])),
                              readouts=tuple(map(PlaceReadouts.from_dict, d['readouts']))))

    @dataclass(frozen=True)
    class GeometryEdge:
        a: str
        b: str
        kind: str
        weight: float
        bearing: float
        distance: float
        extra: Tuple[Tuple[str, float], ...] = ()
        schema = 'm70-geometry-edge-v2'

        def __post_init__(self):
            if not (0 <= self.weight <= 1 and 0 <= self.bearing < tau and self.distance >= 0):
                raise ValueError('invalid edge')

        def to_dict(self):
            return dict(vars(self), schema=self.schema)

        @classmethod
        def from_dict(cls, d):
            data = dict(d)
            if data.pop('schema') != cls.schema:
                raise ValueError('wrong edge schema')
            return cls(**dict(data, extra=tuple(map(tuple, data.get('extra', ())))))

    @dataclass(frozen=True)
    class SharedAlignment:
        pairs: Tuple[Tuple[str, str], ...]
        rotation: float
        scale_x: float
        scale_y: float
        translation: Point
        tilt_deg: float

        def __post_init__(self):
            a = tuple(i for i, _ in self.pairs)
            if not (0 <= self.rotation < tau and a == tuple(sorted(set(a)))
                    and len({j for _, j in self.pairs}) == len(a)):
                raise ValueError('invalid alignment')

        def to_dict(self):
            return vars(self).copy()

        @classmethod
        def from_dict(cls, d):
            return cls(**dict(d, pairs=tuple(map(tuple, d['pairs'])),
                              translation=tuple(d['translation'])))


@dataclass(frozen=True)
class DorsalGeometry:
    view_id: str
    place_ids: Tuple[str, ...]
    edges: Tuple[GeometryEdge, ...]
    schema = 'm70-dorsal-geometry-v1'
    channel = 'DORSAL'

    def __post_init__(self):
        ids = set(self.place_ids)
        if tuple(sorted(ids)) != self.place_ids or any(
                e.a not in ids or e.b not in ids for e in self.edges):
            raise ValueError('noncanonical geometry')

    def to_dict(self):
        return dict(schema=self.schema, channel=self.channel, view_id=self.view_id,
                    place_ids=list(self.place_ids), edges=[e.to_dict() for e in self.edges])

    @classmethod
    def from_dict(cls, d):
        if (d['schema'], d['channel']) != (cls.schema, cls.channel):
            raise ValueError('wrong dorsal contract')
        return cls(d['view_id'], tuple(d['place_ids']), tuple(map(GeometryEdge.from_dict, d['edges'])))


@dataclass(frozen=True)
class Flow:
    place_id: str
    vx: float = 0.
    vy: float = 0.
    coherence: float = 0.
    normal_only: bool = False
    confidence: float = 0.
    state: str = ''
    reason: str = ''

    def __post_init__(self):
        c = _clip(self.confidence)
        if not isfinite(self.speed) or not isfinite(self.coherence):
            raise ValueError('nonfinite flow')
        coherence = max(0., min(1., float(self.coherence)))
        object.__setattr__(self, 'coherence', coherence)
        state = self.state or ('aperture_1d' if self.normal_only else
                               'measured' if c else 'unmeasurable')
        if state not in ('measured', 'aperture_1d', 'unmeasurable') or (state == 'measured' and not c):
            raise ValueError('invalid flow state or confidence')
        normal = state == 'aperture_1d'
        reason = ('measured_zero' if not self.speed else 'ok') if state == 'measured' else (
            'aperture_1d' if normal else self.reason or 'missing')
        object.__setattr__(self, 'state', state)
        object.__setattr__(self, 'reason', reason)
        object.__setattr__(self, 'normal_only', normal)
        object.__setattr__(self, 'confidence', min(c, .1) if normal else 0. if state == 'unmeasurable' else c)

    @property
    def speed(self):
        return hypot(self.vx, self.vy)

    @property
    def direction(self):
        return angle(self.vy, self.vx)

    @property
    def observable(self):
        return self.state == 'measured'

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass(frozen=True)
class MotionField:
    samples: Tuple[Flow, ...]

    @property
    def place_ids(self):
        return tuple(f.place_id for f in self.samples)

    def to_dict(self):
        return {'samples': [f.to_dict() for f in self.samples]}

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(map(Flow.from_dict, d['samples'])))


def _check(pm, field):
    if pm.place_ids != field.place_ids:
        raise ValueError('motion must follow canonical place_ids')


def tracked(pm, source, alignment=None, *, confidence=None):
    """Tracks: (vx,vy[,confidence]), dicts or get_velocity(id), or next map.
    Optional confidence mapping keyed by (a,b) or a, parallel sequence, or callable(a,b).
    """
    pairs = dict(alignment.pairs) if alignment is not None else None
    targets = {p.place_id: p for p in source.places} if hasattr(source, 'places') else None

    def read(i, p):
        k = p.place_id
        try:
            j = pairs[k] if pairs is not None else k
            if targets is not None:
                v = np.subtract(targets[j].anchor, p.anchor)
            else:
                v = source.get_velocity(k) if hasattr(source, 'get_velocity') else source[k]
            if v is None:
                return Flow(k)
            if isinstance(v, dict):
                v = (v['vx'], v['vy'], v.get('confidence', 1.))
            if len(v) == 2 and not np.isscalar(v[0]):
                v = (*v[0], v[1])
            x, y, c = map(float, v if len(v) == 3 else (*v, 1.))
            if confidence is not None:
                if callable(confidence):
                    c = confidence(k, j)
                elif hasattr(confidence, 'get'):
                    c = confidence.get((k, j), confidence.get(k, c))
                else:
                    c = confidence[i]
            elif hasattr(source, 'get_confidence'):
                c = source.get_confidence(k)
            c = float(c)
        except KeyError:
            return Flow(k)
        if not (isfinite(hypot(x, y)) and isfinite(c)):
            return Flow(k, reason='nonfinite')
        return Flow(k, x, y, confidence=c) if c > 0 else Flow(k, reason='zero_confidence')
    return MotionField(tuple(read(i, p) for i, p in enumerate(pm.places)))


def _box(a, r):
    for axis in (0, 1):
        padding = [(0, 0), (0, 0)]
        padding[axis] = (r+1, r)
        s = np.pad(a, padding, mode='edge').cumsum(axis)
        n = 2*r+1
        a = (np.take(s, range(n, s.shape[axis]), axis) -
             np.take(s, range(s.shape[axis]-n), axis)) / n
    return a


def _sample(a, x, y):
    h, w = a.shape
    x, y = np.clip(x, 0, w-1), np.clip(y, 0, h-1)
    i, j = np.minimum(x.astype(int), w-2), np.minimum(y.astype(int), h-2)
    dx, dy = x-i, y-j
    return ((1-dy)*((1-dx)*a[j, i]+dx*a[j, i+1]) +
            dy*((1-dx)*a[j+1, i]+dx*a[j+1, i+1]))


def _dense(a, b, r, levels, iterations):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (a.ndim != 2 or a.shape != b.shape or min(a.shape) < 4 or
            not np.isfinite(a).all() or not np.isfinite(b).all() or
            min(r, levels, iterations) < 1):
        raise ValueError('expected finite matching 2D frames and positive settings')
    scale = max(float(np.ptp(a)), float(np.ptp(b)), 1.)
    pyramid = [(a/scale, b/scale)]
    while len(pyramid) < levels and min(pyramid[-1][0].shape) >= 4*r+8:
        pyramid.append(tuple(_box(im, 1)[::2, ::2] for im in pyramid[-1]))
    u = None
    for a, b in reversed(pyramid):
        y, x = np.indices(a.shape, dtype=float)
        if u is None:
            u, v = np.zeros_like(a), np.zeros_like(a)
        else:
            u, v = (2*_sample(t, x/2, y/2) for t in (u, v))
        gy, gx = np.gradient(a)
        xx, xy, yy = (_box(t, r) for t in (gx*gx, gx*gy, gy*gy))
        gap = np.hypot(xx-yy, 2*xy)
        hi, lo = (xx+yy+gap)/2, (xx+yy-gap)/2
        coherence = np.clip(gap/(xx+yy+1e-15), 0, 1)
        normal = (lo < np.maximum(hi*.025, 1e-6)) & (hi > 1e-5)
        phi = .5*np.arctan2(2*xy, xx-yy)
        c, s = np.cos(phi), np.sin(phi)
        d = c*u+s*v
        u, v = np.where(normal, d*c, u), np.where(normal, d*s, v)
        det = np.maximum(xx*yy-xy**2, 1e-14)
        for _ in range(iterations):
            rhs = a-_sample(b, x+u, y+v)+gx*u+gy*v
            ex = _box(gx*rhs, r)-xx*u-xy*v
            ey = _box(gy*rhs, r)-xy*u-yy*v
            dn = (c*ex+s*ey)/np.maximum(hi, 1e-8)
            du = np.where(normal, dn*c, (yy*ex-xy*ey)/det)
            dv = np.where(normal, dn*s, (xx*ey-xy*ex)/det)
            step = np.where(hi > 1e-5, .8/np.maximum(1, np.hypot(du, dv)), 0.)
            u, v = u+step*du, v+step*dv
    mse = np.maximum(_box((a-_sample(b, x+u, y+v))**2, r), 0)
    conf = np.where(normal, .08, lo/(np.maximum(lo, 0)+1e-5)) / (1+mse/(hi+1e-6))
    h, w = a.shape
    outside = (x+u < 0) | (y+v < 0) | (x+u > w-1) | (y+v > h-1)
    invalid = np.select([hi <= 1e-5, outside, mse >= 2*hi], [1, 2, 3], default=0)
    return u, v, coherence, normal, np.clip(conf, 0, 1), invalid


def image_flow(pm, frame_t, frame_t1, *, radius=4, levels=3, iterations=7):
    """Bilinear continuous channels; conservatively flag any contributing 1D constraint."""
    u, v, coh, normal, conf, invalid = _dense(frame_t, frame_t1, radius, levels, iterations)
    h, w = u.shape

    def read(p):
        x, y = p.anchor
        k = p.place_id
        if not (isfinite(x) and isfinite(y)):
            return Flow(k, reason='nonfinite')
        if not (0 <= x <= w-1 and 0 <= y <= h-1):
            return Flow(k, reason='oob')
        i, j = int(x), int(y)
        bad = invalid[j:j+1+int(y>j), i:i+1+int(x>i)].max()
        if bad:
            return Flow(k, reason=('', 'low_texture', 'oob', 'high_residual')[bad])
        dx, dy, co, c = (float(_sample(t, x, y)) for t in (u, v, coh, conf))
        return Flow(k, dx, dy, co, bool(_sample(normal, x, y)), c)
    return MotionField(tuple(map(read, pm.places)))


@dataclass(frozen=True)
class GlobalMotion:
    center: Point
    translation: Point = (0., 0.)
    expansion: float = 0.
    spin: float = 0.
    confidence: float = 0.

    def __post_init__(self):
        object.__setattr__(self, 'confidence', _clip(self.confidence))

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(**dict(d, center=tuple(d['center']), translation=tuple(d['translation'])))

    def predict(self, point):
        x, y = (a-b for a, b in zip(point, self.center))
        return (self.translation[0]+self.expansion*x-self.spin*y,
                self.translation[1]+self.spin*x+self.expansion*y)

    @property
    def divergence(self):
        return 2*self.expansion

    @property
    def curl(self):
        return 2*self.spin

    @property
    def ttc(self):
        rate = hypot(1+self.expansion, self.spin)-1
        return 1/rate if self.confidence and rate > .001 else None


def dominant(pm, field, tolerance=.4):
    """Complex similarity with farthest-first seeds, Huber IRLS and weighted refit."""
    _check(pm, field)
    rows = [(complex(*p.anchor)-complex(*pm.centroid), complex(f.vx, f.vy), f.confidence)
            for p, f in zip(pm.places, field.samples) if f.observable]
    empty = GlobalMotion(pm.centroid)
    if len(rows) < 3:
        return empty
    x, y, weights = map(np.asarray, zip(*rows))
    subset = []
    distance = abs(x-x.mean())
    best = np.inf
    for _ in range(min(20, len(x))):
        i = int(distance.argmax())
        if subset and distance[i] < 1e-6:
            break
        for j in subset:
            k = (y[i]-y[j])/(x[i]-x[j])
            b = y[i]-k*x[i]
            loss = weights @ np.minimum(abs(y-b-k*x)**2, tolerance**2)
            if loss < best:
                best, coef = loss, (b, k)
        distance = np.minimum(distance, abs(x-x[i])) if subset else abs(x-x[i])
        subset.append(i)
    if not np.isfinite(best):
        return empty
    A = np.column_stack((np.ones_like(x), x))
    for _ in range(6):
        err = abs(y-A@coef)
        w = np.sqrt(weights*np.minimum(1., tolerance*.15/np.maximum(err, 1e-10)))
        coef = np.linalg.lstsq(A*w[:,None], y*w, rcond=None)[0]
    inliers = abs(y-A@coef) < tolerance
    if inliers.sum() < 3 or inliers.mean() <= .5:
        return empty
    w = np.sqrt(weights[inliers])
    coef, _, rank, _ = np.linalg.lstsq(A[inliers]*w[:,None], y[inliers]*w, rcond=None)
    if rank < 2:
        return empty
    b, k = coef
    return GlobalMotion(pm.centroid, (float(b.real), float(b.imag)), float(k.real),
                        float(k.imag), float(weights[inliers].sum()/len(x)))


@dataclass(frozen=True)
class CameraMotion:
    focal_px: float
    baseline: Point
    static_ids: Tuple[str, ...]
    noise_px: float = .2

    def __post_init__(self):
        if not (self.focal_px > 0 and self.noise_px > 0 and
                all(map(isfinite, (*self.baseline, self.focal_px, self.noise_px)))):
            raise ValueError('finite camera, positive focal length and noise required')

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(**dict(d, baseline=tuple(d['baseline']), static_ids=tuple(d['static_ids'])))


@dataclass(frozen=True)
class Depth:
    place_id: str
    z: float = 0.
    sigma_z: float = 0.
    rigidity_err: float = 0.
    observable: bool = False
    reason: str = 'unmatched'
    frame_view_id: str | None = None

    def __post_init__(self):
        if self.frame_view_id is not None and (not isinstance(self.frame_view_id, str)
                                               or not self.frame_view_id.strip()):
            raise ValueError('frame_view_id must be a non-empty string or None')

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def _lift(pm, depths):
    # [Pack 1] observable_z flips True ONLY for a measured depth: the
    # z=0.0 / sigma_z=0.0 defaults stay the unlifted sentinel otherwise.
    places = tuple(replace(p, z=d.z, sigma_z=d.sigma_z, observable_z=True)
                   if d.observable else replace(p, z=0.0, sigma_z=0.0,
                                                observable_z=False)
                   for p, d in zip(pm.places, depths))
    return replace(pm, places=places), depths


def lift_places_3d(place_map, motion_field, *, camera_motion=None):
    """Opt-in lateral camera translation only. Input flow must be derotated."""
    _check(place_map, motion_field)
    cam = camera_motion
    static = set(cam.static_ids) if cam else set()
    bx, by = cam.baseline if cam else (0., 0.)
    B = hypot(bx, by)

    def lift(f):
        k = f.place_id
        if not B:
            return Depth(k, reason='no_baseline', frame_view_id=place_map.view_id)
        if k not in static:
            return Depth(k, reason='not_static', frame_view_id=place_map.view_id)
        if not f.observable:
            return Depth(k, frame_view_id=place_map.view_id)
        disparity = -(f.vx*bx+f.vy*by)/B
        if disparity <= 3*cam.noise_px:
            return Depth(k, reason='weak_disparity', frame_view_id=place_map.view_id)
        if abs(f.vx*by-f.vy*bx)/B > 3*cam.noise_px:
            return Depth(k, reason='high_cross_error', frame_view_id=place_map.view_id)
        z = cam.focal_px*B/disparity
        return Depth(k, z, z*cam.noise_px/disparity, observable=True, reason='ok',
                         frame_view_id=place_map.view_id)
    return _lift(place_map, tuple(map(lift, motion_field.samples)))


def _view(view):
    #: [Build M] explicit camera pose / raw SO(3) matrix (opaque IDs
    #: only via CameraPose); tag/tuple path below is verbatim legacy.
    if not isinstance(view, str):
        try:
            from matching.m70.camera_adapter import CameraPose as _CP
            from matching.m70.camera_adapter import validate_rotation
        except Exception:
            _CP = None
        if _CP is not None and isinstance(view, _CP):
            return np.asarray(view.R, dtype=float)
        try:
            _arr = np.asarray(view, dtype=float)
        except (ValueError, TypeError):
            _arr = None
        if _arr is not None and _arr.shape == (3, 3):
            if _CP is None:
                raise ValueError(
                    "matrix views require matching.m70.camera_adapter")
            return validate_rotation(_arr)
    if isinstance(view, str):
        import re
        view = re.fullmatch(r'([+-]?[\d.]+)-([+-]?[\d.]+)', view)
        if not view:
            raise ValueError('expected elev-azim')
        view = view.groups()
    e, a = map(radians, map(float, view))
    if not (isfinite(e) and isfinite(a)):
        raise ValueError('nonfinite view')
    return np.array([[cos(a), 0., sin(a)], [sin(e)*sin(a), cos(e), -sin(e)*cos(a)],
                     [-cos(e)*sin(a), sin(e), cos(e)*cos(a)]])


def orbit_depth(map_a, map_b, alignment, view_a, view_b, *, sigma_px=.5,
                min_sin_angle=.15, max_rigidity_px=3.):
    """Equal-scale orthographic gallery views, centered at each map centroid.

    Right-handed camera axes: x right, y down, z into the image. For column
    vectors world-to-camera C(elev,azim) = Rx(+elev) @ Ry(+azim), degrees.
    Positive azimuth turns +z toward +x, then positive elevation turns +z
    toward -y. R = C_b @ C_a.T. [Build M] ``view_a``/``view_b`` may also
    be ``camera_adapter.CameraPose`` objects or raw 3x3 SO(3) matrices
    (opaque string IDs only via CameraPose); tag/tuple inputs take the
    verbatim legacy path. Depth is signed relative to the object
    center in A, in pixel units, not absolute range. Alignment supplies IDs only.

    [Build G] Descriptor-agnostic by construction: this reads ONLY
    ``Place.anchor`` / map centroids and the alignment pair IDs (plus the
    informational alignment scales in meta).  No readout column is ever
    touched, so it is safe on descriptor v2 maps exactly as on v1 -- the
    v1-only fallback ``PlaceReadouts`` above can never be reached from
    here.  Unobservable places abstain (`Depth.observable` False with a
    reason; the lifted place keeps the z=0.0 SENTINEL with
    ``observable_z=False`` -- never presented as a measured depth).
    """
    if not (all(map(isfinite, (sigma_px, min_sin_angle, max_rigidity_px))) and
            sigma_px > 0 and 0 <= min_sin_angle <= 1 and max_rigidity_px >= 0):
        raise ValueError('invalid orbit thresholds')
    R = _view(view_b) @ _view(view_a).T
    u, v = R[:2, 2]
    s = hypot(u, v)
    pairs = dict(alignment.pairs)
    targets = {p.place_id: p for p in map_b.places}

    def solve(p):
        k = p.place_id
        q = targets.get(pairs.get(k))
        if q is None:
            return Depth(k, frame_view_id=map_a.view_id)
        if s < min_sin_angle or s <= 1e-12:
            return Depth(k, reason='low_sin_angle', frame_view_id=map_a.view_id)
        x = np.subtract(p.anchor, map_a.centroid)
        rx, ry = np.subtract(q.anchor, map_b.centroid) - R[:2, :2] @ x
        if not isfinite(hypot(rx, ry)):
            return Depth(k, reason='nonfinite', frame_view_id=map_a.view_id)
        err = float(abs(v*rx-u*ry)/s)
        if err > max_rigidity_px:
            return Depth(k, rigidity_err=err, reason='high_rigidity_residual',
                         frame_view_id=map_a.view_id)
        # [Pack 1] exact epipolar-residual uncertainty propagation:
        # sigma_z = hypot(sigma_px, err) / s -- divide by s (the parallax
        # scale), NOT s**2.  The epipolar-perpendicular residual `err` is a
        # second independent error source, so it adds in quadrature with the
        # anchor noise.  A 45-degree planar foreshortening leaves err ~ 0
        # (no false uncertainty); real rigidity drift widens sigma_z.
        return Depth(k, float((u*rx+v*ry)/(s*s)), hypot(sigma_px, err)/s,
                     err, True, 'ok', map_a.view_id)
    lifted, depths = _lift(map_a, tuple(map(solve, map_a.places)))
    meta = {'R': R.tolist(), 'sin_angle': s, 'sigma_px': sigma_px}
    sx = float(getattr(alignment, 'scale_x', 1.0))
    sy = float(getattr(alignment, 'scale_y', 1.0))
    # [Pack 1] alignment_scale is INFORMATIONAL metadata only: the old
    # isotropic |sqrt(sx*sy) - 1| > 0.25 warning misread anisotropic
    # foreshortening as drift and added no information the per-pin sigma_z
    # propagation does not already carry exactly.
    meta['alignment_scale'] = (sx, sy)
    return lifted, depths, meta


@dataclass(frozen=True)
class Component:
    place_ids: Tuple[str, ...]
    centroid: Point
    bounds: Tuple[float, float, float, float]
    velocity: Point

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(d['place_ids']), tuple(d['centroid']), tuple(d['bounds']), tuple(d['velocity']))


@dataclass(frozen=True)
class Scene:
    field: MotionField
    global_motion: GlobalMotion
    residual: MotionField
    geometry: DorsalGeometry
    components: Tuple[Component, ...]
    depths: Tuple[Depth, ...]

    def to_dict(self):
        return dict(field=self.field.to_dict(), global_motion=self.global_motion.to_dict(),
                    residual=self.residual.to_dict(), geometry=self.geometry.to_dict(),
                    components=[c.to_dict() for c in self.components],
                    depths=[d.to_dict() for d in self.depths])

    @classmethod
    def from_dict(cls, d):
        return cls(MotionField.from_dict(d['field']), GlobalMotion.from_dict(d['global_motion']),
                   MotionField.from_dict(d['residual']), DorsalGeometry.from_dict(d['geometry']),
                   tuple(map(Component.from_dict, d['components'])), tuple(map(Depth.from_dict, d['depths'])))


def _candidates(points):
    # Bounded local neighborhoods in two axis sweeps; no dense distance matrix.
    rows = [set() for _ in points]
    for axis in (0, 1):
        order = sorted(range(len(points)), key=lambda i: (points[i][axis], points[i][1-axis]))
        for n, i in enumerate(order):
            for j in order[n+1:n+25]:
                rows[i].add(j)
                rows[j].add(i)
    # [Build Z9.5 F13] union with the true 24 nearest neighbours:
    # the axis sweeps link only the next 24 by each axis order, so
    # in a dense web a point's DIAGONAL neighbours (and same-row
    # neighbours beyond 24 same-x points) never enter the scan --
    # the motion-opposition/accretion evidence behind occlusion
    # order was built from an incomplete neighbourhood.  KD-tree
    # kNN is exact and bounded; on ImportError the legacy sweeps
    # stand alone (previous behaviour).
    n = len(points)
    if n > 1:
        try:
            from scipy.spatial import cKDTree
            _pts = np.asarray(points, float)
            _k = min(25, n)
            _d, _idx = cKDTree(_pts).query(_pts, k=_k)
            for i in range(n):
                for j in _idx[i]:
                    j = int(j)
                    if j != i:
                        rows[i].add(j)
                        rows[j].add(i)
        except Exception:
            pass
    return rows


_COHERENCE_GAP_FACTOR = 2.5


def _rigidity_split(components, points, residual, place_ids, floor):
    """[Build I] opt-in rigidity split (default off; existing
    behaviour is bit-identical when ``rigidity_split=False``).

    Within ONE common-fate component, if residual velocities deviate from
    their median by more than ``floor`` (the caller-supplied measured
    Step 2 rigidity noise floor, in residual-speed units -- no angle or
    motion constants are invented here), split along the principal
    residual-velocity axis (deterministic 1-D 2-means on projections).
    The split is accepted only when both halves have >= 2 places and each
    half's max deviation strictly shrinks versus the parent.  Chains of
    gradual hinge drift (single-linkage neighbours all within tolerance)
    are exactly what this catches.

    [Build Z6] the velocity split now recurses (Build I split only
    once, so a gradual velocity gradient chained head-motion to
    frame-edge clutter in one component -- the cat1 t26 hull cone);
    halves are re-tested until velocity-homogeneous.  A spatial
    backstop then cuts any remaining component at minimum-spanning-
    tree gaps exceeding ``_COHERENCE_GAP_FACTOR`` x its median edge
    (sparse bridges between otherwise coherent clusters), which is
    scale-free and a no-op on uniform place lattices."""
    index = {pid: i for i, pid in enumerate(place_ids)}

    def _make(gidx):
        gidx = sorted(gidx)
        pts = np.array([points[i] for i in gidx])
        vels = [(residual[i].vx, residual[i].vy) for i in gidx]
        return Component(
            tuple(place_ids[i] for i in gidx),
            tuple(map(float, pts.mean(0))),
            tuple(map(float, np.r_[pts.min(0), pts.max(0)])),
            tuple(map(float, np.mean(vels, axis=0))))

    def _maxdev(gidx):
        v = np.array([(residual[i].vx, residual[i].vy) for i in gidx],
                     dtype=float)
        return float(np.linalg.norm(v - np.median(v, axis=0),
                                    axis=1).max())

    def _velocity_halves(idx):
        """Accepted 2-means velocity halves of idx, or None."""
        if len(idx) < 4:
            return None
        vel = np.array([(residual[i].vx, residual[i].vy) for i in idx],
                       dtype=float)
        med = np.median(vel, axis=0)
        dev_max = float(np.linalg.norm(vel - med, axis=1).max())
        if not dev_max > floor:
            return None
        cen = vel - vel.mean(axis=0)
        evals, evecs = np.linalg.eigh(cen.T @ cen)
        axis = evecs[:, int(np.argmax(evals))]
        proj = cen @ axis
        if not float(proj.max()) > float(proj.min()):
            return None
        c_lo, c_hi = float(proj.min()), float(proj.max())
        assign = np.abs(proj - c_hi) < np.abs(proj - c_lo)
        for _ in range(20):
            if assign.all() or not assign.any():
                break
            c_lo = float(proj[~assign].mean())
            c_hi = float(proj[assign].mean())
            new = np.abs(proj - c_hi) < np.abs(proj - c_lo)
            if bool((new == assign).all()):
                break
            assign = new
        groups = [[idx[i] for i in np.flatnonzero(~assign)],
                  [idx[i] for i in np.flatnonzero(assign)]]
        if min(len(groups[0]), len(groups[1])) < 2 or \
                not (_maxdev(groups[0]) < dev_max
                     and _maxdev(groups[1]) < dev_max):
            return None
        return groups

    def _spatial_clusters(idx):
        """MST-gap clusters of idx (backstop), or [idx] unchanged."""
        if len(idx) < 6:
            return [idx]
        pts = np.array([points[i] for i in idx], float)
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        n = len(idx)
        in_tree = np.zeros(n, bool)
        min_d = np.full(n, np.inf)
        parent = -np.ones(n, int)
        min_d[0] = 0.0
        edges = []
        for _ in range(n):
            u = int(np.argmin(np.where(in_tree, np.inf, min_d)))
            in_tree[u] = True
            if parent[u] >= 0:
                edges.append((float(min_d[u]), int(parent[u]), u))
            upd = d[u] < min_d
            min_d = np.where(upd, d[u], min_d)
            parent = np.where(upd & ~in_tree, u, parent)
        if not edges:
            return [idx]
        med = float(np.median([w for w, _, _ in edges]))
        if med <= 0.0:
            return [idx]
        cut = _COHERENCE_GAP_FACTOR * med
        root = list(range(n))

        def _find(x):
            while root[x] != x:
                root[x] = root[root[x]]
                x = root[x]
            return x

        for w, a, b in edges:
            if w <= cut:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    root[ra] = rb
        groups: dict = {}
        for k in range(n):
            groups.setdefault(_find(k), []).append(idx[k])
        return list(groups.values())

    out = []
    for comp in components:
        work = [[index[pid] for pid in comp.place_ids]]
        settled = []
        while work:
            idx = work.pop()
            halves = _velocity_halves(idx)
            if halves is None:
                settled.append(idx)
            else:
                work.extend(halves)
        for idx in settled:
            for cluster in _spatial_clusters(idx):
                out.append(_make(cluster))
    return out


def analyze(pm, field, *, camera_motion=None, tolerance=.4, link_radius=None, top_k=TOP_K,
            rigidity_floor=None):
    """Sparse local graph; component connectivity uses candidates before edge pruning.

    [Part 4] the rigidity split is the SOLE path: any common-fate
    component whose structured residual exceeds ``rigidity_floor``
    (default: ``tolerance``) is split; see :func:`_rigidity_split`.
    Residual velocities are median-smoothed over the 6 nearest
    observable neighbours (the graduated ``smooth_k=6`` median).
    [Build L / #13 doc] ``rigidity_floor`` (and ``tolerance``) are in
    px/frame — per-frame velocity-residual units, NOT static epipolar
    px: the floor is compared against structured residuals of the
    per-sample flow velocities, so a static-image caller must supply
    an explicitly converted value, not a reprojection threshold.
    """
    if tolerance <= 0 or pm.extent <= 0 or not isinstance(top_k, int) or not 0 <= top_k <= TOP_K:
        raise ValueError('invalid tolerance, extent or edge budget')
    if rigidity_floor is not None and not (isfinite(rigidity_floor) and rigidity_floor > 0):
        raise ValueError('invalid rigidity floor')
    g = dominant(pm, field, tolerance)
    _, depths = lift_places_3d(pm, field, camera_motion=camera_motion)
    ids = pm.place_ids
    points = [p.anchor for p in pm.places]
    residual = []
    for pt, f in zip(points, field.samples):
        x, y = g.predict(pt)
        residual.append(replace(f, vx=f.vx-x, vy=f.vy-y) if f.observable else f)
    _cands_all = _candidates(points)
    _residual_raw = residual  # [Part 4] rigidity split measures RAW residuals
    # Spatial median smoothing of residual velocities over nearest
    # observable neighbours: per-place single-track velocities on
    # real video are noise-dominated (shear between neighbours
    # routinely exceeds ``tolerance``), which fragments common-fate
    # components into 2-3 place shards.  Median-of-neighbours keeps
    # coherent regional motion and suppresses single-track jitter.
    _sm = list(residual)
    for i, f in enumerate(residual):
        if not f.observable:
            continue
        _nb = [j for j in _cands_all[i] if residual[j].observable]
        _nb.sort(key=lambda j: hypot(points[j][0]-points[i][0],
                                     points[j][1]-points[i][1]))
        _nb = _nb[:6]
        if not _nb:
            continue
        _vxs = [f.vx] + [residual[j].vx for j in _nb]
        _vys = [f.vy] + [residual[j].vy for j in _nb]
        _sm[i] = replace(f, vx=float(np.median(_vxs)),
                         vy=float(np.median(_vys)))
    residual = _sm
    radius = pm.extent*.45 if link_radius is None else link_radius
    moving = {i for i, f in enumerate(residual) if f.observable and f.speed > tolerance}
    neighbors = {i: set() for i in moving}
    edges = []
    quotas = {'common_fate': 2, 'motion_opposition': 2, 'looming_pair': 1,
              'depth_order': 1, 'spatial_anchor': 2}
    for i, candidates in enumerate(_cands_all):
        x, y = points[i]
        bins = {kind: [] for kind in quotas}
        for j in sorted(candidates):
            dx, dy = points[j][0]-x, points[j][1]-y
            dist = hypot(dx, dy)
            if not dist:
                continue
            bins['spatial_anchor'].append((dist, j, 1., ()))
            a, b = depths[i], depths[j]
            if a.observable and b.observable and b.z-a.z > 2*hypot(a.sigma_z, b.sigma_z):
                bins['depth_order'].append((dist, j, 1., ()))
            if j < i:
                continue  # canonical orientation for symmetric motion cues
            u, v = residual[i], residual[j]
            if not (u.observable and v.observable):
                continue
            shear = hypot(u.vx-v.vx, u.vy-v.vy)
            w = min(u.confidence, v.confidence)
            if dist <= radius:
                if shear <= tolerance and i in moving and j in moving:
                    bins['common_fate'].append((dist, j, w/(1+shear/tolerance), ()))
                    neighbors[i].add(j)
                    neighbors[j].add(i)
                elif shear > tolerance:
                    bins['motion_opposition'].append((dist, j, w*(1-tolerance/shear), ()))
            f, h = field.samples[i], field.samples[j]
            rate = hypot(dx+h.vx-f.vx, dy+h.vy-f.vy)/dist-1
            if rate > .001 and rate*dist > tolerance and shear <= tolerance:
                bins['looming_pair'].append((dist, j, w, (('ttc', float(1/rate)),)))
        budget = top_k
        for kind, cap in quotas.items():
            for dist, j, w, extra in sorted(bins[kind])[:min(cap, budget)]:
                bearing = angle(points[j][1]-y, points[j][0]-x, pm.places[i].frame_angle)
                edges.append(GeometryEdge(a=ids[i], b=ids[j], kind=kind, weight=float(w),
                                          bearing=float(bearing), distance=dist/pm.extent, extra=extra))
                budget -= 1
    components = []
    for start in sorted(moving):
        if start not in moving:
            continue
        stack = [start]
        group = set()
        while stack:
            i = stack.pop()
            if i in moving:
                moving.remove(i)
                group.add(i)
                stack.extend(neighbors[i])
        idx = sorted(group)
        p = np.array([points[i] for i in idx])
        vel = [(residual[i].vx, residual[i].vy) for i in idx]
        components.append(Component(tuple(ids[i] for i in idx), tuple(map(float, p.mean(0))),
                          tuple(map(float, np.r_[p.min(0), p.max(0)])),
                          tuple(map(float, np.mean(vel, axis=0)))))
    floor = tolerance if rigidity_floor is None else float(rigidity_floor)
    # The split measures structured deviation on the RAW residuals:
    # median smoothing (for component formation) would blur exactly
    # the hinge/flex-zone deviation the split exists to detect.
    components = _rigidity_split(components, points, _residual_raw, ids, floor)
    # [Part 4] rigidity split sole path (opt-in param deleted).
    geometry = DorsalGeometry(pm.view_id, ids, tuple(edges))
    return Scene(field, g, MotionField(tuple(residual)), geometry, tuple(components), depths)


def proposals(pm, scene, candidates, *, dt=1., radius_px=None, radius=None):
    """Short-horizon frame tracking only, not cross-view instance matching.
    Default gate is extent/32 pixels. Legacy radius is an alias for radius_px.
    """
    _check(pm, scene.field)
    if radius_px is not None and radius is not None:
        raise ValueError('specify one radius')
    gate = radius_px if radius_px is not None else radius
    gate = pm.extent/32 if gate is None else gate
    if not isfinite(gate) or gate < 0:
        raise ValueError('invalid gate')
    groups = {k: c for c in scene.components for k in c.place_ids}
    rows = []
    for p, f in zip(pm.places, scene.field.samples):
        x, y = p.anchor
        vx, vy = f.vx, f.vy
        if p.place_id in groups:
            u, v = groups[p.place_id].velocity
            a, b = scene.global_motion.predict(p.anchor)
            vx, vy = (vx+u+a)/2, (vy+v+b)/2
        rows.append((p.place_id, tuple(q.place_id for q in candidates.places if not f.observable
                     or hypot(q.anchor[0]-x-vx*dt, q.anchor[1]-y-vy*dt) <= gate)))
    return tuple(rows)

# ---- Ordinal depth cues, common-fate weights, conflict-abstaining fusion ----
# [Build Z] appended from the cue-code draft with three adaptations:
# (1) looming growth uses geometry_ops.size_ratio's log2 convention
#     directly (sign of the log-ratio), not np.log of it;
# (2) GlobalMotion.ttc is a property in this module, not a method;
# (3) _residual_field marks valid samples state="measured" explicitly
#     (Flow.observable) so analyze() never skips them.
from dataclasses import dataclass, field as _dc_field
from typing import Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class OrdinalEdge:
    near_id: str
    far_id: str
    source_cue: str
    confidence: float
    margin: float = 0.0


@dataclass(frozen=True)
class CueResult:
    source_cue: str
    observable: bool
    confidence: float
    abstain_reason: str = "ok"
    regime: Optional[str] = None
    values: Mapping = _dc_field(default_factory=dict)
    ordinal_edges: tuple = ()
    place_weights: Mapping = _dc_field(default_factory=dict)   # may be held while abstaining

    def __post_init__(self):
        if not self.observable and (self.confidence != 0.0 or self.ordinal_edges
                                    or self.abstain_reason in ("", "ok")):
            raise ValueError("abstention needs confidence 0, a reason and no edges")


def _cue_abstain(name, reason, **kw):
    return CueResult(name, False, 0.0, reason, **kw)


def _cue_regime(ego):
    r = getattr(ego, "regime", ego)
    return None if r is None else str(getattr(r, "name", r)).upper()


def _scene_edges(scene, kind):
    geom = getattr(scene, "geometry", None)
    return [e for e in getattr(geom, "edges", ()) if e.kind == kind]


def motion_parallax_order(pm, field, global_motion, ego_regime, *, fg_weights=None,
                          noise_px=0.5, k_sigma=2.5, max_pairs_per_node=4,
                          gyro_omega=None) -> CueResult:
    """`field` must be RAW image flow, not ego-compensated or residual flow."""
    name, regime = "motion_parallax", _cue_regime(ego_regime)

    def no(reason):
        return _cue_abstain(name, reason, regime=regime)

    if regime != "TRANSLATION_PARALLAX":
        return no("no_translation_parallax")
    if gyro_omega is not None and np.linalg.norm(gyro_omega) > 1e-3:
        return no("rotation_compensation_needs_focal_length")
    # [Build Z8a.1 #1] parallel-flow shortcut CLOSED.  The Z8a L1
    # "verified-parallel" unlock (||R-I||_F < 0.02) was unsafe: a
    # yaw rotation and a translation produce IDENTICAL flow on a
    # near-frontal plane, and the ego fit's R is not an independent
    # witness -- on the synthetic yaw case (128px translate+yaw,
    # near subject centred) the near-parallel branch projected
    # rho signs that INVERTED the true depth order.  The shortcut
    # now stays OFF entirely: parallel flow without a gyro
    # witness abstains "yaw_translation_ambiguity" honestly.  It
    # may only reopen when an INDEPENDENT occlusion witness (an
    # occlusion-order edge between the same pair of places)
    # resolves the near side; when the two disagree the cue
    # abstains (never an inverted edge).  Neighbouring places
    # only -- cross-frame pairing of distant places is not a
    # witness.
    no_rotation = gyro_omega is not None

    pos = {p.place_id: p.anchor for p in pm.places}
    rows = [(s.place_id, pos[s.place_id], (s.vx, s.vy)) for s in field.samples
            if s.place_id in pos and s.confidence > 0 and not s.normal_only
            and np.isfinite([s.vx, s.vy]).all()
            and (fg_weights or {}).get(s.place_id, 0.0) <= 0.5]
    if len(rows) < 6:
        return no("insufficient_static_points")
    ids = [r[0] for r in rows]
    P = np.array([r[1] for r in rows], float)
    V = np.array([r[2] for r in rows], float)
    speed = np.linalg.norm(V, axis=1)
    fit = speed > 2 * noise_px
    if fit.sum() < 6:
        return no("insufficient_motion")

    N = np.c_[-V[:, 1], V[:, 0]] / np.maximum(speed, 1e-9)[:, None]
    sv = np.linalg.svd(N[fit], compute_uv=False)
    foe = None
    if sv[-1] / sv[0] >= 0.2:                        # flow lines meet at a finite FOE
        use = fit.copy()
        for _ in range(5):
            #: [Audit] the IRLS inlier set can collapse onto near-
            #: parallel normals (one flow direction survives): the FOE
            #: lstsq is then rank-deficient.  Re-check the SVD rank on
            #: the CURRENT inliers and stop with the previous foe.
            _svu = np.linalg.svd(N[use], compute_uv=False)
            if len(_svu) < 2 or _svu[0] <= 0 or _svu[-1] / _svu[0] < 0.2:
                break
            foe = np.linalg.lstsq(N[use], (N[use] * P[use]).sum(1), rcond=None)[0]
            r = P - foe
            dist = np.maximum(np.linalg.norm(r, axis=1), 1e-9)
            radial = (V * r).sum(1) / dist
            perp = np.linalg.norm(V - radial[:, None] * r / dist[:, None], axis=1)
            inl = perp <= k_sigma * noise_px
            use = inl & fit
            if use.sum() < 6:
                break
        sign = np.sign(np.median(radial[use])) if use.any() else 0
        bad = use.sum() < 6 or inl.mean() < 0.7 or np.mean(radial[use] * sign > 0) < 0.9
        if bad:
            return no("inconsistent_epipolar_flow" if no_rotation
                      else "yaw_translation_ambiguity")
        rho, sig = sign * radial / dist, noise_px / dist
    else:
        if not no_rotation:
            return no("yaw_translation_ambiguity")
        d = np.linalg.svd(V[fit], full_matrices=False)[2][0]
        d = d if np.median(V[fit] @ d) > 0 else -d
        rho = V @ d
        #: [Audit] allow rho within noise of zero: a point whose flow
        #: along d is a hair negative is parallel-flow-consistent, not
        #: counter-flow evidence (the hard rho > 0 gate dropped valid
        #: near-zero-depth-rate inliers).
        inl = (np.linalg.norm(V - rho[:, None] * d, axis=1) <= k_sigma * noise_px) \
            & (rho >= -k_sigma * noise_px)
        if inl.mean() < 0.7:
            return no("inconsistent_epipolar_flow")
        sig = np.full(len(V), noise_px)

    edges, degree, seen = [], np.zeros(len(ids), int), set()
    good = np.flatnonzero(inl)
    scale = max(float(np.abs(rho[good]).max()), 1e-12)
    for i in good:
        for j in good[np.argsort(np.linalg.norm(P[good] - P[i], axis=1))]:
            if degree[i] >= max_pairs_per_node:
                break
            key = frozenset((i, j))
            if i == j or key in seen or degree[j] >= max_pairs_per_node:
                continue
            z = abs(rho[i] - rho[j]) / np.hypot(sig[i], sig[j])
            if z <= k_sigma:
                continue
            near, far = (i, j) if rho[i] > rho[j] else (j, i)
            edges.append(OrdinalEdge(ids[near], ids[far], name,
                                     float(min(1.0, z / (2 * k_sigma))),
                                     float(abs(rho[i] - rho[j]) / scale)))
            degree[i] += 1
            degree[j] += 1
            seen.add(key)
    if not edges:
        return no("no_significant_depth_separation")
    return CueResult(name, True, float(inl.mean()), regime=regime,
                     values={"foe_xy": None if foe is None else tuple(map(float, foe)),
                             "n_static": int(inl.sum())},
                     ordinal_edges=tuple(edges))


def looming_scale_cue(pm, scene, *, prev_extent=None, ego_regime=None,
                      min_rate=0.015, k_sigma=2.0) -> CueResult:
    """Approach/recession rate. Emits no ordinal edges: looming does not order places."""
    from .geometry_ops import size_ratio

    name, regime = "looming", _cue_regime(ego_regime)

    def no(reason):
        return _cue_abstain(name, reason, regime=regime)

    if scene is None or scene.global_motion.confidence <= 0:
        return no("no_global_motion")
    gm = scene.global_motion
    T = getattr(ego_regime, "transform_2d", None)
    ego_rate = float(T[0] - 1) if regime == "PLANAR_2D" and T is not None else 0.0
    rate = float(gm.expansion) - ego_rate

    res = [np.hypot(s.vx, s.vy) for s in scene.residual.samples if s.confidence > 0]
    pts = np.array([p.anchor for p in pm.places], float)
    spread = np.sqrt(((pts - pts.mean(0)) ** 2).sum(1).mean()) if len(pts) > 1 else 0.0
    if spread <= 0:
        return no("degenerate_layout")
    sigma = float(np.median(res) / (spread * np.sqrt(len(res)))) if res else 0.0
    if abs(rate) < max(min_rate, k_sigma * sigma):
        return no("rate_below_noise")

    agrees = None
    if prev_extent is not None:
        # [Build Z fix] geometry_ops.size_ratio(prev, cur) already
        # returns log2(cur/prev) (negative on shrink, 0.0 unchanged);
        # its sign IS the growth direction -- no further log/probe.
        ratio = size_ratio(prev_extent, pm.extent)
        if ratio is not None:
            growth = float(np.sign(ratio))
            agrees = bool(growth == np.sign(rate)) if growth != 0 else None
            if growth != 0 and not agrees:
                return no("expansion_extent_disagree")
    n_pairs = len(_scene_edges(scene, "looming_pair"))
    conf = float(gm.confidence) * (1.0 if agrees or n_pairs else 0.5)
    return CueResult(name, True, float(min(conf, 1.0)), regime=regime,
                     values={"rate": rate, "ttc_frames": 1.0 / rate, "ttc_raw": gm.ttc,
                             "direction": "approach" if rate > 0 else "recede",
                             "n_looming_pairs": n_pairs})


def occlusion_order_cue(pm, boundary_geom=None, *, scene=None, track_ages=None,
                        place_to_track=None, bo_thresh=0.25, t_thresh=0.20,
                        bo_sign=None, young_age=2, max_edge_px=None) -> CueResult:
    name = "occlusion"
    places = {p.place_id: p for p in pm.places}
    flags = {i: dict(p.edge_flags) for i, p in places.items()}
    found = {}

    def add(near, far, conf):
        if near == far:
            return
        if max_edge_px is not None:
            # [Build Z4 opt-in] an occlusion relation is physical only
            # where occluder meets occluded: within a couple of patch
            # supports.  Distant pairs (floor<->window) are dropped.
            a_, b_ = places[near].anchor, places[far].anchor
            if hypot(b_[0]-a_[0], b_[1]-a_[1]) > float(max_edge_px):
                return
        if conf > found.get((near, far), 0.0):
            found[near, far] = min(float(conf), 1.0)

    def junction(i):
        return max(flags[i].get("t_junction", 0.0), flags[i].get("termination", 0.0))

    for e in getattr(boundary_geom, "edges", ()):
        if e.a not in places or e.b not in places:
            continue
        if e.kind == "amodal_link" and max(junction(e.a), junction(e.b)) >= t_thresh:
            # Places crossing the completed contour belong to the occluder.
            a, b = np.array(places[e.a].anchor), np.array(places[e.b].anchor)
            ab = b - a
            L2 = float(ab @ ab)
            if L2 <= 0:
                continue
            for i, p in places.items():
                d = np.array(p.anchor) - a
                u = float(d @ ab) / L2
                off = np.linalg.norm(d - u * ab)
                strength = max(flags[i].get("t_junction", 0.0),
                               abs(flags[i].get("border_own", 0.0)))
                thresh = t_thresh if flags[i].get("t_junction", 0.0) >= t_thresh else bo_thresh
                if 0.15 < u < 0.85 and off <= 0.2 * np.sqrt(L2) and strength >= thresh:
                    for far in (e.a, e.b):
                        add(i, far, strength * e.weight)
        elif e.kind == "border_ownership" and bo_sign is not None:
            # [Build Z] verified in-repo convention (placemap
            # _place_figure_weight): positive border_own = owner/
            # figure side, so bo_sign=+1 reproduces it.  Default
            # None keeps ownership edges OFF.
            oa = bo_sign * flags[e.a].get("border_own", 0.0)
            ob = bo_sign * flags[e.b].get("border_own", 0.0)
            if oa >= bo_thresh and ob <= -bo_thresh:
                add(e.a, e.b, min(oa, -ob))
            elif ob >= bo_thresh and oa <= -bo_thresh:
                add(e.b, e.a, min(ob, -oa))

    # Accretion: newly revealed points lie on the far side of a motion boundary.
    # Deletion is not observable here because deleted places are absent from pm.
    if scene is not None and track_ages and place_to_track:
        def age(i):
            return track_ages.get(place_to_track.get(i))

        for e in _scene_edges(scene, "motion_opposition"):
            x, y = age(e.a), age(e.b)
            if x is None or y is None or e.a not in places or e.b not in places:
                continue
            if x <= young_age < y:
                add(e.b, e.a, e.weight)
            elif y <= young_age < x:
                add(e.a, e.b, e.weight)

    edges = tuple(OrdinalEdge(n, f, name, c) for (n, f), c in sorted(found.items()) if c > 0)
    if not edges:
        unset = bo_sign is None and any("border_own" in f for f in flags.values())
        return _cue_abstain(name, "border_own_convention_unspecified" if unset
                            else "no_occlusion_evidence")
    return CueResult(name, True, float(np.mean([e.confidence for e in edges])),
                     ordinal_edges=edges)


def _residual_field(pm, disp):
    return MotionField(tuple(
        Flow(p.place_id, float(disp[p.place_id][0]), float(disp[p.place_id][1]),
             coherence=1.0, confidence=1.0, state="measured")
        if p.place_id in disp else Flow(p.place_id, reason="unmatched")
        for p in pm.places))


def common_fate_fg_weights(pm, prev_xy_by_tid, cur_xy_by_tid, place_to_tid, *,
                           ego_transform=None, prev_fg_weights=None, tolerance_px=0.75,
                           min_fg_speed_px=0.75, rigidity_floor=None,
                           field_builder=None):
    """Returns (CueResult, Scene | None, CommonFateSocket | None).
    ego_transform=None means identity; only pass None for a static camera."""
    from .salience import CommonFateSocket

    name, held = "common_fate", dict(prev_fg_weights or {})
    s, R, t = ego_transform or (1.0, np.eye(2), np.zeros(2))
    disp = {}
    for p in pm.places:
        tid = place_to_tid.get(p.place_id)
        if tid in prev_xy_by_tid and tid in cur_xy_by_tid:
            d = np.asarray(cur_xy_by_tid[tid], float) - (
                s * R @ np.asarray(prev_xy_by_tid[tid], float) + t)
            if np.isfinite(d).all():
                disp[p.place_id] = d
    if len(disp) < 4:
        return (_cue_abstain(name, "insufficient_tracked_places", place_weights=held),
                None, None)
    # Median-smooth the per-place residual displacement field over
    # the 6 nearest tracked places before the speed->weight ramp,
    # so isolated jittery tracks cannot claim full foreground
    # weight (weights then describe coherent moving regions, not
    # single-track noise).
    _anc = {p.place_id: np.asarray(p.anchor, float) for p in pm.places}
    _ids = list(disp.keys())
    _sm = {}
    for _pid in _ids:
        _nb = sorted((q for q in _ids if q != _pid),
                     key=lambda q: float(np.linalg.norm(
                         _anc[q] - _anc[_pid])))[:6]
        _vecs = np.array([disp[_pid]] + [disp[q] for q in _nb], float)
        _sm[_pid] = tuple(float(v) for v in np.median(_vecs, axis=0))
    disp = _sm
    speed = {i: float(np.linalg.norm(d)) for i, d in disp.items()}
    if sum(v >= min_fg_speed_px for v in speed.values()) < 2:
        reason = "static_object_hold" if held else "no_independent_motion"
        return _cue_abstain(name, reason, place_weights=held), None, None

    scene = analyze(pm, (field_builder or _residual_field)(pm, disp), tolerance=tolerance_px,
                    rigidity_floor=rigidity_floor)
    weights = {i: 0.9 * w for i, w in held.items()}
    for i, v in speed.items():
        now = float(np.clip(v / min_fg_speed_px - 0.5, 0.0, 1.0))
        weights[i] = max(now, weights.get(i, 0.0))
    result = CueResult(name, True, float(len(disp) / len(pm.places)), place_weights=weights,
                       values={"ego_assumed_static": ego_transform is None})
    return result, scene, CommonFateSocket.from_scene(scene)


def _reaches(graph, start, goal):
    stack, seen = [start], set()
    while stack:
        u = stack.pop()
        if u == goal:
            return True
        if u not in seen:
            seen.add(u)
            stack.extend(graph.get(u, ()))
    return False


def resolve_depth_order_edges(cue_results, *, ablate_cues=frozenset(),
                              min_fused_conf=0.25, dominance_ratio=0.50):
    """Returns (((near, far), ...), {(near, far): confidence}). Conflicts and cycles abstain."""
    per_cue = {}
    for r in cue_results:
        if not r.observable or r.source_cue in ablate_cues:
            continue
        for e in r.ordinal_edges:
            if e.source_cue in ablate_cues or e.near_id == e.far_id:
                continue
            key = (e.source_cue, e.near_id, e.far_id)
            w = float(np.clip(e.confidence * r.confidence, 0, 1))
            per_cue[key] = max(w, per_cue.get(key, 0.0))
    votes = {}
    for (_, near, far), w in per_cue.items():
        votes.setdefault((near, far), []).append(w)

    def noisy_or(ws):
        return 1.0 - float(np.prod([1.0 - w for w in ws]))

    fused = {}
    for near, far in votes:
        win = noisy_or(votes[near, far])
        lose = noisy_or(votes.get((far, near), []))
        if win <= lose or lose > dominance_ratio * win:
            continue
        conf = win * (1.0 - lose / win)
        if conf >= min_fused_conf:
            fused[near, far] = conf
    graph = {}
    for near, far in fused:
        graph.setdefault(near, []).append(far)
    out = {k: v for k, v in fused.items() if not _reaches(graph, k[1], k[0])}
    return tuple(sorted(out)), out

```

### `p6ext/accumulate.py:1-57`

```python
import numpy as np


class Evidence:
    """score(part_id, {track_id: quality}) -> {object_id: llr or None}.
    Your scorer applies model_prior and condition_confidence, once."""

    def __init__(self, score):
        self.score, self.log = score, []
        # [Build W] finalized segments archived by _reinit: entries
        # already scored into a dead segment stay countable in
        # totals() forever (they were real observations), while the
        # live log restarts clean with the new segment.  Entries are
        # MOVED (never copied), so archive + log always partition
        # the full history -- no double-counting across reinit.
        self.archive = []

    def __call__(self, part_id, bin_key, info, place_map=None):
        # [Build V] place_map is forwarded only when explicitly
        # supplied (split-keyframe replay scoring a masked per-child
        # map); legacy 2-arg scorers and callers are untouched.
        _kw = {} if place_map is None else {"place_map": place_map}
        for obj, llr in self.score(part_id, info, **_kw).items():
            if llr is not None and np.isfinite(llr):
                self.log.append((part_id, bin_key, obj, float(llr)))

    @property
    def n_total(self):
        """Entries across archived segments + the live segment."""
        return len(self.archive) + len(self.log)

    def totals(self):
        out = {}
        for _, _, obj, llr in self.archive + self.log:
            out[obj] = out.get(obj, 0.0) + llr
        return out

    def archive_segment(self):
        """Finalize the live segment across a tracking reinit
        [Build W]: move (not copy) log entries into the archive so
        totals() keeps them while the new segment starts empty.
        Archived entries are immutable from here on -- drop_part
        prunes only the live log, so recycled part ids after a
        reinit can never delete or double-count a dead segment's
        evidence."""
        if self.log:
            self.archive.extend(self.log)
            self.log = []

    def drop_part(self, part_id):          # before re-slicing after a split
        # Live segment only: archived (finalized) entries belong to
        # dead segments and must survive part-id recycling [Build W].
        self.log = [e for e in self.log if e[0] != part_id]

    def reset(self):
        self.log.clear()
        self.archive.clear()

```

### `p6ext/deform.py:1-397`

```python
"""L2: Phase A similarity; Phase B sparse control-node embedded deformation (M << N)."""
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, lil_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation


#: [L11 audit fix] reference variance for the dimensionless
#: keypoint variances (``Keypoint.var_x/var_y`` live in (0, 1], NOT
#: px^2 -- ``_width_var`` normalises by the detector length).  The
#: old law ``max(sigma_px, sqrt(var_across))`` was identically
#: ``sigma_px`` at the default 1.0, so anisotropy never actually
#: widened sigma_n.  ``sigma_px * sqrt(var / REF_VAR)`` keeps the
#: dimensionless variance meaningful: var == REF_VAR is the
#: neutral point (sigma_n == sigma_px), sharper-than-reference
#: variances keep sigma_px, flatter ones widen it.
_ANISO_REF_VAR = 0.25


def _aniso_params(meta, sigma_px):
    """[L11] Validate one anisotropy side-car tuple and resolve its
    per-axis sigmas.  ``meta = (theta, var_across, var_along, dim)``
    with ``theta`` the NORMAL angle: ``n = (cos, sin)`` (across),
    ``t = (-sin, cos)`` (along).  Returns
    ``((nx, ny), (tx, ty), sigma_n, sigma_t)`` or None (isotropic
    fallback: missing/malformed, any non-finite or negative variance,
    ``dim`` not in (1, 2), or a non-positive resolved sigma).

    ``sigma_n = sigma_px * max(1.0, sqrt(var_across / _ANISO_REF_VAR))``
    (the variances are dimensionless (0, 1] -- see ``_ANISO_REF_VAR``);
    ``ratio = 1/sqrt(10)`` for a 1-D (edge) keypoint, else
    ``clip(sqrt(var_across / max(eps, var_along)), 1/sqrt(10), 1.0)``
    -- the lower clamp matches the dim-1 ratio so a degenerate
    ``var_across = 0`` corner cannot claim a 1000x along-axis sigma;
    ``sigma_t = sigma_n / ratio`` (along is localised WORSE, so its
    sigma is larger and its data term weaker).
    """
    if meta is None:
        return None
    try:
        theta, var_across, var_along, dim = meta
    except (TypeError, ValueError):
        return None
    if isinstance(dim, bool) or dim not in (1, 2):
        return None
    # [Audit fix 4] bool is an int subclass: float(True) == 1.0
    # would silently pass as a real angle/variance/sigma.
    if isinstance(theta, bool) or isinstance(var_across, bool) \
            or isinstance(var_along, bool) \
            or isinstance(sigma_px, bool):
        return None
    try:
        theta = float(theta)
        var_across = float(var_across)
        var_along = float(var_along)
        sigma_px = float(sigma_px)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(theta) and math.isfinite(var_across)
            and math.isfinite(var_along) and math.isfinite(sigma_px)):
        return None
    if var_across < 0.0 or var_along < 0.0:
        return None
    sigma_n = sigma_px * max(1.0, math.sqrt(var_across / _ANISO_REF_VAR))
    if not math.isfinite(sigma_n) or sigma_n <= 0.0:
        return None
    if dim == 1:
        ratio = 1.0 / math.sqrt(10.0)
    else:
        ratio = min(1.0, max(1.0 / math.sqrt(10.0), math.sqrt(
            var_across / max(1e-12, var_along))))
    sigma_t = sigma_n / ratio
    if not math.isfinite(sigma_t) or sigma_t <= 0.0:
        return None
    c, s = math.cos(theta), math.sin(theta)
    return ((c, s), (-s, c), sigma_n, sigma_t)


def fit_similarity_2d(src, dst, w=None):
    """dst ~ s R src + t, or None if degenerate."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    if len(src) < 2 or w.sum() <= 0:
        return None
    w = w / w.sum()
    a, b = w @ src, w @ dst
    X, Y = src - a, dst - b
    var = w @ (X ** 2).sum(1)
    if var < 1e-12:
        return None
    # [Build Z9.5 F19] degenerate collapsed dst (all points equal)
    # carries no similarity: s would be 0 and every prediction
    # collapses onto the dst centroid, poisoning pred_xy.
    if float((Y ** 2).sum()) < 1e-12:
        return None
    U, S, Vt = np.linalg.svd((Y * w[:, None]).T @ X)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / var
    if not np.isfinite(s) or float(s) <= 1e-6:
        return None
    return s, R, b - s * R @ a


class DeformGraph:
    def __init__(self, projector, sigma_px=1.0, spacing_frac=0.4, k_skin=3, knn=4,
                 sigma_edge=0.05, sigma_rot=0.1, sigma_move=0.2,
                 cut=0.25, join=0.08, k_frames=5):
        self.proj, self.sigma_px = projector, sigma_px
        self.frac, self.k_skin, self.knn = spacing_frac, k_skin, knn
        self.se, self.sr, self.sm = sigma_edge, sigma_rot, sigma_move
        self.cut, self.join, self.k_frames = cut, join, k_frames
        self.G = None

    def build(self, points):
        """Start an anchor epoch. Node layout and scales are frozen until the next build."""
        ids = sorted(points, key=str)
        X = np.array([points[i] for i in ids], float)
        if len(X) < 2 or not np.isfinite(X).all():
            raise ValueError("need >=2 points with real 3D positions")
        r = np.linalg.norm(X - X.mean(0), axis=1)
        self.spacing = self.frac * max(r.max(), 1e-9)
        sel = [int(r.argmax())]
        d = np.linalg.norm(X - X[sel[0]], axis=1)
        while d.max() > self.spacing:                 # farthest point sampling
            sel.append(int(d.argmax()))
            d = np.minimum(d, np.linalg.norm(X - X[sel[-1]], axis=1))
        self.G, self.Q = X[sel].copy(), X[sel].copy()
        self.R = np.tile(np.eye(3), (len(sel), 1, 1))
        self.rest = dict(zip(ids, X))
        self.cut_set, self.count = set(), {}
        self._reskin()

    def add(self, pid, X_cam):
        """Newborn attaches by CURRENT-frame (Q) distance -- see
        [Build Q] note: nearest control node a = argmin ||Q - X_cam||
        in the CURRENT deformed frame; rest position is
        G[a] + R[a]^T (X - Q[a]).  A new control node is born only
        if that rest position is > spacing from every existing
        node.  After a hinge tear (cut_set), a newborn near the
        tear therefore attaches to whichever side is currently
        nearest in the camera frame, which need not be its
        rest-space neighbour; add() before tearing (or accept the
        camera-frame semantics).  Edge cases verified in
        tests/test_build_q.py: M == 1 (single control node, no
        edges) steps/predicts cleanly; len(E) == 0 (all edges cut)
        degrades to prior-only motion for unsupported nodes.
        """
        X = np.asarray(X_cam, float)
        if self.G is None or not np.isfinite(X).all():
            raise ValueError("build first; newborns need a real 3D position")
        a = int(np.linalg.norm(self.Q - X, axis=1).argmin())
        rest = self.G[a] + self.R[a].T @ (X - self.Q[a])
        self.rest[pid] = rest
        if np.linalg.norm(self.G - rest, axis=1).min() > self.spacing:
            self.G = np.vstack([self.G, rest])
            self.Q = np.vstack([self.Q, X])
            self.R = np.concatenate([self.R, self.R[a:a + 1]])
        self._reskin()

    def remove(self, ids):
        for p in ids:
            self.rest.pop(p, None)
        self._reskin()

    def predict(self, R, t):
        self.Q = self.Q @ R.T + t
        self.R = R @ self.R

    def cut_by_labels(self, labels):
        """[L15a] Instant, label-driven cuts.  ``labels`` maps track
        id -> split label (e.g. 0/1 from a confirmed rigidity split).
        Each labeled track votes for its primary control node
        ``I[n, 0]`` (fallback: its highest-W skin entry when that
        weight is zero).  [L15a audit fix] a node that received
        ZERO primary votes additionally collects fallback votes
        from labeled tracks whose skin weight ``W[n, k] > 0.1`` at
        that node -- primary voters are never diluted.  A node's
        label is the STRICT majority of its votes; a 50/50 node
        (or a still-voteless node) abstains.
        Every candidate edge whose endpoints carry differing strict
        labels joins ``cut_set`` immediately (counters reset to 0)
        and ``_reskin()`` runs once if anything was added.  The
        strain-hysteresis join path in :meth:`step` is untouched:
        a cut added here rejoins only through that same hysteresis.

        Returns the number of edges NEWLY added to ``cut_set``
        (0 when the graph is unbuilt/degenerate or labels empty).
        """
        if self.G is None or len(self.G) <= 1 or not labels:
            return 0
        ids = getattr(self, "ids", None)
        if not ids:
            return 0
        votes = {}
        for n, pid in enumerate(ids):
            if pid not in labels:
                continue
            wrow = self.W[n]
            if float(wrow[0]) > 0.0:
                node = int(self.I[n, 0])
            else:
                # Highest-W fallback among this track's skin entries.
                if not np.isfinite(wrow).any() or float(wrow.max()) <= 0.0:
                    continue
                node = int(self.I[n, int(np.argmax(wrow))])
            if not (0 <= node < len(self.G)):
                continue
            votes.setdefault(node, {}).setdefault(
                labels[pid], 0)
            votes[node][labels[pid]] += 1
        # [L15a audit fix] fallback votes for voteless nodes only:
        # strong skin entries (W > 0.1) of labeled tracks whose
        # primary node is elsewhere still evidence this node's
        # allegiance, without diluting nodes that have primaries.
        # (The primary-voted set is snapshotted first: fallback
        # votes accumulate into `votes` itself.)
        _primary_nodes = set(votes)
        for n, pid in enumerate(ids):
            if pid not in labels:
                continue
            wrow = self.W[n]
            for k in range(wrow.shape[0]):
                if float(wrow[k]) <= 0.1:
                    continue
                node = int(self.I[n, k])
                if not (0 <= node < len(self.G)) \
                        or node in _primary_nodes:
                    continue
                votes.setdefault(node, {}).setdefault(
                    labels[pid], 0)
                votes[node][labels[pid]] += 1
        node_label = {}
        for node, counts in votes.items():
            total = sum(counts.values())
            lab, cnt = max(counts.items(), key=lambda kv: kv[1])
            if cnt * 2 > total:      # strict majority; 50/50 abstains
                node_label[node] = lab
        added = 0
        for e in self._pairs():
            i, j = e
            if i not in node_label or j not in node_label:
                continue
            if node_label[i] == node_label[j]:
                continue
            self.count[e] = 0
            if e not in self.cut_set:
                self.cut_set.add(e)
                added += 1
        if added:
            self._reskin()
        return added

    def _pairs(self):
        """Candidate edges: kNN in REST space."""
        M = len(self.G)
        d = np.linalg.norm(self.G[:, None] - self.G[None], axis=2)
        nb = np.argsort(d, axis=1)[:, 1:self.knn + 1]
        return sorted({tuple(sorted((a, int(b)))) for a in range(M) for b in nb[a]})

    def _edges(self):
        return np.array([e for e in self._pairs() if e not in self.cut_set], int).reshape(-1, 2)

    def _reskin(self):
        M, E = len(self.G), self._edges()
        A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(M, M))
        label = connected_components(A, directed=False)[1]
        self.ids = list(self.rest)
        K = min(self.k_skin, M)
        self.I = np.zeros((len(self.ids), K), int)
        self.W = np.zeros((len(self.ids), K))
        for n, pid in enumerate(self.ids):
            d = np.linalg.norm(self.G - self.rest[pid], axis=1)
            comp = np.flatnonzero(label == label[d.argmin()])
            near = comp[np.argsort(d[comp])][:K]
            w = np.exp(-(d[near] / self.spacing) ** 2) + 1e-12
            self.I[n, :len(near)] = near
            self.W[n, :len(near)] = w / w.sum()

    def _points(self, R, Q, rows):
        X = np.array([self.rest[self.ids[n]] for n in rows]).reshape(-1, 3)
        I = self.I[rows]
        Y = np.einsum("nkij,nkj->nki", R[I], X[:, None] - self.G[I]) + Q[I]
        return (Y * self.W[rows][..., None]).sum(1)

    def positions(self):
        rows = np.arange(len(self.ids))
        return dict(zip(self.ids, self._points(self.R, self.Q, rows)))

    def step(self, obs, aniso_meta=None):
        """obs: {id: (uv, weight)}. Returns (positions, info).

        [L11; Part 4 sole path] ``aniso_meta`` maps track id ->
        ``(theta, var_across, var_along, dim)`` (see
        :func:`_aniso_params`).  When metadata is supplied the
        per-observation data residual is projected onto the
        keypoint's (normal, tangent) axes and scaled by
        ``(sigma_n, sigma_t)`` -- still exactly 2 residual rows per
        observation, so the sparsity pattern ``S`` below is unchanged.
        Missing/invalid metadata falls back to the isotropic row for
        that observation.  (The ``enable_anisotropic_kp`` flag is
        deleted; meta presence is the switch.)"""
        # [p6ext audit] the weight must be finite too: an inf/nan
        # weight passed `> 0` and poisoned the sqrt-weighted solve.
        o = np.array([n for n, p in enumerate(self.ids) if p in obs and obs[p][1] > 0
                      and np.isfinite(obs[p][1])
                      and np.isfinite(obs[p][0]).all()], int)
        if len(o) == 0:
            return self.positions(), dict(n_obs=0, prior_driven_frac=1.0)
        uv = np.array([obs[self.ids[n]][0] for n in o], float)
        sw = np.sqrt([obs[self.ids[n]][1] for n in o])[:, None]
        M, G, Q0, R0 = len(self.G), self.G, self.Q.copy(), self.R.copy()
        E = self._edges()
        a, b = E[:, 0], E[:, 1]
        length = np.maximum(np.linalg.norm(G[a] - G[b], axis=1), 1e-9)

        def unpack(x):
            x = x.reshape(M, 6)
            return Rotation.from_rotvec(x[:, :3]).as_matrix() @ R0, Q0 + x[:, 3:], x

        def arap(R, Q, i, j):
            return np.einsum("eij,ej->ei", R[i], G[j] - G[i]) - (Q[j] - Q[i])

        # [L11] per-observation anisotropy params (None = isotropic row).
        _aniso = [None] * len(o)
        if aniso_meta:  # [Part 4] meta presence is the switch
            for r, n in enumerate(o):
                _aniso[r] = _aniso_params(aniso_meta.get(self.ids[n]),
                                          self.sigma_px)
        _use_aniso = any(p is not None for p in _aniso)

        def residual(x):
            R, Q, d = unpack(x)
            _res = self.proj.project(self._points(R, Q, o)) - uv
            if _use_aniso:
                _data = np.empty_like(_res)
                for r, _p in enumerate(_aniso):
                    _w = float(sw[r, 0])
                    if _p is None:
                        _data[r] = _res[r] * _w / self.sigma_px
                    else:
                        (_nx, _ny), (_tx, _ty), _sn, _st = _p
                        _data[r, 0] = (_res[r, 0] * _nx
                                       + _res[r, 1] * _ny) * _w / _sn
                        _data[r, 1] = (_res[r, 0] * _tx
                                       + _res[r, 1] * _ty) * _w / _st
                out = [_data.ravel()]
            else:
                out = [(_res * sw / self.sigma_px).ravel()]
            if len(E):
                s = (self.se * length)[:, None]
                rot = Rotation.from_matrix(R[a].transpose(0, 2, 1) @ R[b]).as_rotvec()
                out.append(np.hstack([arap(R, Q, a, b) / s, arap(R, Q, b, a) / s,
                                      rot / self.sr]).ravel())
            out.append(np.hstack([d[:, :3] / self.sr, d[:, 3:] / (self.sm * self.spacing)]).ravel())
            return np.concatenate(out)

        S = lil_matrix((2 * len(o) + 9 * len(E) + 6 * M, 6 * M), dtype=int)
        for r, n in enumerate(o):
            for q in self.I[n][self.W[n] > 0]:
                S[2 * r:2 * r + 2, 6 * q:6 * q + 6] = 1
        base = 2 * len(o)
        for r, e in enumerate(E):
            for q in e:
                S[base + 9 * r:base + 9 * r + 9, 6 * q:6 * q + 6] = 1
        base += 9 * len(E)
        for q in range(M):
            S[base + 6 * q:base + 6 * q + 6, 6 * q:6 * q + 6] = 1

        sol = least_squares(residual, np.zeros(6 * M), jac_sparsity=S, loss="huber",
                            f_scale=1.5, max_nfev=25)
        self.R, self.Q, _ = unpack(sol.x)

        support = np.zeros(M, int)
        for n in o:
            support[self.I[n][self.W[n] > 0.1]] += 1
        changed = False
        for e in self._pairs():
            i, j = e
            if not (support[i] and support[j]):
                continue                                  # unobserved: counter frozen
            ln = max(np.linalg.norm(G[i] - G[j]), 1e-9)
            strain = max(np.linalg.norm(arap(self.R, self.Q, [i], [j])),
                         np.linalg.norm(arap(self.R, self.Q, [j], [i]))) / ln
            flip = strain < self.join if e in self.cut_set else strain > self.cut
            self.count[e] = self.count.get(e, 0) + 1 if flip else 0
            if self.count[e] >= self.k_frames:
                self.cut_set ^= {e}
                self.count[e] = 0
                changed = True
        if changed:
            self._reskin()
        return self.positions(), dict(n_obs=len(o),
                                      prior_driven_frac=float((support < 3).mean()))
```

### `p6ext/ego.py:1-299`

```python
"""L0: camera-free background motion. Never fits a transform to noise."""
import numpy as np
from .deform import fit_similarity_2d


def _spread(p, wh, grid=3, cells=4):
    c = np.clip((p / np.asarray(wh) * grid).astype(int), 0, grid - 1)
    return len({tuple(x) for x in c}) >= cells


def estimate_ego(prev, cur, background, image_wh, noise=0.35, min_n=12,
                 min_frac=0.3, iters=100, seed=0):
    """Returns ('static'|'moving'|'unobservable', (s,R,t) or None)."""
    ok = background & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    none = ("unobservable", None)
    if len(p) < min_n or not _spread(p, image_wh):
        return none

    def good(m):
        return m.sum() >= min_n and m.mean() >= min_frac and _spread(p[m], image_wh)

    mag = np.linalg.norm(c - p, axis=1)
    if np.median(mag) < noise:
        return ("static", (1.0, np.eye(2), np.zeros(2))) if good(mag <= 3 * noise) else none

    def inliers(T):
        s, R, t = T
        return np.linalg.norm(s * p @ R.T + t - c, axis=1) <= 3 * noise

    rng, best = np.random.default_rng(seed), np.zeros(len(p), bool)
    for _ in range(iters):
        i = rng.choice(len(p), 2, replace=False)
        T = fit_similarity_2d(p[i], c[i])
        if T is not None and 0.5 < T[0] < 2 and inliers(T).sum() > best.sum():
            best = inliers(T)
    if not good(best):
        return none
    T = fit_similarity_2d(p[best], c[best])
    if T is None or not good(inliers(T)):
        return none
    s, R, t = T
    q = p[inliers(T)]
    if np.median(np.linalg.norm(s * q @ R.T + t - q, axis=1)) < noise:
        return none
    return "moving", T
# ---- L0: ego regime, track masking and splitting ----
# [Build Z] appended from the cue-code draft; _ransac hardened against
# degenerate/collinear minimal samples (LinAlgError / non-finite models
# skip the sample instead of crashing the classifier).
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, Optional, Tuple


class EgoRegime(Enum):
    STATIC = 1
    PLANAR_2D = 2
    TRANSLATION_PARALLAX = 3
    UNOBSERVABLE = 4


@dataclass(frozen=True)
class EgoObs:
    regime: EgoRegime
    observable: bool
    transform_2d: Optional[tuple] = None        # (s, R, t); coarse only under parallax
    drift_valid: bool = False
    parallax_observable: bool = False
    parallax_score: float = 0.0
    confidence: float = 0.0
    abstain_reason: str = "ok"
    foe_xy: Optional[Tuple[float, float]] = None


def _ego_abstain(reason):
    return EgoObs(EgoRegime.UNOBSERVABLE, False, abstain_reason=reason)


def _hom(p):
    return np.c_[p, np.ones(len(p))]


def _hartley(p):
    c = p.mean(0)
    k = np.sqrt(2) / max(np.linalg.norm(p - c, axis=1).mean(), 1e-9)
    T = np.array([[k, 0, -k * c[0]], [0, k, -k * c[1]], [0, 0, 1.0]])
    return _hom(p) @ T.T, T


def _fit_h(a, b):
    na, Ta = _hartley(a)
    nb, Tb = _hartley(b)
    O = np.zeros_like(na)
    A = np.vstack([np.hstack([-na, O, nb[:, :1] * na]),
                   np.hstack([O, -na, nb[:, 1:2] * na])])
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    return np.linalg.inv(Tb) @ H @ Ta


def _err_h(H, a, b):
    q = _hom(a) @ H.T
    w = q[:, 2:]
    valid = np.abs(w[:, 0]) > 1e-12
    err = np.full(len(a), np.inf)
    err[valid] = np.linalg.norm(q[valid, :2] / w[valid] - b[valid], axis=1)
    return err


def _fit_f(a, b):
    na, Ta = _hartley(a)
    nb, Tb = _hartley(b)
    A = (nb[:, :, None] * na[:, None, :]).reshape(len(a), 9)
    U, S, Vt = np.linalg.svd(np.linalg.svd(A)[2][-1].reshape(3, 3))
    S[2] = 0
    return Tb.T @ (U @ np.diag(S) @ Vt) @ Ta


def _err_f(F, a, b):
    ha, hb = _hom(a), _hom(b)
    Fa, Fb = ha @ F.T, hb @ F
    den = (Fa[:, :2] ** 2).sum(1) + (Fb[:, :2] ** 2).sum(1)
    return np.abs((hb * Fa).sum(1)) / np.sqrt(np.maximum(den, 1e-18))


def _ransac(fit, err, a, b, k, thr, iters, rng):
    # [Build Z fix] degenerate/collinear minimal samples (singular
    # SVD, zero Hartley norm, non-finite model) skip cleanly.
    best_model, best = None, np.zeros(len(a), bool)
    for _ in range(iters):
        i = rng.choice(len(a), k, replace=False)
        try:
            model = fit(a[i], b[i])
            if model is None or not np.all(np.isfinite(model)):
                continue
            inl = err(model, a, b) <= thr
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        if inl.sum() > best.sum():
            best_model, best = model, inl
    if best.sum() >= k:
        try:
            model = fit(a[best], b[best])
            if model is not None and np.all(np.isfinite(model)):
                inl = err(model, a, b) <= thr
                if inl.sum() >= best.sum():
                    best_model, best = model, inl
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            pass
    return best_model, best


def classify_ego_regime(prev, cur, background, image_wh, *, noise_px=0.35, min_n=12,
                        min_frac=0.3, min_cells=4, iters=100, seed=0,
                        parallax_norm_px=8.0, gyro_omega=None) -> EgoObs:
    """gyro_omega is reserved: derotation needs a focal length, which is not an input."""
    prev, cur = np.asarray(prev, float), np.asarray(cur, float)
    ok = np.asarray(background, bool) & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    if len(p) < max(min_n, 8):
        return _ego_abstain("insufficient_background_tracks")
    if not _spread(p, image_wh, cells=min_cells):
        return _ego_abstain("insufficient_spread")

    state, T = estimate_ego(prev, cur, background, image_wh, noise=noise_px, min_n=min_n,
                            min_frac=min_frac, iters=iters, seed=seed)
    thr = 3 * noise_px
    # [Build Z8a L1] a successful similarity fit no longer
    # short-circuits unconditionally: a two-depth scene under a
    # lateral pan fits ONE similarity to the dominant plane with
    # frac well below 0.9, and the old code stamped PLANAR_2D and
    # never reached the H/F parallax test.  Short-circuit only on
    # a near-perfect fit (frac >= 0.9 AND median residual below
    # 2*noise); otherwise fall through to H/F and the STATIC/PLANAR
    # observation below survives as the fallback when F cannot
    # prove structured parallax (e.g. a tilted planar wall, whose
    # off-similarity residuals H absorbs -- never abstain there).
    fallback = None
    if state != "unobservable":
        s, R, t = T
        resid = np.linalg.norm(s * p @ R.T + t - c, axis=1)
        frac = float((resid <= thr).mean())
        regime = EgoRegime.STATIC if state == "static" else EgoRegime.PLANAR_2D
        # [Build Z9.5 F6] drift_valid only under the near-perfect
        # criterion: the fallback below survives as a REGIME LABEL
        # when H/F are inconclusive (Z8a L1), but stamping
        # drift_valid=True on a frac<<0.9 similarity made the
        # runner adopt it as THE ego transform (drift compensation
        # + dorsal drift residuals) -- a poor fit trusted as drift.
        _sim_trusted = bool(frac >= 0.9
                            and float(np.median(resid)) < 2 * noise_px)
        fallback = EgoObs(regime, True, T, drift_valid=_sim_trusted,
                          confidence=frac)
        if _sim_trusted:
            return fallback

    rng = np.random.default_rng(seed)
    n_iter = max(iters, 300)
    H, h_in = _ransac(_fit_h, _err_h, p, c, 4, thr, n_iter, rng)
    if H is None:
        return fallback if fallback is not None else _ego_abstain(
            "no_consistent_motion_model")
    if h_in.mean() >= 0.9:          # plane or pure rotation: depth is not observable
        return fallback if fallback is not None else _ego_abstain(
            "planar_or_rotation_degenerate")
    F, f_in = _ransac(_fit_f, _err_f, p, c, 8, thr, n_iter, rng)
    off = f_in & (_err_h(H, p, c) > thr)
    # A degenerate F (plane + a few outliers) cannot collect this many off-plane inliers.
    if F is None or f_in.mean() < 0.7 or off.sum() < max(8, int(0.15 * len(p))):
        return fallback if fallback is not None else _ego_abstain(
            "no_structured_parallax")

    score = float(min(1.0, np.median(_err_h(H, p[off], c[off])) / parallax_norm_px))
    e = np.linalg.svd(F.T)[2][-1]
    foe = (float(e[0] / e[2]), float(e[1] / e[2])) if abs(e[2]) > 1e-6 else None
    # [Build Z9.5 F6] coarse similarity from the F-INLIER set, not
    # all background points: under parallax the LSQ fit over both
    # planes is a mush intermediate; consumers (common-fate ego
    # compensation) need the dominant-plane motion.
    return EgoObs(EgoRegime.TRANSLATION_PARALLAX, True,
                  fit_similarity_2d(p[f_in], c[f_in]),
                  drift_valid=False, parallax_observable=True, parallax_score=score,
                  confidence=float(f_in.mean() * score), foe_xy=foe)


def _inside(mask, xy):
    finite = np.isfinite(xy).all(1)
    q = np.round(np.where(finite[:, None], xy, -1)).astype(int)
    ok = finite & (q >= 0).all(1) & (q[:, 0] < mask.shape[1]) & (q[:, 1] < mask.shape[0])
    out = np.zeros(len(xy), bool)
    out[ok] = mask[q[ok, 1], q[ok, 0]]
    return out


def _dilate(mask, r):
    out = mask.copy()
    for _ in range(r):
        p = np.pad(out, 1)
        out = np.logical_or.reduce([p[i:i + mask.shape[0], j:j + mask.shape[1]]
                                    for i in range(3) for j in range(3)])
    return out


class TrackSet(NamedTuple):
    prev_xy: np.ndarray
    cur_xy: np.ndarray
    bg_mask: np.ndarray
    tracked_ids: tuple
    keep_index: np.ndarray


def filter_tracks_by_mask(prev_xy, cur_xy, bg_mask, tracked_ids, fg_mask, *,
                          margin_px=2.0, reassign_outside_to_bg=False) -> TrackSet:
    """fg_mask refers to the current frame. All inputs are row-aligned.

    [Build Z9.5] mask-consistency filter (drops rows contaminated
    by a caller fg_mask), NOT a splitter; canonical splitter is
    `p6ext.fg_split.split_bg_fg`."""
    prev, cur = np.asarray(prev_xy, float), np.asarray(cur_xy, float)
    bg, ids = np.array(bg_mask, bool), tuple(tracked_ids)
    if not len(prev) == len(cur) == len(bg) == len(ids):
        raise ValueError("track arrays must be row-aligned")
    keep = np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    if fg_mask is not None and np.any(fg_mask):       # an empty mask is a failed mask
        near = _inside(_dilate(np.asarray(fg_mask, bool), int(np.ceil(margin_px))), cur)
        outside_fg = ~bg & ~near
        keep &= ~(bg & near)                          # would contaminate ego estimation
        if reassign_outside_to_bg:
            bg = bg | outside_fg
        else:
            keep &= ~outside_fg
    i = np.flatnonzero(keep)
    return TrackSet(prev[i], cur[i], bg[i], tuple(ids[k] for k in i), i)


def split_tracks_bg_fg(prev_xy, cur_xy, image_wh, *, noise_px=0.35, fg_mask=None, min_bg=12):
    """Returns (bg_mask, reason). All-False bg_mask means the split abstained.

    [Build Z9.5] LEGACY/test-only splitter -- NOT canonical.  The
    canonical production bg/fg split is `p6ext.fg_split.split_bg_fg`
    (aged-track hypothesis compare, border-texture turntable guard,
    age==1 classification, empty-bg abstain contract).  This helper
    survives only for test_new_cues coverage; do not wire new code
    to it."""
    prev, cur = np.asarray(prev_xy, float), np.asarray(cur_xy, float)
    finite = np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    if fg_mask is not None:
        m = np.asarray(fg_mask, bool)
        fg = _inside(m, cur) if m.ndim == 2 else m    # image mask or per-track mask
        return finite & ~fg, "caller_mask"
    none = np.zeros(len(prev), bool)
    state, T = estimate_ego(prev, cur, finite, image_wh, noise=noise_px, min_n=min_bg,
                            min_frac=0.5)             # background must be the majority
    if state == "unobservable":
        return none, "no_dominant_background_motion"
    s, R, t = T
    res = np.linalg.norm(s * prev @ R.T + t - cur, axis=1)
    bg = finite & (res <= 3 * noise_px)
    return (bg, "ok") if bg.sum() >= min_bg else (none, "too_few_background_tracks")

```

### `p6ext/fg_split.py:1-183`

```python
"""[Build Z9 Part 2] Foreground/background track split.

Moved from scripts/pc_eval_video.py (thin re-export there so all
existing harness scripts keep working).  Raw specialist maps are
never touched: this module only labels already-tracked 2D points
as ego witnesses (bg) or foreground tracks.

CANONICAL SPLITTER: this module is the one canonical bg/fg track
splitter for the harness/traces/runner path.  `p6ext.ego.
split_tracks_bg_fg` is a legacy test-only helper (no production
callers; different contract, no hypothesis compare, no border
guard) -- do not wire new code to it.  `ego.filter_tracks_by_mask`
is a mask-consistency filter, not a splitter.

Root-cause fix vs the Z8d-era harness: when border texture info
was supplied and >=12 tracks satisfied disp <= 0.35px across >=4
cells, the split returned that strict zero-motion set IMMEDIATELY
without ever running dominant-motion RANSAC.  On a shaken camera
a handful of slow points (cat fur, near-axis drift) satisfied the
strict test, so the towel/blanket -- actually moving with the
camera -- was labelled foreground by complement (1,500+ points).

Now the two hypotheses COMPETE on the aged tracks:
  H0 "camera still":  zero-motion witnesses (disp <= 0.35px when
     border info is supplied, else disp <= bg_disp_px legacy).
  H1 "camera moved":  deterministic RANSAC similarity inliers.
The winner must explain a majority of aged tracks and clearly
out-explain the loser; a near-identity H1 transform means the
hypotheses coincide (still camera) and H0 keeps its legacy mode.

[Build Z9.5 Bug A] If neither explains a majority, or the counts
are close under a substantially non-identity transform, the split
ABSTAINS with an EMPTY bg mask (`np.zeros`, mode
`abstain_ambiguous` / `abstain_unobservable`): the ego is honestly
unobservable this frame.  Callers MUST set `fg = []` whenever
`mode.startswith("abstain")` -- never `fg = ~bg` on abstain (that
dumps every conflicting track into the foreground).

[Build Z9.5 Bug B / F3] The hypothesis COMPETE runs on aged
tracks (age>=2, falling back to all finite tracks when aged is
sparse -- e.g. t=1), but the WINNING hypothesis then classifies
ALL finite tracks INCLUDING age==1 replenished tracks.  Age-1
tracks are never left "unassigned-neutral" with bg=False: callers
compute fg as the complement and the runner's Phase A reads
`~bg_mask`, so an unclassified age-1 track would be treated as
foreground motion regardless of `tracked_ids`.

Preserved guard [Build U]: border_textured=False (featureless
border, e.g. turntable on black surround) REFUSES dominant-motion
promotion outright -- the rotating object itself is the dominant
similarity there.  Legacy fallbacks (static_sparse /
static_no_consensus / static_consensus_spread_fail) are kept for
the no-RANSAC-consensus paths.
"""
import numpy as np

from .deform import fit_similarity_2d


def _spread_cells(pts, wh, grid=3):
    if len(pts) == 0:
        return 0
    c = np.clip((pts / np.asarray(wh, float) * grid).astype(int),
                0, grid - 1)
    return len({tuple(x) for x in c})


def _ransac_dominant(P, C, seed, iters=200):
    """Deterministic RANSAC similarity.  Returns (inlier_mask_over_
    cand, (s, R, t)) refit on inliers, or (None, None)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i = rng.choice(len(P), 2, replace=False)
        T = fit_similarity_2d(P[i], C[i])
        if T is None or not (0.5 < T[0] < 2.0):
            continue
        s_, R_, t_ = T
        resid = np.linalg.norm(s_ * P @ R_.T + t_ - C, axis=1)
        inl = resid <= 2.0
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 12:
        return None, None
    T = fit_similarity_2d(P[best], C[best])
    if T is None:
        return None, None
    s_, R_, t_ = T
    resid = np.linalg.norm(s_ * P @ R_.T + t_ - C, axis=1)
    return resid <= 2.0, T


def _near_identity(T):
    s_, R_, t_ = T
    ang = float(np.arccos(np.clip((np.trace(R_) - 1.0) / 2.0, -1, 1)))
    return (abs(float(s_) - 1.0) <= 0.03 and ang <= 0.0175
            and float(np.linalg.norm(t_)) <= 0.75)


def split_bg_fg(prev_xy, cur_xy, ages, wh, bg_disp_px=1.0, seed=0,
                border_textured=None, return_mode=False):
    """Real-input bg/fg split (no oracle mask).

    Hypotheses H0 (camera still, zero-motion witnesses) and H1
    (camera moved, dominant-motion RANSAC similarity) compete over
    the aged tracks; see module docstring.  The winner classifies
    ALL finite tracks (including age==1).  On abstain the returned
    bg mask is EMPTY (all False) and callers must yield fg=[].
    ``border_textured`` False refuses H1 promotion entirely
    (turntable guard); None keeps the legacy <=bg_disp_px still
    set as H0.
    """
    def _ret(mask, mode):
        return (mask, mode) if return_mode else mask

    prev_xy = np.asarray(prev_xy, float)
    cur_xy = np.asarray(cur_xy, float)
    n = len(prev_xy)
    if n == 0:
        return _ret(np.zeros(0, bool), "empty")
    ages_a = np.asarray(ages)
    finite = np.isfinite(prev_xy).all(axis=1) & np.isfinite(cur_xy).all(axis=1)
    disp = np.linalg.norm(cur_xy - prev_xy, axis=1)
    aged = finite & (ages_a >= 2)
    thr = 0.35 if border_textured is not None else bg_disp_px
    # [Z9.5 Bug B] classification sets cover ALL finite tracks.
    h0_all = finite & (disp <= thr)
    strict_all = finite & (disp <= 0.35)

    if border_textured is False:
        # [Build U preserved] featureless border: H1 promotion
        # refused; honest strict witnesses only (all finite tracks).
        if strict_all.sum() >= 12 and _spread_cells(prev_xy[strict_all], wh) >= 4:
            return _ret(strict_all, "static_strict")
        return _ret(strict_all, "static_strict_featureless")

    cand = np.flatnonzero(aged)
    if len(cand) < 12:
        # t=1 / sparse-aged fallback: compete on all finite tracks.
        cand = np.flatnonzero(finite)
    if len(cand) < 12:
        return _ret(h0_all, "static_sparse")

    h0_mode = "static_strict" if border_textured is not None else "static"
    h0_cand = h0_all[cand]
    h0_ok = bool(h0_cand.sum() >= 12
                 and _spread_cells(prev_xy[cand[h0_cand]], wh) >= 4)

    inl, T = _ransac_dominant(prev_xy[cand], cur_xy[cand], seed)
    if inl is None:
        if h0_ok:
            return _ret(h0_all, h0_mode)
        return _ret(h0_all, "static_no_consensus")
    s_, R_, t_ = T
    resid_all = np.linalg.norm(s_ * prev_xy @ R_.T + t_ - cur_xy, axis=1)
    mask1_all = finite & (resid_all <= 2.0)
    spread1 = bool(mask1_all.sum() >= 12
                   and _spread_cells(prev_xy[mask1_all], wh) >= 4)

    if _near_identity(T):
        # Hypotheses coincide (still camera): legacy H0 wins when
        # it qualifies; otherwise the identity inliers are the
        # witnesses under their legacy mode name.
        if h0_ok:
            return _ret(h0_all, h0_mode)
        if spread1:
            return _ret(mask1_all, "dominant")
        return _ret(h0_all, "static_consensus_spread_fail")

    e0 = int(h0_cand.sum()) if h0_ok else 0
    e1 = int(mask1_all[cand].sum()) if spread1 else 0
    n_cand = int(len(cand))
    if e1 > n_cand / 2 and e1 > 1.5 * e0:
        return _ret(mask1_all, "dominant")
    if e0 > n_cand / 2 and e0 >= e1:
        return _ret(h0_all, h0_mode)
    # [Z9.5 Bug A] no clear majority winner: ABSTAIN with an EMPTY
    # bg mask (unobservable ego) instead of guessing -- and never
    # label everything bg (that fed conflicting fg tracks to ego).
    empty = np.zeros(n, bool)
    if e0 >= 12 and e1 >= 12:
        return _ret(empty, "abstain_ambiguous")
    return _ret(empty, "abstain_unobservable")

```

### `p6ext/keyframe.py:1-269`

```python
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple
import numpy as np

from .views import ViewBins, PatchMap, NoveltyLedger


class Birth(Enum):
    ANCHORED = 1
    PROVISIONAL = 2
    UNATTACHED = 3


class Status(Enum):
    ACCEPTED = 1
    REJECTED = 2
    ABSTAINED = 3       # not enough to judge
    REFRESHED_2D = 4    # 2D keyframe refresh; no L5


class Lifecycle:
    def __init__(self, ttl=30):
        self.ttl, self.state, self.parent, self.age = ttl, {}, {}, {}

    def born(self, pid, parent=None):
        if self.state.get(parent) is Birth.ANCHORED:
            self.state[pid], self.parent[pid] = Birth.PROVISIONAL, parent
        else:
            self.state[pid] = Birth.UNATTACHED
        self.age[pid] = 0

    def anchor(self, ids):
        for p in ids:
            if p in self.state:
                self.state[p] = Birth.ANCHORED
                self.parent.pop(p, None)

    def tick(self, seen):
        """Ages unseen places; returns the expired ids."""
        for p in self.age:
            self.age[p] = 0 if p in seen else self.age[p] + 1
        gone = [p for p, a in self.age.items() if a > self.ttl]
        for p in gone:
            del self.state[p], self.age[p]
            self.parent.pop(p, None)
        for child, par in list(self.parent.items()):
            if par not in self.state:
                self.state[child] = Birth.UNATTACHED
                del self.parent[child]
        return gone


class Liveness:
    def __init__(self, max_unattached=0.6, dwell=3, min_pins=4, acquire_frames=90):
        self.max_unattached, self.dwell = max_unattached, dwell
        self.min_pins, self.acquire_frames = min_pins, acquire_frames
        self.reset()

    def reset(self):
        self.had_anchor, self.had_min, self.bad, self.waiting = False, False, 0, 0

    def alive(self):
        self.waiting = 0

    def update(self, n_anchored, n_unattached, n_tracked, failing_frac) -> Optional[str]:
        self.had_anchor |= n_anchored > 0
        self.had_min |= n_anchored >= self.min_pins
        if failing_frac > 0.5:
            return "repeated anchor rejection"
        if not self.had_anchor:
            self.waiting = self.waiting + 1 if n_tracked >= self.min_pins else 0
            return "never acquired" if self.waiting >= self.acquire_frames else None
        why = None
        if self.had_min and n_anchored < self.min_pins:
            why = "anchors lost"
        elif n_tracked == 0:
            why = "nothing tracked"
        elif n_unattached > self.max_unattached * n_tracked:
            why = "mostly unattached"
        self.bad = self.bad + 1 if why else 0
        return why if self.bad >= self.dwell else None


class Drift:
    """Input: obs - rigid prediction from ANCHOR geometry, not post-L2 residuals."""

    def __init__(self, alpha=0.25, min_n=3):
        self.alpha, self.min_n, self.m = alpha, min_n, {}

    def update(self, residual):
        v = []
        for p, r in residual.items():
            if np.all(np.isfinite(r)):
                self.m[p] = (1 - self.alpha) * self.m.get(p, 0) + self.alpha * np.asarray(r, float)
                v.append(np.linalg.norm(self.m[p]))
        return float(np.median(v)) if len(v) >= self.min_n else 0.0

    def forget(self, ids):
        for p in ids:
            self.m.pop(p, None)


class PoseInfo:
    def __init__(self, P0):
        self.L = np.linalg.inv(P0)

    def mi(self, J, sigma):
        if J is None or len(J) == 0:
            return 0.0
        A = np.asarray(J) / sigma
        return 0.5 * float(np.linalg.slogdet(self.L + A.T @ A)[1]
                           - np.linalg.slogdet(self.L)[1])

    def commit(self, J, sigma):
        if J is not None and len(J):
            A = np.asarray(J) / sigma
            self.L = self.L + A.T @ A


@dataclass
class PartObs:
    part_id: str
    info: Dict[str, float]                  # persistent track id -> quality in [0,1]
    residual_px: Dict[str, np.ndarray] = field(default_factory=dict)
    R_cam_part: Optional[np.ndarray] = None
    c_cam: Optional[np.ndarray] = None
    canon: Dict[str, np.ndarray] = field(default_factory=dict)   # id -> part-frame xyz
    parents: Dict[str, str] = field(default_factory=dict)        # newborn -> parent
    J_new: Optional[np.ndarray] = None      # (2m,6)
    parallax_rad: float = 0.0
    ref_dist: Optional[float] = None
    #: [Build S] anchor-predicted residuals for Drift (obs minus the
    #: rigid prediction from anchor geometry -- see Drift).  None
    #: falls back to residual_px (legacy callers/tests).
    drift_residual_px: Optional[Dict[str, np.ndarray]] = None


@dataclass
class AnchorResult:
    status: Status
    anchored_ids: tuple = ()


@dataclass(frozen=True)
class TopDownBelief:
    """[Build Z3] gated top-down object belief (off by default).

    ``active`` is strictly False unless confidence clears the
    runner's threshold (>= 0.6) AND the belief was confirmed within
    the last ``max_stale`` frames (runner decays confidence x0.7 per
    unconfirmed frame).  When inactive, suppression/points/labels
    are sanitized to empty by the runner -- no stale mask persists.
    """
    active: bool = False
    source: str = "abstain"          # "3d_verified"|"2d_common_fate"|"abstain"
    object_id: Optional[str] = None
    confidence: float = 0.0          # [0, 1]
    expected_fg_points: Tuple[Tuple[float, float], ...] = ()
    expected_fg_bbox: Optional[Tuple[float, float, float, float]] = None
    part_labels: Dict[Any, str] = field(default_factory=dict)   # tid -> part_id
    suppress_from_ego: Tuple[Any, ...] = ()                     # object tids


@dataclass
class Ports:
    anchor: Callable        # (PartObs, reasons, allow_3d) -> AnchorResult
    accumulate: Callable    # (part_id, bin_key, {track_id: quality})
    reinit: Callable        # (reason); must also reset the L5 evidence
    # [Build Z hook] opt-in SEPARATE 2D evidence sink (its own
    # Evidence instance); never mixed into 3D ACCEPTED totals.
    accumulate_2d: Optional[Callable] = None


class KeyframeController:
    def __init__(self, ports, sigma_px, patch_radius, P0=None, tau_res=1.0, tau_mi=0.5,
                 min_parallax=np.radians(2), cooldown=3, max_reject=5):
        self.ports, self.sigma = ports, sigma_px
        self.P0 = np.eye(6) if P0 is None else P0
        self.tau_res, self.tau_mi = tau_res, tau_mi
        self.min_parallax, self.cooldown, self.max_reject = min_parallax, cooldown, max_reject
        self.bins, self.patches = ViewBins(), PatchMap(patch_radius)
        self.ledger, self.life, self.live = NoveltyLedger(), Lifecycle(), Liveness()
        self.reset()

    def reset(self):
        for x in (self.bins, self.patches, self.ledger, self.live):
            x.reset()
        self.life = Lifecycle(self.life.ttl)
        self.drift, self.pose, self.wait, self.rejects = {}, {}, {}, {}

    def _patch_info(self, o):
        info, members = {}, {}
        for pid, q in o.info.items():
            if pid in o.canon:
                k = self.patches.key(o.part_id, o.canon[pid])
                if k is not None and np.isfinite(q):
                    info[k] = max(q, info.get(k, 0.0))
                    members.setdefault(k, []).append(pid)
        return info, members

    def step(self, parts):
        tracked = {p for o in parts for p in o.info}
        gone = self.life.tick(tracked)
        for d in self.drift.values():
            d.forget(gone)

        for o in parts:
            p = o.part_id
            for pid in o.info:
                if pid not in self.life.state:
                    self.life.born(pid, o.parents.get(pid))
            key, settled = None, False
            if o.R_cam_part is not None and o.c_cam is not None:
                key, settled = self.bins.observe(p, o.R_cam_part, o.c_cam, o.ref_dist)
            drift = self.drift.setdefault(p, Drift())
            pose = self.pose.setdefault(p, PoseInfo(self.P0))
            info, members = self._patch_info(o)
            novel = self.ledger.novel(p, key, info) if settled else set()

            reasons = []
            _dres = getattr(o, "drift_residual_px", None)
            if drift.update(_dres if _dres is not None
                            else o.residual_px) >= self.tau_res * self.sigma:
                reasons.append("drift")
            if pose.mi(o.J_new, self.sigma) >= self.tau_mi:
                reasons.append("information")
            if novel:
                reasons.append("novel_view")
            if self.wait.get(p, 0) > 0:
                self.wait[p] -= 1
                continue
            if not reasons:
                continue

            res = self.ports.anchor(o, reasons, o.parallax_rad >= self.min_parallax)
            if res.status is Status.ACCEPTED:
                self.rejects[p] = 0
                self.life.anchor(res.anchored_ids)
                drift.m.clear()
                pose.commit(o.J_new, self.sigma)
                if novel:
                    ids = {i: o.info[i] for k in novel for i in members[k]}
                    self.ports.accumulate(p, key, ids)
                    self.ledger.commit(p, key, info, novel)
            elif res.status is Status.REFRESHED_2D:
                drift.m.clear()
                self.live.alive()
                # [Build Z hook] opt-in 2D sink: log novel-view info
                # WITHOUT ledger/pose commit, so a later 3D anchor
                # may still count this view.  The same view may be
                # logged repeatedly -- treat as a log, not evidence.
                if novel and self.ports.accumulate_2d:
                    self.ports.accumulate_2d(
                        p, key, {i: o.info[i] for k in novel for i in members[k]})
            else:
                self.wait[p] = self.cooldown
                if res.status is Status.REJECTED:
                    self.rejects[p] = self.rejects.get(p, 0) + 1

        st = [self.life.state[i] for i in tracked]
        failing = sum(len(o.info) for o in parts
                      if self.rejects.get(o.part_id, 0) >= self.max_reject)
        why = self.live.update(st.count(Birth.ANCHORED), st.count(Birth.UNATTACHED),
                               len(tracked), failing / max(len(tracked), 1))
        if why:
            self.reset()
            self.ports.reinit(why)
        return why
```

### `p6ext/projectors.py:1-112`

```python
"""Projectors and covariance-weighted pose fit. Points are camera frame, x right, y down, z forward."""
import numpy as np
from scipy.spatial.transform import Rotation


class Pinhole:
    is_perspective = True

    def __init__(self, f, cx=0.0, cy=0.0):
        self.f, self.c = f, np.array([cx, cy], float)

    def project(self, X):
        return self.f * X[:, :2] / np.maximum(X[:, 2:], 1e-6) + self.c

    def jacobian(self, X):
        Z = np.maximum(X[:, 2], 1e-6)
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.f / Z
        J[:, :, 2] = -self.f * X[:, :2] / Z[:, None] ** 2
        return J


class Ortho:
    is_perspective = False

    def __init__(self, scale, cx=0.0, cy=0.0):
        self.s, self.c = scale, np.array([cx, cy], float)

    def project(self, X):
        return self.s * X[:, :2] + self.c

    def jacobian(self, X):
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.s
        return J


def whitener(Xc, cov_cam, proj, sigma):
    J = proj.jacobian(Xc)
    S = sigma ** 2 * np.eye(2) + J @ cov_cam @ J.transpose(0, 2, 1)
    #: [Build Q guard] jittered Cholesky retry: a singular S (sigma=0
    #: with rank-deficient cov, e.g. seam_test n=4 subsets) must not
    #: crash the fit -- escalate diagonal jitter, re-raise only if
    #: every retry fails (fit_pose catches that).
    jitter = 0.0
    for _ in range(8):
        try:
            L = np.linalg.cholesky(S + jitter * np.eye(2))
            break
        except np.linalg.LinAlgError:
            jitter = 1e-12 if jitter == 0.0 else jitter * 10.0
    else:
        raise np.linalg.LinAlgError("whitener: S not PD even with jitter")
    return np.linalg.inv(L), J


def fit_pose(X, cov, uv, proj, sigma, R, t, iters=50):
    """Returns R, t, chi2, rank (number of observable pose DOF).

    [Build Q guards] empty input returns (R0, t0, inf, 0); the LM
    damping lam is clamped to [1e-12, 1e12] (previously unbounded
    growth could overflow to inf/nan on divergent residuals); a
    singular (H + lam*D) solve escalates lam instead of crashing,
    and a linearise failure stops the loop keeping the current
    estimate.  Rank-deficient subsets (n=4 seams) therefore return
    cleanly.  Numerics on well-posed inputs are unchanged."""
    X = np.asarray(X, float)
    if len(X) == 0:
        return np.array(R, float), np.array(t, float), float("inf"), 0
    R, t, lam = np.array(R, float), np.array(t, float), 1e-3
    I = np.tile(np.eye(3), (len(X), 1, 1))

    def linearise(R, t):
        Xr = X @ R.T
        W, J = whitener(Xr + t, R @ cov @ R.T, proj, sigma)
        r = np.einsum("nij,nj->ni", W, uv - proj.project(Xr + t)).ravel()
        dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x
        A = (W @ J @ np.concatenate([dw, I], 2)).reshape(-1, 6)
        return W, r, A

    r = A = None
    for _ in range(iters):
        try:
            W, r, A = linearise(R, t)
        except np.linalg.LinAlgError:
            break
        H = A.T @ A
        D = np.diag(np.diag(H) + 1e-6)
        try:
            step = np.linalg.solve(H + lam * D, A.T @ r)
        except np.linalg.LinAlgError:
            if lam >= 1e12:
                break
            lam = min(lam * 10, 1e12)
            continue
        R1 = Rotation.from_rotvec(step[:3]).as_matrix() @ R
        t1 = t + step[3:]
        r1 = np.einsum("nij,nj->ni", W, uv - proj.project(X @ R1.T + t1)).ravel()
        if r1 @ r1 < r @ r:
            R, t, lam = R1, t1, max(lam / 3, 1e-12)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam = min(lam * 10, 1e12)
    if A is None:
        return R, t, float("inf"), 0
    try:
        _, r, A = linearise(R, t)
    except np.linalg.LinAlgError:
        return R, t, float(r @ r), 0
    sv = np.linalg.svd(A, compute_uv=False)
    return R, t, float(r @ r), int((sv > 1e-7 * sv[0]).sum())
```
