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
    from contracts.contracts import CHANNELS, GeometryEdge, Place, PlaceMap, PlaceReadouts, SharedAlignment
    if not hasattr(GeometryEdge, 'schema'):
        import contracts.contracts as _contracts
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
            from geometry_3d.camera_adapter import CameraPose as _CP
            from geometry_3d.camera_adapter import validate_rotation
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
    #: [Phase 3] propose-only provenance tags (seam_cut:<source>,
    #: hinge[:<source>], fragment).  Empty under legacy behaviour;
    #: absent in pre-Phase-3 dicts (from_dict defaults to ()).
    tags: Tuple[str, ...] = ()

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(d['place_ids']), tuple(d['centroid']),
                   tuple(d['bounds']), tuple(d['velocity']),
                   tuple(d.get('tags', ())))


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


def _rigidity_split(components, points, residual, place_ids, floor, preserve_fragments=False):
    """[Build I] opt-in rigidity split (default off; existing
    behaviour is bit-identical when ``rigidity_split=False``).

    Within ONE common-fate component, if residual velocities deviate from
    their median by more than ``floor`` (the caller-supplied measured
    Step 2 rigidity noise floor, in residual-speed units -- no angle or
    motion constants are invented here), split along the principal
    residual-velocity axis (deterministic 1-D 2-means on projections).
    The split is accepted only when both halves have >= 2 places and each
    half's max deviation strictly shrinks versus the parent (with
    ``preserve_fragments=True`` a velocity-isolated singleton half is
    instead emitted as its own component tagged ``fragment``).
    Chains of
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

    def _make(gidx, base_tags=()):
        gidx = sorted(gidx)
        pts = np.array([points[i] for i in gidx])
        vels = [(residual[i].vx, residual[i].vy) for i in gidx]
        tags = set(base_tags)
        if preserve_fragments and len(gidx) < 2:
            tags.add('fragment')
        return Component(
            tuple(place_ids[i] for i in gidx),
            tuple(map(float, pts.mean(0))),
            tuple(map(float, np.r_[pts.min(0), pts.max(0)])),
            tuple(map(float, np.mean(vels, axis=0))),
            tags=tuple(sorted(tags)))

    def _maxdev(gidx):
        v = np.array([(residual[i].vx, residual[i].vy) for i in gidx],
                     dtype=float)
        return float(np.linalg.norm(v - np.median(v, axis=0),
                                    axis=1).max())

    def _velocity_halves(idx):
        """Accepted 2-means velocity halves of idx, or None."""
        if len(idx) < (2 if preserve_fragments else 4):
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
        if min(len(groups[0]), len(groups[1])) < (1 if preserve_fragments else 2) or \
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
                out.append(_make(cluster, comp.tags))
    return out


def _canon_pair(a, b):
    return (a, b) if a <= b else (b, a)


def analyze(pm, field, *, camera_motion=None, tolerance=.4, link_radius=None, top_k=TOP_K,
            rigidity_floor=None, seam_cut=None, hinge_links=None,
            preserve_fragments=False):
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

    [Phase 3] propose-only seam/hinge inputs (all default off;
    ``seam_cut=None, hinge_links=None, preserve_fragments=False``
    is bit-identical to legacy behaviour):

    * ``seam_cut``: mapping of unordered place-id pair -> provenance
      label (e.g. ``"BOUNDARY"``, ``"COLOUR"``, ``"SURFACE"``,
      ``"occlusion_order"``).  A ``"keep:<source>"`` label is an
      explicit keep proposal; any other label is a cut proposal;
      an absent pair is can't-tell (legacy linking).  A cut proposal
      removes that pair's blind common-fate link (the
      ``link_radius=extent*0.45`` merge) once, here; it cannot create
      links or veto any other evidence.  Applied cuts are recorded
      as ``seam_cut:<source>`` tags on the affected components.
    * ``hinge_links``: iterable of unordered place-id pairs (or a
      mapping pair -> source label) proposed hinge-connected by
      temporal common fate.  A hinge pair overrides a seam-cut vote
      for that pair (the link forms normally) and is tagged
      ``hinge[:<source>]`` when both places land in one component.
    * ``preserve_fragments``: forward to :func:`_rigidity_split` --
      velocity-isolated <2-place fragments are emitted as their own
      components tagged ``fragment`` instead of being silently
      merged back into the parent.
    """
    if tolerance <= 0 or pm.extent <= 0 or not isinstance(top_k, int) or not 0 <= top_k <= TOP_K:
        raise ValueError('invalid tolerance, extent or edge budget')
    if rigidity_floor is not None and not (isfinite(rigidity_floor) and rigidity_floor > 0):
        raise ValueError('invalid rigidity floor')
    _seam_votes = {}
    if seam_cut is not None:
        for _pair, _label in seam_cut.items():
            if not (isinstance(_pair, tuple) and len(_pair) == 2
                    and all(isinstance(_x, str) for _x in _pair)
                    and isinstance(_label, str)):
                raise ValueError('seam_cut must map (place_id, place_id) -> label')
            _key = _canon_pair(*_pair)
            if _label.startswith('keep'):
                _seam_votes[_key] = ('keep', _label[4:].lstrip(':') or _label)
            else:
                _seam_votes[_key] = ('cut', _label)
    _hinge = {}
    if hinge_links is not None:
        _hinge_items = (hinge_links.items() if hasattr(hinge_links, 'items')
                        else (( _pr, '') for _pr in hinge_links))
        for _pair, _label in _hinge_items:
            if not (isinstance(_pair, tuple) and len(_pair) == 2
                    and all(isinstance(_x, str) for _x in _pair)):
                raise ValueError('hinge_links must be place-id pairs')
            _hinge[_canon_pair(*_pair)] = _label if isinstance(_label, str) else ''
    _applied_cuts = []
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
                    _pair = _canon_pair(ids[i], ids[j])
                    _vote = _seam_votes.get(_pair)
                    if _vote is not None and _vote[0] == 'cut' and _pair not in _hinge:
                        _applied_cuts.append((_pair, _vote[1]))
                    else:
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
    # [Phase 3] provenance: applied seam cuts tag both sides'
    # components; hinge pairs landing in one component are tagged.
    # One round only -- tags never feed back into linking or cues.
    if _applied_cuts or _hinge:
        _tag_by_pid = {}
        for (_a, _b), _src in _applied_cuts:
            _tag_by_pid.setdefault(_a, set()).add(f'seam_cut:{_src}')
            _tag_by_pid.setdefault(_b, set()).add(f'seam_cut:{_src}')
        _comp_of = {}
        for _ci, _c in enumerate(components):
            for _pid in _c.place_ids:
                _comp_of[_pid] = _ci
        for (_a, _b), _lab in _hinge.items():
            if _a in _comp_of and _comp_of.get(_a) == _comp_of.get(_b):
                _t = f'hinge:{_lab}' if _lab else 'hinge'
                _tag_by_pid.setdefault(_a, set()).add(_t)
                _tag_by_pid.setdefault(_b, set()).add(_t)
        if _tag_by_pid:
            components = [
                replace(_c, tags=tuple(sorted(set(_c.tags) | {
                    _t for _pid in _c.place_ids for _t in _tag_by_pid.get(_pid, ())})))
                if any(_pid in _tag_by_pid for _pid in _c.place_ids) else _c
                for _c in components]
    # The split measures structured deviation on the RAW residuals:
    # median smoothing (for component formation) would blur exactly
    # the hinge/flex-zone deviation the split exists to detect.
    components = _rigidity_split(components, points, _residual_raw, ids, floor,
                                 preserve_fragments=preserve_fragments)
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
    from contracts.geometry_ops import size_ratio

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
    #: [Remediation R3/F10] flags read from the REAL v1 readout slots
    #: (boundary[26] border_own, [28] t_junction, [30] termination):
    #: Place.edge_flags is never populated by the map builder, so
    #: the old edge_flags read made junction()/border_own reads
    #: silently 0.0 on every real map and this cue always abstained.
    #: Explicit edge_flags entries remain as a legacy fallback when
    #: the readout slot is absent/zero (synthetic callers).
    _rods = {r.place_id: r for r in pm.readouts}
    flags = {}
    for _i, _p in places.items():
        _rod = _rods.get(_i)
        _b = getattr(_rod, "boundary", None) if _rod is not None else None
        if _b is None:
            _b = ()
        _ef = dict(_p.edge_flags)
        _f = {}
        for _nm, _idx in (("t_junction", 28), ("termination", 30),
                          ("border_own", 26)):
            _v = float(_b[_idx]) if len(_b) > _idx else 0.0
            if _v == 0.0 and _nm in _ef:
                _v = float(_ef[_nm])
            _f[_nm] = _v
        for _k, _v in _ef.items():
            _f.setdefault(_k, float(_v))
        flags[_i] = _f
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
    from similarity_scoring.salience import CommonFateSocket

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
