"""Orthographic search and pin storage. No modification of gallery views."""
from dataclasses import dataclass, replace
from hashlib import sha256
from math import cos, sin, radians, isfinite, sqrt, fsum
import json
import re
from typing import Optional, Tuple
import numpy as np

try:
    from matching.m70.camera_adapter import CameraPose as _CameraPose
    from matching.m70.camera_adapter import validate_rotation as \
        _validate_rotation
except Exception:  # standalone module use: tag path only
    _CameraPose = None
    _validate_rotation = None

#: [Build M] public re-export (None only in standalone module use).
CameraPose = _CameraPose

try:
    from matching.m70.contracts import (CHANNELS, READOUT_DIMS,
                                        READOUT_DIMS_V2, PlaceReadouts,
                                        descriptor_version_for_dims)
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.contracts'):
        raise
    CHANNELS = ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')
    READOUT_DIMS = dict(zip(CHANNELS, (39, 57, 33, 7)))
    READOUT_DIMS_V2 = dict(zip(CHANNELS, (17, 8, 10, 24)))

    def descriptor_version_for_dims(dims):
        got = {ch: int(dims.get(ch, -1)) for ch in CHANNELS}
        if got == READOUT_DIMS:
            return "v1"
        if got == READOUT_DIMS_V2:
            return "v2"
        raise ValueError("readout dims do not match any descriptor version")

    @dataclass(frozen=True)
    class PlaceReadouts:
        place_id: str
        boundary: tuple
        colour: tuple
        surface: tuple
        structure: tuple
        schema = 'm70-readouts-v5'

        def __post_init__(self):
            for ch in CHANNELS:
                v = tuple(map(float, getattr(self, ch.lower())))
                if len(v) != READOUT_DIMS[ch] or not all(map(isfinite, v)):
                    raise ValueError('invalid readout: ' + ch)
                object.__setattr__(self, ch.lower(), v)

        def to_dict(self):
            return dict(vars(self), schema=self.schema)

        @classmethod
        def from_dict(cls, data):
            d = dict(data)
            if d.pop('schema') != cls.schema:
                raise ValueError('wrong readout schema')
            return cls(**d)


_VERSION = 2
_SLOTS = tuple(c.lower() for c in CHANNELS)


def _degrees(view):
    if isinstance(view, str):
        m = re.fullmatch(r'([+-]?[\d.]+)-([+-]?[\d.]+)', view)
        if not m:
            raise ValueError('expected elevation-azimuth')
        view = m.groups()
    e, a = map(float, view)
    if not all(map(isfinite, (e, a))):
        raise ValueError('nonfinite view')
    return (e % 360) % 360, (a % 360) % 360


def _unique_views(views):
    seen = set()
    for v in views:
        if not isinstance(v, str) or not v:
            raise ValueError('invalid view id')
        key = _degrees(v) if re.fullmatch(r'[+-]?[\d.]+-[+-]?[\d.]+', v) else v
        if key not in seen:
            seen.add(key)
            yield v


@dataclass(frozen=True)
class PlaceBundle3D:
    """observable_mask follows CHANNELS. Missing depth uses None, not zero.
    Use updated(...) for edits; bare dataclasses.replace allows stale detection.
    """
    pin_id: str
    object_id: str
    x: float
    y: float
    z: Optional[float]
    sigma_z: Optional[float]
    observable_z: bool
    observable_mask: tuple
    provenance: Tuple[str, ...]
    boundary: tuple
    colour: tuple
    surface: tuple
    structure: tuple
    rep_count: int
    distinct_view_ids: Tuple[str, ...]
    summary_sig: Tuple[float, ...] = ()
    summary_mask: Tuple[bool, ...] = ()
    summary_version: int = 0
    source_digest: str = ''
    retrieval_only: bool = True
    z_frame_view_id: Optional[str] = None
    schema = 'm70-place-bundle3d-v1'

    def __post_init__(self):
        if not all(map(isfinite, (self.x, self.y))) or self.retrieval_only is not True:
            raise ValueError('invalid pin or retrieval flag')
        if self.observable_z:
            if (self.z is None or self.sigma_z is None or not isfinite(self.z)
                    or not isfinite(self.sigma_z) or self.sigma_z <= 0):
                raise ValueError('invalid observed depth')
        elif self.z is not None or self.sigma_z is not None:
            raise ValueError('unobserved depth requires None')
        views = tuple(_unique_views(self.distinct_view_ids))
        if type(self.rep_count) is not int or self.rep_count < len(views):
            raise ValueError('invalid repetition count')
        object.__setattr__(self, 'distinct_view_ids', views)
        if len(self.observable_mask) != len(CHANNELS) or not all(
                isinstance(b, bool) for b in self.observable_mask):
            raise ValueError('expected four channel flags')
        if not all(isinstance(p, str) for p in self.provenance):
            raise ValueError('expected provenance tags')
        if self.z_frame_view_id is not None and (
                not isinstance(self.z_frame_view_id, str) or not self.z_frame_view_id):
            raise ValueError('invalid z_frame_view_id')
        for name in ('observable_mask', 'provenance', 'summary_sig', 'summary_mask'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        #: [Build F3 / #12] accept EITHER descriptor version: the four
        #: slots must jointly match v1 or v2 dims exactly (mixed-slot
        #: bundles fail loud via `descriptor_version_for_dims`).
        _dims = {ch: len(tuple(map(float, getattr(self, ch.lower()))))
                 for ch in CHANNELS}
        try:
            _version = descriptor_version_for_dims(_dims)
        except ValueError:
            raise ValueError('invalid slot dims: %r' % (_dims,))
        _expected = READOUT_DIMS if _version == "v1" else READOUT_DIMS_V2
        for ch in CHANNELS:
            name = ch.lower()
            v = tuple(map(float, getattr(self, name)))
            if len(v) != _expected[ch] or not all(map(isfinite, v)):
                raise ValueError('invalid slot: ' + name)
            object.__setattr__(self, name, v)

    @property
    def distinct_view_count(self):
        return len(self.distinct_view_ids)

    @classmethod
    def from_readouts(cls, readouts, **pin):
        return recompute_summary(cls(**pin, **{k: getattr(readouts, k) for k in _SLOTS}))

    def as_readouts(self):
        if not all(self.observable_mask):
            raise ValueError('missing_channel')
        return PlaceReadouts(self.pin_id, *(getattr(self, k) for k in _SLOTS))

    def updated(self, **changes):
        return recompute_summary(replace(self, **changes))

    def to_dict(self):
        return dict(vars(self), schema=self.schema)

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        if d.pop('schema') != cls.schema:
            raise ValueError('wrong bundle schema')
        return cls(**d)


def _derived(bundle):
    source = bundle.to_dict()
    for k in ('summary_sig', 'summary_mask', 'summary_version', 'source_digest'):
        del source[k]
    data = json.dumps(source, sort_keys=True, separators=(',', ':'), allow_nan=False)
    # Retrieval-only per-slot moments, fixed length 2*len(CHANNELS); masked
    # slots are zeros and the mask itself is tracked separately.
    sig = []
    mask = []
    for name, available in zip(_SLOTS, bundle.observable_mask):
        available = bool(available)
        mask.append(available)
        if available:
            v = getattr(bundle, name)
            sig.extend((float(np.mean(v)), float(np.std(v))))
        else:
            sig.extend((0.0, 0.0))
    return tuple(sig), tuple(mask), sha256(data.encode()).hexdigest()


def recompute_summary(bundle):
    sig, mask, digest = _derived(bundle)
    return replace(bundle, summary_sig=sig, summary_mask=mask,
                   source_digest=digest, summary_version=_VERSION)


def is_summary_fresh(bundle):
    return (bundle.summary_version == _VERSION and
            (bundle.summary_sig, bundle.summary_mask, bundle.source_digest)
            == _derived(bundle))


def _camera_from_tag(view):
    e, a = map(radians, _degrees(view))
    rx = np.array([[1, 0, 0], [0, cos(e), -sin(e)], [0, sin(e), cos(e)]])
    ry = np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])
    return rx @ ry


def _resolve_camera(view):
    """[Build M] Resolve any view spec to a 3x3 world-to-camera R.

    ``CameraPose`` instances and raw 3x3 rotation matrices are used
    directly (matrices validated finite/proper-SO(3)); everything
    else falls back VERBATIM to the ``"elev-azim"`` tag path
    (:func:`_camera_from_tag`), so existing ETH-80 callers are
    bit-identical.  Opaque string IDs are only valid wrapped in a
    ``CameraPose`` -- a bare non-tag string fails in ``_degrees``.
    """
    if _CameraPose is not None and isinstance(view, _CameraPose):
        return np.asarray(view.R, dtype=float)
    try:
        arr = np.asarray(view, dtype=float)
    except (ValueError, TypeError):
        arr = None
    if arr is not None and arr.shape == (3, 3):
        if _validate_rotation is None:
            raise ValueError(
                "matrix views require matching.m70.camera_adapter")
        return _validate_rotation(arr)
    return _camera_from_tag(view)


def _view_label(view):
    """Stable string label for provenance fields: the opaque
    ``view_id`` for CameraPose, else ``str(view)`` (tag path)."""
    if _CameraPose is not None and isinstance(view, _CameraPose):
        return str(view.view_id)
    return str(view)


def _camera(view):
    return _resolve_camera(view)


@dataclass(frozen=True)
class SearchBand:
    p_min: tuple
    p_max: tuple
    band_half_width_px: float


def epipolar_search_band(anchor_a, centroid_a, centroid_b, view_a, view_b, *,
                          z_range=None, extent=None, band_half_width_px=4.,
                          width_extent_frac=None, scale=1.0):
    """Signed A-camera depth in pixels sweeps a 1D strip, not a tight circle.
    Supply z_range or a positive extent for symmetric bounds.  Optional
    ``width_extent_frac`` scales the half-width to ``frac * extent`` (robust
    to self-occlusion centroid shifts that invalidate a fixed 4 px band).

    [Build V] ``scale`` converts view_a pixel units to view_b pixel
    units (pass ``extent_b / extent_a`` when the two views' pixel
    scales differ, e.g. handheld range changes); default 1.0 keeps
    every legacy caller bit-identical.  xy and z are both scaled --
    they share view_a units.
    """
    if (not isfinite(scale) or scale <= 0):
        raise ValueError('invalid scale')
    if width_extent_frac is not None:
        if (extent is None or not isfinite(extent) or extent <= 0 or
                not isfinite(width_extent_frac) or width_extent_frac < 0):
            raise ValueError('invalid width extent fraction')
        #: [Audit] the band half-width is measured in view-B pixels:
        #: `extent` is in view-A units, so convert with `scale`
        #: (filter_candidates passes extent_b/extent_a, i.e. the
        #: half-width becomes frac * extent_b in B px).
        band_half_width_px = float(width_extent_frac) * float(extent) \
            * float(scale)
    if z_range is None:
        if extent is None or not isfinite(extent) or extent <= 0:
            raise ValueError('missing_extent')
        z_range = (-extent, extent)
    lo, hi = z_range
    if (lo > hi or band_half_width_px < 0 or not all(map(isfinite, (
            *anchor_a, *centroid_a, *centroid_b, lo, hi, band_half_width_px)))):
        raise ValueError('invalid band')
    R = _resolve_camera(view_b) @ _resolve_camera(view_a).T
    xy = np.subtract(anchor_a, centroid_a)
    def project(z):
        return tuple(map(float, R[:2] @ [scale * xy[0], scale * xy[1],
                                        scale * z] + centroid_b))
    return SearchBand(project(lo), project(hi), band_half_width_px)


def band_distance(pt_b, band):
    """Perpendicular distance to segment, with round end caps."""
    d = np.subtract(band.p_max, band.p_min)
    q = np.subtract(pt_b, band.p_min)
    t = np.clip((q @ d)/(d @ d), 0., 1.) if d @ d > 0 else 0.
    return float(np.linalg.norm(q - t*d))


def in_band(pt_b, band):
    return band_distance(pt_b, band) <= band.band_half_width_px


def filter_candidates(map_a, map_b, view_a, view_b, *, z_range=None,
                      band_half_width_px=4., width_extent_frac=None):
    """Occluded points may have no in-band matches. Never force a nearest card."""
    result = {}
    for p in map_a.places:
        _ea, _eb = float(map_a.extent), float(map_b.extent)
        _scale = (_eb / _ea) if (_ea > 0 and _eb > 0) else 1.0
        band = epipolar_search_band(p.anchor, map_a.centroid, map_b.centroid,
                                    view_a, view_b, z_range=z_range, extent=map_a.extent,
                                    band_half_width_px=band_half_width_px,
                                    width_extent_frac=width_extent_frac,
                                    scale=_scale)
        result[p.place_id] = tuple(q.place_id for q in map_b.places if in_band(q.anchor, band))
    return result


@dataclass(frozen=True)
class FusedDepth:
    place_id: Optional[str]
    z: Optional[float]
    sigma_z: Optional[float]
    observable: bool
    reason: str
    n_valid: int
    provenance: tuple
    rejected: tuple
    z_frame_view_id: Optional[str] = None


@dataclass(frozen=True)
class ChainedObservation:
    """[Build I] one rigid point observation re-expressed in a single
    canonical (reference) camera frame for multi-view chaining.

    ``point_ref`` / ``cov_ref`` carry the rotated 3D point (centroid-
    centred, pixel units) and its FULL 3x3 covariance ``M Sigma M^T``
    with ``M = C_ref @ C_src.T``.  The scalar ``z`` / ``sigma_z`` fields
    are the Depth-facing projection consumed by :func:`fuse_depths`:
    ``sigma_z = sqrt(cov_ref[2][2])`` -- off-diagonal covariance terms
    are RETAINED in ``cov_ref`` and dropped only in that scalar
    interface (documented here, never silently).  ``frame_view_id`` is
    always the reference view, so correctly chained observations never
    trip ``ValueError('mixed_z_frames')`` in :func:`fuse_depths`.
    """

    place_id: str
    point_ref: tuple
    cov_ref: tuple
    sigma_axis_ref: tuple
    z: float
    sigma_z: float
    observable: bool = True
    reason: str = 'ok'
    rigidity_err: float = 0.0
    frame_view_id: str = ''
    src_view_id: str = ''


def _rotation_between(src_view, ref_view):
    """Rotation mapping src-camera coordinates into ref-camera ones."""
    return _resolve_camera(ref_view) @ _resolve_camera(src_view).T


def rotate_covariance(cov, src_view, ref_view):
    """``M Sigma M^T`` for ``M = C_ref @ C_src.T`` (3x3 tuple out)."""
    m = _rotation_between(src_view, ref_view)
    c = np.asarray(cov, dtype=float)
    if c.shape != (3, 3) or not np.isfinite(c).all():
        raise ValueError('covariance must be a finite 3x3')
    r = m @ c @ m.T
    return tuple(tuple(float(v) for v in row) for row in r)


def reframe_observation(place_id, anchor, centroid, z_src, sigma_z_src,
                        src_view, ref_view, *, sigma_px=0.5,
                        rigidity_err=0.0, observable=True, reason='ok'):
    """Rotate one point (anchor xy + signed depth in the src frame) into
    the reference frame.  Source covariance is diag(sigma_px^2,
    sigma_px^2, sigma_z_src^2): anchor noise isotropic in-plane, depth
    noise along the src optical axis (the ``dorsal.orbit_depth``
    convention ``sigma_z = hypot(sigma_px, err) / sin_angle``)."""
    vals = (float(anchor[0]), float(anchor[1]), float(centroid[0]),
            float(centroid[1]), float(z_src), float(sigma_z_src),
            float(sigma_px), float(rigidity_err))
    if not all(map(isfinite, vals)) or sigma_px <= 0 or sigma_z_src < 0:
        raise ValueError('invalid reframing inputs')
    m = _rotation_between(src_view, ref_view)
    p_src = np.array([anchor[0] - centroid[0], anchor[1] - centroid[1],
                      z_src], dtype=float)
    cov_src = np.diag([sigma_px ** 2, sigma_px ** 2, sigma_z_src ** 2])
    cov_ref = m @ cov_src @ m.T
    p_ref = m @ p_src
    axis = tuple(float(sqrt(max(float(cov_ref[i, i]), 0.0)))
                 for i in range(3))
    return ChainedObservation(
        place_id=place_id,
        point_ref=tuple(map(float, p_ref)),
        cov_ref=tuple(tuple(float(v) for v in row) for row in cov_ref),
        sigma_axis_ref=axis,
        z=float(p_ref[2]), sigma_z=axis[2],
        observable=bool(observable), reason=str(reason),
        rigidity_err=float(rigidity_err),
        frame_view_id=_view_label(ref_view),
        src_view_id=_view_label(src_view))


def reframe_depth(depth, anchor, centroid, src_view, ref_view, *,
                  sigma_px=0.5):
    """Reframe a ``dorsal.Depth`` observation into the reference frame."""
    return reframe_observation(
        depth.place_id, anchor, centroid, depth.z, depth.sigma_z,
        src_view, ref_view, sigma_px=sigma_px,
        rigidity_err=float(getattr(depth, 'rigidity_err', 0.0) or 0.0),
        observable=bool(depth.observable), reason=depth.reason)


def fuse_chained_points(observations):
    """Information-form fusion of ChainedObservation point_refs.

    [Build O] Each observation carries the full 3x3 ``cov_ref`` from
    :func:`reframe_observation`; the fused estimate is
    ``(sum L_i)^-1 sum L_i x_i`` with ``L_i = cov_ref^-1`` (the BLUE
    for independent Gaussian observations), returning
    ``(point, cov)`` with ``cov = (sum L_i)^-1``.

    [Build S] validation mirrors :func:`fuse_depths`: consistent
    ``place_id`` and ``frame_view_id`` across inputs (mixed ->
    ``ValueError``); strictly ``observable`` observations with finite
    ``point_ref`` enter ANY fallback -- unobservable sentinels
    (``z=0, sigma_z=0``) never collapse the fusion into a plain mean.
    BLUE runs over the observable PD-covariance subset; singular-cov
    observable inputs fall back to inverse-variance on ``sigma_z``,
    then the plain mean OF THE OBSERVABLE SET.  Abstains
    (``ValueError``) on empty input or when nothing observable
    remains."""
    obs = list(observations)
    if not obs:
        raise ValueError("fuse_chained_points: no observations")
    pins = [getattr(o, "place_id", None) for o in obs]
    named_pins = {p_ for p_ in pins if p_}
    if len(named_pins) > 1 or (named_pins and any(not p_ for p_ in pins)):
        raise ValueError('mixed place ids')
    frames = [getattr(o, "frame_view_id", "") or "" for o in obs]
    named_frames = {f_ for f_ in frames if f_}
    if len(named_frames) > 1 or (named_frames
                                  and any(not f_ for f_ in frames)):
        raise ValueError('mixed_z_frames')
    valid = []
    for o in obs:
        if not getattr(o, "observable", True):
            continue
        try:
            pt = np.asarray(o.point_ref, dtype=float)
        except Exception:
            continue
        if pt.shape != (3,) or not np.isfinite(pt).all():
            continue
        valid.append((o, pt))
    if not valid:
        raise ValueError("fuse_chained_points: no observable observations")
    pd = []
    for o, pt in valid:
        try:
            cov = np.asarray(o.cov_ref, dtype=float)
            if cov.shape != (3, 3) or not np.isfinite(cov).all():
                continue
            np.linalg.cholesky(cov)  # PD gate
            pd.append((o, pt, cov))
        except Exception:
            continue
    if pd:
        lsum = np.zeros((3, 3))
        lx = np.zeros(3)
        for _o, pt, cov in pd:
            prec = np.linalg.inv(cov)
            lsum += prec
            lx += prec @ pt
        point = np.linalg.solve(lsum, lx)
        cov_out = np.linalg.inv(lsum)
        return (tuple(map(float, point)),
                tuple(tuple(float(v) for v in row) for row in cov_out))
    w = []
    for o, _pt in valid:
        sz = float(getattr(o, "sigma_z", 0.0) or 0.0)
        w.append(1.0 / (sz * sz) if (sz > 0 and isfinite(sz)) else 0.0)
    tw = float(sum(w))
    if tw > 0:
        point = sum(wi * pt for wi, (_o, pt) in zip(w, valid)) / tw
    else:
        point = np.mean(np.asarray([pt for _o, pt in valid], dtype=float),
                        axis=0)
    return tuple(map(float, point)), None


def _tag_views(tag):
    """All view IDs in a provenance tag (e.g. aux:A/B -> {A, B})."""
    if tag is None:
        return frozenset()
    key = str(tag)
    if ':' in key:
        key = key.split(':', 1)[1]
    return frozenset(part for part in key.split('/') if part)


def fuse_depths(observations, *, consistency_k=None, max_rigidity_err=None,
                overlap_inflation=1.0):
    """Independent Depth objects, (tag, Depth) pairs, or (tag, Depth, frame)
    tuples in ONE source frame.  Tags such as 'aux:000-000/022-000' are
    metadata, not stored views.  Mixed explicit source frames are refused
    with ``ValueError('mixed_z_frames')``.

    Default fusion is exact inverse-variance weighting.  Optional guards:
    ``consistency_k`` rejects |z - median| > k * max(1.4826*mad,
    hypot(sigma_i, sigma_median)) with >= 3 valid observations, and reports
    ``bimodal_conflict`` when every input fails; ``max_rigidity_err`` rejects
    observations above the bound.  ``overlap_inflation`` (> 1.0) inflates
    sigma_z for observations whose provenance tags share a view ID.
    """
    if consistency_k is not None and (not isfinite(consistency_k) or consistency_k <= 0):
        raise ValueError('invalid consistency_k')
    if max_rigidity_err is not None and (not isfinite(max_rigidity_err)
                                          or max_rigidity_err < 0):
        raise ValueError('invalid max_rigidity_err')
    if not isfinite(overlap_inflation) or overlap_inflation < 1.0:
        raise ValueError('invalid overlap_inflation')
    valid, rejected = [], []
    pin = None
    frames = []
    real_depth_missing_frame = False
    for item in observations:
        if isinstance(item, tuple):
            if len(item) == 2:
                tag, d = item
                frame = None
            elif len(item) == 3:
                tag, d, frame = item
            else:
                raise ValueError('invalid observation tuple')
        else:
            tag, d = None, item
            frame = None
        if frame is None:
            frame = getattr(d, 'frame_view_id', getattr(d, 'z_frame_view_id', None))
        is_real_depth = type(d).__name__ == "Depth" or hasattr(d, "frame_view_id")
        if is_real_depth and (not isinstance(frame, str) or not frame.strip()):
            real_depth_missing_frame = True
        frames.append(frame)
        if pin is None:
            pin = d.place_id
        if pin != d.place_id:
            raise ValueError('mixed place ids')
        if not d.observable:
            rejected.append((tag, d.reason))
        elif (max_rigidity_err is not None and
              (getattr(d, 'rigidity_err', 0.0) or 0.0) > max_rigidity_err):
            rejected.append((tag, 'high_rigidity_residual'))
        elif d.sigma_z is None or not isfinite(d.sigma_z) or d.sigma_z <= 0:
            rejected.append((tag, 'invalid_sigma_z'))
        elif d.z is None or not isfinite(d.z):
            rejected.append((tag, 'invalid_depth'))
        else:
            valid.append((tag, float(d.z), float(d.sigma_z)))
    named_frames = {f for f in frames if f is not None}
    if len(named_frames) > 1 or (named_frames and any(f is None for f in frames)):
        raise ValueError('mixed_z_frames')
    if real_depth_missing_frame:
        raise ValueError('unknown_z_frame')
    z_frame = next(iter(named_frames)) if named_frames else None
    if consistency_k is not None and len(valid) >= 3:
        zs = np.asarray([z for _, z, _ in valid], dtype=float)
        med = float(np.median(zs))
        mad = float(np.median(np.abs(zs - med)))
        sigma_med = float(np.median([sigma for _, _, sigma in valid]))
        kept = []
        for item in valid:
            scale = max(1.4826*mad, float(np.hypot(item[2], sigma_med)))
            if abs(item[1] - med) > consistency_k * scale:
                rejected.append((item[0], 'consistency_outlier'))
            else:
                kept.append(item)
        if not kept:
            return FusedDepth(pin, None, None, False, 'bimodal_conflict', 0, (),
                              tuple(rejected), z_frame)
        valid = kept
    if not valid:
        return FusedDepth(pin, None, None, False, 'no_valid_observations', 0, (),
                          tuple(rejected), z_frame)
    if overlap_inflation > 1.0:
        from collections import Counter
        view_sets = [_tag_views(tag) for tag, _, _ in valid]
        counts = Counter(v for views in view_sets for v in views)
        valid = [(tag, z, sigma*(overlap_inflation
                                 if any(counts[v] > 1 for v in views) else 1.0))
                 for (tag, z, sigma), views in zip(valid, view_sets)]
    provenance = tuple(tag for tag, _, _ in valid if tag is not None)
    s = min(sigma for _, _, sigma in valid)
    weights = [(s/sigma)**2 for _, _, sigma in valid]
    total = fsum(weights)
    z = fsum((w/total)*v[1] for w, v in zip(weights, valid))
    return FusedDepth(pin, z, s/sqrt(total), True, 'ok', len(valid), provenance,
                      tuple(rejected), z_frame)
