# CONTEXT BUNDLE — 10_geometry_3d

HEAD: c149511c8863c607efe988f14752681112862099  (commit date 2026-12-30)

## Owned files (primary ownership)

- `mechanisms/geometry_3d/__init__.py` (0 lines)
- `mechanisms/geometry_3d/bundle3d.py` (620 lines)
- `mechanisms/geometry_3d/camera_adapter.py` (541 lines)
- `mechanisms/geometry_3d/verify3d.py` (784 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:mechanisms/geometry_3d/__init__.py`
- block 3: `owned:mechanisms/geometry_3d/bundle3d.py`
- block 4: `owned:mechanisms/geometry_3d/camera_adapter.py`
- block 5: `owned:mechanisms/geometry_3d/verify3d.py`
- block 6: `ext:mechanisms/contracts/contracts.py:CHANNELS`
- block 7: `ext:mechanisms/contracts/contracts.py:PlaceReadouts`
- block 8: `ext:mechanisms/contracts/contracts.py:READOUT_DIMS`
- block 9: `ext:mechanisms/contracts/contracts.py:descriptor_version_for_dims`
- block 10: `caller:mechanisms/orchestrator/runner.py:9`
- block 11: `caller:mechanisms/orchestrator/runner.py:49`
- block 12: `caller:mechanisms/orchestrator/runner.py:497`
- block 13: `caller:scripts/co3d_eval_adapter.py:5`
- block 14: `caller:scripts/co3d_eval_adapter.py:47`
- block 15: `caller:scripts/co3d_eval_adapter.py:129`
- block 16: `caller:scripts/pc_eval_build_i.py:53`
- block 17: `caller:scripts/pc_eval_build_i.py:162`
- block 18: `caller:scripts/pc_eval_build_i.py:281`
- block 19: `caller:scripts/pc_eval_build_k.py:417`
- block 20: `caller:scripts/pc_eval_build_m.py:385`
- block 21: `caller:scripts/pc_eval_build_m.py:418`
- block 22: `caller:scripts/pc_eval_build_m.py:462`
- block 23: `caller:scripts/pc_eval_video.py:250`
- block 24: `caller:scripts/pc_eval_video.py:298`
- block 25: `caller:scripts/pc_eval_video.py:327`
- block 26: `caller:mechanisms/attention_memory/attention_wiring.py:107`
- block 27: `caller:mechanisms/attention_memory/attention_wiring.py:164`
- block 28: `caller:mechanisms/motion_ego_rigidity/dorsal.py:562`
- block 29: `caller:mechanisms/motion_ego_rigidity/dorsal.py:601`
- block 30: `caller:mechanisms/similarity_scoring/correspondence.py:135`
- block 31: `caller:mechanisms/similarity_scoring/correspondence.py:227`
- block 32: `caller:mechanisms/similarity_scoring/correspondence.py:400`
- block 33: `__PINS__`

### `mechanisms/geometry_3d/__init__.py:1-0`

```python

```

### `mechanisms/geometry_3d/bundle3d.py:1-620`

```python
"""Orthographic search and pin storage. No modification of gallery views."""
from dataclasses import dataclass, replace
from hashlib import sha256
from math import cos, sin, radians, isfinite, sqrt, fsum
import json
import re
from typing import Optional, Tuple
import numpy as np

try:
    from mechanisms.geometry_3d.camera_adapter import CameraPose as _CameraPose
    from mechanisms.geometry_3d.camera_adapter import validate_rotation as _validate_rotation
except Exception:  # standalone module use: tag path only
    _CameraPose = None
    _validate_rotation = None

#: [Build M] public re-export (None only in standalone module use).
CameraPose = _CameraPose

try:
    from mechanisms.contracts.contracts import CHANNELS, READOUT_DIMS, PlaceReadouts, descriptor_version_for_dims
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.contracts'):
        raise
    CHANNELS = ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')
    READOUT_DIMS = dict(zip(CHANNELS, (58, 61, 33, 29)))  # [Part 4 extended dims]
    #: [Part 3] v1-only fallback (READOUT_DIMS_V2 deleted with v2).

    def descriptor_version_for_dims(dims):
        got = {ch: int(dims.get(ch, -1)) for ch in CHANNELS}
        if got == READOUT_DIMS:
            return "v1"
        raise ValueError("readout dims do not match any descriptor version")

    @dataclass(frozen=True)
    class PlaceReadouts:
        place_id: str
        boundary: tuple
        colour: tuple
        surface: tuple
        structure: tuple
        schema = 'm70-readouts-v7'  # [1D.5a] bumped with contracts.SCHEMA_READOUTS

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
        _expected = READOUT_DIMS  #: [Part 3] v1-only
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

```

### `mechanisms/geometry_3d/camera_adapter.py:1-541`

```python
"""[Build M] Explicit camera-table adapter for CO3D/COLMAP ingest.

``bundle3d`` / ``dorsal.orbit_depth`` / ``correspondence.match_pair``
historically take ``"elev-azim"`` string tags (ETH-80 turntable) and
parse angles from them.  Arbitrary calibrated cameras (CO3D, COLMAP
SfM reconstructions) have no such tags: view IDs are opaque strings
and the camera geometry lives in a table.  This module provides:

- :class:`CameraPose` -- frozen world-to-camera pose (proper SO(3)
  ``R`` validated finite/orthonormal/det=+1 at construction, optional
  centre ``C`` and intrinsics dict).
- :class:`CameraTable` -- ``view_id -> CameraPose`` mapping with
  COLMAP sparse-text and CO3D annotation loaders.
- :func:`normalize_scale` -- per-sequence scale normalization
  (COLMAP reconstructions are up-to-scale).
- :func:`build_frame_graph` -- parallax-band neighbor graph replacing
  the ETH-80 ``CHAIN_SEGMENT`` meridian: edges whose relative
  rotation sits in a sin(theta) band, roll-only/duplicate/wide pairs
  excluded, deterministic ordering.

``verify3d`` deliberately does NOT import this module: it consumes
adapter-produced clouds/correspondences and stays tag-free itself.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "CameraPose", "CameraTable", "normalize_scale", "build_frame_graph",
    "validate_rotation", "rotation_angle", "quaternion_to_R",
]

_EPS = 1e-12
_ROT_TOL = 1e-5


def validate_rotation(R, *, tol: float = _ROT_TOL) -> np.ndarray:
    """Return ``R`` as a float64 (3, 3) array after validating it is a
    finite proper rotation: orthonormal within ``tol`` and det = +1.
    Raises ValueError otherwise (loudly -- a reflection or NaN pose
    must never silently enter the geometry path)."""
    A = np.asarray(R, dtype=np.float64)
    if A.shape != (3, 3):
        raise ValueError("rotation must be 3x3, got shape %r" % (A.shape,))
    if not np.isfinite(A).all():
        raise ValueError("rotation contains non-finite values")
    err = float(np.max(np.abs(A @ A.T - np.eye(3))))
    if err > tol:
        raise ValueError(
            "rotation not orthonormal (max |R R^T - I| = %.3g > %g)"
            % (err, tol))
    det = float(np.linalg.det(A))
    if abs(det - 1.0) > tol:
        raise ValueError(
            "rotation determinant must be +1 (got %.6g); reflections "
            "and scalings are rejected" % det)
    return A


def _as_finite_tuple3(v, name: str) -> Tuple[float, float, float]:
    t = tuple(float(x) for x in v)
    if len(t) != 3 or not all(math.isfinite(x) for x in t):
        raise ValueError("%s must be 3 finite numbers" % name)
    return t


@dataclass(frozen=True)
class CameraPose:
    """One calibrated camera view.

    ``R`` is the proper world-to-camera rotation (row-major 3x3
    nested tuples): ``x_cam = R @ x_world (+ t)`` with the camera
    looking down +z, x right, y down (the bundle3d/dorsal convention).
    ``centre`` is the optional camera centre ``C`` in world units
    (``C = -R^T t``).  ``intrinsics`` is an opaque metadata dict
    (e.g. COLMAP model/params) carried for provenance; instances with
    a dict intrinsics are therefore unhashable -- use ``view_id`` as
    the key (CameraTable does).
    """
    view_id: str
    R: Tuple[Tuple[float, float, float], ...]
    centre: Optional[Tuple[float, float, float]] = None
    intrinsics: Optional[dict] = None

    def __post_init__(self):
        if not isinstance(self.view_id, str) or not self.view_id:
            raise ValueError("view_id must be a non-empty string")
        A = validate_rotation(self.R)
        object.__setattr__(
            self, "R", tuple(tuple(float(v) for v in row) for row in A))
        if self.centre is not None:
            object.__setattr__(
                self, "centre", _as_finite_tuple3(self.centre, "centre"))
        if self.intrinsics is not None and not isinstance(
                self.intrinsics, dict):
            raise ValueError("intrinsics must be a dict or None")

    @property
    def R_array(self) -> np.ndarray:
        return np.asarray(self.R, dtype=np.float64)

    def translation(self) -> Optional[Tuple[float, float, float]]:
        """COLMAP-style ``t = -R @ C`` (x_cam = R x_world + t)."""
        if self.centre is None:
            return None
        t = -(self.R_array @ np.asarray(self.centre, dtype=float))
        return tuple(float(x) for x in t)


def quaternion_to_R(qw, qx, qy, qz) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> rotation matrix (COLMAP
    convention: rotates world coordinates into camera coordinates)."""
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    if not np.isfinite(q).all() or float(np.linalg.norm(q)) <= _EPS:
        raise ValueError("quaternion must be finite and non-zero")
    q = q / float(np.linalg.norm(q))
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rotation_angle(R) -> float:
    """Angle (radians) of a rotation matrix via trace."""
    A = np.asarray(R, dtype=np.float64)
    c = (float(np.trace(A)) - 1.0) / 2.0
    return float(math.acos(max(-1.0, min(1.0, c))))


class CameraTable:
    """Mapping of opaque ``view_id`` strings to :class:`CameraPose`."""

    def __init__(self, poses: Iterable[CameraPose] = ()):
        self._poses: Dict[str, CameraPose] = {}
        for p in poses:
            if not isinstance(p, CameraPose):
                raise ValueError("CameraTable entries must be CameraPose")
            if p.view_id in self._poses:
                raise ValueError("duplicate view_id %r" % (p.view_id,))
            self._poses[p.view_id] = p

    # -- mapping protocol -------------------------------------------------
    def __getitem__(self, view_id: str) -> CameraPose:
        return self._poses[view_id]

    def __contains__(self, view_id: str) -> bool:
        return view_id in self._poses

    def __iter__(self):
        return iter(self._poses)

    def __len__(self) -> int:
        return len(self._poses)

    def keys(self):
        return self._poses.keys()

    def items(self):
        return self._poses.items()

    def values(self):
        return self._poses.values()

    def get(self, view_id: str, default=None):
        return self._poses.get(view_id, default)

    @property
    def view_ids(self) -> List[str]:
        return sorted(self._poses.keys())

    def __repr__(self):
        return "CameraTable(%d views)" % len(self._poses)

    # -- loaders ------------------------------------------------------------
    @classmethod
    def from_colmap_txt(cls, images_path, cameras_path=None) -> "CameraTable":
        """Parse COLMAP sparse text format.

        ``images.txt``: ``#`` comment lines, then per image TWO lines:
        line 1 ``IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME`` and
        line 2 the 2D point observations (skipped here).  The
        quaternion/translation map world -> camera
        (``x_cam = R x_world + t``); the centre is ``C = -R^T t``.

        ``cameras.txt`` (optional): ``CAMERA_ID MODEL WIDTH HEIGHT
        PARAMS...`` -- intrinsics are attached to poses by camera id.
        Malformed headers, non-finite quaternions/translations and
        improper rotations raise ValueError.
        """
        intrinsics_by_cam: Dict[str, dict] = {}
        if cameras_path is not None:
            for line in Path(cameras_path).read_text("utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                tok = line.split()
                if len(tok) < 4:
                    raise ValueError("malformed cameras.txt line: %r" % line)
                cam_id, model = tok[0], tok[1]
                try:
                    width, height = int(tok[2]), int(tok[3])
                    params = [float(x) for x in tok[4:]]
                except ValueError as exc:
                    raise ValueError(
                        "malformed cameras.txt line: %r" % line) from exc
                if not all(math.isfinite(x) for x in params):
                    raise ValueError("non-finite camera params: %r" % line)
                intrinsics_by_cam[cam_id] = dict(
                    model=model, width=width, height=height, params=params)
        poses = []
        lines = Path(images_path).read_text("utf-8").splitlines()
        #: [Build O] explicit 2-line record state machine: a header
        #: line (IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, >= 10
        #: tokens) is followed by exactly one 2D-points line (possibly
        #: blank).  The old int(tok[0]) heuristic misread long numeric
        #: points lines as headers and dropped images following a
        #: blank points line.
        expect_points = False
        for raw in lines:
            line = raw.strip()
            if line.startswith("#"):
                continue
            if expect_points:
                expect_points = False
                continue  # the 2D-points line (any content, incl. blank)
            if not line:
                continue  # blank separator before a header
            tok = line.split()
            if len(tok) < 10:
                raise ValueError("malformed images.txt header: %r" % line)
            try:
                int(tok[0])
                qw, qx, qy, qz = (float(tok[k]) for k in (1, 2, 3, 4))
                tx, ty, tz = (float(tok[k]) for k in (5, 6, 7))
            except ValueError as exc:
                raise ValueError(
                    "malformed images.txt header: %r" % line) from exc
            cam_id, name = tok[8], tok[9]
            if not all(math.isfinite(v)
                       for v in (qw, qx, qy, qz, tx, ty, tz)):
                raise ValueError("non-finite pose in images.txt: %r" % line)
            R = quaternion_to_R(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            centre = tuple(float(x) for x in (-(R.T @ t)))
            poses.append(CameraPose(
                view_id=name, R=tuple(map(tuple, R)), centre=centre,
                intrinsics=intrinsics_by_cam.get(cam_id)))
            expect_points = True
        if expect_points:
            raise ValueError(
                "images.txt ends after a header without its "
                "2D-points line: %r" % (lines[-1].strip(),))
        if not poses:
            raise ValueError("no images parsed from %s" % (images_path,))
        return cls(poses)

    @classmethod
    def from_co3d_annotations(cls, records_or_path, *,
                              convention: str = "colmap"
                              ) -> "CameraTable":
        """Parse CO3D annotations into a CameraTable.

        Accepted inputs: a path (``.json`` / ``.jsonl`` / ``.jgz``
        gzipped JSON), or a Python iterable of record dicts.  Records
        may be CO3D category documents (``{"frames": [...]}``) or flat
        per-frame dicts.  Per frame we read:

        - view id: ``view_id``, else ``image.path``, else
          ``image_name``/``image_id``;
        - rotation: ``viewpoint.R`` / ``viewpoint.camera_R`` /
          top-level ``camera_R`` / ``R`` (3x3 nested or flat-9);
        - translation: ``viewpoint.T`` / ``viewpoint.camera_t`` /
          top-level ``camera_t`` / ``T``;
        - intrinsics (optional): ``focal_length`` and
          ``principal_point`` as scalars or ``[fx, fy]`` / ``[px, py]``
          pairs (finite positive values required).

        CONVENTIONS (explicit, ``convention=`` parameter):

        - ``"colmap"`` (default): ``(R, T)`` is OpenCV/COLMAP
          world-to-camera, ``x_cam = R @ x_world + T`` (+x right,
          +y down, +z forward).  ``R_cv = R``, ``t_cv = T``,
          centre ``C = -R^T T``.
        - ``"pytorch3d"``: real CO3D v1/v2 annotations use the
          PyTorch3D convention ``X_cam = X_world @ R_p3d + T``
          (row-vector form; camera axes +x LEFT, +y UP, +z forward).
          With the proper rotation ``D = diag(-1, -1, 1)`` mapping
          p3d axes to OpenCV axes, ``R_cv = D @ R_p3d^T``,
          ``t_cv = D @ T``, centre ``C = -R_cv^T t_cv = -R_p3d @ T``.
          Use this for raw CO3D files.

        Either way the stored pose is OpenCV world-to-camera with
        det(R) = +1 validated.  Unknown conventions, missing keys,
        non-finite values and improper rotations raise ValueError.
        The unit tests pin both orientations by projecting known
        world points.
        """
        if convention not in ("colmap", "pytorch3d"):
            raise ValueError(
                "convention must be 'colmap' or 'pytorch3d' (got %r)"
                % (convention,))
        records = _co3d_records(records_or_path)
        poses = []
        for rec in records:
            if not isinstance(rec, Mapping):
                raise ValueError("CO3D record must be a mapping: %r"
                                 % (type(rec),))
            vid = (rec.get("view_id") or _dig(rec, "image", "path")
                   or rec.get("image_name") or rec.get("image_id"))
            if vid is None or str(vid) == "":
                raise ValueError("CO3D record missing view id: %r"
                                 % (sorted(rec.keys()),))
            vp = rec.get("viewpoint") or {}
            #: explicit None checks (never `or`): R/T may be np.ndarray
            #: values whose truthiness is ambiguous [Build N].
            Rraw = _first_present(vp, ("R", "camera_R"))
            if Rraw is None:
                Rraw = _first_present(rec, ("camera_R", "R"))
            Traw = _first_present(vp, ("T", "camera_t"))
            if Traw is None:
                Traw = _first_present(rec, ("camera_t", "T"))
            if Rraw is None or Traw is None:
                raise ValueError(
                    "CO3D record %r missing R/T (viewpoint.R/camera_R, "
                    "viewpoint.T/camera_t)" % (vid,))
            R_in = _as_rotation_3x3(Rraw, vid)
            t_in = np.asarray(Traw, dtype=np.float64)
            if t_in.shape != (3,) or not np.isfinite(t_in).all():
                raise ValueError("CO3D translation for %r must be 3 "
                                 "finite numbers" % (vid,))
            if convention == "pytorch3d":
                D = np.diag([-1.0, -1.0, 1.0])
                R = validate_rotation(D @ R_in.T)
                t = D @ t_in
            else:
                R, t = R_in, t_in
            centre = tuple(float(x) for x in (-(R.T @ t)))
            intr = _parse_co3d_intrinsics(vp, rec, vid)
            poses.append(CameraPose(
                view_id=str(vid), R=tuple(map(tuple, R)),
                centre=centre, intrinsics=intr))
        if not poses:
            raise ValueError("no CO3D frames parsed")
        return cls(poses)


def _parse_pair(value, name: str, vid: str) -> List[float]:
    """Scalar -> ``(f, f)``; length-2 sequence -> ``[float(x), float(y)]``.
    Both entries must be finite and positive (CO3D stores focal length
    and principal point as ``[fx, fy]`` / ``[px, py]`` pairs)."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("%s for %r is not numeric" % (name, vid)) from exc
    if arr.shape == ():
        pair = [float(arr), float(arr)]
    elif arr.shape == (2,):
        pair = [float(arr[0]), float(arr[1])]
    else:
        raise ValueError(
            "%s for %r must be a scalar or length-2 pair" % (name, vid))
    if not all(math.isfinite(x) and x > 0 for x in pair):
        raise ValueError(
            "%s values for %r must be finite and positive" % (name, vid))
    return pair


def _parse_co3d_intrinsics(vp, rec, vid: str):
    intr = {}
    focal = _first_present(vp, ("focal_length",))
    if focal is None:
        focal = _first_present(rec, ("focal_length",))
    if focal is not None:
        intr["focal_length"] = _parse_pair(focal, "focal_length", vid)
    pp = _first_present(vp, ("principal_point",))
    if pp is None:
        pp = _first_present(rec, ("principal_point",))
    if pp is not None:
        intr["principal_point"] = _parse_pair(pp, "principal_point", vid)
    return intr or None


def _dig(d, *keys):
    cur = d
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _first_present(d, keys):
    if isinstance(d, Mapping):
        for k in keys:
            if d.get(k) is not None:
                return d[k]
    return None


def _as_rotation_3x3(Rraw, vid: str) -> np.ndarray:
    A = np.asarray(Rraw, dtype=np.float64)
    if A.shape == (9,):
        A = A.reshape(3, 3)
    if A.shape != (3, 3):
        raise ValueError("CO3D R for %r must be 3x3 or flat-9" % (vid,))
    return validate_rotation(A)


def _co3d_records(records_or_path):
    if isinstance(records_or_path, (str, Path)):
        path = Path(records_or_path)
        suffixes = "".join(path.suffixes).lower()
        if path.suffix == ".gz" or suffixes.endswith(".jgz"):
            text = gzip.open(path, "rt", encoding="utf-8").read()
            data = json.loads(text)
        elif path.suffix == ".jsonl":
            data = [json.loads(line) for line in
                    path.read_text("utf-8").splitlines() if line.strip()]
        else:
            data = json.loads(path.read_text("utf-8"))
    else:
        data = records_or_path
    if isinstance(data, Mapping) and isinstance(data.get("frames"), list):
        return list(data["frames"])
    if isinstance(data, Mapping):
        return [data]
    return list(data)


def normalize_scale(table: CameraTable, *, pin_depths=None
                    ) -> Tuple[CameraTable, float]:
    """Divide camera centres by a robust per-sequence scale.

    Scale source (in order): the median of positive finite
    ``pin_depths`` when supplied, else the median distance of camera
    centres from their centroid.  Returns ``(new_table, scale)`` where
    every centre is ``C / scale`` (translations scale identically,
    ``t' = t / scale``).  Raises ValueError on non-finite/non-positive
    scale or when no centres are available -- a silent wrong scale is
    worse than a loud failure.
    """
    if pin_depths is not None:
        vals = [float(x) for x in pin_depths
                if x is not None and math.isfinite(float(x))
                and float(x) > 0]
        if not vals:
            raise ValueError("pin_depths contains no positive finite value")
        scale = float(np.median(vals))
    else:
        centres = [p.centre for p in table.values() if p.centre is not None]
        if len(centres) < 2:
            raise ValueError(
                "centre-based scale needs >= 2 poses with centres "
                "(or supply pin_depths)")
        C = np.asarray(centres, dtype=np.float64)
        d = np.linalg.norm(C - C.mean(axis=0), axis=1)
        d = d[d > _EPS]
        if d.size == 0:
            raise ValueError("all camera centres coincide; scale undefined")
        scale = float(np.median(d))
    if not math.isfinite(scale) or scale <= _EPS:
        raise ValueError("scale must be finite and > eps (got %r)" % scale)
    out = []
    for p in table.values():
        if p.centre is None:
            out.append(p)
        else:
            out.append(replace(p, centre=tuple(
                float(x) / scale for x in p.centre)))
    return CameraTable(out), scale


def build_frame_graph(table: CameraTable, *, sin_min: float = 0.2,
                      sin_max: float = 0.6, max_neighbors=None
                      ) -> Dict[str, List[str]]:
    """Parallax-band neighbor graph (replaces ``CHAIN_SEGMENT``).

    For each ordered view pair (a, b): relative rotation
    ``R_b @ R_a^T`` with angle theta, and optical-axis angle phi
    between the cameras' world-frame z axes.  The edge a->b is kept
    when ALL of: ``theta <= 90deg``, the optical axes share a
    hemisphere (``dot(Ra[2], Rb[2]) > 0``),
    ``sin_min <= sin(theta) <= sin_max``, and
    ``sin(phi) >= sin_min``.  The angle cap + hemisphere clause are
    essential [Build N]: sin(150deg) = 0.5 lies inside the band, so
    a sin-only test admits 150-degree flips and opposite-hemisphere
    axis pairs.  The axis clause rejects roll-only pairs (pure
    rotation about the optical axis: theta can sit in-band while
    parallax is exactly zero) and duplicate views (theta = 0).

    Neighbors are sorted deterministically -- closest sin(theta) to
    the band midpoint first, ties by view_id -- and optionally
    truncated to ``max_neighbors``.  Every view appears as a key
    (possibly with an empty neighbor list).
    """
    if not (math.isfinite(sin_min) and math.isfinite(sin_max)
            and 0.0 <= sin_min <= sin_max <= 1.0):
        raise ValueError("require 0 <= sin_min <= sin_max <= 1 finite")
    if max_neighbors is not None and (not isinstance(max_neighbors, int)
                                      or max_neighbors < 0):
        raise ValueError("max_neighbors must be a non-negative int or None")
    mid = 0.5 * (sin_min + sin_max)
    ids = table.view_ids
    graph: Dict[str, List[str]] = {}
    for a in ids:
        Ra = table[a].R_array
        scored = []
        for b in ids:
            if b == a:
                continue
            Rb = table[b].R_array
            rel = Rb @ Ra.T
            theta = rotation_angle(rel)
            s_rel = math.sin(theta)
            axis_sin = float(np.linalg.norm(
                np.cross(Ra[2], Rb[2])))
            #: [Build N] sin alone is NOT enough: sin(150deg) = 0.5 sits
            #: inside the band, so cap the angle at <= 90deg and require
            #: the optical axes to share a hemisphere (dot > 0).  This
            #: rejects 150deg flips and opposite-hemisphere axis pairs
            #: (phi ~ 150deg, axis_sin = 0.5) that sin(theta) admits.
            if (theta <= math.pi / 2.0
                    and float(np.dot(Ra[2], Rb[2])) > 0.0
                    and sin_min <= s_rel <= sin_max
                    and axis_sin >= sin_min):
                scored.append((abs(s_rel - mid), b))
        scored.sort(key=lambda kv: (kv[0], kv[1]))
        nbrs = [b for _d, b in scored]
        if max_neighbors is not None:
            nbrs = nbrs[:max_neighbors]
        graph[a] = nbrs
    return graph

```

### `mechanisms/geometry_3d/verify3d.py:1-784`

```python
"""Coarse-to-fine 3D geometric verification [Build I, Step 3].

Pipeline position: appearance shortlist first (``summary_sig``,
retrieval-only -- Step 1), then 3D verification of a candidate gallery
cloud against a query view.  Nothing here blends appearance into the
geometric score, and geometric scores are reported separately from BAG
in evaluation.

Conventions (matching ``bundle3d`` / ``dorsal``): camera x right, y
down, z INTO the image; world-to-camera ``C(elev, azim) = Rx @ Ry``.
A query point is ``x = s * (R X)[0:2] + t``.

Pose: FIXED-scale orthographic, 5 DOF (rotation 3 + translation 2) --
three non-collinear points over-determine it, but the robustness floor
here is ``>= 4`` non-collinear correspondences.  ``det(R) = +1`` is
enforced by construction (rows orthonormalised, third row = cross
product).  The reflection / depth-sign twin (third row negated,
``det = -1``) projects identically, so it is resolved by depth-order
agreement (dorsal ``depth_order`` edges, plus any caller-supplied
signed border-ownership near/far pairs), never by point count alone;
the returned pose always has ``det = +1``.

Visibility: cloud pins are projected under the pose; a pin is predicted
occluded when a strictly nearer pin projects within ``radius_px``.
Predicted-visible pins must correspond; predicted-occluded pins abstain.
[Part 4] the visibility-conditioned dustbin is the SOLE path:
unmatched predicted-occluded pins are neutral while unmatched
predicted-visible pins pay the calibrated dustbin LLR at ``pair_q = 0``
(the legacy every-unmatched-pays penalty and the opt-in flag are
deleted).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "OrthographicPose", "VerificationResult", "estimate_orthographic_pose",
    "flipped_pose", "predict_points", "predict_visible",
    "depth_order_agreement", "cloud_depth_order_edges", "verify_cloud",
]


@dataclass(frozen=True)
class OrthographicPose:
    """Fixed-scale orthographic pose: ``x = scale * (R X)[0:2] + t``."""

    R: tuple          # 3x3 rows, world-to-camera rotation
    t: tuple          # 2-vector translation (px)
    scale: float = 1.0

    @property
    def det(self) -> float:
        return float(np.linalg.det(np.asarray(self.R, dtype=float)))

    def project(self, points3d):
        X = np.asarray(points3d, dtype=float)
        cam = X @ np.asarray(self.R, dtype=float).T
        xy = self.scale * cam[:, :2] + np.asarray(self.t, dtype=float)
        return xy, self.scale * cam[:, 2]


def _orthonormal_rows(m):
    """Project two row vectors onto the first two rows of a rotation."""
    n1 = float(np.linalg.norm(m[0]))
    if not (math.isfinite(n1) and n1 > 0):
        raise ValueError("degenerate pose rows")
    u1 = m[0] / n1
    w = m[1] - float(m[1] @ u1) * u1
    n2 = float(np.linalg.norm(w))
    if not (math.isfinite(n2) and n2 > 0):
        raise ValueError("degenerate pose rows")
    u2 = w / n2
    u3 = np.cross(u1, u2)
    return np.array([u1, u2, u3])


def _expm_so3(w):
    """Rotation matrix for rotation-vector ``w`` (Rodrigues)."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + np.array([[0.0, -w[2], w[1]],
                                     [w[2], 0.0, -w[0]],
                                     [-w[1], w[0], 0.0]])
    k = np.asarray(w, dtype=float) / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _huber_rho(resid_norms, delta_px):
    """Sum of Huber rho (quadratic below ``delta_px``, linear above)."""
    rn = np.asarray(resid_norms, dtype=float)
    d = float(delta_px)
    return float(np.sum(np.where(rn <= d, 0.5 * rn ** 2,
                                 d * (rn - 0.5 * d))))


def _residual_norms(R, t, X, x, scale):
    pred = scale * (X @ np.asarray(R, dtype=float).T)[:, :2] \
        + np.asarray(t, dtype=float)
    return np.linalg.norm(pred - x, axis=1)


def _refine_pose(R, t, X, x, scale, *, huber_px: float = 4.0,
                 max_iter: int = 50):
    """Levenberg-Marquardt on (rotation-vector increment, translation)
    at FIXED scale, minimising the Huber-robust reprojection cost.

    The orthonormalised affine rows are only an initializer: for
    (near-)planar clouds the min-norm lstsq rows are distorted
    off-plane, so reprojection error is minimised directly on SO(3).
    Updates ``R <- expm(w) R`` keep det = +1 exactly.

    [Build J / Part 1B] every step is ACCEPTED ONLY when it strictly
    decreases the robust cost; otherwise the damping ``lam`` grows and
    the step is retried/rejected.  The returned pose therefore never
    has a larger Huber reprojection cost than the initializer (the
    plain Gauss-Newton version always accepted its step, which could
    diverge on outlier-contaminated or near-degenerate inputs)."""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(X)
    if not (math.isfinite(huber_px) and huber_px > 0):
        raise ValueError("huber_px must be finite and > 0")
    E = np.eye(3)
    best_cost = _huber_rho(_residual_norms(R, t, X, x, scale), huber_px)
    best_R, best_t = R.copy(), t.copy()
    lam = 1e-3
    for _ in range(int(max_iter)):
        V = X @ best_R.T
        pred = scale * V[:, :2] + best_t
        rn = np.linalg.norm(pred - x, axis=1)
        if float(rn @ rn) < 1e-24:
            break
        w_pt = np.where(rn <= huber_px, 1.0,
                        huber_px / np.maximum(rn, 1e-300))
        sw = np.repeat(np.sqrt(w_pt), 2)
        r = (pred - x).reshape(-1) * sw
        J = np.zeros((2 * n, 5))
        for k in range(3):
            J[0::2, k] = scale * (np.cross(E[k], V))[:, 0]
            J[1::2, k] = scale * (np.cross(E[k], V))[:, 1]
        J[0::2, 3] = 1.0
        J[1::2, 4] = 1.0
        Jw = J * sw[:, None]
        A = Jw.T @ Jw
        gvec = Jw.T @ r
        diag = np.maximum(np.diag(A), 1e-12)
        accepted = False
        for _try in range(30):
            try:
                delta = np.linalg.solve(A + lam * np.diag(diag), -gvec)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if not np.isfinite(delta).all():
                lam *= 10.0
                continue
            cand_R = _expm_so3(delta[:3]) @ best_R
            cand_t = best_t + delta[3:]
            cand_cost = _huber_rho(
                _residual_norms(cand_R, cand_t, X, x, scale), huber_px)
            if cand_cost < best_cost:
                tiny = float(np.linalg.norm(delta)) < 1e-12
                best_cost, best_R, best_t = cand_cost, cand_R, cand_t
                lam = max(lam / 3.0, 1e-9)
                accepted = True
                if tiny:
                    return best_R, best_t
                break
            lam *= 10.0
            if lam > 1e9:
                break
        if not accepted:
            break
    return best_R, best_t


#: [Build L / #1] near-planar threshold: third singular value of the
#: centred cloud at most this fraction of the first -> planar branch.
PLANAR_SV_REL: float = 1e-4


def _affine_pose_candidates(X, x, scale):
    """Analytic pose candidates (no refine) as ``[(R, t, s, sign)]``.

    Non-planar clouds return the single legacy orthonormalised-affine
    candidate (``sign=0``).  NEAR-PLANAR clouds (third singular value
    ``sv[2] <= PLANAR_SV_REL * sv[0]``) return the EXACT closed-form
    ``±tilt`` twin pair [Build L / #1 CRITICAL]:

    the min-norm affine rows ``m/s`` are the true rotation rows
    PROJECTED onto the cloud plane (the normal component is
    unobservable from image points alone, and orthonormalising the
    projection lands on a saddle — the broken wide-baseline pose of
    Build K).  With plane basis ``(e1, e2, n=e1×e2)`` from the SVD of
    ``X - xm``, ``B = (m/s) @ [e1 e2]`` is ``R[:2] @ [e1 e2]``; its
    2×2 SVD ``B = U2 diag(σ1, σ2) V2ᵀ`` gives the normal components
    ``c = ±√(1−r²)·U2[:,1]`` with ``r = min(1, σ2/max(σ1, 1))``.
    ``[B, +c]`` / ``[B, −c]`` (mapped back to world coordinates,
    third row ``u1×u2`` so ``det=+1``) are the two exact candidate
    poses; both are scored by reprojection cost and the sign is
    resolved downstream (depth-order agreement when edges are given).
    Raises ValueError on degenerate rows/scale.
    """
    xm = X.mean(axis=0)
    ym = x.mean(axis=0)
    sol, *_ = np.linalg.lstsq(X - xm, x - ym, rcond=None)
    m = sol.T                                    # 2x3
    if scale is None:
        s = 0.5 * (float(np.linalg.norm(m[0]))
                   + float(np.linalg.norm(m[1])))
        if not (math.isfinite(s) and s > 0):
            raise ValueError("degenerate pose scale")
    else:
        s = float(scale)
    if not (math.isfinite(s) and s > 0):
        raise ValueError("invalid pose scale")
    _U, sv, Vt = np.linalg.svd(X - xm)
    if sv[0] > 0 and sv[2] <= PLANAR_SV_REL * sv[0]:
        e1, e2 = Vt[0], Vt[1]
        n = np.cross(e1, e2)
        _basis2 = np.column_stack([e1, e2])
        if scale is None:
            #: [Build S] unforeshortened tilt-axis singular value:
            #: affine row norms underestimate s on tilted planes
            #: (rows shrink by cos(tilt)); B_raw's top singular
            #: value is the untilted-axis scale.
            _sv_raw = np.linalg.svd(m @ _basis2, compute_uv=False)
            s = float(_sv_raw[0]) if len(_sv_raw) else 0.0
            if not (math.isfinite(s) and s > 0):
                raise ValueError("degenerate pose scale")
            B = (m @ _basis2) / s                       # 2x2
        else:
            B = (m / s) @ _basis2                       # 2x2
        U2, sv2, _V2t = np.linalg.svd(B)
        #: [Build O] guard only the near-zero singular value: dividing
        #: by max(sv1, 1.0) invented foreshortening at any sub-unit
        #: scale (B = 0.9I read r=0.9 -> a spurious 25.8deg tilt twin).
        r = (min(1.0, float(sv2[1]) / float(sv2[0]))
             if float(sv2[0]) > 1e-12 else 1.0) if len(sv2) > 1 else 1.0
        c = math.sqrt(max(0.0, 1.0 - r * r)) * U2[:, 1]
        basis = np.vstack([e1, e2, n])                # rows: e1, e2, n
        out = []
        for sign in (1.0, -1.0):
            Rp = np.hstack([B, sign * c[:, None]])    # rows in (e1,e2,n)
            R2 = _orthonormal_rows(Rp @ basis)
            t = ym - s * (R2 @ xm)[:2]
            out.append((R2, t, s, int(sign)))
        return out
    R = _orthonormal_rows(m / s)
    t = ym - s * (R @ xm)[:2]
    return [(R, t, s, 0)]


def _affine_pose(X, x, scale):
    """Orthonormalised affine-rows pose from one point set (no refine).

    Returns ``(R, t, s)``; raises ValueError on degenerate rows/scale.
    With ``scale=None`` the scale is the mean affine row norm.
    [Build L] planar clouds return the ``+tilt`` candidate here;
    :func:`estimate_orthographic_pose` scores BOTH twins via
    :func:`_affine_pose_candidates`."""
    R, t, s, _sign = _affine_pose_candidates(X, x, scale)[0]
    return R, t, s


#: [Build L / #16] analytic-RANSAC shortlist size: LM refinement runs
#: only on these top-K subsets (never inside the 512-trial loop).
RANSAC_TOP_K: int = 8


def estimate_orthographic_pose(points3d, points2d, *, scale=None,
                               huber_px: float = 4.0,
                               ransac_trials: int = 512,
                               ransac_seed: int = 12345,
                               depth_order_edges=None,
                               points_by_id=None):
    """Fixed-scale orthographic pose from >= 4 non-collinear pairs.

    ``scale`` is FIXED when supplied (the caller passes the gallery/query
    extent ratio).  When ``scale=None`` it is estimated from the mean row
    norm of the unconstrained affine fit -- a documented fallback only.

    [Build J / Part 1B] the initializer is DETERMINISTIC RANSAC over
    4-point subsets (exhaustive when C(n,4) fits the trial budget,
    otherwise a fixed-seed sample), scored by the Huber-robust
    reprojection cost over ALL points; the winner is refit on its
    inliers (residual <= 3*``huber_px``) and polished by the
    step-rejecting LM refiner.  Correspondence sets from the matcher
    carry a heavy-tailed error floor (Build I Step 2: median 2.50px,
    p90 8.51px, p99 16.23px), so the plain whole-set lstsq initializer
    could be dragged by a minority of gross mismatches; with exact
    inputs every subset is exact and recovery is unchanged.

    [Build L / #1, #16] subsets are scored ANALYTICALLY only (exact
    closed-form candidates from :func:`_affine_pose_candidates`,
    including both ``±tilt`` twins for near-planar clouds); the LM
    refiner runs afterwards ONLY on the winning candidate (plus the
    best candidate of each planar sign, so both twins are always
    refined — never inside the 512-trial loop).  The signature is
    unchanged for existing callers:
    ``depth_order_edges``/``points_by_id`` are OPTIONAL — when supplied
    (``verify_cloud`` does), near-tied refined candidates (the ±tilt
    twins project identically on planar clouds) are disambiguated by
    depth-order agreement instead of cost alone."""
    X = np.asarray(points3d, dtype=float)
    x = np.asarray(points2d, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or x.shape != (X.shape[0], 2):
        raise ValueError("need (n,3) points and (n,2) image points")
    n = len(X)
    if n < 4:
        raise ValueError("need >= 4 correspondences (robustness floor)")
    if not (np.isfinite(X).all() and np.isfinite(x).all()):
        raise ValueError("non-finite pose inputs")
    if not (math.isfinite(huber_px) and huber_px > 0):
        raise ValueError("huber_px must be finite and > 0")
    if scale is not None and not (math.isfinite(float(scale))
                                  and float(scale) > 0):
        raise ValueError("invalid pose scale")
    Xc = X - X.mean(axis=0)
    sv = np.linalg.svd(Xc, compute_uv=False)
    if sv[0] <= 0 or sv[1] <= 1e-9 * sv[0]:
        raise ValueError("collinear points do not determine a pose")

    def _subset_non_collinear(idx):
        s = np.linalg.svd(X[idx] - X[idx].mean(axis=0), compute_uv=False)
        return s[0] > 0 and s[1] > 1e-9 * s[0]

    from itertools import combinations
    if n == 4:
        subsets = [np.arange(4)]
    elif math.comb(n, 4) <= int(ransac_trials):
        subsets = [np.array(c) for c in combinations(range(n), 4)]
    else:
        rng = np.random.default_rng(int(ransac_seed))
        subsets = [rng.choice(n, size=4, replace=False)
                   for _ in range(int(ransac_trials))]
    #: [Build L / #16] ANALYTIC scoring only inside the trial loop:
    #: closed-form candidates (both ±tilt twins when planar) scored by
    #: full-set Huber cost; LM refinement is deferred to the top-K.
    scored = []                                   # (cost, R, t, s, sign)
    best_by_sign = {}
    #: [Audit] subset-local SVD basis (e1,e2,n) per 4-point subset has
    #: ARBITRARY orientation, so the candidate-local ``sign`` (+/-c)
    #: from `_affine_pose_candidates` does not agree across subsets:
    #: the same physical pose carries sign=+1 from one subset and
    #: sign=-1 from another.  Canonicalize the reported sign against
    #: a FULL-set reference plane: `n_ref` is the whole cloud's plane
    #: normal (full-set SVD, computed once) and `c_ref` is that normal
    #: PROJECTED by the first valid tilted planar candidate,
    #: ``R_ref[:2] @ n_ref`` -- using the projected normal itself (not
    #: the candidate's third column ``R[:2, 2]``, which degenerates to
    #: zero/orthogonal for vertical planes) guarantees the reference
    #: scores strictly positive and its twin strictly negative.
    #: sign_i = +1 iff ``dot(R_i[:2] @ n_ref, c_ref) >= 0``.  When no
    #: valid tilted planar candidate exists (non-planar cloud or
    #: fronto-parallel) the raw candidate signs are kept.
    _Uf, _svf, _Vtf = np.linalg.svd(X - X.mean(axis=0),
                                    full_matrices=False)
    _nf = None
    if len(_svf) >= 3 and _svf[0] > 0 \
            and _svf[2] <= PLANAR_SV_REL * _svf[0]:
        _nf = np.cross(_Vtf[0], _Vtf[1])
    _n_ref = None
    _c_ref = None
    scored_raw = []
    for idx in subsets:
        if not _subset_non_collinear(idx):
            continue
        try:
            cands_i = _affine_pose_candidates(X[idx], x[idx], scale)
        except ValueError:
            continue
        for R_i, t_i, s_i, sign_i in cands_i:
            resid = _residual_norms(R_i, t_i, X, x, s_i)
            _cost_i = _huber_rho(resid, huber_px)
            if _n_ref is None and sign_i in (1, -1) and _nf is not None:
                _c_i = R_i[:2] @ _nf
                if float(np.linalg.norm(_c_i)) > 1e-9:
                    _n_ref, _c_ref = _nf, _c_i
            scored_raw.append((_cost_i, R_i, t_i, s_i, sign_i))
    for _cost_i, R_i, t_i, s_i, sign_i in scored_raw:
        if _n_ref is not None and sign_i in (1, -1):
            _dot_i = float(np.dot(R_i[:2] @ _n_ref, _c_ref))
            sign_i = 1 if _dot_i >= 0 else -1
        entry = (_cost_i, R_i, t_i, s_i, sign_i)
        scored.append(entry)
        if sign_i not in best_by_sign \
                or entry[0] < best_by_sign[sign_i][0]:
            best_by_sign[sign_i] = entry

    def _refine_candidate(R0, t0, s0, sign0):
        """Inlier refit + iterated MAD re-gating + LM polish for ONE
        analytic candidate; returns (full_cost, R, t, s).  Candidates
        compete on the full-set Huber cost (the RANSAC objective), so
        a collapsing gate can never make the answer worse."""
        resid0 = _residual_norms(R0, t0, X, x, s0)
        cands = [(_huber_rho(resid0, huber_px), R0, t0, s0)]
        inl = np.nonzero(resid0 <= 3.0 * float(huber_px))[0]
        if len(inl) >= 4 and _subset_non_collinear(inl):
            cur = inl
            for _pass in range(3):
                try:
                    icands = _affine_pose_candidates(X[cur], x[cur],
                                                     scale)
                except ValueError:
                    break
                # [Audit] pick the inlier candidate CLOSEST to the
                # seed R0 (Frobenius), not the one whose subset-local
                # sign matches sign0: with arbitrary subset bases the
                # sign label is not comparable across subsets, while
                # closeness to R0 is frame-independent.
                Rc, tc, sc, _sgn_c = min(
                    icands,
                    key=lambda c: float(np.linalg.norm(c[0] - R0)))
                Rc, tc = _refine_pose(Rc, tc, X[cur], x[cur], sc,
                                      huber_px=huber_px)
                resid_c = _residual_norms(Rc, tc, X, x, sc)
                cands.append((_huber_rho(resid_c, huber_px), Rc, tc, sc))
                sigma = 1.4826 * float(np.median(resid_c[cur]))
                gate = max(5.0 * sigma, 1e-9)
                nxt = np.nonzero(resid_c <= gate)[0]
                if (len(nxt) < 4 or len(nxt) == len(cur)
                        or not _subset_non_collinear(nxt)):
                    break
                cur = nxt
        else:
            Rr, tr = _refine_pose(R0, t0, X, x, s0, huber_px=huber_px)
            cands.append((_huber_rho(_residual_norms(Rr, tr, X, x, s0),
                                     huber_px), Rr, tr, s0))
        return min(cands, key=lambda c: c[0])

    if not scored:
        # every minimal subset degenerate: whole-set initializer (the
        # pre-J behaviour); raises ValueError if truly degenerate.
        R, t, s = _affine_pose(X, x, scale)
        R, t = _refine_pose(R, t, X, x, s, huber_px=huber_px)
        scale = s
    else:
        scored.sort(key=lambda e: e[0])
        #: [Build L / #16] LM runs ONLY on the winning analytic
        #: candidate (the Build J winner procedure — refining a
        #: contaminated runner-up can beat the exact truth on raw
        #: Huber cost by trading quadratic inlier error against
        #: linear outlier gains) plus, for planar clouds, the best
        #: candidate of EACH ±tilt sign so both twins are always
        #: refined and available for depth-order selection.  At most
        #: 1 + 2 <= RANSAC_TOP_K refinements, never inside the loop.
        pool = [scored[0]]
        for _sign in (1, -1):
            if _sign in best_by_sign \
                    and all(best_by_sign[_sign] is not e for e in pool):
                pool.append(best_by_sign[_sign])
        #: Primary = refinement of the winning analytic candidate
        #: (the Build J procedure).  Per-sign extras are refined ONLY
        #: as ±tilt twins for depth-order selection below — they must
        #: never win on raw Huber cost alone: a twin/contaminated
        #: refinement can trade quadratic inlier error against linear
        #: outlier gains and undercut the exact pose's cost.
        _pc, _pR, _pt0, _ps0, _psign0 = pool[0]
        refined = [_refine_candidate(_pR, _pt0, _ps0, _psign0)]
        for _c0, R0, t0, s0, sign0 in pool[1:]:
            refined.append(_refine_candidate(R0, t0, s0, sign0))
        _bcost, R, t, s = refined[0]
        if depth_order_edges and points_by_id:
            cands = list(refined)
            if sv[2] <= 0.35 * sv[0]:
                #: [Build S / A1] on moderately planar clouds the
                #: legacy single-candidate path has NO +-tilt pool,
                #: and an independently refined twin can land >5%
                #: above primary cost through inlier-gating
                #: divergence (measured twin/primary Huber ratios
                #: 1.1-1.8 on near-planar clouds).  Add the exact
                #: proper-SO(3) planar twin of the primary (det=+1;
                #: identical on-plane projection) as a candidate.
                _tw = planar_twin(
                    OrthographicPose(
                        R=tuple(tuple(float(v) for v in row) for row in R),
                        t=tuple(map(float, t)), scale=s), X)
                _tc = _huber_rho(
                    _residual_norms(np.asarray(_tw.R), np.asarray(_tw.t),
                                    X, x, _tw.scale), huber_px)
                cands.append((_tc, np.asarray(_tw.R),
                              np.asarray(_tw.t), _tw.scale))
            #: ±tilt twins project identically on (near-)planar clouds,
            #: so their reprojection costs tie in the planar limit;
            #: depth-order agreement is the ONLY signal that separates
            #: them.  Among candidates within 2.5x the PRIMARY's cost
            #: (measured twin ratios 1.1-1.8; the old 5% window let
            #: gating divergence exclude the true twin), pick the best
            #: depth agreement (cost breaks remaining ties).
            near = [c for c in cands
                    if c[0] <= _bcost * 2.5 + 1e-9]
            if len(near) > 1:
                def _agree(c):
                    _p = OrthographicPose(
                        R=tuple(tuple(float(v) for v in row)
                                for row in c[1]),
                        t=tuple(map(float, c[2])), scale=c[3])
                    return depth_order_agreement(
                        _p, points_by_id, depth_order_edges)
                _bcost, R, t, s = max(
                    near, key=lambda c: (_agree(c), -c[0]))
        scale = s
    pose = OrthographicPose(
        R=tuple(tuple(float(v) for v in row) for row in R),
        t=tuple(map(float, t)), scale=scale)
    if abs(pose.det - 1.0) > 1e-9:               # pragma: no cover
        raise ValueError("pose determinant is not +1")
    return pose


def flipped_pose(pose: OrthographicPose) -> OrthographicPose:
    """Depth-sign mirror twin: third row negated (det = -1).  Projects
    to the identical image points; only depth ordering differs.
    [Build S / A1] AGREEMENT COMPARISON ONLY -- a det=-1 reflection
    must never be returned as an accepted pose; use
    :func:`planar_twin` (proper SO(3)) for that."""
    R = [list(map(float, pose.R[0])), list(map(float, pose.R[1])),
         [-float(v) for v in pose.R[2]]]
    return OrthographicPose(R=tuple(tuple(r) for r in R), t=pose.t,
                            scale=pose.scale)


def planar_twin(pose: OrthographicPose, points3d) -> OrthographicPose:
    """Proper-SO(3) depth-sign twin (det = +1) of ``pose`` for a
    (near-)planar cloud [Build S / A1]: reflect rows 0-1 across the
    cloud plane (their plane-normal components flip sign), rebuild
    row 3 as u1 x u2, and shift t so the cloud centroid projects
    identically.  Projects identically on the cloud plane; off-plane
    it is the other +-tilt twin.  Exact involution.  Unlike
    :func:`flipped_pose` (det = -1) this twin is a valid rotation
    and may be returned as a pose."""
    X = np.asarray(points3d, dtype=float)
    R = np.asarray(pose.R, dtype=float)
    t = np.asarray(pose.t, dtype=float)
    xm = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - xm)
    n = Vt[2]
    H = np.eye(3) - 2.0 * np.outer(n, n)
    rows = R[:2] @ H
    u1 = rows[0] / float(np.linalg.norm(rows[0]))
    w = rows[1] - float(rows[1] @ u1) * u1
    u2 = w / float(np.linalg.norm(w))
    Rp = np.array([u1, u2, np.cross(u1, u2)])
    tp = t + pose.scale * (R[:2] @ xm - Rp[:2] @ xm)
    out = OrthographicPose(R=tuple(tuple(map(float, r)) for r in Rp),
                           t=tuple(map(float, tp)), scale=pose.scale)
    assert abs(out.det - 1.0) < 1e-9
    return out


def predict_points(pose: OrthographicPose, points3d):
    """(xy_px, z_px) of cloud points under ``pose``."""
    return pose.project(points3d)


def predict_visible(xy, z, *, radius_px=None):
    """Predicted visibility under a pose: a pin is occluded when a
    strictly nearer pin projects within ``radius_px`` of it."""
    xy = np.asarray(xy, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(xy)
    if radius_px is None or n == 0:
        return np.ones(n, dtype=bool)
    if not (math.isfinite(radius_px) and radius_px >= 0):
        raise ValueError("invalid visibility radius")
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)
    nearer = z[None, :] < z[:, None] - 1e-9
    occluded = ((d2 <= float(radius_px) ** 2) & nearer).any(axis=1)
    return ~occluded


def cloud_depth_order_edges(points_by_id, pin_pairs, *, pose=None,
                            min_dz: float = 0.0):
    """LIVE depth-order edges from triangulated cloud depth differences.

    ``pin_pairs``: iterable of (pin_a, pin_b) candidate adjacencies
    (e.g. neighbouring pins in an enrolled view).  For each pair present
    in ``points_by_id`` the NEARER pin is the one with smaller camera z
    under ``pose`` when a pose is supplied (pose-transported ordering:
    the enrolled view nearest the query supplies the ordering, which is
    then tested under the fitted query pose); with ``pose=None`` the
    canonical cloud z orders the pair.  Pairs with |dz| <= ``min_dz``
    are dropped as uninformative.  Returns [(near_id, far_id), ...] in
    deterministic (sorted-pair) order.  This replaces the Build I eval's
    dorsal-``analyze`` edges, which were vacuous ([0, 0]) because
    ``lift_places_3d`` without camera motion yields no observable depths.
    """
    pairs = sorted({(a, b) if a <= b else (b, a) for a, b in pin_pairs})
    usable = [(a, b) for a, b in pairs
              if a in points_by_id and b in points_by_id and a != b]
    if not usable:
        return []
    if pose is not None:
        _, z = predict_points(pose, [points_by_id[a] for a, _ in usable])
        _, zb = predict_points(pose, [points_by_id[b] for _, b in usable])
        dz = np.asarray(z) - np.asarray(zb)
    else:
        dz = np.array([float(points_by_id[a][2])
                       - float(points_by_id[b][2]) for a, b in usable])
    out = []
    for (a, b), d in zip(usable, dz):
        if abs(float(d)) <= float(min_dz):
            continue
        out.append((a, b) if d < 0 else (b, a))
    return out


def depth_order_agreement(pose: OrthographicPose, points_by_id,
                          edges) -> Tuple[int, int]:
    """(agreements, total) over ``(near_id, far_id)`` edges: the near
    pin must project strictly in front (smaller camera z)."""
    pairs = [(a, b) for a, b in edges
             if a in points_by_id and b in points_by_id]
    near = [a for a, _ in pairs]
    far = [b for _, b in pairs]
    if not near:
        return (0, 0)
    _, z = predict_points(pose, [points_by_id[k] for k in near])
    _, zf = predict_points(pose, [points_by_id[k] for k in far])
    return (int((np.asarray(z) < np.asarray(zf)).sum()), len(near))


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    pose: Optional[OrthographicPose]
    residuals_px: tuple
    median_residual_px: Optional[float]
    n_cloud: int
    n_correspondences: int
    visible: tuple
    n_visible: int
    n_visible_matched: int
    n_visible_unmatched: int
    n_occluded_unmatched: int
    score: float
    depth_order: tuple          # (agree, total) for the returned pose
    flipped_depth_order: tuple  # (agree, total) for the det=-1 twin
    reason: str


def _cloud_arrays(cloud):
    if isinstance(cloud, Mapping):
        ids = list(cloud.keys())
        pts = [cloud[k] for k in ids]
    else:
        ids = [pid for pid, _ in cloud]
        pts = [p for _, p in cloud]
    X = np.asarray(pts, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or len(set(ids)) != len(ids):
        raise ValueError("cloud must be unique (pin_id, xyz) triples")
    if not np.isfinite(X).all():
        #: [Build L / #15] an unpaired NaN/Inf pin would silently poison
        #: every downstream pose/residual — reject loudly instead.
        raise ValueError("cloud points must be finite (NaN/Inf rejected)")
    return ids, X


#: [Build O] minimum edge total before depth_order can reject (below
#: this the ordering evidence is uninformative and never gates).
DEPTH_ORDER_MIN_TOTAL: int = 8


def verify_cloud(cloud, correspondences, query_pm=None, *, dustbin_llr=None,
                 scale=None,
                 visibility_radius_px=None, gate_px=None,
                 accept_median_px: float = 2.0, min_correspondences: int = 4,
                 min_visible_fraction: float = 0.5,
                 pose_huber_px: Optional[float] = None,
                 depth_order_edges: Sequence = ()):
    """Verify a gallery cloud against a query view.

    ``cloud``: pin_id -> (x, y, z) (canonical ref frame) or (pin_id, xyz)
    pairs.  ``correspondences``: pin_id -> query anchor (x, y), OR
    pin_id -> query place_id when ``query_pm`` is supplied (anchors are
    resolved from it).  ``dustbin_llr``: optional calibrated curve;
    matched pins score ``LLR(pair_q)``, unmatched penalties use
    ``LLR(0)`` (visibility-conditioned only when the opt-in flag is on).
    """
    ids, X = _cloud_arrays(cloud)
    by_id = {pid: X[i] for i, pid in enumerate(ids)}
    if query_pm is not None:
        anchors = {p.place_id: p.anchor for p in query_pm.places}
        corr = {k: anchors[v] for k, v in correspondences.items()
                if k in by_id and v in anchors}
    else:
        corr = {k: v for k, v in correspondences.items() if k in by_id}
    if gate_px is None:
        gate_px = float(max(1.0, 0.25 * (X.max() - X.min())))
    if not (math.isfinite(gate_px) and gate_px > 0
            and math.isfinite(accept_median_px) and accept_median_px >= 0
            and isinstance(min_correspondences, int)
            and min_correspondences >= 4
            and 0.0 <= min_visible_fraction <= 1.0):
        raise ValueError("invalid verification controls")
    if len(corr) < min_correspondences:
        return VerificationResult(
            False, None, (), None, len(ids), len(corr),
            tuple([True] * len(ids)), len(ids), 0, len(ids), 0, -math.inf,
            (0, 0), (0, 0), "too_few_correspondences")
    paired_ids = [pid for pid in ids if pid in corr]
    Xp = np.array([by_id[pid] for pid in paired_ids], dtype=float)
    xp = np.array([corr[pid] for pid in paired_ids], dtype=float)
    try:
        pose = estimate_orthographic_pose(
            Xp, xp, scale=scale,
            depth_order_edges=(list(depth_order_edges)
                               if depth_order_edges else None),
            points_by_id=by_id,
            **({} if pose_huber_px is None
               else {"huber_px": float(pose_huber_px)}))
    except ValueError as exc:
        return VerificationResult(
            False, None, (), None, len(ids), len(corr),
            tuple([True] * len(ids)), len(ids), 0, len(ids), 0, -math.inf,
            (0, 0), (0, 0), "pose_failed:%s" % exc)
    xy_pred, _ = pose.project(Xp)
    residuals = np.linalg.norm(xp - xy_pred, axis=1)
    xy_all, z_all = pose.project(X)
    # [Build Z9.5 F12 / Part 4] pin footprint radius: half the median
    # nearest-neighbour spacing of the PROJECTED pins (pose-scale
    # consistent by construction) when the caller supplies none.
    # (radius None previously disabled occlusion modelling entirely;
    # the dustbin is now unconditional, so the radius is derived.)
    _vis_radius = visibility_radius_px
    if _vis_radius is None and len(xy_all) > 1:
        _d2 = ((xy_all[:, None, :] - xy_all[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(_d2, np.inf)
        _nn = np.sqrt(_d2.min(axis=1))
        _vis_radius = 0.5 * float(np.median(_nn))
    visible = predict_visible(xy_all, z_all, radius_px=_vis_radius)
    matched = np.array([pid in corr for pid in ids])
    vis_matched = int((visible & matched).sum())
    vis_unmatched = int((visible & ~matched).sum())
    occ_unmatched = int((~visible & ~matched).sum())
    agree = depth_order_agreement(pose, by_id, depth_order_edges)
    agree_flip = depth_order_agreement(flipped_pose(pose), by_id,
                                       depth_order_edges)

    def _llr(q):
        return float(dustbin_llr.score(q)) if dustbin_llr is not None \
            else None

    score = 0.0
    for r in residuals:
        q = min(1.0, max(0.0, 1.0 - float(r) / gate_px))
        v = _llr(q)
        score += v if v is not None else -float(r)
    penalty = _llr(0.0)
    if penalty is None:
        penalty = -float(gate_px)
    score += penalty * vis_unmatched
    # [Part 4] occluded unmatched pins abstain (no penalty) -- sole path.
    median_resid = float(np.median(residuals))
    frac = vis_matched / max(1, int(visible.sum()))
    #: [Build O] coherent depth_order use: reject only GENUINE gross
    #: inversions -- enough edges to mean something AND strictly
    #: fewer agreements than the flipped twin (agree < agree_flip).
    #: Uninformative depth order (few/no edges, ties) never rejects;
    #: the empty-edges path is unchanged (agree total 0).
    _depth_inverted = bool(
        depth_order_edges and agree[1] >= DEPTH_ORDER_MIN_TOTAL
        and agree[0] < agree_flip[0])
    accepted = bool(median_resid <= accept_median_px
                    and vis_matched >= min_correspondences
                    and frac >= min_visible_fraction
                    and not _depth_inverted)
    _reason = ("depth_order_inverted" if _depth_inverted
               else ("ok" if accepted else "rejected"))
    return VerificationResult(
        accepted, pose, tuple(map(float, residuals)), median_resid,
        len(ids), len(corr), tuple(bool(v) for v in visible),
        int(visible.sum()), vis_matched, vis_unmatched, occ_unmatched,
        float(score), agree, agree_flip,
        _reason)

```

### `mechanisms/contracts/contracts.py:26-26` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")  # was matching/m70/__init__
```

### `mechanisms/contracts/contracts.py:451-498` — class `PlaceReadouts`

```python
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_READOUTS, "place_id": self.place_id,
                **{c.lower(): list(getattr(self, c.lower())) for c in CHANNELS}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out
```

### `mechanisms/contracts/contracts.py:86-86` — const `READOUT_DIMS`

```python
READOUT_DIMS: Dict[str, int] = READOUT_DIMS_V1
```

### `mechanisms/contracts/contracts.py:96-103` — def `descriptor_version_for_dims`

```python
def descriptor_version_for_dims(dims: Mapping[str, int]) -> str:
    """Recover the descriptor version from an exact four-channel dim map."""
    got = {ch: int(dims.get(ch, -1)) for ch in CHANNELS}
    for version, ref in _DESCRIPTOR_DIMS.items():
        if got == ref:
            return version
    raise ValueError("readout dims do not match any descriptor version: %r"
                     % (got,))
```

### caller `mechanisms/orchestrator/runner.py:9-37` (references `validate_rotation`)

```python
``partgraph_*`` namespace (never stacked into L5 evidence).
``p6ext.stage0b`` remains unwired.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import mechanisms.fixed_features.frontend as frontend
import mechanisms.similarity_scoring.query_weighting as QW
from mechanisms.geometry_3d.camera_adapter import validate_rotation
import mechanisms.geometry_3d.bundle3d as _bundle3d
import mechanisms.motion_ego_rigidity.dorsal as _dorsal
from mechanisms.channels_placemap.continuity import build_channel_geometries, extract_form_cues
from mechanisms.contracts.contracts import CHANNELS, PlaceMap
from mechanisms.similarity_scoring.correspondence import NoCorrespondence, match_pair
from mechanisms.similarity_scoring.correspondence_score import _unified_channel_sum
from mechanisms.channels_placemap.placemap import build_place_map
from mechanisms.geometry_3d.verify3d import cloud_depth_order_edges, depth_order_agreement, planar_twin, verify_cloud
from mechanisms.fixed_features.local_difference import DenseField

from mechanisms.motion_ego_rigidity.accumulate import Evidence
from mechanisms.attention_memory.adapters import require_frame, verify_anchor
from mechanisms.motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from mechanisms.motion_ego_rigidity.ego import EgoRegime, classify_ego_regime, estimate_ego
```

### caller `mechanisms/orchestrator/runner.py:49-77` (references `verify_cloud`)

```python
#: [Phase A3c] THE frozen sigma convention (px) shared by every
#: enrollment/reference-uncertainty consumer: the scalar-baseline
#: calibration in _stage2_enroll (_b), the cov_ref lateral term
#: (_lat), reference_cov for legacy pins, and the Stage-2 live
#: sigma floor.  Reference uncertainty is FROZEN at enrollment --
#: it must not scale with live tracker noise -- while the live
#: whitener sigma (median tracker residual, floored here) stays
#: adaptive.  [Z9.5 CP4] recalibrated 2.0 -> 1.0.
SIGMA_FLOOR_PX = 1.0


def _corr_arrays(cloud, corr, kw):
    """(by_id, X, x) aligned cloud/correspondence arrays, or None.

    Mirrors verify_cloud's resolution: correspondences map pin_id ->
    query anchor, or pin_id -> place_id when kw carries query_pm."""
    try:
        if hasattr(cloud, "items"):
            by = {k: tuple(map(float, v)) for k, v in cloud.items()}
        else:
            by = {pid: tuple(map(float, xyz)) for pid, xyz in cloud}
        qpm = kw.get("query_pm") if kw else None
        pairs = []
        if qpm is not None:
            anchors = {pl.place_id: pl.anchor for pl in qpm.places}
            pairs = [(by[k], anchors[v]) for k, v in corr.items()
                     if k in by and v in anchors]
        else:
            pairs = [(by[k], tuple(map(float, v)))
```

### caller `mechanisms/orchestrator/runner.py:497-525` (references `VerificationResult`)

```python
        self._persist2d = {}
        self._ref2d = {}
        self._ordinal_pairs = ()
        self.last_rigidity_2d = None
        self.last_graph_2d = None
        #: [Build Z2] cue diagnostics (read-only; never written into
        #: L5 Evidence totals).  ``ablate_cues`` names cues excluded
        #: from ordinal fusion (still computed/logged for audit).
        self.ablate_cues = frozenset(str(c) for c in ablate_cues)
        self.last_ego_obs = None
        #: [Build Z8a L1] row-aligned (prev_xy, cur_xy, bg_eff) of
        #: the latest frame -- the static-track witness handed to
        #: _update_ordinal_cues (bg rows carry no tracked_ids).
        self._last_bg_tracks = None
        #: [Build Z8a L12] (verified_object_id, VerificationResult)
        #: witness from the latest _verify_staged, consumed by
        #: _score as condition_confidence visibility_fraction for
        #: THAT object only.  Cleared before every verify, on
        #: _reinit and on _pm change -- never stale across frames.
        self._last_verify_result = None
        self._staged_object_id = None
        #: [Build Z8a L14] t-1 looming witness + the extent it was
        #: measured against (identical definition both frames:
        #: pm.extent).  Read by _z4_motion_gate on the NEXT frame.
        self._prev_looming_extent = None
        self._last_looming = None
        #: [Build Z8a L2a] per-cue ordinal edge counts (provenance
        #: for stats.json / seed_info; 0 = cue abstained).
        self.last_cue_edge_counts: Dict[str, int] = {}
```

### caller `scripts/co3d_eval_adapter.py:5-33` (references `CameraTable`)

```python

  CO3D:
    .venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
        --annotations /path/to/<category>.json[.gz/.jgz] \
        --image-root /path/to/co3d_images \
        --out /tmp/co3d_out.json

  COLMAP:
    .venv/bin/python scripts/co3d_eval_adapter.py --source colmap \
        --annotations /path/to/sparse/0/images.txt \
        --cameras /path/to/sparse/0/cameras.txt \
        --image-root /path/to/images \
        --out /tmp/colmap_out.json

Pipeline: CameraTable -> per-sequence scale normalization ->
parallax-band frame graph -> place extraction per view (shared
frontend cache) -> pose-known matching along graph edges ->
orbit_depth + bundle3d reframing/chaining into the root frame ->
verify3d per non-root view.  View IDs are opaque strings throughout;
no "elev-azim" parsing happens on this path.

Smoke checks without a dataset:
  .venv/bin/python scripts/co3d_eval_adapter.py --help
  .venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
      --annotations <file> --out /tmp/out.json --no-chain
(the latter writes table/graph/scale metadata only).
"""
from __future__ import annotations

```

### caller `scripts/co3d_eval_adapter.py:47-75` (references `CameraTable`)

```python
spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", str(ROOT / "scripts" / "pc_eval_build_h.py"))
H = importlib.util.module_from_spec(spec)
sys.modules["pc_eval_build_h"] = H
spec.loader.exec_module(H)

import numpy as np  # noqa: E402

import mechanisms.geometry_3d.bundle3d as B3D
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.motion_ego_rigidity.dorsal as DOR
import mechanisms.geometry_3d.verify3d as V3
import mechanisms.similarity_scoring.calibration as CAL
import mechanisms.similarity_scoring.variable_similarity as VS
from mechanisms.geometry_3d.camera_adapter import CameraTable, build_frame_graph, normalize_scale
from mechanisms.similarity_scoring.recognition import ViewGraph


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _sanitize(view_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(view_id))
    return s[:100] or "view"


def _resolve_image(image_root: Path, view_id: str):
    cand = image_root / str(view_id)
```

### caller `scripts/co3d_eval_adapter.py:129-157` (references `reframe_depth`)

```python
        for a, b in pairs.items():
            member_anchor.setdefault(uf.find((p, a)), {})[(p, a)] = (p, a)
            member_anchor.setdefault(uf.find((v, b)), {})[(v, b)] = (v, b)
    return member_anchor

def _lift_edge_obs(ga, p, depths, pose_p, root_pose, root_centroid, find,
                 *, sigma_px=0.5):
    """Reframe one BFS edge's ``orbit_depth`` output into root-frame obs.

    [Build N-fix] ``dorsal.orbit_depth(map_a=ga, ...)`` measures depth
    in the PARENT frame (map_a == ga, pose table[p]): each
    ``d.place_id`` is a ga place, ``d.frame_view_id`` equals
    ``ga.places.view_id`` and ``d.z`` is relative to ga's centroid
    plane.  The anchor, centroid and source pose fed to
    ``reframe_depth`` must therefore come from ga/table[p] -- never
    from the child view (gb/table[v] pixels turn parent depth into a
    pin twisted by the full inter-view rotation).  The frame assert
    pins this contract; pin identity is ``find((p, d.place_id))``.
    """
    anchor_of = {pl.place_id: pl.anchor for pl in ga.places.places}
    out = {}
    for d in depths:
        if not getattr(d, "observable", False):
            continue
        assert getattr(d, "frame_view_id", None) == ga.places.view_id, (
            "depth for place %r measured in frame %r; expected parent "
            "frame %r" % (d.place_id,
                          getattr(d, "frame_view_id", None),
                          ga.places.view_id))
```

### caller `scripts/pc_eval_build_i.py:53-81` (references `_camera`)

```python
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.motion_ego_rigidity.dorsal as D
import mechanisms.diagnostics_eval.evaluation as EV
import mechanisms.channels_placemap.placemap as PM
import mechanisms.geometry_3d.verify3d as V
from mechanisms.similarity_scoring.query_weighting import query_weights
from mechanisms.channels_placemap.placemap_v2_precompute import PLACE_MIN

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
RING_VIEWS = ["090-%03d" % a for a in
              (0, 22, 45, 68, 90, 112, 135, 158, 180, 202, 225, 248, 270,
               292, 315, 338)]
CHAIN_SEGMENT = ["000-000", "022-000", "045-000", "068-000", "090-000"]
# ^ azimuth-0 meridian, adjacent ~22deg elevation steps (parallax sin~0.37).
# Elevation-90 azimuth steps are roll-only under bundle3d._camera
# (sin_angle ~ 0, orbit_depth can never observe) -- not a usable orbit.
REF_TAG = CHAIN_SEGMENT[0]
HELD_OUT_TAG = "045-000"
WIDE_QUERY_TAG = "090-000"
GALLERY_TAGS = ["000-000", "022-000", "045-000", "068-000", "090-000",
                "022-090", "045-090", "068-090",
                "022-180", "045-180", "068-180",
                "035-045", "035-135"]
# ^ 13 hemisphere-spanning views/object (meridian + azimuth-90/180 columns
# + elevation-35 pair).  Trimmed from 24 for cold-build cost; documented.
PHASE_OOP = ("000-000", "090-022")       # Build H Arm D pose-known oracle pair


def _log(msg):
```

### caller `scripts/pc_eval_build_i.py:162-190` (references `filter_candidates`)

```python
           and r.get("ok")]
    orbit_fracs = [r["orbit"]["observable_frac"] for r in pos
                   if r.get("orbit") is not None]
    vote_conf = [r["vote_conflict"] for r in pos
                 if r.get("vote_conflict") is not None]
    violations, checked = 0, 0
    for r in pos:
        lab = r["q"]
        ga, gb = views[(lab, "base")], views[(lab, "oop")]
        res = H._match_pair(ga, gb, llr_profile=profile, local_warp=True,
                               query_weighting=True,
                               pose_known_views=PHASE_OOP)
        if res is None:
            continue
        allowed = B3D.filter_candidates(_pm(ga), _pm(gb), *PHASE_OOP,
                                        width_extent_frac=0.2)
        checked += 1
        for qa, qb in dict(res["alignment"].pairs).items():
            if qb not in allowed.get(qa, ()):
                violations += 1
    _log("Step 0: Arm D COMBINED top1=%.3f orbit=%.3f subset violations=%d/%d"
         % (cond["COMBINED"]["top1_accuracy"],
            float(np.mean(orbit_fracs)) if orbit_fracs else -1, violations,
            checked))
    return dict(
        arm_d_post_fix={m: cond[m] for m in ("COMBINED", "BAG")},
        orbit_depth_observable_frac_mean=(
            cond["_pairs"]["orbit_observable_frac_pos_mean"]),
        orbit_depth_observable_frac_per_query=orbit_fracs,
```

### caller `scripts/pc_eval_build_i.py:281-309` (references `reframe_depth`)

```python
        for a, b in dict(align.pairs).items():
            uf.union(a, b)
        rev = SimpleNamespace(
            pairs={b: a for a, b in dict(align.pairs).items()})
        for mx, my, al, vx, vy in ((ma, mb, align, va, vb),
                                   (mb, ma, rev, vb, va)):
            _lifted, depths, _meta = D.orbit_depth(mx, my, al, vx, vy)
            pmap = {p.place_id: p for p in mx.places}
            for dep in depths:
                if dep.reason in ("ok", "high_rigidity_residual"):
                    residuals.append(float(dep.rigidity_err))
                if not dep.observable:
                    continue
                place = pmap[dep.place_id]
                obs = B3D.reframe_depth(dep, place.anchor, mx.centroid,
                                        vx, ref)
                raw_obs.append((dep.place_id, "aux:%s/%s" % (va, vb), obs))
    for va, vb in pairs:
        if va in exclude_tags or vb in exclude_tags:
            continue
        ga, gb = views[va], views[vb]
        res_cf = H._match_pair(ga, gb, llr_profile=profile,
                                  orbit_views=(va, vb))
        if res_cf is not None and res_cf.get("orbit_depth") is not None:
            orbit_fracs_cf.append(
                float(res_cf["orbit_depth"]["observable_frac"]))
    obs_by_pin: Dict[str, List[Tuple[str, Any]]] = {}
    for pid, tag, obs in raw_obs:
        root = uf.find(pid)
```

### caller `scripts/pc_eval_build_k.py:417-445` (references `estimate_orthographic_pose`)

```python
                and root in chain["cloud"] and qpid in amap:
            corr[root] = amap[qpid]
    assert all(k in chain["cloud"] for k in corr)   # pairs subset of cloud
    ref_pm = I._pm(chain["views"][I.REF_TAG])
    pose_v = None
    try:
        sel_pm = I._pm(vg)
        xs, ys = [], []
        for p in sel_pm.places:
            pin = chain["membership"].get(p.place_id)
            if pin is not None and pin in chain["cloud"]:
                xs.append(chain["cloud"][pin])
                ys.append(p.anchor)
        if len(xs) >= 4:
            pose_v = V3.estimate_orthographic_pose(
                xs, ys, scale=float(sel_pm.extent) / float(ref_pm.extent))
    except Exception:
        pose_v = None
    edges = V3.cloud_depth_order_edges(
        chain["cloud"], _knn_pin_pairs(chain, chosen), pose=pose_v,
        min_dz=1.0)
    scale = float(q_pm.extent) / float(ref_pm.extent)
    vr = V3.verify_cloud(
        chain["cloud"], corr, scale=scale,
        visibility_radius_px=float(q_pm.extent) / 32.0,
        dustbin_llr=_WP.dustbin,
        depth_order_edges=edges, accept_median_px=3.0)
    return dict(
        accepted=bool(vr.accepted), score=float(vr.score),
```

### caller `scripts/pc_eval_build_m.py:385-413` (references `verify_cloud`)

```python
    """Multi-view BAG: max bag_score over the enrolled pool."""
    q_pm = I._pm(query_vg)
    vals = [EV.bag_score(I._pm(chain["views"][t]), q_pm)
            for t in pool_tags if t in chain["views"]]
    return float(max(vals)) if vals else None


def _verify_mv_k(chain, query_vg, pool_tags):
    """verify3d over the enrolled pool with the clean L1 v2 vsim.

    Pool parity is asserted: the candidate view set used here is
    EXACTLY ``pool_tags`` (the same set _bag_pool_score enumerates).
    [Build L / #1] the enrolled-view pose fit receives canonical-z
    depth edges + points_by_id so near-planar clouds resolve their
    +-tilt twin by depth order instead of cost alone; verify_cloud
    likewise receives the pose-transported edges for the query pose.
    Pure verify3d is scored at the extent-ratio scale (primary) and
    at the ablation scale=1.0; the free-scale pose fit on the
    correspondences reports the data-driven scale for comparison.
    """
    assert set(pool_tags) <= set(chain["views"]), "pool/view mismatch"
    if not chain.get("cloud"):
        return None
    q_pm = I._pm(query_vg)
    tags = [t for t in pool_tags if t in chain["views"]]
    if not tags:
        return None
    chosen = max(tags, key=lambda t: EV.bag_score(
        I._pm(chain["views"][t]), q_pm))
```

### caller `scripts/pc_eval_build_m.py:418-446` (references `cloud_depth_order_edges`)

```python
    align = res["alignment"]
    amap = {p.place_id: p.anchor for p in q_pm.places}
    corr = {}
    for pid, qpid in dict(align.pairs).items():
        root = chain["membership"].get(pid)
        if root is not None and root not in corr \
                and root in chain["cloud"] and qpid in amap:
            corr[root] = amap[qpid]
    assert all(k in chain["cloud"] for k in corr)   # pairs subset of cloud
    ref_pm = I._pm(chain["views"][I.REF_TAG])
    knn = _knn_pin_pairs(chain, chosen)
    # canonical-z depth edges first (pose=None): transport ordering
    # for the enrolled-view pose fit; multi-view clouds have real dz,
    # the wide flat cloud has none (edges == [] by construction).
    edges0 = V3.cloud_depth_order_edges(chain["cloud"], knn,
                                        pose=None, min_dz=1.0)
    pose_v = None
    try:
        sel_pm = I._pm(vg)
        xs, ys = [], []
        for p in sel_pm.places:
            pin = chain["membership"].get(p.place_id)
            if pin is not None and pin in chain["cloud"]:
                xs.append(chain["cloud"][pin])
                ys.append(p.anchor)
        if len(xs) >= 4:
            pose_v = V3.estimate_orthographic_pose(
                xs, ys, scale=float(sel_pm.extent) / float(ref_pm.extent),
                depth_order_edges=edges0 or None,
```

### caller `scripts/pc_eval_build_m.py:462-490` (references `verify_cloud`)

```python
                points_by_id=chain["cloud"]).scale)
        except Exception:
            est_scale = None
    extent_ratio = float(q_pm.extent) / float(ref_pm.extent)
    bag_pool = _bag_pool_score(chain, query_vg, pool_tags)
    _bag_logit = 0.0
    if bag_pool is not None:
        _b = min(max(float(bag_pool), 1e-6), 1.0 - 1e-6)
        _bag_logit = math.log(_b / (1.0 - _b))
    out = dict(chosen_tag=chosen, n_edges=int(len(edges)),
               n_corr=int(len(corr)), pose_from_enrolled=pose_v is not None,
               est_scale=est_scale, extent_ratio=extent_ratio,
               bag_pool=bag_pool)
    for label, scale in (("extent", extent_ratio), ("scale1", 1.0)):
        vr = V3.verify_cloud(
            chain["cloud"], corr, scale=scale,
            visibility_radius_px=float(q_pm.extent) / 32.0,
            dustbin_llr=_WP.dustbin,
            depth_order_edges=edges, accept_median_px=3.0)
        _nt = int(vr.n_correspondences + vr.n_visible_unmatched)
        out[label] = dict(
            accepted=bool(vr.accepted), score=float(vr.score),
            n_terms=_nt,
            mean_score=float(vr.score) / max(_nt, 1),
            median_residual_px=(float(vr.median_residual_px)
                                if vr.median_residual_px is not None
                                else None),
            depth_order=[int(x) for x in vr.depth_order],
            flipped_depth_order=[int(x) for x in vr.flipped_depth_order])
```

### caller `scripts/pc_eval_video.py:250-278` (references `CameraTable`)

```python
    mag = np.hypot(gx, gy)
    m = np.zeros((h, w), bool)
    m[:b] = m[-b:] = True
    m[:, :b] = m[:, -b:] = True
    frac = float((mag[m] > grad_thresh).mean())
    return frac >= min_frac, frac


# ---------------------------------------------------------- [Build U]
# Real triangulated geometry modes.  Depths fed to the runner come
# ONLY from dorsal.orbit_depth triangulations of real correspondences
# (match_pair at enrollment; LK two-step tracks per step) under
# explicitly-labelled camera models:
#   mode "herz": real calibrated EPFL poses (.png.P), loaded through
#                camera_adapter.CameraTable.from_colmap_txt.
#   mode "ring": COIL-20 turntable ring assumption (5deg steps,
#                stated radius/focal; sign probed, see t-results).
# orbit_depth returns ORTHOGRAPHIC signed depths (px rel. centroid);
# conversion to the runner's metric camera depth uses a scale/shift
# fit: Herz via DLT triangulation under the real P matrices on the
# enrollment pairs; ring via the stated model (a=D, b=+-D/f).


def _rq_from_P(P):
    """P (3x4) -> (K, R_wc, C) with K upper-triangular, det(R)=+1."""
    M = np.asarray(P, float)[:, :3]
    r3 = M[2] / np.linalg.norm(M[2])
    r2 = M[1] - (M[1] @ r3) * r3
    r2 = r2 / np.linalg.norm(r2)
```

### caller `scripts/pc_eval_video.py:298-326` (references `CameraTable`)

```python
             (R[0, 1] + R[1, 0]) / s_, (R[0, 2] + R[2, 0]) / s_)
    elif R[1, 1] > R[2, 2]:
        s_ = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 2] - R[2, 0]) / s_, (R[0, 1] + R[1, 0]) / s_,
             0.25 * s_, (R[1, 2] + R[2, 1]) / s_)
    else:
        s_ = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[1, 0] - R[0, 1]) / s_, (R[0, 2] + R[2, 0]) / s_,
             (R[1, 2] + R[2, 1]) / s_, 0.25 * s_)
    q = np.asarray(q, float)
    return tuple(float(v) for v in q / np.linalg.norm(q))


def herz_cameras(p_dir, stems, orig_wh, width=128):
    """Real EPFL Herz-Jesu poses (.png.P) via COLMAP txt + CameraTable.

    Returns dict(R=[R_wc...], C=[...], f=focal@width, P=[P@width...]).
    The COLMAP files are written to a temp dir; poses are then loaded
    back through camera_adapter.from_colmap_txt (Build U spec)."""
    W0, H0 = orig_wh
    sx = width / float(W0)
    h128 = max(1, round(H0 * sx))
    S = np.diag([sx, sx, 1.0])
    Rs, Cs, Ps = [], [], []
    K0 = None
    for stem in stems:
        P = np.loadtxt(Path(p_dir) / f"{stem}.png.P")
        K, R, C = _rq_from_P(P)
        K0 = K if K0 is None else K0
```

### caller `scripts/pc_eval_video.py:327-355` (references `CameraTable`)

```python
        Rs.append(R); Cs.append(C); Ps.append(S @ P)
    f128 = float(0.5 * (K0[0, 0] + K0[1, 1]) * sx)
    tmp = Path(tempfile.mkdtemp(prefix="herz_colmap_"))
    cam_lines = [f"1 PINHOLE {width} {h128} {K0[0,0]*sx:.6f} {K0[1,1]*sx:.6f} "
                 f"{K0[0,2]*sx:.6f} {K0[1,2]*sx:.6f}"]
    img_lines = []
    for i, stem in enumerate(stems):
        q = _R_to_quat(Rs[i])
        t = -(Rs[i] @ Cs[i])
        img_lines.append(f"{i+1} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} "
                         f"{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} 1 {stem}.png")
        img_lines.append("")
    (tmp / "cameras.txt").write_text("\n".join(cam_lines) + "\n")
    (tmp / "images.txt").write_text("\n".join(img_lines) + "\n")
    table = _CA.CameraTable.from_colmap_txt(str(tmp / "images.txt"),
                                            str(tmp / "cameras.txt"))
    R_out, C_out = [], []
    for stem in stems:
        pose = table[f"{stem}.png"]
        R_out.append(np.asarray(pose.R, float))
        C_out.append(np.asarray(pose.centre, float))
    return {"R": R_out, "C": C_out, "f": f128, "P": Ps, "table_n": len(table)}


def ring_cameras(n, step_deg=5.0, dist=10.0, focal=110.0, sign=1):
    """COIL-20 turntable ring model (stated assumptions, Build U).

    World: origin at object centre, y down, frame0 camera at
    (0,0,-dist) looking +z (R_wc=I, depth=dist to centre).  Camera t
```

### caller `mechanisms/attention_memory/attention_wiring.py:107-135` (references `PlaceBundle3D`)

```python
    return query_weighting.query_weights(llrs, reliabilities, **kwargs)


def _channel_mask(value):
    if isinstance(value, Mapping):
        return tuple(bool(value.get(ch, False)) for ch in CHANNELS)
    flags = tuple(bool(v) for v in value)
    if len(flags) != len(CHANNELS):
        raise ValueError('channel mask must follow CHANNELS')
    return flags


def place_bundles(pm, depths=None, *, provenance=(), source_views=None,
                  channel_valid=None):
    """PlaceMap + readouts (+ optional dorsal/orbit depths) -> PlaceBundle3D tuple.

    ``channel_valid`` supplies per-place channel validity: a mapping keyed by
    place_id, or a callable(place) -> bool sequence / channel mapping.  Only
    when channel_valid is None (no validity info supplied) does this default
    to ``(True,) * len(CHANNELS)`` for every Place.
    """
    by_depth = {d.place_id: d for d in (depths or ())}
    readouts = pm.readout_by_id()
    views = tuple(source_views or (pm.view_id,))
    if not views:
        views = (pm.view_id,)
    rows = []
    for p in pm.places:
        r = readouts[p.place_id]
```

### caller `mechanisms/attention_memory/attention_wiring.py:164-192` (references `PlaceBundle3D`)

```python
        else:
            oz = False
            z = sigma = None
        if channel_valid is None:
            mask = (True,) * len(CHANNELS)
        else:
            if callable(channel_valid):
                mask = _channel_mask(channel_valid(p))
            elif isinstance(channel_valid, Mapping):
                if p.place_id not in channel_valid:
                    raise ValueError('missing channel_valid for ' + p.place_id)
                mask = _channel_mask(channel_valid[p.place_id])
            else:
                raise TypeError('channel_valid must be a mapping or callable')
        rows.append(bundle3d.PlaceBundle3D.from_readouts(
            r, pin_id=p.place_id, object_id=pm.object_id,
            x=float(p.anchor[0]), y=float(p.anchor[1]),
            z=z, sigma_z=sigma, observable_z=oz,
            observable_mask=mask, provenance=tuple(provenance),
            rep_count=len(views), distinct_view_ids=views))
    return tuple(rows)


def epipolar_band(anchor_a, pm_a, pm_b, view_a, view_b, **kwargs):
    """Wrap bundle3d.epipolar_search_band with map centroids/extent."""
    _ea, _eb = float(pm_a.extent), float(pm_b.extent)
    _scale = (_eb / _ea) if (_ea > 0 and _eb > 0) else 1.0
    return bundle3d.epipolar_search_band(
        anchor_a, pm_a.centroid, pm_b.centroid, view_a, view_b,
```

### caller `mechanisms/motion_ego_rigidity/dorsal.py:562-590` (references `CameraPose`)

```python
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
            from mechanisms.geometry_3d.camera_adapter import CameraPose as _CP
            from mechanisms.geometry_3d.camera_adapter import validate_rotation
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
```
