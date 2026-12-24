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
