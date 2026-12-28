"""Percept6 Learned Atoms - track schema + positive-pair rules (Part 2).

A *session* is one video sequence (all frames, one ``instance_group``
or ``None`` when unlabelled).  Detections are anchored at keyframes;
LK chains propagate them frame-to-frame (the PyrLK stepping itself
lives only in ``scripts/mine_atom_tracks.py``).  This module owns
everything downstream of the raw LK endpoints:

* ``TrackRow`` - the row schema (one observation at one frame).
* ``independent_affine`` - per point, the keyframe->frame affine from
  NEIGHBOUR CONSENSUS (leave-one-out: neighbours within 2r fitted
  robustly, the point's own track never used) or, when no local
  consensus exists, an independent global keyframe alignment
  (leave-one-out).  It NEVER comes from the validated LK track.
* ``affine_keyframe_fb_err`` = ||A^{-1}(p_frame) - p_anchor|| under
  that independent affine (motion-compensated consistency).
* Positives: ``step_fb_err <= 1.0`` AND ``affine_keyframe_fb_err
  <= 1.5`` AND local consensus within 2r (>=3 neighbours, majority
  inliers); both endpoints non-carried.  BOUNDARY/LAYOUT require
  geometric change (rotation / scale / non-rigid deformation of the
  consensus affine); photometric-only change (exposure/blur) is a
  COLOUR/SURFACE view_spread positive.  Identical frames and pure
  pans therefore emit zero pairs.
* Carried rows (LK-propagated, not re-detected at that keyframe)
  never appear in pairs and never increment support.
* Unlabelled sessions (``instance_group is None``) are fit-only:
  their pairs carry ``use_for_identity=False`` (view_spread/globals
  only) and ``assert_split_hygiene`` rejects them in dev/test.
* Zero masks: any ``*mask*`` keyword raises (fail-closed).

All pure NumPy/SciPy (cKDTree); OpenCV-free by construction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

CHANNELS: Tuple[str, ...] = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
GEOM_CHANNELS = frozenset(("BOUNDARY", "LAYOUT"))
PHOTO_CHANNELS = frozenset(("COLOUR", "SURFACE"))

STEP_FB_MAX = 1.0            # px, LK forward-backward (chain max)
AFFINE_KF_FB_MAX = 1.5       # px, independent-affine FB error
CONSENSUS_MIN_NEIGHBORS = 3  # tracked neighbours within 2r
CONSENSUS_MIN_INLIER_FRAC = 0.5
CONSENSUS_NEIGHBOR_MULT = 2.0
ROT_MIN_RAD = 0.05           # ~2.9 deg of consensus rotation
SCALE_LOG_MIN = 0.05         # ~5% consensus scale change
DEFORM_MIN_PX = 0.75         # median neighbour residual (non-rigid)
PHOTO_DELTA_MIN = 0.04       # mean |d log-lum| over the disk

IDENTITY_AFFINE: Tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


# ---------------------------------------------------------------- schema
@dataclass(frozen=True)
class TrackRow:
    session_id: str
    instance_group: Optional[str]
    frame: int
    point_id: int
    x: float
    y: float
    radius: float
    independent_affine: Tuple[float, ...]   # 2x3 row-major, anchor->frame
    step_fb_err: float
    affine_keyframe_fb_err: float
    carried: bool
    is_grid: bool
    kind: str                                # "harris" | "grid"


@dataclass(frozen=True)
class PairRecord:
    session_id: str
    instance_group: Optional[str]
    point_id: int
    frame_a: int
    frame_b: int
    x_a: float
    y_a: float
    x_b: float
    y_b: float
    radius: float
    is_grid: bool
    kind: str
    channels: Tuple[str, ...]                # subset of CHANNELS
    step_fb_err: float
    affine_keyframe_fb_err: float
    geometric_change: bool
    photometric_change: bool
    photo_delta: float
    use_for_identity: bool                   # False for unlabelled
    use_for_view_spread: bool


# ------------------------------------------------------------------ affine
def _as_pts(pts, name: str) -> np.ndarray:
    a = np.asarray(pts, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("%s must be Nx2, got shape %r" % (name, a.shape))
    if not np.all(np.isfinite(a)):
        raise ValueError("%s contains non-finite values" % name)
    return a


def fit_affine_ls(src, dst) -> np.ndarray:
    """Least-squares 2x3 affine src->dst (n=0: identity, n<3: shift/lstsq).

    n>=3 uses centred normal equations (2x2 solve - far cheaper than
    SVD lstsq on the thousands of tiny neighbour fits mining needs),
    falling back to lstsq when the centred scatter is singular."""
    s, d = _as_pts(src, "src"), _as_pts(dst, "dst")
    if s.shape != d.shape:
        raise ValueError("src/dst shape mismatch %r vs %r"
                         % (s.shape, d.shape))
    n = s.shape[0]
    if n == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    if n < 3:
        design = np.column_stack([s, np.ones(n)])
        sol, *_ = np.linalg.lstsq(design, d, rcond=None)
        return sol.T.copy()
    cs, cd = s.mean(axis=0), d.mean(axis=0)
    S, D = s - cs, d - cd
    try:
        Lt = np.linalg.solve(S.T @ S, S.T @ D)   # D ~= S @ Lt
    except np.linalg.LinAlgError:
        design = np.column_stack([s, np.ones(n)])
        sol, *_ = np.linalg.lstsq(design, d, rcond=None)
        return sol.T.copy()
    A = np.zeros((2, 3))
    A[:, :2] = Lt.T
    A[:, 2] = cd - Lt.T @ cs
    return A


def apply_affine(A, pts) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    p = _as_pts(pts, "pts")
    return p @ A[:, :2].T + A[:, 2]


def affine_residuals(A, src, dst) -> np.ndarray:
    return np.linalg.norm(apply_affine(A, src) - _as_pts(dst, "dst"),
                          axis=1)


def fit_affine_robust(src, dst, *, iters: int = 3,
                      resid_px: float = 3.0):
    """LS affine with inlier refits.  Returns (A, inlier_mask, resid)."""
    s, d = _as_pts(src, "src"), _as_pts(dst, "dst")
    if s.shape[0] == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), \
            np.zeros(0, dtype=bool), np.zeros(0)
    A = fit_affine_ls(s, d)
    for _ in range(int(iters)):
        resid = affine_residuals(A, s, d)
        inl = resid <= float(resid_px)
        if int(inl.sum()) < 3 or bool(inl.all()):
            break
        A = fit_affine_ls(s[inl], d[inl])
    resid = affine_residuals(A, s, d)
    return A, resid <= float(resid_px), resid


def invert_affine(A) -> Optional[np.ndarray]:
    A = np.asarray(A, dtype=np.float64)
    M = A[:, :2]
    det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
    scale = max(1e-12, float(np.max(np.abs(M))) ** 2)
    if not math.isfinite(det) or abs(det) <= 1e-12 * scale:
        return None
    Mi = np.linalg.inv(M)
    out = np.zeros((2, 3))
    out[:, :2] = Mi
    out[:, 2] = -(Mi @ A[:, 2])
    return out


def decompose_affine(A) -> Tuple[float, float, float]:
    """(rotation_rad, s1, s2) via polar decomposition; s1 >= s2 >= 0."""
    M = np.asarray(A, dtype=np.float64)[:, :2]
    U, S, Vt = np.linalg.svd(M)
    if S.size < 2:
        return 0.0, 0.0, 0.0
    R = U @ Vt
    rot = float(math.atan2(R[1, 0], R[0, 0]))
    return rot, float(S[0]), float(S[1])


@dataclass(frozen=True)
class GeomMetrics:
    rot_rad: float          # |rotation| of the consensus affine
    log_s1: float
    log_s2: float
    deform_px: float        # median neighbour residual (non-rigid)
    changed: bool


def geometric_change_metrics(A, deform_px: float, *,
                             rot_min: float = ROT_MIN_RAD,
                             scale_log_min: float = SCALE_LOG_MIN,
                             deform_min: float = DEFORM_MIN_PX
                             ) -> GeomMetrics:
    rot, s1, s2 = decompose_affine(A)
    eps = 1e-9
    ls1 = float(math.log(max(s1, eps)))
    ls2 = float(math.log(max(s2, eps)))
    deformed = float(deform_px) >= float(deform_min)
    changed = bool(abs(rot) >= rot_min or abs(ls1) >= scale_log_min
                   or abs(ls2) >= scale_log_min or deformed)
    return GeomMetrics(rot_rad=abs(rot), log_s1=ls1, log_s2=ls2,
                       deform_px=float(deform_px), changed=changed)


def positive_channels(geometric_change: bool,
                      photometric_change: bool) -> Tuple[str, ...]:
    if geometric_change:
        return CHANNELS
    if photometric_change:
        return tuple(c for c in CHANNELS if c in PHOTO_CHANNELS)
    return ()


# --------------------------------------------------------------- consensus
@dataclass(frozen=True)
class ConsensusResult:
    affine: np.ndarray                 # 2x3, anchor->frame
    n_neighbors: int                   # neighbours within 2r (excl. self)
    inlier_frac: float                 # over those neighbours
    deform_px: float                   # median inlier residual
    used_local: bool


def consensus_affine(src_all, dst_all, query_idx: int, radius: float, *,
                     neighbor_mult: float = CONSENSUS_NEIGHBOR_MULT,
                     resid_px: float = 2.5,
                     neighbor_idx: Optional[Sequence[int]] = None
                     ) -> Optional[ConsensusResult]:
    """Leave-one-out neighbour-consensus affine for one point.

    Neighbours are the other tracked points within
    ``neighbor_mult * radius`` of the query's anchor position,
    robustly fitted.  ``neighbor_idx`` may supply a precomputed
    neighbour set (e.g. from a KD-tree); it is still filtered to
    spec (excl. self, within 2r).  Returns None when fewer than
    ``CONSENSUS_MIN_NEIGHBORS`` neighbours exist (caller falls back
    to the independent global alignment)."""
    s, d = _as_pts(src_all, "src_all"), _as_pts(dst_all, "dst_all")
    q = s[int(query_idx)]
    if neighbor_idx is None:
        dist = np.linalg.norm(s - q, axis=1)
        nbr = np.nonzero((dist > 0.0)
                         & (dist <= float(neighbor_mult)
                            * float(radius)))[0]
    else:
        nbr = np.array(sorted({int(j) for j in neighbor_idx}), dtype=int)
        if nbr.size:
            dist = np.linalg.norm(s[nbr] - q, axis=1)
            nbr = nbr[(dist > 0.0)
                      & (dist <= float(neighbor_mult) * float(radius))]
    nbr = nbr[nbr != int(query_idx)] if nbr.size else nbr
    return _consensus_core(s, d, nbr, resid_px)


def _consensus_core(s: np.ndarray, d: np.ndarray, nbr: np.ndarray,
                    resid_px: float) -> Optional[ConsensusResult]:
    """Robust neighbour fit on pre-validated arrays (builder path)."""
    if nbr.size < CONSENSUS_MIN_NEIGHBORS:
        return None
    A, inl, resid = fit_affine_robust(s[nbr], d[nbr], resid_px=resid_px)
    frac = float(inl.mean()) if inl.size else 0.0
    deform = float(np.median(resid[inl])) if inl.any() else float("inf")
    return ConsensusResult(affine=A, n_neighbors=int(nbr.size),
                           inlier_frac=frac, deform_px=deform,
                           used_local=True)


def global_affine_loo(src_all, dst_all, exclude_idx: int, *,
                      resid_px: float = 3.0) -> ConsensusResult:
    """Independent global keyframe alignment excluding the query point."""
    s, d = _as_pts(src_all, "src_all"), _as_pts(dst_all, "dst_all")
    keep = np.ones(len(s), dtype=bool)
    keep[int(exclude_idx)] = False
    if int(keep.sum()) == 0:
        A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        return ConsensusResult(affine=A, n_neighbors=0, inlier_frac=0.0,
                               deform_px=float("inf"), used_local=False)
    A, inl, resid = fit_affine_robust(s[keep], d[keep], resid_px=resid_px)
    frac = float(inl.mean()) if inl.size else 0.0
    deform = float(np.median(resid[inl])) if inl.any() else float("inf")
    return ConsensusResult(affine=A, n_neighbors=int(keep.sum()),
                           inlier_frac=frac, deform_px=deform,
                           used_local=False)


# ----------------------------------------------------------------- builder
@dataclass
class _Chain:
    point_id: int
    radius: float
    is_grid: bool
    kind: str
    last_row: TrackRow


def _det_parts(det) -> Tuple[float, float, float, str]:
    if hasattr(det, "x"):
        x, y = float(det.x), float(det.y)
        r = float(det.radius)
        kind = str(getattr(det, "kind", "harris"))
    else:
        x, y, r, kind = det
        x, y, r, kind = float(x), float(y), float(r), str(kind)
    if not (math.isfinite(x) and math.isfinite(y)
            and math.isfinite(r) and r > 0.0):
        raise ValueError("bad detection %r" % (det,))
    return x, y, r, kind


class SessionBuilder:
    """Assembles TrackRows + positive pairs keyframe by keyframe.

    Feed detections anchored at each keyframe plus, for chains
    propagated by the script's LK, their endpoints
    ``incoming[point_id] = (x, y, step_fb_err)`` (chain-max FB since
    the previous keyframe) and optional per-point ``photo_deltas``
    (mean |d log-lum| over the disk, anchor vs current frame).
    Chains not fed are dropped (LK death).  Carried rows never pair.
    """

    def __init__(self, session_id: str,
                 instance_group: Optional[str] = None, *,
                 redetect_tol_frac: float = 0.35,
                 redetect_tol_min: float = 2.5,
                 photo_delta_min: float = PHOTO_DELTA_MIN,
                 **kw):
        _reject_mask_kwargs(kw)
        self.session_id = str(session_id)
        self.instance_group = instance_group
        self.redetect_tol_frac = float(redetect_tol_frac)
        self.redetect_tol_min = float(redetect_tol_min)
        self.photo_delta_min = float(photo_delta_min)
        self._chains: Dict[int, _Chain] = {}
        self._rows: List[TrackRow] = []
        self._pairs: List[PairRecord] = []
        self._next_pid = 0
        self._last_frame: Optional[int] = None

    # -- internals -----------------------------------------------------
    def _anchor_row(self, frame_idx: int, x: float, y: float,
                    radius: float, is_grid: bool, kind: str) -> TrackRow:
        return TrackRow(session_id=self.session_id,
                        instance_group=self.instance_group,
                        frame=int(frame_idx), point_id=self._next_pid,
                        x=float(x), y=float(y), radius=float(radius),
                        independent_affine=IDENTITY_AFFINE,
                        step_fb_err=0.0, affine_keyframe_fb_err=0.0,
                        carried=False, is_grid=bool(is_grid),
                        kind=str(kind))

    def _global_loo(self, src, dst, idx: int, cache: dict
                    ) -> ConsensusResult:
        """Global alignment excluding point ``idx`` (cached robust fit
        on all points, one LS refit on its inliers minus the point)."""
        if "inl" not in cache:
            _A, inl, _r = fit_affine_robust(src, dst, resid_px=3.0)
            cache["inl"] = inl
            cache["A"] = _A
        keep = cache["inl"].copy()
        keep[idx] = False
        if int(keep.sum()) >= 3:
            A = fit_affine_ls(src[keep], dst[keep])
        else:
            others = np.ones(len(src), dtype=bool)
            others[idx] = False
            A = fit_affine_ls(src[others], dst[others]) \
                if others.any() else cache["A"]
        resid = affine_residuals(A, src, dst)
        mask = np.ones(len(src), dtype=bool)
        mask[idx] = False
        inl = (resid <= 3.0) & mask
        frac = float(inl.sum()) / max(1, int(mask.sum()))
        deform = float(np.median(resid[inl])) if inl.any() \
            else float("inf")
        return ConsensusResult(affine=A, n_neighbors=int(mask.sum()),
                               inlier_frac=frac, deform_px=deform,
                               used_local=False)

    def _consensus_for_fed(self, fed_pids, src, dst):
        """Per-chain ConsensusResult (local LOO, else global LOO)."""
        out: Dict[int, ConsensusResult] = {}
        if not fed_pids:
            return out
        tree = cKDTree(src)
        glob_cache: dict = {}
        for i, pid in enumerate(fed_pids):
            r = float(self._chains[pid].radius)
            ball = tree.query_ball_point(
                src[i], CONSENSUS_NEIGHBOR_MULT * r)
            nbr = np.array([j for j in ball if j != i], dtype=int)
            if nbr.size:
                dd = np.linalg.norm(src[nbr] - src[i], axis=1)
                nbr = nbr[dd > 0.0]
            local = _consensus_core(src, dst, nbr, resid_px=2.5)
            out[pid] = local if local is not None else \
                self._global_loo(src, dst, i, glob_cache)
        return out

    # -- public --------------------------------------------------------
    def add_keyframe(self, frame_idx: int, detections,
                     incoming: Optional[Mapping[int, Tuple[float, float, float]]] = None,
                     photo_deltas: Optional[Mapping[int, float]] = None,
                     **kw) -> List[TrackRow]:
        _reject_mask_kwargs(kw)
        frame_idx = int(frame_idx)
        if self._last_frame is not None and frame_idx <= self._last_frame:
            raise ValueError("keyframe frames must strictly increase "
                             "(%r after %r)" % (frame_idx, self._last_frame))
        self._last_frame = frame_idx
        dets = [_det_parts(d) for d in detections]
        incoming = dict(incoming or {})
        photo_deltas = dict(photo_deltas or {})
        for pid, val in incoming.items():
            if int(pid) not in self._chains:
                raise ValueError("incoming point_id %r has no live chain"
                                 % (pid,))
            ex, ey, fb = (float(val[0]), float(val[1]), float(val[2]))
            if not (math.isfinite(ex) and math.isfinite(ey)
                    and math.isfinite(fb) and fb >= 0.0):
                raise ValueError("bad LK endpoint for point %r: %r"
                                 % (pid, val))
        fed_pids = sorted(int(p) for p in incoming)
        # chains the LK did not feed are dead
        for pid in [p for p in self._chains if p not in set(fed_pids)]:
            del self._chains[pid]

        # greedy re-detection matching (endpoint <-> detection);
        # KD-tree ball queries per radius tier give exactly the
        # in-tolerance candidate set without an O(P x D) scan.
        cands = []
        if dets and fed_pids:
            det_xy = np.array([(dx, dy) for (dx, dy, _r, _k) in dets],
                              dtype=np.float64)
            det_tree = cKDTree(det_xy)
            by_tol: Dict[float, List[Tuple[int, float, float]]] = {}
            for pid in fed_pids:
                tol = max(self.redetect_tol_min,
                          self.redetect_tol_frac
                          * self._chains[pid].radius)
                by_tol.setdefault(float(tol), []).append(
                    (pid, float(incoming[pid][0]),
                     float(incoming[pid][1])))
            for tol, group in by_tol.items():
                pts_q = np.array([(x, y) for (_p, x, y) in group])
                for gi, ball in enumerate(
                        det_tree.query_ball_point(pts_q, tol)):
                    pid, ex, ey = group[gi]
                    for j in ball:
                        dx, dy = det_xy[j]
                        cands.append((float(math.hypot(dx - ex, dy - ey)),
                                      pid, int(j)))
        cands.sort()
        claimed_det: Dict[int, int] = {}
        used_det = set()
        for _dist, pid, j in cands:
            if pid in claimed_det or j in used_det:
                continue
            claimed_det[pid] = j
            used_det.add(j)

        # consensus affines over fed chains (anchor row -> endpoint)
        src = np.array([(self._chains[p].last_row.x,
                         self._chains[p].last_row.y) for p in fed_pids],
                       dtype=np.float64).reshape(-1, 2)
        dst = np.array([(incoming[p][0], incoming[p][1])
                        for p in fed_pids],
                       dtype=np.float64).reshape(-1, 2)
        cons = self._consensus_for_fed(fed_pids, src, dst) \
            if fed_pids else {}

        new_rows: List[TrackRow] = []
        for i, pid in enumerate(fed_pids):
            chain = self._chains[pid]
            prev_row = chain.last_row
            ex, ey, fb = incoming[pid]
            cres = cons[pid]
            A = cres.affine
            Ainv = invert_affine(A)
            if Ainv is None:
                kf_err = float("inf")
            else:
                back = apply_affine(Ainv, np.array([[ex, ey]]))[0]
                kf_err = float(np.linalg.norm(
                    back - np.array([prev_row.x, prev_row.y])))
            if pid in claimed_det:
                dx, dy, _dr, _dk = dets[claimed_det[pid]]
                row = TrackRow(
                    session_id=self.session_id,
                    instance_group=self.instance_group,
                    frame=frame_idx, point_id=pid, x=float(dx),
                    y=float(dy), radius=chain.radius,
                    independent_affine=tuple(float(v) for v in A.ravel()),
                    step_fb_err=float(fb), affine_keyframe_fb_err=kf_err,
                    carried=False, is_grid=chain.is_grid, kind=chain.kind)
            else:
                row = TrackRow(
                    session_id=self.session_id,
                    instance_group=self.instance_group,
                    frame=frame_idx, point_id=pid, x=float(ex),
                    y=float(ey), radius=chain.radius,
                    independent_affine=tuple(float(v) for v in A.ravel()),
                    step_fb_err=float(fb), affine_keyframe_fb_err=kf_err,
                    carried=True, is_grid=chain.is_grid, kind=chain.kind)
            new_rows.append(row)
            self._maybe_pair(prev_row, row, cres,
                             float(photo_deltas.get(pid, 0.0)))
            chain.last_row = row

        for j, (dx, dy, dr, dk) in enumerate(dets):
            if j in used_det:
                continue
            row = self._anchor_row(frame_idx, dx, dy, dr,
                                   dk == "grid", dk)
            self._next_pid += 1
            self._chains[row.point_id] = _Chain(
                point_id=row.point_id, radius=dr,
                is_grid=(dk == "grid"), kind=dk, last_row=row)
            new_rows.append(row)

        self._rows.extend(new_rows)
        return new_rows

    def _maybe_pair(self, prev_row: TrackRow, row: TrackRow,
                    cres: ConsensusResult, photo_delta: float) -> None:
        if prev_row.carried or row.carried:
            return
        if row.step_fb_err > STEP_FB_MAX:
            return
        if row.affine_keyframe_fb_err > AFFINE_KF_FB_MAX:
            return
        if not (cres.used_local
                and cres.n_neighbors >= CONSENSUS_MIN_NEIGHBORS
                and cres.inlier_frac >= CONSENSUS_MIN_INLIER_FRAC):
            return
        A = np.array(row.independent_affine,
                     dtype=np.float64).reshape(2, 3)
        geom = geometric_change_metrics(A, cres.deform_px)
        photo_change = bool(photo_delta >= self.photo_delta_min)
        channels = positive_channels(geom.changed, photo_change)
        if not channels:
            return
        self._pairs.append(PairRecord(
            session_id=self.session_id,
            instance_group=self.instance_group,
            point_id=row.point_id,
            frame_a=prev_row.frame, frame_b=row.frame,
            x_a=prev_row.x, y_a=prev_row.y, x_b=row.x, y_b=row.y,
            radius=row.radius, is_grid=row.is_grid, kind=row.kind,
            channels=channels, step_fb_err=row.step_fb_err,
            affine_keyframe_fb_err=row.affine_keyframe_fb_err,
            geometric_change=bool(geom.changed),
            photometric_change=photo_change,
            photo_delta=float(photo_delta),
            use_for_identity=self.instance_group is not None,
            use_for_view_spread=True))

    def finalize(self) -> Tuple[List[TrackRow], List[PairRecord]]:
        return list(self._rows), list(self._pairs)

    @property
    def rows(self) -> List[TrackRow]:
        return list(self._rows)

    @property
    def pairs(self) -> List[PairRecord]:
        return list(self._pairs)


# ------------------------------------------------------------- diagnostics
def support_count(rows: Sequence[TrackRow],
                  session_id: Optional[str] = None) -> int:
    """Detected (non-carried) rows only: carried never counts."""
    return sum(1 for r in rows if not r.carried
               and (session_id is None or r.session_id == session_id))


def channel_yield(pairs: Sequence[PairRecord],
                  session_ids: Optional[Sequence[str]] = None
                  ) -> Dict[Tuple[str, str], int]:
    """Per (session, channel) positive counts, zeros included."""
    if session_ids is None:
        session_ids = sorted({p.session_id for p in pairs})
    counts = {(s, c): 0 for s in session_ids for c in CHANNELS}
    for p in pairs:
        for c in p.channels:
            counts[(p.session_id, c)] = \
                counts.get((p.session_id, c), 0) + 1
    return counts


def median_channel_yield(pairs: Sequence[PairRecord],
                         session_ids: Sequence[str]) -> Dict[str, float]:
    counts = channel_yield(pairs, session_ids)
    return {c: float(np.median([counts.get((s, c), 0)
                                 for s in session_ids]))
            for c in CHANNELS}


@dataclass(frozen=True)
class YieldReport:
    sessions: Tuple[str, ...]
    counts: Dict[Tuple[str, str], int]
    medians: Dict[str, float]


def yield_report(pairs: Sequence[PairRecord],
                 session_ids: Sequence[str]) -> YieldReport:
    sessions = tuple(session_ids)
    return YieldReport(sessions=sessions,
                       counts=channel_yield(pairs, sessions),
                       medians=median_channel_yield(pairs, sessions))


# ------------------------------------------------------------------- splits
def assign_splits(metas: Sequence[Tuple[str, Optional[str]]]
                  ) -> Dict[str, str]:
    """session_id -> "dev"|"test"|"fit".  Unlabelled sessions are
    fit-only (never dev/test); labelled sessions rotate
    deterministically (sorted order): test, dev, fit, test, ..."""
    out: Dict[str, str] = {}
    labelled = sorted(s for s, g in metas if g is not None)
    rot = ("test", "dev", "fit")
    for s, g in metas:
        if g is None:
            out[s] = "fit"
    for i, s in enumerate(labelled):
        out[s] = rot[i % 3]
    return out


def assert_split_hygiene(pairs: Sequence[PairRecord],
                         split_map: Mapping[str, str]) -> None:
    """Fail-closed: unlabelled pairs must be fit-only and must never
    carry identity weight."""
    for p in pairs:
        if p.instance_group is not None:
            continue
        split = split_map.get(p.session_id, "fit")
        if split != "fit":
            raise AssertionError(
                "unlabelled session %r assigned to %r (fit-only)"
                % (p.session_id, split))
        if p.use_for_identity:
            raise AssertionError(
                "unlabelled pair (session %r, point %r) claims "
                "identity weight" % (p.session_id, p.point_id))
