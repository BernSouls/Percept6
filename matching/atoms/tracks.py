"""Percept6 Learned Atoms - track schema + positive-pair rules (Part 2).

A *session* is one video sequence (all frames, one ``instance_group``
or ``None`` when unlabelled).  Detections are anchored at keyframes;
LK chains propagate them frame-to-frame (the PyrLK stepping itself
lives only in ``scripts/mine_atom_tracks.py``).  This module owns
everything downstream of the raw LK endpoints:

* ``TrackRow`` - the row schema (one observation at one frame).
* ``independent_affine`` - per point, the previous-keyframe->frame
  affine from
  NEIGHBOUR CONSENSUS (leave-one-out: neighbours within 2r fitted
  robustly, the point's own track never used) or, when no local
  consensus exists, an independent global keyframe alignment
  (leave-one-out).  It NEVER comes from the validated LK track.
* ``affine_keyframe_fb_err`` = ||A^{-1}(p_frame) - p_anchor|| under
  that independent affine (motion-compensated consistency).
* Positives: ``step_fb_err <= 1.0`` AND ``affine_keyframe_fb_err
  <= 1.5`` AND local consensus within 2r (>=5 neighbours, majority
  inliers; grid chains may instead validate via the global voter
  consensus - see ``_maybe_pair``); both endpoints non-carried.  BOUNDARY/LAYOUT require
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

import hashlib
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
CONSENSUS_MIN_NEIGHBORS = 5  # VOTER neighbours within 2r;
GRID_MAX_BAD_STREAK = 3      # consecutive inconsistent grid rows -> retire
                             # 3 points fit an affine exactly
                             # (resid 0, inlier_frac 1 vacuously)
CONSENSUS_MIN_INLIER_FRAC = 0.5
CONSENSUS_NEIGHBOR_MULT = 2.0
ROT_MIN_RAD = 0.05           # ~2.9 deg of consensus rotation
SCALE_LOG_MIN = 0.05         # ~5% consensus scale change
DEFORM_MIN_PX = 1.5          # median neighbour residual (non-rigid);
                             # 0.75 sat in normal tracker noise and
                             # labelled pure pans as geometric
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
    independent_affine: Tuple[float, ...]   # 2x3, prev-keyframe->frame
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


def _pooled_noise_sigma(results: Sequence[ConsensusResult]) -> float:
    """Pooled endpoint-noise sigma (px) for adaptive geom floors.

    Dof-corrected per-fit variance estimates (resid_ss / Wilson-
    Hilferty median chi2) from LOCAL fits with dof >= 1 (3-point
    fits interpolate and cannot estimate sigma - excluded), pooled
    by median over RIGID fits only (deform_px <= DEFORM_MIN_PX).
    [2.5a audit] pooling over ALL fits let widespread non-rigid
    motion (moving fur/limbs) inflate sigma_e and with it the
    rotation/scale floors, suppressing legitimate moderate
    rotations frame-wide.  Falls back to all dof>=1 fits when no
    rigid fit exists this keyframe."""
    rigid: List[float] = []
    allv: List[float] = []
    for c in results:
        if not (c.used_local and math.isfinite(c.resid_ss)):
            continue
        dof = 2 * int(c.n_inliers) - 6
        if dof < 1:
            continue
        med_chi2 = dof * (1.0 - 2.0 / (9.0 * dof)) ** 3
        var = float(c.resid_ss) / med_chi2
        allv.append(var)
        if float(c.deform_px) <= DEFORM_MIN_PX:
            rigid.append(var)
    pool = rigid if rigid else allv
    return float(np.sqrt(np.median(pool))) if pool else 0.0


def geometric_change_metrics(A, deform_px: float,
                             nbr_sigma_factor: float = 0.0, *,
                             rot_min: float = ROT_MIN_RAD,
                             scale_log_min: float = SCALE_LOG_MIN,
                             deform_min: float = DEFORM_MIN_PX,
                             noise_mult: float = 5.0,
                             noise_sigma_px: float = 0.0,
                             n_inliers: int = 0,
                             resid_ss: float = 0.0
                             ) -> GeomMetrics:
    """Geometric-change test with NOISE-ADAPTIVE rotation/scale floors.

    Endpoint noise sigma_e is estimated dof-corrected from fit
    residuals (per-point when dof >= 1, else the builder's pooled
    per-keyframe estimate ``noise_sigma_px`` - 3-neighbour fits
    interpolate noise exactly, so their own residuals read ~0 and
    cannot certify sigma).  Rotation/log-scale estimator sigma is
    ``sigma_e * nbr_sigma_factor`` with the factor from the actual
    neighbour scatter (anisotropic/thin sets inflate automatically);
    floors are ``max(absolute, noise_mult * that)`` - clean tracks
    keep the spec floors (2.9deg / 5%), noisy tracks must show
    proportionally more rotation/scale before BOUNDARY/LAYOUT
    positives fire.  (Fixed floors false-fired ~25% of points on
    0.8px pan jitter.)  Deformation itself is floored absolutely."""
    rot, s1, s2 = decompose_affine(A)
    eps = 1e-9
    ls1 = float(math.log(max(s1, eps)))
    ls2 = float(math.log(max(s2, eps)))
    sigma_e = float(noise_sigma_px or 0.0)
    dof = 2 * int(n_inliers) - 6
    if dof >= 1 and resid_ss and float(resid_ss) > 0.0:
        sigma_e = max(sigma_e,
                      math.sqrt(float(resid_ss) / float(dof)))
    if nbr_sigma_factor and float(nbr_sigma_factor) > 0.0:
        noise_floor = float(noise_mult) * sigma_e \
            * float(nbr_sigma_factor)
    else:
        noise_floor = 0.0
    # [Audit] inf sigma_factor (collinear neighbours) with sigma_e==0
    # multiplies to nan, and max(rot_min, nan) would silently fall
    # back to the absolute floor.  Fail closed instead: an
    # uncertifiable rotation/scale estimate never fires geometric
    # change (deformation below can still).
    if math.isfinite(noise_floor):
        rot_eff = max(float(rot_min), noise_floor)
        scale_eff = max(float(scale_log_min), noise_floor)
    else:
        rot_eff = scale_eff = float("inf")
    # [Audit C1] deform floor uses the POOLED rigid noise estimate
    # only (noise_sigma_px).  sigma_e here also folds in this
    # neighbourhood's own residuals, so a genuinely deforming
    # neighbourhood raises its own threshold past the clipped
    # median and the test can almost never fire.  (Jitter-only
    # neighbourhoods have resid ~ pooled noise, so the pooled
    # floor still suppresses pan-jitter false positives.)
    deform_floor = max(float(deform_min),
                       3.0 * float(noise_sigma_px or 0.0))
    deformed = float(deform_px) >= deform_floor
    changed = bool(abs(rot) >= rot_eff or abs(ls1) >= scale_eff
                   or abs(ls2) >= scale_eff or deformed)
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
    affine: np.ndarray                 # 2x3, prev-keyframe->frame
    n_neighbors: int                   # neighbours within 2r (excl. self)
    inlier_frac: float                 # over those neighbours
    deform_px: float                   # median inlier residual
    used_local: bool
    nbr_rms_px: float = 0.0            # RMS neighbour distance from query
    sigma_factor: float = 0.0          # sqrt(0.5*tr(Sxx^-1)) over inliers:
                                       # estimator sigma = sigma_e * factor
    n_inliers: int = 0                 # inlier count of the fit
    resid_ss: float = 0.0              # sum sq inlier residuals (dof noise)


def consensus_affine(src_all, dst_all, query_idx: int, radius: float, *,
                     neighbor_mult: float = CONSENSUS_NEIGHBOR_MULT,
                     resid_px: float = 2.5,
                     neighbor_idx: Optional[Sequence[int]] = None
                     ) -> Optional[ConsensusResult]:
    """Leave-one-out neighbour-consensus affine for one point.

    Neighbours are the other tracked points within
    ``neighbor_mult * radius`` of the query's previous-keyframe
    row position,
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
    return _consensus_core(s, d, nbr, resid_px, query_xy=q)


def _consensus_core(s: np.ndarray, d: np.ndarray, nbr: np.ndarray,
                    resid_px: float,
                    query_xy: Optional[np.ndarray] = None
                    ) -> Optional[ConsensusResult]:
    """Robust neighbour fit on pre-validated arrays (builder path)."""
    if nbr.size < CONSENSUS_MIN_NEIGHBORS:
        return None
    A, inl, resid = fit_affine_robust(s[nbr], d[nbr], resid_px=resid_px)
    frac = float(inl.mean()) if inl.size else 0.0
    # [Audit] deform over ALL neighbours (residuals clipped at
    # 2*resid_px), not inliers only: genuine non-rigid motion beyond
    # the inlier cap was discarded as outliers before the median, so
    # the deform test rarely fired.  The clip + majority-inlier_frac
    # gate (in _maybe_pair) keep foreground/background borders from
    # false-firing on rigid scenes.
    deform = float(np.median(np.minimum(resid, 2.0 * float(resid_px)))) \
        if resid.size else float("inf")
    if inl.any():
        ctr = s[nbr[inl]]
        q = ctr.mean(axis=0) if query_xy is None \
            else np.asarray(query_xy, dtype=np.float64)
        rms = float(np.sqrt(np.mean(
            np.linalg.norm(ctr - q, axis=1) ** 2)))
        # estimator-noise factor from the actual neighbour scatter:
        # Var(rotation) ~= Var(log-scale) ~= sigma_e^2 * 0.5*tr(Sxx^-1)
        # (Sxx = centred inlier scatter).  Near-collinear/thin
        # neighbour sets blow up automatically (fail-closed).
        cen = ctr - ctr.mean(axis=0)
        sxx = cen.T @ cen
        det = float(sxx[0, 0] * sxx[1, 1] - sxx[0, 1] * sxx[1, 0])
        tr_max = float(sxx[0, 0] + sxx[1, 1])
        if det > 1e-12 * max(tr_max, 1e-30) ** 2:
            sigma_factor = float(np.sqrt(
                0.5 * tr_max / det))
        else:
            sigma_factor = float("inf")
    else:
        rms = 0.0
        sigma_factor = 0.0
    return ConsensusResult(affine=A, n_neighbors=int(nbr.size),
                           inlier_frac=frac, deform_px=deform,
                           used_local=True, nbr_rms_px=rms,
                           sigma_factor=sigma_factor,
                           n_inliers=int(inl.sum()),
                           resid_ss=float(np.sum(resid[inl] ** 2))
                           if inl.any() else 0.0)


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
    deform = float(np.median(np.minimum(resid, 2.0 * float(resid_px)))) \
        if resid.size else float("inf")
    rms = 0.0
    if inl.any():
        kept_idx = np.nonzero(keep)[0]
        ctr = s[kept_idx[inl]]
        rms = float(np.sqrt(np.mean(
            np.linalg.norm(ctr - s[int(exclude_idx)], axis=1) ** 2)))
    return ConsensusResult(affine=A, n_neighbors=int(keep.sum()),
                           inlier_frac=frac, deform_px=deform,
                           used_local=False, nbr_rms_px=rms,
                           n_inliers=int(inl.sum()),
                           resid_ss=float(np.sum(resid[inl] ** 2))
                           if inl.any() else 0.0)


# ----------------------------------------------------------------- builder
@dataclass
class _Chain:
    point_id: int
    radius: float
    is_grid: bool
    kind: str
    last_row: TrackRow
    bad_streak: int = 0      # grid only: consecutive kf-inconsistent rows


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
    (mean |d log-lum| over the disk, PREVIOUS keyframe vs current
    frame — the pair being judged, not the chain anchor).
    Chains not fed are dropped (LK death).  Carried rows never pair.
    """

    def __init__(self, session_id: str,
                 instance_group: Optional[str] = None, *,
                 redetect_tol_frac: float = 0.35,
                 grid_redetect_tol_frac: float = 0.9,
                 redetect_tol_min: float = 2.5,
                 photo_delta_min: float = PHOTO_DELTA_MIN,
                 **kw):
        _reject_mask_kwargs(kw)
        self.session_id = str(session_id)
        self.instance_group = instance_group
        self.redetect_tol_frac = float(redetect_tol_frac)
        self.grid_redetect_tol_frac = float(grid_redetect_tol_frac)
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

    def _global_loo_voters(self, src, dst, qidx: int,
                           voters: List[int], cache: dict
                           ) -> ConsensusResult:
        """Global alignment over the VOTER pool excluding ``qidx``
        (cached robust fit on voters, one LS refit on inliers)."""
        if not voters:
            return ConsensusResult(
                affine=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                n_neighbors=0, inlier_frac=0.0,
                deform_px=float("inf"), used_local=False)
        vi = np.array(voters, dtype=int)
        if "inl" not in cache:
            _A, inl, _r = fit_affine_robust(src[vi], dst[vi],
                                            resid_px=3.0)
            cache["inl"] = set(vi[inl].tolist())
            cache["A"] = _A
        keep = [v for v in voters if v != qidx and v in cache["inl"]]
        if len(keep) >= 3:
            A = fit_affine_ls(src[keep], dst[keep])
        else:
            others = [v for v in voters if v != qidx]
            A = fit_affine_ls(src[others], dst[others]) \
                if others else cache["A"]
        others = [v for v in voters if v != qidx]
        rms = 0.0
        ss = 0.0
        nin = 0
        if others:
            resid = affine_residuals(A, src[others], dst[others])
            inl = resid <= 3.0
            frac = float(inl.mean())
            deform = float(np.median(np.minimum(resid, 6.0))) \
                if resid.size else float("inf")
            nin = int(inl.sum())
            ss = float(np.sum(resid[inl] ** 2)) if inl.any() else 0.0
            if inl.any():
                ctr = src[np.array(others, dtype=int)[inl]]
                rms = float(np.sqrt(np.mean(
                    np.linalg.norm(ctr - src[qidx], axis=1) ** 2)))
        else:
            frac, deform = 0.0, float("inf")
        return ConsensusResult(affine=A, n_neighbors=len(others),
                               inlier_frac=frac, deform_px=deform,
                               used_local=False, nbr_rms_px=rms,
                               n_inliers=nin, resid_ss=ss)

    def _consensus_for_fed(self, fed_pids, src, dst,
                           voter_ok: Sequence[bool]):
        """Per-chain ConsensusResult (local LOO, else global LOO).

        Only VOTER chains (re-detected this keyframe AND
        step_fb_err <= STEP_FB_MAX) may vote: carried or drifting
        endpoints must never corrupt a valid point's independent
        affine / deform / kf_err.  Every fed chain still RECEIVES a
        consensus (from the voter pool); the query point's own track
        is always excluded (leave-one-out)."""
        out: Dict[int, ConsensusResult] = {}
        if not fed_pids:
            return out
        voters = [i for i, ok in enumerate(voter_ok) if ok]
        tree = cKDTree(src[voters]) if voters else None
        glob_cache: dict = {}
        for i, pid in enumerate(fed_pids):
            local = None
            if tree is not None:
                r = float(self._chains[pid].radius)
                ball = tree.query_ball_point(
                    src[i], CONSENSUS_NEIGHBOR_MULT * r)
                nbr = np.array(sorted({voters[j] for j in ball
                                       if voters[j] != i}), dtype=int)
                if nbr.size:
                    dd = np.linalg.norm(src[nbr] - src[i], axis=1)
                    nbr = nbr[dd > 0.0]
                if nbr.size < CONSENSUS_MIN_NEIGHBORS and len(voters) > 1:
                    # [Audit] sparse voter fields (e.g. lattice
                    # spacing whose diagonals fall just outside 2r)
                    # must not silently demote every point to the
                    # global fallback, which _maybe_pair rejects:
                    # take the nearest voters instead - still local,
                    # still leave-one-out.
                    kk = min(len(voters),
                             CONSENSUS_MIN_NEIGHBORS + 3)
                    # [Audit C3] capped neighbourhood: an uncapped
                    # kNN let voters hundreds of px away masquerade
                    # as a LOCAL consensus (used_local=True).
                    _dd, idxs = tree.query(
                        src[i], k=kk, distance_upper_bound=4.0 * r)
                    nbr = np.array(sorted(
                        {voters[int(j)] for j in np.atleast_1d(idxs)
                         if int(j) < len(voters)
                         and voters[int(j)] != i}), dtype=int)
                local = _consensus_core(src, dst, nbr, resid_px=2.5,
                                        query_xy=src[i])
            out[pid] = local if local is not None else \
                self._global_loo_voters(src, dst, i, voters, glob_cache)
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
        # [Audit] _last_frame advances only AFTER all validation, so a
        # rejected call leaves the builder retryable at the same frame.
        self._last_frame = frame_idx
        fed_pids = sorted(int(p) for p in incoming)
        # chains the LK did not feed are dead
        for pid in [p for p in self._chains if p not in set(fed_pids)]:
            del self._chains[pid]

        # greedy re-detection matching (endpoint <-> detection),
        # SAME radius tier AND SAME kind only (a detection at one
        # tier/kind must never be stolen by a chain of another:
        # [Audit B5] a lost corner must not claim a grid lattice
        # node and thereby vote/count as re-detected).  KD-tree ball
        # queries per (tier, kind, tol) group give the in-tolerance
        # candidate set without an O(P x D) scan.
        cands = []
        if dets and fed_pids:
            det_xy = np.array([(dx, dy) for (dx, dy, _r, _k) in dets],
                              dtype=np.float64)
            by_tier: Dict[Tuple[float, str], List[int]] = {}
            for j, (_dx, _dy, dr, dk) in enumerate(dets):
                by_tier.setdefault((round(float(dr), 6), str(dk)),
                                   []).append(j)
            tier_trees = {rk: (cKDTree(det_xy[idxs]), idxs)
                          for rk, idxs in by_tier.items()}
            groups: Dict[Tuple[float, str, float],
                         List[Tuple[int, float, float]]] = {}
            for pid in fed_pids:
                ch = self._chains[pid]
                cr = float(ch.radius)
                _frac = self.grid_redetect_tol_frac if ch.is_grid \
                    else self.redetect_tol_frac
                tol = max(self.redetect_tol_min, _frac * cr)
                groups.setdefault((round(cr, 6), str(ch.kind), float(tol)),
                                  []).append(
                    (pid, float(incoming[pid][0]),
                     float(incoming[pid][1])))
            for (rk, ckind, tol), group in groups.items():
                tk = (rk, ckind)
                if tk not in tier_trees:
                    continue
                tree_r, idxs_r = tier_trees[tk]
                pts_q = np.array([(x, y) for (_p, x, y) in group])
                for gi, ball in enumerate(
                        tree_r.query_ball_point(pts_q, tol)):
                    pid, ex, ey = group[gi]
                    for jj in ball:
                        j = idxs_r[jj]
                        dx, dy = det_xy[j]
                        cands.append(
                            (float(math.hypot(dx - ex, dy - ey)),
                             pid, int(j)))
        cands.sort()
        claimed_det: Dict[int, int] = {}
        used_det = set()
        for _dist, pid, j in cands:
            if pid in claimed_det or j in used_det:
                continue
            claimed_det[pid] = j
            used_det.add(j)

        # consensus affines over fed chains (prev row -> endpoint)
        src = np.array([(self._chains[p].last_row.x,
                         self._chains[p].last_row.y) for p in fed_pids],
                       dtype=np.float64).reshape(-1, 2)
        dst = np.array([(incoming[p][0], incoming[p][1])
                        for p in fed_pids],
                       dtype=np.float64).reshape(-1, 2)
        # consensus voters: re-detected NON-GRID chains with clean
        # step-FB.  Carried / high-FB chains receive a consensus but
        # never vote, and GRID chains never vote at all [Audit C2]:
        # on flat interiors LK returns ~zero flow with ~zero FB
        # error, which would let meaningless endpoints validate
        # each other.  Grid points are judged by voter consensus.
        voter_ok = [(not self._chains[pid].is_grid
                     and pid in claimed_det
                     and float(incoming[pid][2]) <= STEP_FB_MAX)
                    for pid in fed_pids]
        cons = self._consensus_for_fed(fed_pids, src, dst, voter_ok) \
            if fed_pids else {}
        # pooled endpoint-noise estimate for adaptive geom floors
        # (rigid fits only - see _pooled_noise_sigma).
        noise_sigma = _pooled_noise_sigma(list(cons.values()))

        new_rows: List[TrackRow] = []
        for i, pid in enumerate(fed_pids):
            chain = self._chains[pid]
            prev_row = chain.last_row
            ex, ey, fb = incoming[pid]
            cres = cons[pid]
            A = cres.affine
            if chain.is_grid:
                # [Audit C2] grid chains emit the LK ENDPOINT and
                # are non-carried on clean step-FB alone - requiring
                # a fixed lattice node within tol dropped ~75% of
                # endpoints (hit area at r=8/16), so consecutive
                # non-carried grid rows were rare.  A nearby node is
                # still CONSUMED via the wider grid tol (claim) so
                # duplicate chains don't pile up; the position/
                # consistency of the row is judged at the endpoint
                # under NON-GRID voter consensus (grid never votes),
                # which is also the flat-area guard: zero-flow LK
                # on flat interiors fails kf_err under real motion.
                row_x, row_y = float(ex), float(ey)
                carried = bool(float(fb) > STEP_FB_MAX)
            elif pid in claimed_det:
                dx, dy, _dr, _dk = dets[claimed_det[pid]]
                row_x, row_y, carried = float(dx), float(dy), False
            else:
                row_x, row_y, carried = float(ex), float(ey), True
            # kf consistency is evaluated at the EMITTED point (the
            # position downstream actually uses), under the voter
            # consensus affine - never the point's own track.
            Ainv = invert_affine(A)
            if Ainv is None:
                kf_err = float("inf")
            else:
                back = apply_affine(Ainv, np.array([[row_x, row_y]]))[0]
                kf_err = float(np.linalg.norm(
                    back - np.array([prev_row.x, prev_row.y])))
            if chain.is_grid:
                # [Part 1.3a] a grid row is only as good as its
                # consensus consistency: zero-flow LK on flat
                # interiors has step_fb ~ 0 but fails kf_err under
                # real motion.  Such rows go carried, and
                # GRID_MAX_BAD_STREAK consecutive bad rows RETIRE
                # the chain (row suppressed, chain dropped) so
                # flat chains don't linger forever.  Valid interior
                # tracks keep kf_err small under voter consensus
                # (local or global - see _maybe_pair) and survive.
                bad = bool(float(fb) > STEP_FB_MAX
                           or kf_err > AFFINE_KF_FB_MAX)
                chain.bad_streak = chain.bad_streak + 1 if bad else 0
                carried = bool(carried or bad)
                if chain.bad_streak >= GRID_MAX_BAD_STREAK:
                    del self._chains[pid]
                    continue
            row = TrackRow(
                session_id=self.session_id,
                instance_group=self.instance_group,
                frame=frame_idx, point_id=pid, x=row_x, y=row_y,
                radius=chain.radius,
                independent_affine=tuple(float(v) for v in A.ravel()),
                step_fb_err=float(fb), affine_keyframe_fb_err=kf_err,
                carried=carried, is_grid=chain.is_grid, kind=chain.kind)
            new_rows.append(row)
            self._maybe_pair(prev_row, row, cres,
                             float(photo_deltas.get(pid, 0.0)),
                             noise_sigma_px=noise_sigma)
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
                    cres: ConsensusResult, photo_delta: float,
                    noise_sigma_px: float = 0.0) -> None:
        if prev_row.carried or row.carried:
            return
        if row.step_fb_err > STEP_FB_MAX:
            return
        if row.affine_keyframe_fb_err > AFFINE_KF_FB_MAX:
            return
        local_ok = (cres.used_local
                    and cres.n_neighbors >= CONSENSUS_MIN_NEIGHBORS
                    and cres.inlier_frac >= CONSENSUS_MIN_INLIER_FRAC)
        if not local_ok and row.is_grid:
            # [Part 1.3a] valid FLAT-INTERIOR grid tracks have no
            # Harris voters within 4r, so no LOCAL consensus exists;
            # they may still pair when the GLOBAL voter consensus
            # (harris-only voters, grid never votes) certifies the
            # motion: majority inliers + the kf_err gate above
            # applied at the emitted endpoint.  Harris chains keep
            # the strict local requirement.
            local_ok = bool(cres.n_neighbors >= CONSENSUS_MIN_NEIGHBORS
                            and cres.n_inliers >= 3
                            and cres.inlier_frac
                            >= CONSENSUS_MIN_INLIER_FRAC)
        if not local_ok:
            return
        A = np.array(row.independent_affine,
                     dtype=np.float64).reshape(2, 3)
        geom = geometric_change_metrics(A, cres.deform_px,
                                        cres.sigma_factor,
                                        noise_sigma_px=noise_sigma_px,
                                        n_inliers=cres.n_inliers,
                                        resid_ss=cres.resid_ss)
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
def assign_splits(metas: Sequence[Tuple[str, Optional[str]]],
                  smoke_sessions: Sequence[str] = (),
                  sizes: Optional[Mapping[str, int]] = None
                  ) -> Dict[str, str]:
    """session_id -> "fit"|"dev"|"test", split BY INSTANCE_GROUP.

    All sessions of one instance_group share a split (no group ever
    spans splits - checked by ``assert_split_hygiene``).  Each group
    is assigned by a STABLE hash of its ID (md5): non-smoke groups
    over (fit, dev, test), smoke groups over (fit, dev) only - smoke
    clips are NEVER test.  [Audit] the hash (vs sorted rotation)
    means adding/removing groups never moves existing assignments.
    A group containing any smoke session is treated as smoke.
    Unlabelled sessions are always fit (identity-excluded by
    construction; operators must not pool clips of test animals as
    unlabelled - that leakage is not detectable from metadata)."""
    out: Dict[str, str] = {}
    smoke = set(smoke_sessions or ())
    groups: Dict[str, List[str]] = {}
    for s, g in metas:
        if g is None:
            out[s] = "fit"
        else:
            groups.setdefault(g, []).append(s)
    def _hash_idx(group: str, n: int) -> int:
        return int(hashlib.md5(group.encode("utf-8"))
                   .hexdigest()[:8], 16) % n

    smoke_groups = {g for g, ss in groups.items()
                    if any(s in smoke for s in ss)}
    if sizes is not None:
        #: [1C.1 balanced FIT] greedy by group pair-count: largest
        #: groups first (deterministic tie-break on group id) into
        #: the currently lightest eligible split.  The md5 hash path
        #: (default, sizes=None) can strand a single tiny clip as
        #: the whole FIT split (the cat5-only FIT imbalance); with
        #: sizes known the splits balance by mined-pair mass instead
        #: of relying on manual --split-override.  Unlabelled
        #: sessions pre-load the fit total (they are fit-only).
        # NOTE: the sizes path trades the hash path's add-one-group
        # stability for balance -- callers opt in explicitly.
        totals = {"fit": 0, "dev": 0, "test": 0}
        for s, g in metas:
            if g is None:
                totals["fit"] += int(sizes.get(s, 0))
        gsize = {g: sum(int(sizes.get(s, 0)) for s in ss)
                 for g, ss in groups.items()}
        #: smoke groups first: they may only take fit/dev, so dealing
        #: them before the open groups keeps "test" reachable for the
        #: remaining groups instead of stranding it empty.
        _order = sorted(groups, key=lambda gg: (gg not in smoke_groups,
                                                -gsize[gg], gg))
        for g in _order:
            eligible = ("fit", "dev") if g in smoke_groups \
                else ("fit", "dev", "test")
            split = min(eligible,
                        key=lambda sp: (totals[sp], eligible.index(sp)))
            totals[split] += gsize[g]
            for s in groups[g]:
                out[s] = split
        return out
    for g, ss in groups.items():
        if g in smoke_groups:
            split = ("fit", "dev")[_hash_idx(g, 2)]
        else:
            split = ("fit", "dev", "test")[_hash_idx(g, 3)]
        for s in ss:
            out[s] = split
    return out


def assert_split_hygiene(pairs: Sequence[PairRecord],
                         split_map: Mapping[str, str],
                         smoke_sessions: Sequence[str] = ()) -> None:
    """Fail-closed split hygiene over mined pairs:
    unlabelled sessions are fit-only and never carry identity
    weight; smoke sessions never sit in test; every instance_group
    is disjoint across splits (zero group overlap)."""
    smoke = set(smoke_sessions or ())
    group_splits: Dict[str, set] = {}
    for p in pairs:
        split = split_map.get(p.session_id)
        if split is None:
            raise AssertionError(
                "session %r missing from split_map" % (p.session_id,))
        if p.instance_group is None:
            if split != "fit":
                raise AssertionError(
                    "unlabelled session %r assigned to %r (fit-only)"
                    % (p.session_id, split))
            if p.use_for_identity:
                raise AssertionError(
                    "unlabelled pair (session %r, point %r) claims "
                    "identity weight" % (p.session_id, p.point_id))
            continue
        if p.session_id in smoke and split == "test":
            raise AssertionError(
                "smoke session %r assigned to test (smoke clips are "
                "excluded from test)" % (p.session_id,))
        group_splits.setdefault(p.instance_group, set()).add(split)
    for g, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            raise AssertionError(
                "instance_group %r spans splits %s (must be disjoint)"
                % (g, sorted(splits)))


def assert_session_hygiene(metas: Sequence[Tuple[str, Optional[str]]],
                           split_map: Mapping[str, str],
                           smoke_sessions: Sequence[str] = ()) -> None:
    """Fail-closed split hygiene over ALL session metadata (not just
    sessions that happen to have pairs).  [Audit] zero-pair /
    globals-only sessions must not slip past unchecked: every meta
    session must appear in split_map exactly once, groups disjoint,
    smoke never test, unlabelled fit-only."""
    smoke = set(smoke_sessions or ())
    group_splits: Dict[str, set] = {}
    seen = set()
    for s, g in metas:
        if s in seen:
            raise AssertionError("duplicate session %r in metas" % (s,))
        seen.add(s)
        split = split_map.get(s)
        if split is None:
            raise AssertionError("session %r missing from split_map"
                                 % (s,))
        if g is None:
            if split != "fit":
                raise AssertionError(
                    "unlabelled session %r assigned to %r (fit-only)"
                    % (s, split))
            continue
        if s in smoke and split == "test":
            raise AssertionError(
                "smoke session %r assigned to test (smoke clips are "
                "excluded from test)" % (s,))
        group_splits.setdefault(g, set()).add(split)
    for g, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            raise AssertionError(
                "instance_group %r spans splits %s (must be disjoint)"
                % (g, sorted(splits)))
