"""Freeze witnesses for bank slot-0 (extracted from runner).

Stage-2 Step 2: verbatim moves of ``Stage1Runner._freeze_enc_contrast``
and ``._freeze_fg_motion_frac`` with the runner-state inputs made
explicit (``image``/``frame_enc_map``/``last_ego_T``); the runner
methods delegate.  Zero behaviour change.
"""
import math

import numpy as np


def freeze_enc_contrast(image, frame_enc_map, snap):
    """[Build Z8d L7] same-frame pre-pop enclosure contrast
    at candidate snapshot anchors: median enc_map at anchors
    minus the 2px frame-border median.  None (witness absent,
    never a deferral) when the current frame or anchors are
    unavailable or anything raises."""
    try:
        _arr = image
        if _arr is None or snap is None:
            return None
        _arr = np.asarray(_arr)
        _pts = np.asarray(getattr(snap, "anchors", None), float)
        if _pts.ndim != 2 or len(_pts) == 0:
            return None
        _enc = frame_enc_map(_arr)
        _xi = np.clip(_pts[:, 0].round().astype(int),
                      0, _enc.shape[1] - 1)
        _yi = np.clip(_pts[:, 1].round().astype(int),
                      0, _enc.shape[0] - 1)
        _border = np.concatenate([
            _enc[:2].ravel(), _enc[-2:].ravel(),
            _enc[:, :2].ravel(), _enc[:, -2:].ravel()])
        # [Cleanup-5] B5 border can't-tell is encoded as the
        # neutral 0.5 (exact float).  Both medians here were
        # abstain-dominated (border band is ALL abstain;
        # anchors near the border abstain too), collapsing
        # the contrast to exactly 0.0 and deferring slot-0
        # freeze forever (measured pro cat1: contrast 0.093
        # at t1 then 0.0 t3+; bank never formed vs baseline
        # freeze t5).  Exclude abstains from BOTH medians --
        # can't-tell is absent evidence, in EITHER term; a
        # side with no measured pixels returns None (witness
        # absent, never a deferral -- existing semantics).
        _avals = _enc[_yi, _xi]
        _avals = _avals[_avals != 0.5]
        _bvals = _border[_border != 0.5]
        if not len(_avals) or not len(_bvals):
            return None
        return float(np.median(_avals) - np.median(_bvals))
    except Exception:
        return None


def freeze_fg_motion_frac(snap, prev_pos=None, cur_pos=None,
                          last_ego_T=None):
    """[L7 audit] Fraction of snapshot anchors mapped to a
    track that ACTUALLY MOVED this frame (>= 0.5 px).

    Each anchor takes its nearest ``cur_pos`` track within
    the snapshot support radius; the anchor counts only when
    that track is present in BOTH ``prev_pos`` and
    ``cur_pos`` with displacement >= 0.5 px -- ego-compensated
    (``cur - (s*prev@R.T + t)``) when ``self._last_ego_T`` is
    valid, raw otherwise.  ``_last_ego_T`` is cleared at
    ``step_frame`` entry and stashed mid-frame, so a non-None
    value seen here (inside ``_update_ordinal_cues``, later
    the same frame) is this frame's transform -- never a
    stale t-1 ego.  Proximity alone NEVER counts: static
    tracks (0 px/frame) yield 0.0 and cannot rescue a low
    enclosure contrast.  Returns None (never rescues on
    unmeasured motion) when anchors are unavailable or
    ``prev_pos``/``cur_pos`` is missing/empty."""
    try:
        if snap is None:
            return None
        _pts = np.asarray(getattr(snap, "anchors", None), float)
        if _pts.ndim != 2 or len(_pts) == 0:
            return None
        if not prev_pos or not cur_pos:
            return None
        # Ego model (same parsing/validation as the L2b
        # parallax consumer): array (3, 2) -> (s, R, t), else
        # a (s, R, t) tuple.  Anything malformed/non-finite
        # falls back to raw displacement.
        _ego = None
        _T = last_ego_T
        if _T is not None:
            try:
                if isinstance(_T, np.ndarray) and _T.shape == (3, 2):
                    _s_e = float(np.linalg.norm(_T[0]))
                    _R_e = np.asarray(_T[:2], float) / max(_s_e, 1e-9)
                    _t_e = np.asarray(_T[2], float).reshape(-1)
                else:
                    _s_e = float(_T[0])
                    _R_e = np.asarray(_T[1], float)
                    _t_e = np.asarray(_T[2], float).reshape(-1)
                if (_s_e > 1e-6 and math.isfinite(_s_e)
                        and _R_e.shape == (2, 2)
                        and _t_e.shape == (2,)
                        and np.isfinite(_R_e).all()
                        and np.isfinite(_t_e).all()):
                    _ego = (_s_e, _R_e, _t_e)
            except (TypeError, ValueError, AttributeError,
                    IndexError):
                _ego = None
        # Per-track motion residual for tracks in BOTH dicts.
        _moving = {}
        for _tid in cur_pos:
            if _tid not in prev_pos:
                continue
            try:
                _pv = np.asarray(prev_pos[_tid], float).reshape(-1)
                _cv = np.asarray(cur_pos[_tid], float).reshape(-1)
                if _pv.size < 2 or _cv.size < 2:
                    continue
                _pv, _cv = _pv[:2], _cv[:2]
                if not (np.isfinite(_pv).all()
                        and np.isfinite(_cv).all()):
                    continue
                if _ego is not None:
                    _s_e, _R_e, _t_e = _ego
                    _res = float(np.linalg.norm(
                        _cv - (_s_e * (_pv @ _R_e.T) + _t_e)))
                else:
                    _res = float(np.linalg.norm(_cv - _pv))
                _moving[_tid] = _res >= 0.5
            except (TypeError, ValueError, AttributeError,
                    IndexError):
                continue
        # Current-frame track positions for anchor matching.
        _tids = []
        _txy = []
        for _tid, _xy in cur_pos.items():
            try:
                _v = np.asarray(_xy, float).reshape(-1)
                if _v.size < 2 or not np.isfinite(_v[:2]).all():
                    continue
                _tids.append(_tid)
                _txy.append(_v[:2])
            except (TypeError, ValueError, AttributeError,
                    IndexError):
                continue
        if not _tids:
            return None
        _txy = np.asarray(_txy, float)
        _sr = float(getattr(snap, "support_radius", 0.0) or 0.0)
        _tol = _sr if _sr > 0 else 28.0
        _d = np.linalg.norm(_pts[:, None, :] - _txy[None, :, :],
                            axis=2)
        _near = _d.argmin(axis=1)
        _hit = np.zeros(len(_pts), bool)
        for _i in range(len(_pts)):
            if float(_d[_i, _near[_i]]) <= _tol:
                _hit[_i] = bool(_moving.get(_tids[_near[_i]], False))
        return float(_hit.mean())
    except (TypeError, ValueError, AttributeError, IndexError):
        return None
