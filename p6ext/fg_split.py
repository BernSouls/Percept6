"""[Build Z9 Part 2] Foreground/background track split.

Moved from scripts/pc_eval_video.py (thin re-export there so all
existing harness scripts keep working).  Raw specialist maps are
never touched: this module only labels already-tracked 2D points
as ego witnesses (bg) or foreground tracks.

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
If neither explains a majority, or the counts are close under a
substantially non-identity transform, the split ABSTAINS:
bg = all tracks (empty fg, honest unobservable downstream)
instead of guessing which coherent motion is the camera.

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
    the aged tracks; see module docstring.  ``border_textured``
    False refuses H1 promotion entirely (turntable guard);
    None keeps the legacy <=bg_disp_px still set as H0.
    """
    def _ret(mask, mode):
        return (mask, mode) if return_mode else mask

    prev_xy = np.asarray(prev_xy, float)
    cur_xy = np.asarray(cur_xy, float)
    n = len(prev_xy)
    if n == 0:
        return _ret(np.zeros(0, bool), "empty")
    disp = np.linalg.norm(cur_xy - prev_xy, axis=1)
    aged = np.asarray(ages) >= 2
    static = (disp <= bg_disp_px) & aged
    strict = (disp <= 0.35) & aged

    if border_textured is False:
        # [Build U preserved] featureless border: H1 promotion
        # refused; honest strict witnesses only.
        if strict.sum() >= 12 and _spread_cells(prev_xy[strict], wh) >= 4:
            return _ret(strict, "static_strict")
        return _ret(strict, "static_strict_featureless")

    cand = np.flatnonzero(aged)
    if len(cand) < 12:
        return _ret(static, "static_sparse")

    if border_textured is not None:
        h0, h0_mode = strict, "static_strict"
    else:
        h0, h0_mode = static, "static"
    h0_ok = bool(h0.sum() >= 12
                 and _spread_cells(prev_xy[h0], wh) >= 4)

    inl, T = _ransac_dominant(prev_xy[cand], cur_xy[cand], seed)
    if inl is None:
        if h0_ok:
            return _ret(h0, h0_mode)
        return _ret(static, "static_no_consensus")
    mask1 = np.zeros(n, bool)
    mask1[cand[inl]] = True
    spread1 = bool(mask1.sum() >= 12
                   and _spread_cells(prev_xy[mask1], wh) >= 4)

    if _near_identity(T):
        # Hypotheses coincide (still camera): legacy H0 wins when
        # it qualifies; otherwise the identity inliers are the
        # witnesses under their legacy mode name.
        if h0_ok:
            return _ret(h0, h0_mode)
        if spread1:
            return _ret(mask1, "dominant")
        return _ret(static, "static_consensus_spread_fail")

    e0 = int(h0.sum()) if h0_ok else 0
    e1 = int(mask1.sum()) if spread1 else 0
    n_aged = int(len(cand))
    if e1 > n_aged / 2 and e1 > 1.5 * e0:
        return _ret(mask1, "dominant")
    if e0 > n_aged / 2 and e0 >= e1:
        return _ret(h0, h0_mode)
    # No clear majority winner: abstain with empty fg (all tracks
    # labelled bg) rather than guessing the camera hypothesis.
    if e0 >= 12 and e1 >= 12:
        return _ret(np.ones(n, bool), "abstain_ambiguous")
    return _ret(np.ones(n, bool), "abstain_unobservable")
