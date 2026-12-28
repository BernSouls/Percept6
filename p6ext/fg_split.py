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
