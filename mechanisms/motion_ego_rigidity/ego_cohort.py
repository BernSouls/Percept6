"""Ego similarity + founding cohort (extracted from runner).

Stage-2 Step 2: verbatim move of ``_ego_similarity_2d`` and
``_founding_cohort`` (with ``_epoch_order``) out of
``p6ext.runner``; runner re-exports both public-ish names.
Zero behaviour change.
"""
import numpy as np

from mechanisms.motion_ego_rigidity.deform import fit_similarity_2d


def _ego_similarity_2d(prev_xy, cur_xy, bg_mask):
    """[Phase B/Addendum-1] ego similarity from background tracks
    (prev -> cur) for tracked_view_input's distant-point
    transform.  Returns fit_similarity_2d's (s, R, t) or None
    when ego abstains (<3 finite background pairs / degenerate)."""
    try:
        _p = np.asarray(prev_xy, float)
        _c = np.asarray(cur_xy, float)
        _m = np.asarray(bg_mask, bool) & np.isfinite(_p).all(1) \
            & np.isfinite(_c).all(1)
        if int(_m.sum()) < 3:
            return None
        return fit_similarity_2d(_p[_m], _c[_m])
    except Exception:
        return None


def _epoch_order(e):
    """[Phase A3d] numeric-aware epoch ordering: numeric epochs
    (and numeric strings) order by VALUE (2 < 10 -- the lexical
    str() order sorts "10" < "2"); non-numeric labels sort
    lexically after all numeric ones."""
    try:
        return (0, float(e), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(e))


def _founding_cohort(tids, epochs, founded_at, min_n=8):
    """[Z9.5 CP4] Stage-2 test cohort: pins enrolled at the part's
    founding frame, window expanded chronologically until the
    cohort reaches ``min_n`` pins (or exhausts ``tids``).

    Canon is frozen per pin at enrollment, mapped into the part
    frame (defined at FIRST enrollment) by the RIGID camera pose
    of that epoch.  Under articulation a pin enrolled late therefore
    encodes the BENT configuration: mixing epochs in one rigidity
    test lets the pose fit absorb the deformation (and inflates
    dof), diluting the chi2 until a real hinge reads 'rigid'
    forever (test_build_v articulated + test_build_r hinge
    regressions, bisected to CP1's wider cand admission).  This is
    the Stage-2 analogue of F15's common-epoch restriction in
    ``rigidity_2d_test``: one test, one reference snapshot -- the
    founding one.  Split children inherit same-epoch canon by
    construction (Build S frame transform), so for them the
    cohort is simply all pins.  Missing epoch info (hand-built
    part dicts) falls back to the legacy all-pins cohort."""
    tids = list(tids)
    if not tids or not epochs:
        return tids
    ep = {t: epochs.get(t, founded_at) for t in tids}
    if founded_at is None:
        founded_at = min(ep.values(), key=_epoch_order)
    groups = {}
    for t in tids:
        groups.setdefault(ep[t], []).append(t)
    chosen = []
    _epochs_used = 0
    for e in sorted(groups, key=_epoch_order):
        # [Phase A3d] fold cap: reaching min_n by folding MANY
        # later epochs (long tracks whose founding pins died down
        # to 1-2 survivors) silently re-mixes epochs -- the exact
        # CP4 failure this helper exists to prevent.  Expansion
        # is now bounded to the founding epoch + the NEXT one; a
        # still-small cohort (< min_n, possibly < 4 -> caller
        # abstains) is honest where a 5-epoch blend is not.
        if chosen and (len(chosen) >= min_n or _epochs_used >= 2):
            break
        chosen.extend(groups[e])
        _epochs_used += 1
    return chosen or tids
