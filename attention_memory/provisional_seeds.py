"""Pre-bank provisional seed proposals (extracted from runner).

Stage-2 Step 2: verbatim move of the [Phase B/Addendum-3]
provisional-seed block out of ``Stage1Runner._update_figure_gain``.
The caller keeps the ``provisional_no_store`` guard at the persist
block in runner.py — visible, untouched.  Zero behaviour change.

[Phase 3.2(b)] ``provisional_pop_is_flood`` is the outcome gate
for provisional-only pops (see runner persist block): cold-start
growth that covers most of the frame from a handful of clustered
seeds is background leakage, not object evidence.
"""
import numpy as np

#: Provisional-pop credibility caps [Phase 3.2(b), measured on the
#: unp_cat5 trace: legit pops maskfrac <= 0.293 with seed-dilation
#: coverage mostly >= 0.06; floods maskfrac >= 0.428 (18 frames,
#: 0.43-0.79) with coverage <= 0.08 except the dense-seed t20
#: flood caught by the absolute cap.  Scored GT mask fractions
#: across all clips top out at 0.42 (white), hence the 0.45
#: absolute cap plus the joint sparse-support rule below it.
PROVISIONAL_MASK_FRAC_MAX = 0.45
PROVISIONAL_SPARSE_FRAC = 0.35
PROVISIONAL_SPARSE_COV_MAX = 0.06


def provisional_pop_is_flood(mask, kept_pts, link_radius):
    """(is_flood, info) for a provisional-source grown mask.

    Flood signature: the grown region covers a large frame
    fraction while the kept seed points support only a small part
    of it (seeds clustered on enclosed background; growth leaked
    through stripped exterior walls).  ``info`` carries the
    measured maskfrac + seed-coverage for seed_info reporting.
    """
    m = np.asarray(mask, bool)
    h, w = m.shape
    frac = float(m.mean()) if m.size else 0.0
    info = {"mask_frac": frac, "seed_cov": None}
    if frac <= PROVISIONAL_SPARSE_FRAC:
        return False, info
    cov = 0.0
    pts = np.asarray(kept_pts, float) if kept_pts is not None \
        else np.zeros((0, 2))
    if len(pts):
        from scipy.ndimage import binary_dilation
        sm = np.zeros((h, w), bool)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        sm[yi, xi] = True
        dil = binary_dilation(
            sm, iterations=max(1, int(round(float(link_radius)))))
        cov = float((m & dil).sum()) / max(int(m.sum()), 1)
    info["seed_cov"] = cov
    flood = bool(frac > PROVISIONAL_MASK_FRAC_MAX
                 or (frac > PROVISIONAL_SPARSE_FRAC
                     and cov < PROVISIONAL_SPARSE_COV_MAX))
    return flood, info


def _enc_ranked_rows(rows, enc_map, w, h):
    """Rows whose enclosure exceeds 0.5 STRICT (top-150 by
    enclosure) -- the [Cleanup-1] evidence bar shared by the fg
    enclosure fallback.  Empty in -> empty out."""
    rows = np.asarray(rows, float)
    if not len(rows) or enc_map is None:
        return np.zeros((0, 2))
    _rx = np.clip(np.round(rows[:, 0]).astype(int), 0, w - 1)
    _ry = np.clip(np.round(rows[:, 1]).astype(int), 0, h - 1)
    _ev = np.asarray(enc_map, float)[_ry, _rx]
    _keep = _ev > 0.5
    rows, _ev = rows[_keep], _ev[_keep]
    if len(rows) > 150:
        rows = rows[np.argsort(-_ev)[:150]]
    return rows.copy()

def provisional_seed_points(bg_tracks, enc_map, w, h):
    """Motion-proposed provisional seed points for cold start.

    Verbatim logic: fg rows whose displacement residual vs the
    frame median (ego proxy) is >= 1.5px (top-250); if fewer than
    3, fall back to fg rows ranked by enclosure (top-150, enc > 0.5
    STRICT — B5's neutral 0.5 abstain must not count as positive
    enclosure evidence [Cleanup-1]); if that also yields < 3 and an
    enclosure map exists, fall back further to ALL finite rows
    ranked by the same bar [Phase 3.2(c) starve rescue].  Returns
    the (N, 2) point set
    when >= 3 in-frame points survive, else None; any failure
    returns None (never raises), matching the original inline
    try/except-pass.
    """
    if bg_tracks is None:
        return None
    _lbt = bg_tracks
    try:
            _pv = np.asarray(_lbt[0], float)
            _cv = np.asarray(_lbt[1], float)
            _bgv = np.asarray(_lbt[2], bool)
            _fin = (np.isfinite(_pv).all(1)
                    & np.isfinite(_cv).all(1))
            if _fin.any() and len(_pv) == len(_cv):
                _disp = _cv - _pv
                _med = np.median(_disp[_fin], axis=0)
                _res = np.linalg.norm(_disp - _med, axis=1)
                _sel = _fin & (~_bgv) & (_res >= 1.5)
                _pts_p = _cv[_sel].copy()
                _res_p = _res[_sel]
                if len(_pts_p) > 250:
                    _top = np.argsort(-_res_p)[:250]
                    _pts_p = _pts_p[_top]
                _motion_pts = _pts_p.copy()
                if enc_map is not None and len(_pts_p) >= 3:
                    # [Phase 3.2(c) refinement] motion-selected fg
                    # rows can sit on open background (split
                    # mislabels, camera residual): cat3 t100 had
                    # 41 motion pts but only 1 passed the seed
                    # filter's enclosure gate.  Require enclosure
                    # support (STRICT > 0.5, the Cleanup-1 bar)
                    # when it exists; the fg/all-rows enclosure
                    # fallbacks below then engage, with the legacy
                    # motion set kept as last resort.
                    _mx = np.clip(np.round(
                        _pts_p[:, 0]).astype(int), 0, w - 1)
                    _my = np.clip(np.round(
                        _pts_p[:, 1]).astype(int), 0, h - 1)
                    _mev = np.asarray(enc_map, float)[_my, _mx]
                    _strong = _pts_p[_mev > 0.5]
                    # [Stage6b cleanup] both arms of the old
                    # len>=3 if/else assigned _strong (dead
                    # branch): the enclosure-supported subset
                    # unconditionally replaces the motion set
                    # here -- when it has <3 points the fg /
                    # rescue / last-resort fallbacks below engage
                    # (the legacy motion set survives as
                    # _motion_pts, restored at the last resort).
                    _pts_p = _strong
                if len(_pts_p) < 3:
                    # [Phase B/Addendum-3 fix] no
                    # independent motion this frame (cat1
                    # t15: residuals ~0.06px -- the split
                    # abstained for the same reason).
                    # Motion's honest output is can't-tell:
                    # propose the fg rows by figure's OWN
                    # enclosure measurement (top-150 with
                    # enc > 0.5 STRICT; measured cat1 t15:
                    # GT tracks 94% >= 0.5 vs background
                    # 29%), still labelled provisional; the
                    # seed filter re-checks enclosure/
                    # border/Lab.  [Cleanup-1] STRICT >:
                    # B5 encodes border can't-tell as the
                    # neutral 0.5, which must NOT count as
                    # positive enclosure evidence here.
                    # (Proposing all rows flooded 79% of
                    # the frame -- measured, rejected.)
                    _rows = _cv[_fin & (~_bgv)]
                    if len(_rows) and enc_map is not None:
                        _rx = np.clip(np.round(
                            _rows[:, 0]).astype(int), 0, w - 1)
                        _ry = np.clip(np.round(
                            _rows[:, 1]).astype(int), 0, h - 1)
                        _ev = np.asarray(
                            enc_map, float)[_ry, _rx]
                        _keep_r = _ev > 0.5  # [Cleanup-1] excludes B5 0.5 abstain
                        _rows = _rows[_keep_r]
                        _ev = _ev[_keep_r]
                        if len(_rows) > 150:
                            _rows = _rows[
                                np.argsort(-_ev)[:150]]
                        _pts_p = _rows.copy()
                    else:
                        _pts_p = _rows.copy()
                #: [Commit A] the all-rows enclosure ranking is
                #: computed ONCE and shared by the minority union
                #: below and the starve rescue after it (was: two
                #: _enc_ranked_rows calls on the same rows).
                #: [Stage6b proof] ranking ALL finite rows here
                #: (no ~_bgv exclusion, unlike _sel/_rows above) is
                #: DELIBERATE, not an oversight: the Commit-3
                #: minority union exists precisely because still
                #: body tracks ride the dominant background motion
                #: and are labelled bg -- excluding _bgv rows here
                #: would remove exactly the points the union is
                #: meant to rescue (cat1 t15 still body).  The
                #: _n_strong count below uses the same all-rows
                #: universe so the <1/3 trigger compares like with
                #: like; the seed filter + flood gate downstream
                #: re-judge every unioned point.
                _ranked_all = (_enc_ranked_rows(_cv[_fin],
                                            enc_map, w, h)
                               if enc_map is not None
                               else None)
                # [H3c] enclosure-strong row count BEFORE the
                # top-150 cap: the minority-union trigger below is
                # documented ([Commit 3]) as "<1/3 of ALL
                # enclosure-strong rows", but compared against the
                # CAPPED sample (<=150), so a 132-point motion
                # selection over 1129 strong rows (cat3 t25, 12%)
                # never fired the union and motion-residual bias
                # (rug LK residuals >=1.5px; torso p50 0.73px) went
                # uncorrected.  Measure the minority uncapped.
                _n_strong = 0
                if enc_map is not None and _fin.any():
                    _sx = np.clip(np.round(_cv[_fin][:, 0]).astype(int),
                                  0, w - 1)
                    _sy = np.clip(np.round(_cv[_fin][:, 1]).astype(int),
                                  0, h - 1)
                    _strong_rows = _cv[_fin][np.asarray(
                        enc_map, float)[_sy, _sx] > 0.5]
                    # [I4] count UNIQUE points, not raw track rows:
                    # bg_tracks rows carry duplicated (prev, curr)
                    # pairs (measured raw/unique 1.44-1.65x, cat5),
                    # so the H3c "<1/3 of strong rows" trigger
                    # compared a point count against an inflated
                    # row count.
                    _n_strong = len({(round(float(_r[0]), 6),
                                      round(float(_r[1]), 6))
                                     for _r in _strong_rows})
                if enc_map is not None and len(_pts_p) >= 3:
                    # [Stage3/N5] unique-count the fg selection for
                    # the trigger below: _pts_p rows carry duplicated
                    # track rows (raw/unique 1.44-1.65x measured, cat5)
                    # while _n_strong was already I4-corrected to
                    # unique points -- comparing rows*3 against unique
                    # suppressed the minority union whenever the fg
                    # selection was duplication-heavy (probe: 40 rows /
                    # 10 unique fg pts vs 90 unique strong rows never
                    # fired; unique 10*3 < 90 fires).
                    _n_pts_u = len({(round(float(_r[0]), 6),
                                     round(float(_r[1]), 6))
                                    for _r in _pts_p})
                    # [Commit 3] decouple provisional support from
                    # the motion-defined fg split: cat1 t15's
                    # split labels only the moving head/front paw
                    # fg (the still body tracks ride the dominant
                    # background motion), so an fg-only selection
                    # seeds a head-sized pop (mask_frac 0.067,
                    # capture 0.33) while the enclosure-strong
                    # body tracks go unseeded.  When the fg
                    # selection is a small minority (<1/3) of ALL
                    # enclosure-strong rows, union the ranked
                    # all-rows set in -- still the STRICT >0.5
                    # enclosure bar, still top-150 ranked, and
                    # the runner's seed filter + cold-start
                    # flood gate downstream re-judge every point
                    # (the measured 79% flood was the UNRANKED
                    # all-rows dump, which stays rejected).  A
                    # sufficient fg selection (>=1/3 of strong
                    # rows) is unchanged (legacy pins).
                    if len(_ranked_all) >= 3 \
                            and _n_pts_u * 3 < _n_strong:
                        # [Commit A] deduplicate the union (fg rows are a
                        # subset of the all-rows ranking; duplicates
                        # inflated seed clusters downstream).
                        _comb = np.vstack([_pts_p, _ranked_all])
                        _seen = set()
                        _keep = []
                        for _ri, _row in enumerate(_comb):
                            _key = (round(float(_row[0]), 6),
                                    round(float(_row[1]), 6))
                            if _key not in _seen:
                                _seen.add(_key)
                                _keep.append(_ri)
                        _pts_p = _comb[np.asarray(_keep, int)]
                if len(_pts_p) < 3 and enc_map is not None:
                    # [Phase 3.2(c)] starve rescue: the fg identity
                    # can be empty while tracks exist (split
                    # abstained / no fg-matched overlap -- cat3
                    # t100 fg_empty with 48 matched places).
                    # Rank ALL finite rows by the same STRICT
                    # enclosure bar; seed filter + cold-start gate
                    # downstream re-check everything.  Only
                    # replaces a <3 fg selection (legacy fg path
                    # untouched when it yields >= 3).
                    if len(_ranked_all) > len(_pts_p):
                        _pts_p = _ranked_all
                if len(_pts_p) < 3:
                    # last resort: legacy motion set (enclosure
                    # alternatives starved; the seed filter still
                    # judges enclosure on its own).
                    _pts_p = _motion_pts
                if len(_pts_p):
                    # [I4] order-preserving dedup of the returned
                    # set: duplicated track rows otherwise survive
                    # as duplicate seed points (cat3 t15: 51 kept,
                    # 21 unique), inflating downstream cluster
                    # sizes in the cold-start dominance test
                    # without adding seed geometry.
                    _seen = set()
                    _keep = []
                    for _ri, _row in enumerate(_pts_p):
                        _key = (round(float(_row[0]), 6),
                                round(float(_row[1]), 6))
                        if _key not in _seen:
                            _seen.add(_key)
                            _keep.append(_ri)
                    _pts_p = _pts_p[np.asarray(_keep, int)]
                    _inb = ((_pts_p[:, 0] >= 0)
                            & (_pts_p[:, 0] < w)
                            & (_pts_p[:, 1] >= 0)
                            & (_pts_p[:, 1] < h))
                    _pts_p = _pts_p[_inb]
                if len(_pts_p) >= 3:
                    return _pts_p
    except Exception:
        return None
