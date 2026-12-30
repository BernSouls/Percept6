### `mechanisms/motion_ego_rigidity/ego.py:153-223` — def `classify_ego_regime`

```python
def classify_ego_regime(prev, cur, background, image_wh, *, noise_px=0.35, min_n=12,
                        min_frac=0.3, min_cells=4, iters=100, seed=0,
                        parallax_norm_px=8.0, gyro_omega=None) -> EgoObs:
    """gyro_omega is reserved: derotation needs a focal length, which is not an input."""
    prev, cur = np.asarray(prev, float), np.asarray(cur, float)
    ok = np.asarray(background, bool) & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    if len(p) < max(min_n, 8):
        return _ego_abstain("insufficient_background_tracks")
    if not _spread(p, image_wh, cells=min_cells):
        return _ego_abstain("insufficient_spread")

    state, T = estimate_ego(prev, cur, background, image_wh, noise=noise_px, min_n=min_n,
                            min_frac=min_frac, iters=iters, seed=seed)
    thr = 3 * noise_px
    # [Build Z8a L1] a successful similarity fit no longer
    # short-circuits unconditionally: a two-depth scene under a
    # lateral pan fits ONE similarity to the dominant plane with
    # frac well below 0.9, and the old code stamped PLANAR_2D and
    # never reached the H/F parallax test.  Short-circuit only on
    # a near-perfect fit (frac >= 0.9 AND median residual below
    # 2*noise); otherwise fall through to H/F and the STATIC/PLANAR
    # observation below survives as the fallback when F cannot
    # prove structured parallax (e.g. a tilted planar wall, whose
    # off-similarity residuals H absorbs -- never abstain there).
    fallback = None
    if state != "unobservable":
        s, R, t = T
        resid = np.linalg.norm(s * p @ R.T + t - c, axis=1)
        frac = float((resid <= thr).mean())
        regime = EgoRegime.STATIC if state == "static" else EgoRegime.PLANAR_2D
        # [Build Z9.5 F6] drift_valid only under the near-perfect
        # criterion: the fallback below survives as a REGIME LABEL
        # when H/F are inconclusive (Z8a L1), but stamping
        # drift_valid=True on a frac<<0.9 similarity made the
        # runner adopt it as THE ego transform (drift compensation
        # + dorsal drift residuals) -- a poor fit trusted as drift.
        _sim_trusted = bool(frac >= 0.9
                            and float(np.median(resid)) < 2 * noise_px)
        fallback = EgoObs(regime, True, T, drift_valid=_sim_trusted,
                          confidence=frac)
        if _sim_trusted:
            return fallback

    rng = np.random.default_rng(seed)
    n_iter = max(iters, 300)
    H, h_in = _ransac(_fit_h, _err_h, p, c, 4, thr, n_iter, rng)
    if H is None:
        return fallback if fallback is not None else _ego_abstain(
            "no_consistent_motion_model")
    if h_in.mean() >= 0.9:          # plane or pure rotation: depth is not observable
        return fallback if fallback is not None else _ego_abstain(
            "planar_or_rotation_degenerate")
    F, f_in = _ransac(_fit_f, _err_f, p, c, 8, thr, n_iter, rng)
    off = f_in & (_err_h(H, p, c) > thr)
    # A degenerate F (plane + a few outliers) cannot collect this many off-plane inliers.
    if F is None or f_in.mean() < 0.7 or off.sum() < max(8, int(0.15 * len(p))):
        return fallback if fallback is not None else _ego_abstain(
            "no_structured_parallax")

    score = float(min(1.0, np.median(_err_h(H, p[off], c[off])) / parallax_norm_px))
    e = np.linalg.svd(F.T)[2][-1]
    foe = (float(e[0] / e[2]), float(e[1] / e[2])) if abs(e[2]) > 1e-6 else None
    # [Build Z9.5 F6] coarse similarity from the F-INLIER set, not
    # all background points: under parallax the LSQ fit over both
    # planes is a mush intermediate; consumers (common-fate ego
    # compensation) need the dominant-plane motion.
    return EgoObs(EgoRegime.TRANSLATION_PARALLAX, True,
                  fit_similarity_2d(p[f_in], c[f_in]),
                  drift_valid=False, parallax_observable=True, parallax_score=score,
                  confidence=float(f_in.mean() * score), foe_xy=foe)
```

### `mechanisms/motion_ego_rigidity/fg_split.py:59-64` — def `_spread_cells`

```python
def _spread_cells(pts, wh, grid=3):
    if len(pts) == 0:
        return 0
    c = np.clip((pts / np.asarray(wh, float) * grid).astype(int),
                0, grid - 1)
    return len({tuple(x) for x in c})
```

### `mechanisms/motion_ego_rigidity/fg_split.py:99-182` — def `split_bg_fg`

```python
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
```
