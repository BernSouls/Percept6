### `motion_ego_rigidity/dorsal.py:1174-1288` — def `motion_parallax_order`

```python
def motion_parallax_order(pm, field, global_motion, ego_regime, *, fg_weights=None,
                          noise_px=0.5, k_sigma=2.5, max_pairs_per_node=4,
                          gyro_omega=None) -> CueResult:
    """`field` must be RAW image flow, not ego-compensated or residual flow."""
    name, regime = "motion_parallax", _cue_regime(ego_regime)

    def no(reason):
        return _cue_abstain(name, reason, regime=regime)

    if regime != "TRANSLATION_PARALLAX":
        return no("no_translation_parallax")
    if gyro_omega is not None and np.linalg.norm(gyro_omega) > 1e-3:
        return no("rotation_compensation_needs_focal_length")
    # [Build Z8a.1 #1] parallel-flow shortcut CLOSED.  The Z8a L1
    # "verified-parallel" unlock (||R-I||_F < 0.02) was unsafe: a
    # yaw rotation and a translation produce IDENTICAL flow on a
    # near-frontal plane, and the ego fit's R is not an independent
    # witness -- on the synthetic yaw case (128px translate+yaw,
    # near subject centred) the near-parallel branch projected
    # rho signs that INVERTED the true depth order.  The shortcut
    # now stays OFF entirely: parallel flow without a gyro
    # witness abstains "yaw_translation_ambiguity" honestly.  It
    # may only reopen when an INDEPENDENT occlusion witness (an
    # occlusion-order edge between the same pair of places)
    # resolves the near side; when the two disagree the cue
    # abstains (never an inverted edge).  Neighbouring places
    # only -- cross-frame pairing of distant places is not a
    # witness.
    no_rotation = gyro_omega is not None

    pos = {p.place_id: p.anchor for p in pm.places}
    rows = [(s.place_id, pos[s.place_id], (s.vx, s.vy)) for s in field.samples
            if s.place_id in pos and s.confidence > 0 and not s.normal_only
            and np.isfinite([s.vx, s.vy]).all()
            and (fg_weights or {}).get(s.place_id, 0.0) <= 0.5]
    if len(rows) < 6:
        return no("insufficient_static_points")
    ids = [r[0] for r in rows]
    P = np.array([r[1] for r in rows], float)
    V = np.array([r[2] for r in rows], float)
    speed = np.linalg.norm(V, axis=1)
    fit = speed > 2 * noise_px
    if fit.sum() < 6:
        return no("insufficient_motion")

    N = np.c_[-V[:, 1], V[:, 0]] / np.maximum(speed, 1e-9)[:, None]
    sv = np.linalg.svd(N[fit], compute_uv=False)
    foe = None
    if sv[-1] / sv[0] >= 0.2:                        # flow lines meet at a finite FOE
        use = fit.copy()
        for _ in range(5):
            #: [Audit] the IRLS inlier set can collapse onto near-
            #: parallel normals (one flow direction survives): the FOE
            #: lstsq is then rank-deficient.  Re-check the SVD rank on
            #: the CURRENT inliers and stop with the previous foe.
            _svu = np.linalg.svd(N[use], compute_uv=False)
            if len(_svu) < 2 or _svu[0] <= 0 or _svu[-1] / _svu[0] < 0.2:
                break
            foe = np.linalg.lstsq(N[use], (N[use] * P[use]).sum(1), rcond=None)[0]
            r = P - foe
            dist = np.maximum(np.linalg.norm(r, axis=1), 1e-9)
            radial = (V * r).sum(1) / dist
            perp = np.linalg.norm(V - radial[:, None] * r / dist[:, None], axis=1)
            inl = perp <= k_sigma * noise_px
            use = inl & fit
            if use.sum() < 6:
                break
        sign = np.sign(np.median(radial[use])) if use.any() else 0
        bad = use.sum() < 6 or inl.mean() < 0.7 or np.mean(radial[use] * sign > 0) < 0.9
        if bad:
            return no("inconsistent_epipolar_flow" if no_rotation
                      else "yaw_translation_ambiguity")
        rho, sig = sign * radial / dist, noise_px / dist
    else:
        if not no_rotation:
            return no("yaw_translation_ambiguity")
        d = np.linalg.svd(V[fit], full_matrices=False)[2][0]
        d = d if np.median(V[fit] @ d) > 0 else -d
        rho = V @ d
        #: [Audit] allow rho within noise of zero: a point whose flow
        #: along d is a hair negative is parallel-flow-consistent, not
        #: counter-flow evidence (the hard rho > 0 gate dropped valid
        #: near-zero-depth-rate inliers).
        inl = (np.linalg.norm(V - rho[:, None] * d, axis=1) <= k_sigma * noise_px) \
            & (rho >= -k_sigma * noise_px)
        if inl.mean() < 0.7:
            return no("inconsistent_epipolar_flow")
        sig = np.full(len(V), noise_px)

    edges, degree, seen = [], np.zeros(len(ids), int), set()
    good = np.flatnonzero(inl)
    scale = max(float(np.abs(rho[good]).max()), 1e-12)
    for i in good:
        for j in good[np.argsort(np.linalg.norm(P[good] - P[i], axis=1))]:
            if degree[i] >= max_pairs_per_node:
                break
            key = frozenset((i, j))
            if i == j or key in seen or degree[j] >= max_pairs_per_node:
                continue
            z = abs(rho[i] - rho[j]) / np.hypot(sig[i], sig[j])
            if z <= k_sigma:
                continue
            near, far = (i, j) if rho[i] > rho[j] else (j, i)
            edges.append(OrdinalEdge(ids[near], ids[far], name,
                                     float(min(1.0, z / (2 * k_sigma))),
                                     float(abs(rho[i] - rho[j]) / scale)))
            degree[i] += 1
            degree[j] += 1
            seen.add(key)
    if not edges:
        return no("no_significant_depth_separation")
    return CueResult(name, True, float(inl.mean()), regime=regime,
                     values={"foe_xy": None if foe is None else tuple(map(float, foe)),
                             "n_static": int(inl.sum())},
                     ordinal_edges=tuple(edges))
```

### `motion_ego_rigidity/dorsal.py:288-325` — def `tracked`

```python
def tracked(pm, source, alignment=None, *, confidence=None):
    """Tracks: (vx,vy[,confidence]), dicts or get_velocity(id), or next map.
    Optional confidence mapping keyed by (a,b) or a, parallel sequence, or callable(a,b).
    """
    pairs = dict(alignment.pairs) if alignment is not None else None
    targets = {p.place_id: p for p in source.places} if hasattr(source, 'places') else None

    def read(i, p):
        k = p.place_id
        try:
            j = pairs[k] if pairs is not None else k
            if targets is not None:
                v = np.subtract(targets[j].anchor, p.anchor)
            else:
                v = source.get_velocity(k) if hasattr(source, 'get_velocity') else source[k]
            if v is None:
                return Flow(k)
            if isinstance(v, dict):
                v = (v['vx'], v['vy'], v.get('confidence', 1.))
            if len(v) == 2 and not np.isscalar(v[0]):
                v = (*v[0], v[1])
            x, y, c = map(float, v if len(v) == 3 else (*v, 1.))
            if confidence is not None:
                if callable(confidence):
                    c = confidence(k, j)
                elif hasattr(confidence, 'get'):
                    c = confidence.get((k, j), confidence.get(k, c))
                else:
                    c = confidence[i]
            elif hasattr(source, 'get_confidence'):
                c = source.get_confidence(k)
            c = float(c)
        except KeyError:
            return Flow(k)
        if not (isfinite(hypot(x, y)) and isfinite(c)):
            return Flow(k, reason='nonfinite')
        return Flow(k, x, y, confidence=c) if c > 0 else Flow(k, reason='zero_confidence')
    return MotionField(tuple(read(i, p) for i, p in enumerate(pm.places)))
```

### `motion_ego_rigidity/ego.py:56-60` — class `EgoRegime`

```python
class EgoRegime(Enum):
    STATIC = 1
    PLANAR_2D = 2
    TRANSLATION_PARALLAX = 3
    UNOBSERVABLE = 4
```

### `motion_ego_rigidity/ego.py:153-223` — def `classify_ego_regime`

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

### `motion_ego_rigidity/fg_split.py:59-64` — def `_spread_cells`

```python
def _spread_cells(pts, wh, grid=3):
    if len(pts) == 0:
        return 0
    c = np.clip((pts / np.asarray(wh, float) * grid).astype(int),
                0, grid - 1)
    return len({tuple(x) for x in c})
```

### `motion_ego_rigidity/fg_split.py:99-182` — def `split_bg_fg`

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
