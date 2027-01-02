### `figure/figure.py:591-956` — def `filter_seed_points`

```python
def filter_seed_points(points, pair_cos=None, point_lab=None, *,
                       belief_mask=None, belief_lab=None, shape=None,
                       point_enc=None, point_enc_conn=None, is_cold=None,
                       border_modes=None,
                       cfg: Optional[SeedFilterConfig] = None
                       ) -> Tuple[np.ndarray, Dict[str, object]]:
    """[Build Z7d] Core-interior filter for verified seed candidates.

    Z7c seeded F directly from ``matched_anchors`` intersected with
    homography-residual foreground.  The bank web is broad (it covers
    the whole frame) and camera motion also moves blanket/blinds, so
    off-object candidates survived both gates and locked F onto
    background (cat1 t52 top-blanket lock; cat5 t51 blinds).  This
    filter rejects such candidates in four zero-hardcoded steps
    (the enclosure gate is what stops a poisoned belief from
    sustaining itself: points outside every sealed region are
    rejected before belief appearance is even consulted):

    1. **Memory-match appearance** — ``pair_cos`` (per-candidate
       median descriptor cosine across COLOUR/SURFACE/BOUNDARY/
       STRUCTURE against the bank anchor it matched) must clear
       ``app_cos_min``.  Cross-material proximity accidents (a
       blanket place paired to a fur bank anchor under drift) score
       low; same-place matches score high.
    2. **Enclosure support** — ``point_enc`` (the dense enclosure
       value at the point, from :func:`_enclosure_map`) must clear
       ``enc_min``.  A seed is interior evidence for a figure;
       points the bounded diffusion reaches freely (open
       background, frame-border strips) carry no such evidence —
       measured: legitimate kept points >= 0.33, border junk
       <= 0.12 (cat1/cat5 candidate distributions).
    3. **Belief appearance** — when a tracked belief exists, the
       candidate's Lab colour must lie within ``lab_gate`` of the
       belief prototype (median Lab of the previous accepted F mask,
       warped to this frame).  Background places that legitimately
       match their own bank places still fail here: they are not the
       tracked subject's appearance.  Frame-border-strip candidates
       are likewise rejected when enough interior survivors remain
       (the runner's Z5 border-strip rule: camera pans drag edge
       tracks into coherent border chains that otherwise win
       cold-start dominance).
    4. **Spatial coherence / core-interiority** — survivors are
       clustered by single linkage at ``link_radius``.  With a belief
       mask, a cluster is core iff at least ``core_frac_min`` of its
       points fall inside the warped belief.  Without a belief
       (cold start), the largest cluster must strictly dominate
       (more than ``dominance_min`` of survivors; a tie abstains).
       Isolated strays never seed.
    5. **Cold re-acquisition** [Build Z7g] — ``is_cold`` marks
       candidates from the runner's fg-verified cold pool (active
       runner-native foreground identity; temporal self-seeds are
       never cold).  With a belief mask, temporal clusters must
       satisfy step 4 strictly, but a cluster that is >=
       ``cold_reacq_frac`` cold, has >= ``min_cluster_points``
       points, median ``pair_cos`` >= ``cold_reacq_cos`` and
       median enclosure >= ``enc_min`` is kept even with zero
       belief overlap: an articulated part that moved outside the
       warped previous mask (turning head) re-acquires from
       memory evidence instead of locking out, while stray
       low-cosine or majority-temporal drift stays gated out.

    Abstention is first-class: when no coherent verified cluster
    survives, this returns an empty (0, 2) array plus a reason in
    ``info`` — callers must propagate the abstention, never fall
    back to unfiltered seeds.  Pure function of its inputs; the
    caller owns belief tracking (previous F mask warped by motion)
    and descriptor scoring (bank vs current snapshot).
    """
    cfg = cfg or SeedFilterConfig()
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1:] != (2,):
        raise ValueError(f"points must have shape (n, 2), got {pts.shape}")
    n = int(pts.shape[0])
    if is_cold is not None:
        _ic = np.asarray(is_cold, bool).ravel()
        if _ic.shape != (n,):
            raise ValueError(f"is_cold must have shape ({n},), "
                             f"got {_ic.shape}")
    else:
        _ic = None
    info: Dict[str, object] = {"n_cand": n, "n_app_ok": n, "n_enc_ok": n,
                               "n_lab_ok": n, "n_border_rejected": 0,
                               "n_border_app_rejected": 0,
                               "border_app": "absent",
                               "seed_points": [],
                               "n_survivors": n, "n_clusters": 0,
                               "cluster_sizes": [], "kept": 0,
                               "n_cluster_kept": 0,
                               "n_cold_reacquired_clusters": 0,
                               "n_cold_kept": 0,
                               # [G5] CF-12 lab-gate bypass count,
                               # CF-13 equal-top-cluster abstention,
                               # CF-11 empty-belief nullification.
                               "n_lab_bypass_cold": 0,
                               "equal_cluster_abstain": False,
                               "belief_mask_empty": False,
                               "belief_lab_no_mask_ignored": False,
                               "reason": "ok"}
    if n == 0:
        info["reason"] = "empty_candidates"
        return np.zeros((0, 2), float), info
    #: [G5/CF-11] an EMPTY belief mask is no belief: nullify mask AND
    #: lab together so the frame takes the cold-start dominance path
    #: instead of failing every cluster's core test against an empty
    #: set (and still applying the belief Lab gate).  Non-2D masks are
    #: left untouched -- the step-4 validation still raises on them.
    if belief_mask is not None:
        _bm0 = np.asarray(belief_mask, bool)
        if _bm0.ndim == 2 and not _bm0.any():
            belief_mask = None
            belief_lab = None
            info["belief_mask_empty"] = True
    # [Stage3 belief_lab audit] the step-4 Lab gate keys on
    # belief_lab ALONE, so a lab handed over with NO belief mask
    # (stale persist prototype after a failed/empty warp -- the
    # runner contained this caller-side in Part I; eval trace mode
    # leaked it) gated candidates with no belief at all, contradicting
    # belief_present()/CF-11 semantics: no mask = no belief = no Lab
    # gate.  Nullify here (defence in depth at the callee) and record.
    if belief_mask is None and belief_lab is not None:
        belief_lab = None
        info["belief_lab_no_mask_ignored"] = True
    keep = np.ones(n, bool)
    if pair_cos is not None:
        pc = np.asarray(pair_cos, float).ravel()
        if pc.shape != (n,):
            raise ValueError(f"pair_cos must have shape ({n},), "
                             f"got {pc.shape}")
        keep &= pc >= float(cfg.app_cos_min)
        info["n_app_ok"] = int(keep.sum())
        if not keep.any():
            info["reason"] = "appearance_gate_empty"
            info["n_enc_ok"] = 0
            info["n_lab_ok"] = 0
            info["n_survivors"] = 0
            return np.zeros((0, 2), float), info
    if point_enc is not None:
        # Enclosure support: a seed is interior evidence for a
        # figure; points the enclosure diffusion reaches freely
        # (open background, frame-border strips, regions no sealed
        # contour encloses) are not.  Calibrated gap (cat1/cat5):
        # legitimate kept points >= 0.33, junk <= 0.12.
        pe = np.asarray(point_enc, float).ravel()
        if pe.shape != (n,):
            raise ValueError(f"point_enc must have shape ({n},), "
                             f"got {pe.shape}")
        keep &= pe >= float(cfg.enc_min)
        info["n_enc_ok"] = int(keep.sum())
        if not keep.any():
            info["reason"] = "enclosure_gate_empty"
            info["n_lab_ok"] = 0
            info["n_survivors"] = 0
            return np.zeros((0, 2), float), info
    if point_lab is not None and belief_lab is not None:
        pl = np.asarray(point_lab, float)
        if pl.shape != (n, 3):
            raise ValueError(f"point_lab must have shape ({n}, 3), "
                             f"got {pl.shape}")
        proto = np.asarray(belief_lab, float).ravel()
        if proto.shape != (3,):
            raise ValueError(f"belief_lab must have shape (3,), "
                             f"got {proto.shape}")
        dist = np.sqrt(((pl - proto[None, :]) ** 2).sum(axis=1))
        #: [G5/CF-12] strong cold points bypass the belief Lab gate:
        #: is_cold AND pair_cos >= cold_reacq_cos (step 5's own
        #: strength bar -- memory-verified foreground identity).
        #: Without the bypass the pre-clustering gate kills a
        #: legitimately moved/recoloured part before step-5 cold
        #: re-acquisition can ever see it.  Weak cold points and
        #: temporal points stay gated.
        _bypass = np.zeros(n, bool)
        if _ic is not None and pair_cos is not None:
            _bypass = _ic & (pc >= float(cfg.cold_reacq_cos))
        info["n_lab_bypass_cold"] = int(
            (_bypass & (dist > float(cfg.lab_gate))).sum())
        keep &= (dist <= float(cfg.lab_gate)) | _bypass
        info["n_lab_ok"] = int(keep.sum())
        if not keep.any():
            info["reason"] = "belief_lab_gate_empty"
            info["n_survivors"] = 0
            return np.zeros((0, 2), float), info
    info["n_lab_ok"] = int(keep.sum())
    # [Build Z8a.1 #6] frame-border "not figure" appearance witness:
    # candidates whose Lab matches a DOMINANT border appearance mode
    # are background by appearance, wherever they sit.  Small
    # touches are tolerated (a subject touching the border keeps
    # its non-matching points -- the mode it contributes is a
    # minor share and its appearance differs from the background
    # modes); when rejection would drop survivors below
    # min_cluster_points the witness falls back to keeping
    # everyone (a subject whose appearance matches its surround
    # is never emptied).  Subject-fills-frame guard: one mode
    # covering >= border_fill_share of the strip AND matching
    # >= that share of survivors -> abstain (that mode may BE the
    # subject).  Raw maps are never modified; gates candidates only.
    if point_lab is not None and border_modes:
        _pl = np.asarray(point_lab, float)
        _modes = [(np.asarray(m[0], float).ravel(), float(m[1]))
                  for m in border_modes
                  if np.asarray(m[0], float).shape == (3,)]
        if _pl.shape == (n, 3) and _modes:
            _gate = float(cfg.border_app_gate)
            _dists = [np.sqrt(((_pl - _ml[None, :]) ** 2).sum(axis=1))
                      for _ml, _sh in _modes]
            _matches = np.zeros(n, bool)
            for _d in _dists:
                _matches |= _d <= _gate
            # [F4] enclosure-deep candidates are exempt from the
            # appearance rejection: torso points inside strong
            # enclosure must not be vetoed because the subject
            # touches the frame border and its colour became a
            # border mode (cat3 audit: 90/111 candidates rejected
            # at t15; border-strip chain px sit at enc~0.5 and
            # stay rejected).  Threshold >= 2.0 = legacy.
            _exempt_thr = float(getattr(cfg, "border_enc_exempt", 0.65))
            if point_enc is not None and _exempt_thr < 2.0:
                _pe = np.asarray(point_enc, float).ravel()
                if _pe.shape == (n,):
                    _exempt = _pe >= _exempt_thr
                    # [Stage B/M7] opt-in: exemption also requires
                    # connected-interior evidence when supplied.
                    if bool(getattr(cfg, "border_enc_connected",
                                    False)) \
                            and point_enc_conn is not None:
                        _pcn = np.asarray(point_enc_conn, bool).ravel()
                        if _pcn.shape == (n,):
                            _exempt = _exempt & _pcn
                    _matches = _matches & (~_exempt)
            _top = int(np.argmax([_sh for _ml, _sh in _modes]))
            _top_share = _modes[_top][1]
            _nsurv = max(int(keep.sum()), 1)
            _top_match_frac = float(
                (keep & (_dists[_top] <= _gate)).sum()) / _nsurv
            if (_top_share >= float(cfg.border_fill_share)
                    and _top_match_frac
                    >= float(cfg.border_fill_share)):
                info["border_app"] = "abstained_subject_fills_frame"
            else:
                _nonmatch = keep & ~_matches
                if int(_nonmatch.sum()) >= int(cfg.min_cluster_points):
                    info["n_border_app_rejected"] = \
                        int((keep & _matches).sum())
                    keep = _nonmatch
                    info["n_lab_ok"] = int(keep.sum())
                    info["border_app"] = "applied"
                else:
                    info["border_app"] = "applied_fallback_kept"
    if shape is not None:
        # [Build Z9.5 F8] positional border-strip rejection REMOVED
        # (was the appearance witness's fallback: it fired even
        # when border_modes was absent/applied, double-rejecting
        # border-touching subjects and polluting the CP4 witness
        # OFF/ON ablation -- OFF must mean NO border rule).  The
        # measured failure it guarded (cat1 t52 bottom-edge chain
        # winning cold-start dominance) is covered by the
        # appearance witness above: chain points sit on border-
        # strip pixels, so their Lab matches a dominant mode by
        # construction.  `shape` is retained for signature
        # compatibility (validated when supplied); the strip
        # fraction still scopes border_appearance_modes.
        shp = tuple(int(s) for s in shape)
        if len(shp) != 2:
            raise ValueError(f"shape must be (H, W), got {shape}")
    surv = pts[keep]
    info["n_survivors"] = int(len(surv))
    if len(surv) == 0:
        info["reason"] = "appearance_gate_empty"
        return np.zeros((0, 2), float), info

    # Single-linkage clustering (union-find; n is a place-web subset,
    # so the O(n^2) pairwise pass is bounded and deterministic).
    m = len(surv)
    parent = list(range(m))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    r2 = float(cfg.link_radius) ** 2
    d2 = ((surv[:, None, :] - surv[None, :, :]) ** 2).sum(axis=2)
    ii, jj = np.where(np.triu(d2 <= r2, k=1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    clusters: Dict[int, list] = {}
    for idx in range(m):
        clusters.setdefault(_find(idx), []).append(idx)
    groups = sorted(clusters.values(), key=lambda g: -len(g))
    info["n_clusters"] = int(len(groups))
    info["cluster_sizes"] = [int(len(g)) for g in groups]

    if belief_mask is not None:
        bm = np.asarray(belief_mask, bool)
        if bm.ndim != 2:
            raise ValueError(f"belief_mask must be 2D, got {bm.shape}")
        bh, bw = bm.shape
        xs = np.clip(np.round(surv[:, 0]).astype(int), 0, bw - 1)
        ys = np.clip(np.round(surv[:, 1]).astype(int), 0, bh - 1)
        inside = bm[ys, xs]
        # [Build Z7g] survivor-aligned evidence for cold
        # re-acquisition (step 5): cold flag, real pair cosine and
        # enclosure of the SURVIVING points only.
        _cold_surv = _ic[keep] if _ic is not None else None
        _pc_surv = np.asarray(pair_cos, float).ravel()[keep] \
            if pair_cos is not None else None
        _pe_surv = np.asarray(point_enc, float).ravel()[keep] \
            if point_enc is not None else None
        kept_idx: list = []
        for g in groups:
            if len(g) < int(cfg.min_cluster_points):
                continue
            _core_ok = float(inside[g].mean()) \
                >= float(cfg.core_frac_min)
            _cold_ok = False
            if _cold_surv is not None \
                    and float(_cold_surv[g].mean()) \
                    >= float(cfg.cold_reacq_frac):
                if _pc_surv is not None \
                        and float(np.median(_pc_surv[g])) \
                        >= float(cfg.cold_reacq_cos) \
                        and (_pe_surv is None
                             or float(np.median(_pe_surv[g]))
                             >= float(cfg.enc_min)):
                    _cold_ok = True
            if _core_ok or _cold_ok:
                kept_idx.extend(g)
                if _cold_ok and not _core_ok:
                    info["n_cold_reacquired_clusters"] = \
                        int(info["n_cold_reacquired_clusters"]) + 1
        info["n_cluster_kept"] = int(len(kept_idx))
        if _cold_surv is not None and kept_idx:
            info["n_cold_kept"] = int(_cold_surv[kept_idx].sum())
        if not kept_idx:
            info["reason"] = "no_core_cluster"
            return np.zeros((0, 2), float), info
    else:
        top = groups[0]
        #: [G5/CF-13] record the tie explicitly: two equal-size top
        #: clusters abstain by dominance tie (step 4), distinct from
        #: too-small / insufficient-share abstentions.
        info["equal_cluster_abstain"] = bool(
            len(groups) > 1 and len(groups[0]) == len(groups[1]))
        if len(top) < int(cfg.min_cluster_points) \
                or len(top) <= float(cfg.dominance_min) * m:
            info["reason"] = "no_dominant_cluster"
            return np.zeros((0, 2), float), info
        kept_idx = list(top)
        info["n_cluster_kept"] = int(len(kept_idx))
        if _ic is not None:
            info["n_cold_kept"] = int(_ic[keep][kept_idx].sum())

    if len(kept_idx) < int(cfg.min_kept_points):
        info["reason"] = "too_few_after_filter"
        return np.zeros((0, 2), float), info
    kept_idx.sort()
    out = surv[np.asarray(kept_idx, int)]
    info["kept"] = int(len(out))
    info["reason"] = "ok"
    # [Build Z8a.1 #5] actual kept seed points for x-ray sheets
    # (reporting only; distinct from the uniform place web).
    info["seed_points"] = [[float(x), float(y)] for x, y in
                           out.astype(np.float64)]
    return out.astype(np.float64), info
```

### `figure/figure.py:375-396` — def `lab_gate_trim`

```python
def lab_gate_trim(mask: np.ndarray, lab_img: Optional[np.ndarray],
                  proto_lab: Optional[np.ndarray], gate: float,
                  seeds_mask: np.ndarray) -> Optional[np.ndarray]:
    """[F4/S2] seed-connected Lab-gate trim of a grown mask:
    components of ``mask & (Lab dist to proto <= gate)`` that
    intersect the seed stamp survive.  Returns None when no
    prototype/lab evidence exists (caller falls back to the
    full mask); an all-False array when evidence exists but no
    seed-connected consistent pixel survives."""
    if proto_lab is None or lab_img is None:
        return None
    m = np.asarray(mask, bool)
    sm = np.asarray(seeds_mask, bool)
    dlab = np.sqrt(((np.asarray(lab_img, float)
                    - np.asarray(proto_lab, float)) ** 2).sum(axis=-1))
    cand = m & (dlab <= float(gate))
    cc, _nc = label(cand)
    keep = np.unique(cc[sm]) if sm.any() else np.zeros((0,), int)
    keep = keep[keep > 0]
    if not keep.size:
        return np.zeros_like(m)
    return np.isin(cc, keep)
```

### `figure/figure.py:2661-2738` — def `rasterize_depth_order`

```python
def rasterize_depth_order(cue, places, shape,
                          support_radius: Optional[float] = None
                          ) -> Optional[np.ndarray]:
    """Rasterize a dorsal ordinal-depth ``CueResult`` onto a signed
    [-1, 1] HxW map (+1 = near side of the ordinal edges).

    Returns None whenever the cue abstains (unobservable ego sign,
    inconsistent epipolar flow, too few static points, ...) -- the
    caller then passes ``depth_order=None`` and F abstains on the
    parallax cue honestly.  Place depths come from a weighted
    least-squares solve over the ordinal edges (near > far by the
    edge margin, weighted by edge confidence, weakly anchored at
    0), normalised by max |depth|; the dense map is the
    nearest-place (Voronoi) fill, lightly smoothed.  The result
    modulates ownership gain only -- it never labels the figure
    mask (``near != figure``)."""
    if cue is None or not getattr(cue, "observable", False):
        return None
    edges = getattr(cue, "ordinal_edges", ()) or ()
    plist = list(places) if places is not None else []
    if len(plist) < 2 or not edges:
        return None
    idx = {}
    anchors = []
    for i, p in enumerate(plist):
        pid = getattr(p, "place_id", None)
        if pid is None:
            return None
        idx[pid] = i
        anchors.append(tuple(map(float, p.anchor)))
    rows, rhs = [], []  # [G6] weights list dropped: built, never read
    for e in edges:
        ni = idx.get(getattr(e, "near_id", None))
        fi = idx.get(getattr(e, "far_id", None))
        if ni is None or fi is None or ni == fi:
            continue
        conf = float(getattr(e, "confidence", 0.5) or 0.0)
        margin = float(getattr(e, "margin", 0.0) or 0.0)
        w = max(conf, 1e-3)
        row = np.zeros(len(plist))
        row[ni] = w
        row[fi] = -w
        rows.append(row)
        rhs.append(w * margin)
    if not rows:
        return None
    A = np.vstack(rows + [0.05 * np.eye(len(plist))])
    b = np.array(rhs + [0.0] * len(plist))
    try:
        d, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    scale = float(np.abs(d).max()) if len(d) else 0.0
    if not np.isfinite(scale) or scale <= 1e-12:
        return None
    d = d / scale
    h, w = int(shape[0]), int(shape[1])
    seed = np.ones((h, w), bool)
    aval = np.zeros((h, w), float)
    used = np.zeros((h, w), bool)
    for (ax, ay), dv in zip(anchors, d):
        xi = int(np.clip(round(ax), 0, w - 1))
        yi = int(np.clip(round(ay), 0, h - 1))
        if not used[yi, xi]:
            seed[yi, xi] = False
            aval[yi, xi] = dv
            used[yi, xi] = True
    # [Build Z7f audit fix] the guard is "no place landed in-frame"
    # (nothing to rasterize), not "every pixel was landed on" --
    # the latter wrongly nulled dense-but-valid depth maps.
    if not used.any():
        return None
    _, inds = distance_transform_edt(seed, return_indices=True)
    out = aval[tuple(inds)]
    sigma = max(1.0, 0.35 * float(support_radius)) \
        if support_radius else 2.0
    out = gaussian_filter(out, sigma=sigma, mode="nearest")
    return np.clip(out, -1.0, 1.0).astype(np.float32)
```

### `figure/figure.py:399-410` — def `resolve_store_mask`

```python
def resolve_store_mask(mask: np.ndarray,
                       trim: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """[Audit fix S2] persist-store policy for a Lab-gate trim:
    no trim evidence (``trim is None``) -> the full mask; a
    non-empty trim -> the trim; an EMPTY trim (evidence existed,
    zero seed-connected Lab-consistent pixels) -> ``None`` --
    the caller must not store/publish the untrimmed grown mask
    (mirrors the temporal branch's ``_store_mask = None``)."""
    if trim is None:
        return np.asarray(mask, bool)
    t = np.asarray(trim, bool)
    return t if t.any() else None
```

### `figure/figure.py:310-322` — def `seeds_from_points`

```python
def seeds_from_points(points: Sequence[Tuple[float, float]],
                      shape: Tuple[int, int], radius: int = 2) -> np.ndarray:
    """Rasterise (x, y) seed points into a bool mask of small discs."""
    h, w = shape
    mask = np.zeros((h, w), bool)
    r = int(radius)
    for (x, y) in points:
        xi, yi = int(round(float(x))), int(round(float(y)))
        for yy in range(max(0, yi - r), min(h, yi + r + 1)):
            for xx in range(max(0, xi - r), min(w, xi + r + 1)):
                if (xx - xi) ** 2 + (yy - yi) ** 2 <= r * r:
                    mask[yy, xx] = True
    return mask
```

### `figure/figure.py:349-372` — def `strong_typed_wall`

```python
def strong_typed_wall(layers, strength_norm: float = 2.0) -> np.ndarray:
    """Strong typed-wall mask (MULTI | TEXTURE_ONLY at strength >=
    ``strength_norm``, shadow < 0.5) reading the UNSUPPRESSED
    typing (``cause_raw`` / ``strength_raw``) when consensus
    exported it, falling back to ``cause`` / ``strength`` -- the
    identical evidence build_figure's in-loop wall gate reads,
    shadow term included ([Stage A/M2]: a cast-shadow edge is
    shading, not a surface wall; the in-loop gate has always
    required ``_shadow < 0.5``).  [Stage1/N2] Stamp-clip callers
    must use this: the ridge-assigned typing can demote/suppress
    walls the raw typing carries."""
    _cause = np.asarray(layers.cause_raw
                        if getattr(layers, 'cause_raw', None) is not None
                        else layers.cause)
    _strength = np.asarray(
        layers.strength_raw
        if getattr(layers, 'strength_raw', None) is not None
        else layers.strength, float)
    _shadow = getattr(layers, 'shadow', None)
    _shadow_ok = (np.asarray(_shadow, float) < 0.5
                  if _shadow is not None else True)
    return ((_cause == CAUSE_MULTI)
            | (_cause == CAUSE_TEXTURE_ONLY)) \
        & (_strength >= float(strength_norm)) & _shadow_ok
```

### `figure/figure.py:413-427` — def `trim_prototype`

```python
def trim_prototype(persist_lab: Optional[np.ndarray],
                   cold_median_lab: Optional[np.ndarray]
                   ) -> Optional[np.ndarray]:
    """[Stage1/N4] prototype for the corroborated-store Lab trim:
    the frozen persist prototype when present; on the FIRST pop
    (``persist.lab is None``) the cold-kept-point median Lab that
    ``persist.store(lab_points=...)`` is about to install, so a
    first-pop spill is trimmed against the very prototype that
    will gate future frames instead of entering belief memory
    untrimmed."""
    if persist_lab is not None:
        return np.asarray(persist_lab, float)
    if cold_median_lab is not None:
        return np.asarray(cold_median_lab, float)
    return None
```

### `fixed_features/keypoints.py:801-835` — def `as_detections`

```python
def as_detections(image: Any, t: int = 0, **kw: Any) -> Tuple[List[Any], Dict[Any, Tuple[float, float, float]]]:
    """(detections, anchor -> position) for one image.

    The position map is the part that makes the writer real: the binder looks a
    node's position up by its anchor, so every keypoint hands it its own
    sub-pixel (x, y) with z = 0.
    """
    from contracts.types import Detection
    pts = detect(image, **kw)
    dets: List[Any] = []
    pos: Dict[Any, Tuple[float, float, float]] = {}
    # [M38 / F6] z IS A SALIENCE, SO IT MUST BE ON ONE SCALE.  `z = p.resp` handed the binder a
    # Harris response (order 1e-2), a LoG magnitude (order 1e1) and a gradient magnitude (order
    # 1e-1) as if they were the same quantity: a blob outranked every corner by three orders of
    # magnitude for no reason but its units.  Each kind is divided by its own maximum, so z is the
    # detection's strength RELATIVE TO ITS OWN KIND and a cross-kind comparison is meaningful.
    _zmax: Dict[str, float] = {}
    for _p in pts:
        _zmax[_p.kind] = max(_zmax.get(_p.kind, 0.0), abs(float(_p.resp)))
    for i, p in enumerate(pts):
        a = anchor_of(p, i)
        pos[a] = (float(p.x), float(p.y), 0.0)
        _m = _zmax.get(p.kind, 0.0)
        _z = (abs(float(p.resp)) / _m) if _m > 0.0 else 0.0
        d = Detection(k=LENS_OF_KIND.get(p.kind, "Keypoint"),
                      source_layer=0, scale=0, sigma=signature_of(p),
                      alpha=a, z=float(_z), t=int(t), rho=())
        # The detection's own measured place, so the writer fix carries it even
        # if the map lookup is bypassed by a caller.
        object.__setattr__(d, "_place_pos", (float(p.x), float(p.y)))
        # [L11] the anisotropy side-car (not identity: see
        # core/types.py `_kp_aniso`), for opt-in anisotropic consumers.
        object.__setattr__(d, "_kp_aniso", aniso_meta_of(p))
        dets.append(d)
    return dets, pos
```

### `fixed_features/local_difference.py:190-197` — class `DenseField`

```python
class DenseField:
    """The field of one image: its nodes plus the maps they were read from."""

    nodes: Tuple[DenseNode, ...]
    #: per-scale (activity, energy, coherence) maps, for the measurements in
    #: `coverage`/`stability` and for a test that wants to look at the field.
    maps: Dict[str, Any] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)
```

### `geometry_3d/camera_adapter.py:44-64` — def `validate_rotation`

```python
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
```

### `geometry_3d/verify3d.py:581-614` — def `cloud_depth_order_edges`

```python
def cloud_depth_order_edges(points_by_id, pin_pairs, *, pose=None,
                            min_dz: float = 0.0):
    """LIVE depth-order edges from triangulated cloud depth differences.

    ``pin_pairs``: iterable of (pin_a, pin_b) candidate adjacencies
    (e.g. neighbouring pins in an enrolled view).  For each pair present
    in ``points_by_id`` the NEARER pin is the one with smaller camera z
    under ``pose`` when a pose is supplied (pose-transported ordering:
    the enrolled view nearest the query supplies the ordering, which is
    then tested under the fitted query pose); with ``pose=None`` the
    canonical cloud z orders the pair.  Pairs with |dz| <= ``min_dz``
    are dropped as uninformative.  Returns [(near_id, far_id), ...] in
    deterministic (sorted-pair) order.  This replaces the Build I eval's
    dorsal-``analyze`` edges, which were vacuous ([0, 0]) because
    ``lift_places_3d`` without camera motion yields no observable depths.
    """
    pairs = sorted({(a, b) if a <= b else (b, a) for a, b in pin_pairs})
    usable = [(a, b) for a, b in pairs
              if a in points_by_id and b in points_by_id and a != b]
    if not usable:
        return []
    if pose is not None:
        _, z = predict_points(pose, [points_by_id[a] for a, _ in usable])
        _, zb = predict_points(pose, [points_by_id[b] for _, b in usable])
        dz = np.asarray(z) - np.asarray(zb)
    else:
        dz = np.array([float(points_by_id[a][2])
                       - float(points_by_id[b][2]) for a, b in usable])
    out = []
    for (a, b), d in zip(usable, dz):
        if abs(float(d)) <= float(min_dz):
            continue
        out.append((a, b) if d < 0 else (b, a))
    return out
```

### `geometry_3d/verify3d.py:617-629` — def `depth_order_agreement`

```python
def depth_order_agreement(pose: OrthographicPose, points_by_id,
                          edges) -> Tuple[int, int]:
    """(agreements, total) over ``(near_id, far_id)`` edges: the near
    pin must project strictly in front (smaller camera z)."""
    pairs = [(a, b) for a, b in edges
             if a in points_by_id and b in points_by_id]
    near = [a for a, _ in pairs]
    far = [b for _, b in pairs]
    if not near:
        return (0, 0)
    _, z = predict_points(pose, [points_by_id[k] for k in near])
    _, zf = predict_points(pose, [points_by_id[k] for k in far])
    return (int((np.asarray(z) < np.asarray(zf)).sum()), len(near))
```

### `geometry_3d/verify3d.py:532-557` — def `planar_twin`

```python
def planar_twin(pose: OrthographicPose, points3d) -> OrthographicPose:
    """Proper-SO(3) depth-sign twin (det = +1) of ``pose`` for a
    (near-)planar cloud [Build S / A1]: reflect rows 0-1 across the
    cloud plane (their plane-normal components flip sign), rebuild
    row 3 as u1 x u2, and shift t so the cloud centroid projects
    identically.  Projects identically on the cloud plane; off-plane
    it is the other +-tilt twin.  Exact involution.  Unlike
    :func:`flipped_pose` (det = -1) this twin is a valid rotation
    and may be returned as a pose."""
    X = np.asarray(points3d, dtype=float)
    R = np.asarray(pose.R, dtype=float)
    t = np.asarray(pose.t, dtype=float)
    xm = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - xm)
    n = Vt[2]
    H = np.eye(3) - 2.0 * np.outer(n, n)
    rows = R[:2] @ H
    u1 = rows[0] / float(np.linalg.norm(rows[0]))
    w = rows[1] - float(rows[1] @ u1) * u1
    u2 = w / float(np.linalg.norm(w))
    Rp = np.array([u1, u2, np.cross(u1, u2)])
    tp = t + pose.scale * (R[:2] @ xm - Rp[:2] @ xm)
    out = OrthographicPose(R=tuple(tuple(map(float, r)) for r in Rp),
                           t=tuple(map(float, tp)), scale=pose.scale)
    assert abs(out.det - 1.0) < 1e-9
    return out
```

### `geometry_3d/verify3d.py:673-784` — def `verify_cloud`

```python
def verify_cloud(cloud, correspondences, query_pm=None, *, dustbin_llr=None,
                 scale=None,
                 visibility_radius_px=None, gate_px=None,
                 accept_median_px: float = 2.0, min_correspondences: int = 4,
                 min_visible_fraction: float = 0.5,
                 pose_huber_px: Optional[float] = None,
                 depth_order_edges: Sequence = ()):
    """Verify a gallery cloud against a query view.

    ``cloud``: pin_id -> (x, y, z) (canonical ref frame) or (pin_id, xyz)
    pairs.  ``correspondences``: pin_id -> query anchor (x, y), OR
    pin_id -> query place_id when ``query_pm`` is supplied (anchors are
    resolved from it).  ``dustbin_llr``: optional calibrated curve;
    matched pins score ``LLR(pair_q)``, unmatched penalties use
    ``LLR(0)`` (visibility-conditioned only when the opt-in flag is on).
    """
    ids, X = _cloud_arrays(cloud)
    by_id = {pid: X[i] for i, pid in enumerate(ids)}
    if query_pm is not None:
        anchors = {p.place_id: p.anchor for p in query_pm.places}
        corr = {k: anchors[v] for k, v in correspondences.items()
                if k in by_id and v in anchors}
    else:
        corr = {k: v for k, v in correspondences.items() if k in by_id}
    if gate_px is None:
        gate_px = float(max(1.0, 0.25 * (X.max() - X.min())))
    if not (math.isfinite(gate_px) and gate_px > 0
            and math.isfinite(accept_median_px) and accept_median_px >= 0
            and isinstance(min_correspondences, int)
            and min_correspondences >= 4
            and 0.0 <= min_visible_fraction <= 1.0):
        raise ValueError("invalid verification controls")
    if len(corr) < min_correspondences:
        return VerificationResult(
            False, None, (), None, len(ids), len(corr),
            tuple([True] * len(ids)), len(ids), 0, len(ids), 0, -math.inf,
            (0, 0), (0, 0), "too_few_correspondences")
    paired_ids = [pid for pid in ids if pid in corr]
    Xp = np.array([by_id[pid] for pid in paired_ids], dtype=float)
    xp = np.array([corr[pid] for pid in paired_ids], dtype=float)
    try:
        pose = estimate_orthographic_pose(
            Xp, xp, scale=scale,
            depth_order_edges=(list(depth_order_edges)
                               if depth_order_edges else None),
            points_by_id=by_id,
            **({} if pose_huber_px is None
               else {"huber_px": float(pose_huber_px)}))
    except ValueError as exc:
        return VerificationResult(
            False, None, (), None, len(ids), len(corr),
            tuple([True] * len(ids)), len(ids), 0, len(ids), 0, -math.inf,
            (0, 0), (0, 0), "pose_failed:%s" % exc)
    xy_pred, _ = pose.project(Xp)
    residuals = np.linalg.norm(xp - xy_pred, axis=1)
    xy_all, z_all = pose.project(X)
    # [Build Z9.5 F12 / Part 4] pin footprint radius: half the median
    # nearest-neighbour spacing of the PROJECTED pins (pose-scale
    # consistent by construction) when the caller supplies none.
    # (radius None previously disabled occlusion modelling entirely;
    # the dustbin is now unconditional, so the radius is derived.)
    _vis_radius = visibility_radius_px
    if _vis_radius is None and len(xy_all) > 1:
        _d2 = ((xy_all[:, None, :] - xy_all[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(_d2, np.inf)
        _nn = np.sqrt(_d2.min(axis=1))
        _vis_radius = 0.5 * float(np.median(_nn))
    visible = predict_visible(xy_all, z_all, radius_px=_vis_radius)
    matched = np.array([pid in corr for pid in ids])
    vis_matched = int((visible & matched).sum())
    vis_unmatched = int((visible & ~matched).sum())
    occ_unmatched = int((~visible & ~matched).sum())
    agree = depth_order_agreement(pose, by_id, depth_order_edges)
    agree_flip = depth_order_agreement(flipped_pose(pose), by_id,
                                       depth_order_edges)

    def _llr(q):
        return float(dustbin_llr.score(q)) if dustbin_llr is not None \
            else None

    score = 0.0
    for r in residuals:
        q = min(1.0, max(0.0, 1.0 - float(r) / gate_px))
        v = _llr(q)
        score += v if v is not None else -float(r)
    penalty = _llr(0.0)
    if penalty is None:
        penalty = -float(gate_px)
    score += penalty * vis_unmatched
    # [Part 4] occluded unmatched pins abstain (no penalty) -- sole path.
    median_resid = float(np.median(residuals))
    frac = vis_matched / max(1, int(visible.sum()))
    #: [Build O] coherent depth_order use: reject only GENUINE gross
    #: inversions -- enough edges to mean something AND strictly
    #: fewer agreements than the flipped twin (agree < agree_flip).
    #: Uninformative depth order (few/no edges, ties) never rejects;
    #: the empty-edges path is unchanged (agree total 0).
    _depth_inverted = bool(
        depth_order_edges and agree[1] >= DEPTH_ORDER_MIN_TOTAL
        and agree[0] < agree_flip[0])
    accepted = bool(median_resid <= accept_median_px
                    and vis_matched >= min_correspondences
                    and frac >= min_visible_fraction
                    and not _depth_inverted)
    _reason = ("depth_order_inverted" if _depth_inverted
               else ("ok" if accepted else "rejected"))
    return VerificationResult(
        accepted, pose, tuple(map(float, residuals)), median_resid,
        len(ids), len(corr), tuple(bool(v) for v in visible),
        int(visible.sum()), vis_matched, vis_unmatched, occ_unmatched,
        float(score), agree, agree_flip,
        _reason)
```

### `motion_ego_rigidity/accumulate.py:4-57` — class `Evidence`

```python
class Evidence:
    """score(part_id, {track_id: quality}) -> {object_id: llr or None}.
    Your scorer applies model_prior and condition_confidence, once."""

    def __init__(self, score):
        self.score, self.log = score, []
        # [Build W] finalized segments archived by _reinit: entries
        # already scored into a dead segment stay countable in
        # totals() forever (they were real observations), while the
        # live log restarts clean with the new segment.  Entries are
        # MOVED (never copied), so archive + log always partition
        # the full history -- no double-counting across reinit.
        self.archive = []

    def __call__(self, part_id, bin_key, info, place_map=None):
        # [Build V] place_map is forwarded only when explicitly
        # supplied (split-keyframe replay scoring a masked per-child
        # map); legacy 2-arg scorers and callers are untouched.
        _kw = {} if place_map is None else {"place_map": place_map}
        for obj, llr in self.score(part_id, info, **_kw).items():
            if llr is not None and np.isfinite(llr):
                self.log.append((part_id, bin_key, obj, float(llr)))

    @property
    def n_total(self):
        """Entries across archived segments + the live segment."""
        return len(self.archive) + len(self.log)

    def totals(self):
        out = {}
        for _, _, obj, llr in self.archive + self.log:
            out[obj] = out.get(obj, 0.0) + llr
        return out

    def archive_segment(self):
        """Finalize the live segment across a tracking reinit
        [Build W]: move (not copy) log entries into the archive so
        totals() keeps them while the new segment starts empty.
        Archived entries are immutable from here on -- drop_part
        prunes only the live log, so recycled part ids after a
        reinit can never delete or double-count a dead segment's
        evidence."""
        if self.log:
            self.archive.extend(self.log)
            self.log = []

    def drop_part(self, part_id):          # before re-slicing after a split
        # Live segment only: archived (finalized) entries belong to
        # dead segments and must survive part-id recycling [Build W].
        self.log = [e for e in self.log if e[0] != part_id]

    def reset(self):
        self.log.clear()
        self.archive.clear()
```

### `motion_ego_rigidity/deform.py:108-397` — class `DeformGraph`

```python
class DeformGraph:
    def __init__(self, projector, sigma_px=1.0, spacing_frac=0.4, k_skin=3, knn=4,
                 sigma_edge=0.05, sigma_rot=0.1, sigma_move=0.2,
                 cut=0.25, join=0.08, k_frames=5):
        self.proj, self.sigma_px = projector, sigma_px
        self.frac, self.k_skin, self.knn = spacing_frac, k_skin, knn
        self.se, self.sr, self.sm = sigma_edge, sigma_rot, sigma_move
        self.cut, self.join, self.k_frames = cut, join, k_frames
        self.G = None

    def build(self, points):
        """Start an anchor epoch. Node layout and scales are frozen until the next build."""
        ids = sorted(points, key=str)
        X = np.array([points[i] for i in ids], float)
        if len(X) < 2 or not np.isfinite(X).all():
            raise ValueError("need >=2 points with real 3D positions")
        r = np.linalg.norm(X - X.mean(0), axis=1)
        self.spacing = self.frac * max(r.max(), 1e-9)
        sel = [int(r.argmax())]
        d = np.linalg.norm(X - X[sel[0]], axis=1)
        while d.max() > self.spacing:                 # farthest point sampling
            sel.append(int(d.argmax()))
            d = np.minimum(d, np.linalg.norm(X - X[sel[-1]], axis=1))
        self.G, self.Q = X[sel].copy(), X[sel].copy()
        self.R = np.tile(np.eye(3), (len(sel), 1, 1))
        self.rest = dict(zip(ids, X))
        self.cut_set, self.count = set(), {}
        self._reskin()

    def add(self, pid, X_cam):
        """Newborn attaches by CURRENT-frame (Q) distance -- see
        [Build Q] note: nearest control node a = argmin ||Q - X_cam||
        in the CURRENT deformed frame; rest position is
        G[a] + R[a]^T (X - Q[a]).  A new control node is born only
        if that rest position is > spacing from every existing
        node.  After a hinge tear (cut_set), a newborn near the
        tear therefore attaches to whichever side is currently
        nearest in the camera frame, which need not be its
        rest-space neighbour; add() before tearing (or accept the
        camera-frame semantics).  Edge cases verified in
        tests/test_build_q.py: M == 1 (single control node, no
        edges) steps/predicts cleanly; len(E) == 0 (all edges cut)
        degrades to prior-only motion for unsupported nodes.
        """
        X = np.asarray(X_cam, float)
        if self.G is None or not np.isfinite(X).all():
            raise ValueError("build first; newborns need a real 3D position")
        a = int(np.linalg.norm(self.Q - X, axis=1).argmin())
        rest = self.G[a] + self.R[a].T @ (X - self.Q[a])
        self.rest[pid] = rest
        if np.linalg.norm(self.G - rest, axis=1).min() > self.spacing:
            self.G = np.vstack([self.G, rest])
            self.Q = np.vstack([self.Q, X])
            self.R = np.concatenate([self.R, self.R[a:a + 1]])
        self._reskin()

    def remove(self, ids):
        for p in ids:
            self.rest.pop(p, None)
        self._reskin()

    def predict(self, R, t):
        self.Q = self.Q @ R.T + t
        self.R = R @ self.R

    def cut_by_labels(self, labels):
        """[L15a] Instant, label-driven cuts.  ``labels`` maps track
        id -> split label (e.g. 0/1 from a confirmed rigidity split).
        Each labeled track votes for its primary control node
        ``I[n, 0]`` (fallback: its highest-W skin entry when that
        weight is zero).  [L15a audit fix] a node that received
        ZERO primary votes additionally collects fallback votes
        from labeled tracks whose skin weight ``W[n, k] > 0.1`` at
        that node -- primary voters are never diluted.  A node's
        label is the STRICT majority of its votes; a 50/50 node
        (or a still-voteless node) abstains.
        Every candidate edge whose endpoints carry differing strict
        labels joins ``cut_set`` immediately (counters reset to 0)
        and ``_reskin()`` runs once if anything was added.  The
        strain-hysteresis join path in :meth:`step` is untouched:
        a cut added here rejoins only through that same hysteresis.

        Returns the number of edges NEWLY added to ``cut_set``
        (0 when the graph is unbuilt/degenerate or labels empty).
        """
        if self.G is None or len(self.G) <= 1 or not labels:
            return 0
        ids = getattr(self, "ids", None)
        if not ids:
            return 0
        votes = {}
        for n, pid in enumerate(ids):
            if pid not in labels:
                continue
            wrow = self.W[n]
            if float(wrow[0]) > 0.0:
                node = int(self.I[n, 0])
            else:
                # Highest-W fallback among this track's skin entries.
                if not np.isfinite(wrow).any() or float(wrow.max()) <= 0.0:
                    continue
                node = int(self.I[n, int(np.argmax(wrow))])
            if not (0 <= node < len(self.G)):
                continue
            votes.setdefault(node, {}).setdefault(
                labels[pid], 0)
            votes[node][labels[pid]] += 1
        # [L15a audit fix] fallback votes for voteless nodes only:
        # strong skin entries (W > 0.1) of labeled tracks whose
        # primary node is elsewhere still evidence this node's
        # allegiance, without diluting nodes that have primaries.
        # (The primary-voted set is snapshotted first: fallback
        # votes accumulate into `votes` itself.)
        _primary_nodes = set(votes)
        for n, pid in enumerate(ids):
            if pid not in labels:
                continue
            wrow = self.W[n]
            for k in range(wrow.shape[0]):
                if float(wrow[k]) <= 0.1:
                    continue
                node = int(self.I[n, k])
                if not (0 <= node < len(self.G)) \
                        or node in _primary_nodes:
                    continue
                votes.setdefault(node, {}).setdefault(
                    labels[pid], 0)
                votes[node][labels[pid]] += 1
        node_label = {}
        for node, counts in votes.items():
            total = sum(counts.values())
            lab, cnt = max(counts.items(), key=lambda kv: kv[1])
            if cnt * 2 > total:      # strict majority; 50/50 abstains
                node_label[node] = lab
        added = 0
        for e in self._pairs():
            i, j = e
            if i not in node_label or j not in node_label:
                continue
            if node_label[i] == node_label[j]:
                continue
            self.count[e] = 0
            if e not in self.cut_set:
                self.cut_set.add(e)
                added += 1
        if added:
            self._reskin()
        return added

    def _pairs(self):
        """Candidate edges: kNN in REST space."""
        M = len(self.G)
        d = np.linalg.norm(self.G[:, None] - self.G[None], axis=2)
        nb = np.argsort(d, axis=1)[:, 1:self.knn + 1]
        return sorted({tuple(sorted((a, int(b)))) for a in range(M) for b in nb[a]})

    def _edges(self):
        return np.array([e for e in self._pairs() if e not in self.cut_set], int).reshape(-1, 2)

    def _reskin(self):
        M, E = len(self.G), self._edges()
        A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(M, M))
        label = connected_components(A, directed=False)[1]
        self.ids = list(self.rest)
        K = min(self.k_skin, M)
        self.I = np.zeros((len(self.ids), K), int)
        self.W = np.zeros((len(self.ids), K))
        for n, pid in enumerate(self.ids):
            d = np.linalg.norm(self.G - self.rest[pid], axis=1)
            comp = np.flatnonzero(label == label[d.argmin()])
            near = comp[np.argsort(d[comp])][:K]
            w = np.exp(-(d[near] / self.spacing) ** 2) + 1e-12
            self.I[n, :len(near)] = near
            self.W[n, :len(near)] = w / w.sum()

    def _points(self, R, Q, rows):
        X = np.array([self.rest[self.ids[n]] for n in rows]).reshape(-1, 3)
        I = self.I[rows]
        Y = np.einsum("nkij,nkj->nki", R[I], X[:, None] - self.G[I]) + Q[I]
        return (Y * self.W[rows][..., None]).sum(1)

    def positions(self):
        rows = np.arange(len(self.ids))
        return dict(zip(self.ids, self._points(self.R, self.Q, rows)))

    def step(self, obs, aniso_meta=None):
        """obs: {id: (uv, weight)}. Returns (positions, info).

        [L11; Part 4 sole path] ``aniso_meta`` maps track id ->
        ``(theta, var_across, var_along, dim)`` (see
        :func:`_aniso_params`).  When metadata is supplied the
        per-observation data residual is projected onto the
        keypoint's (normal, tangent) axes and scaled by
        ``(sigma_n, sigma_t)`` -- still exactly 2 residual rows per
        observation, so the sparsity pattern ``S`` below is unchanged.
        Missing/invalid metadata falls back to the isotropic row for
        that observation.  (The ``enable_anisotropic_kp`` flag is
        deleted; meta presence is the switch.)"""
        # [p6ext audit] the weight must be finite too: an inf/nan
        # weight passed `> 0` and poisoned the sqrt-weighted solve.
        o = np.array([n for n, p in enumerate(self.ids) if p in obs and obs[p][1] > 0
                      and np.isfinite(obs[p][1])
                      and np.isfinite(obs[p][0]).all()], int)
        if len(o) == 0:
            return self.positions(), dict(n_obs=0, prior_driven_frac=1.0)
        uv = np.array([obs[self.ids[n]][0] for n in o], float)
        sw = np.sqrt([obs[self.ids[n]][1] for n in o])[:, None]
        M, G, Q0, R0 = len(self.G), self.G, self.Q.copy(), self.R.copy()
        E = self._edges()
        a, b = E[:, 0], E[:, 1]
        length = np.maximum(np.linalg.norm(G[a] - G[b], axis=1), 1e-9)

        def unpack(x):
            x = x.reshape(M, 6)
            return Rotation.from_rotvec(x[:, :3]).as_matrix() @ R0, Q0 + x[:, 3:], x

        def arap(R, Q, i, j):
            return np.einsum("eij,ej->ei", R[i], G[j] - G[i]) - (Q[j] - Q[i])

        # [L11] per-observation anisotropy params (None = isotropic row).
        _aniso = [None] * len(o)
        if aniso_meta:  # [Part 4] meta presence is the switch
            for r, n in enumerate(o):
                _aniso[r] = _aniso_params(aniso_meta.get(self.ids[n]),
                                          self.sigma_px)
        _use_aniso = any(p is not None for p in _aniso)

        def residual(x):
            R, Q, d = unpack(x)
            _res = self.proj.project(self._points(R, Q, o)) - uv
            if _use_aniso:
                _data = np.empty_like(_res)
                for r, _p in enumerate(_aniso):
                    _w = float(sw[r, 0])
                    if _p is None:
                        _data[r] = _res[r] * _w / self.sigma_px
                    else:
                        (_nx, _ny), (_tx, _ty), _sn, _st = _p
                        _data[r, 0] = (_res[r, 0] * _nx
                                       + _res[r, 1] * _ny) * _w / _sn
                        _data[r, 1] = (_res[r, 0] * _tx
                                       + _res[r, 1] * _ty) * _w / _st
                out = [_data.ravel()]
            else:
                out = [(_res * sw / self.sigma_px).ravel()]
            if len(E):
                s = (self.se * length)[:, None]
                rot = Rotation.from_matrix(R[a].transpose(0, 2, 1) @ R[b]).as_rotvec()
                out.append(np.hstack([arap(R, Q, a, b) / s, arap(R, Q, b, a) / s,
                                      rot / self.sr]).ravel())
            out.append(np.hstack([d[:, :3] / self.sr, d[:, 3:] / (self.sm * self.spacing)]).ravel())
            return np.concatenate(out)

        S = lil_matrix((2 * len(o) + 9 * len(E) + 6 * M, 6 * M), dtype=int)
        for r, n in enumerate(o):
            for q in self.I[n][self.W[n] > 0]:
                S[2 * r:2 * r + 2, 6 * q:6 * q + 6] = 1
        base = 2 * len(o)
        for r, e in enumerate(E):
            for q in e:
                S[base + 9 * r:base + 9 * r + 9, 6 * q:6 * q + 6] = 1
        base += 9 * len(E)
        for q in range(M):
            S[base + 6 * q:base + 6 * q + 6, 6 * q:6 * q + 6] = 1

        sol = least_squares(residual, np.zeros(6 * M), jac_sparsity=S, loss="huber",
                            f_scale=1.5, max_nfev=25)
        self.R, self.Q, _ = unpack(sol.x)

        support = np.zeros(M, int)
        for n in o:
            support[self.I[n][self.W[n] > 0.1]] += 1
        changed = False
        for e in self._pairs():
            i, j = e
            if not (support[i] and support[j]):
                continue                                  # unobserved: counter frozen
            ln = max(np.linalg.norm(G[i] - G[j]), 1e-9)
            strain = max(np.linalg.norm(arap(self.R, self.Q, [i], [j])),
                         np.linalg.norm(arap(self.R, self.Q, [j], [i]))) / ln
            flip = strain < self.join if e in self.cut_set else strain > self.cut
            self.count[e] = self.count.get(e, 0) + 1 if flip else 0
            if self.count[e] >= self.k_frames:
                self.cut_set ^= {e}
                self.count[e] = 0
                changed = True
        if changed:
            self._reskin()
        return self.positions(), dict(n_obs=len(o),
                                      prior_driven_frac=float((support < 3).mean()))
```

### `motion_ego_rigidity/deform.py:82-105` — def `fit_similarity_2d`

```python
def fit_similarity_2d(src, dst, w=None):
    """dst ~ s R src + t, or None if degenerate."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    if len(src) < 2 or w.sum() <= 0:
        return None
    w = w / w.sum()
    a, b = w @ src, w @ dst
    X, Y = src - a, dst - b
    var = w @ (X ** 2).sum(1)
    if var < 1e-12:
        return None
    # [Build Z9.5 F19] degenerate collapsed dst (all points equal)
    # carries no similarity: s would be 0 and every prediction
    # collapses onto the dst centroid, poisoning pred_xy.
    if float((Y ** 2).sum()) < 1e-12:
        return None
    U, S, Vt = np.linalg.svd((Y * w[:, None]).T @ X)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / var
    if not np.isfinite(s) or float(s) <= 1e-6:
        return None
    return s, R, b - s * R @ a
```

### `motion_ego_rigidity/ego.py:56-60` — class `EgoRegime`

```python
class EgoRegime(Enum):
    STATIC = 1
    PLANAR_2D = 2
    TRANSLATION_PARALLAX = 3
    UNOBSERVABLE = 4
```

### `motion_ego_rigidity/ego.py:6-8` — def `_spread`

```python
def _spread(p, wh, grid=3, cells=4):
    c = np.clip((p / np.asarray(wh) * grid).astype(int), 0, grid - 1)
    return len({tuple(x) for x in c}) >= cells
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

### `motion_ego_rigidity/ego.py:11-46` — def `estimate_ego`

```python
def estimate_ego(prev, cur, background, image_wh, noise=0.35, min_n=12,
                 min_frac=0.3, iters=100, seed=0):
    """Returns ('static'|'moving'|'unobservable', (s,R,t) or None)."""
    ok = background & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    none = ("unobservable", None)
    if len(p) < min_n or not _spread(p, image_wh):
        return none

    def good(m):
        return m.sum() >= min_n and m.mean() >= min_frac and _spread(p[m], image_wh)

    mag = np.linalg.norm(c - p, axis=1)
    if np.median(mag) < noise:
        return ("static", (1.0, np.eye(2), np.zeros(2))) if good(mag <= 3 * noise) else none

    def inliers(T):
        s, R, t = T
        return np.linalg.norm(s * p @ R.T + t - c, axis=1) <= 3 * noise

    rng, best = np.random.default_rng(seed), np.zeros(len(p), bool)
    for _ in range(iters):
        i = rng.choice(len(p), 2, replace=False)
        T = fit_similarity_2d(p[i], c[i])
        if T is not None and 0.5 < T[0] < 2 and inliers(T).sum() > best.sum():
            best = inliers(T)
    if not good(best):
        return none
    T = fit_similarity_2d(p[best], c[best])
    if T is None or not good(inliers(T)):
        return none
    s, R, t = T
    q = p[inliers(T)]
    if np.median(np.linalg.norm(s * q @ R.T + t - q, axis=1)) < noise:
        return none
    return "moving", T
```

### `motion_ego_rigidity/ego_cohort.py:13-27` — def `_ego_similarity_2d`

```python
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
```

### `motion_ego_rigidity/ego_cohort.py:30-38` — def `_epoch_order`

```python
def _epoch_order(e):
    """[Phase A3d] numeric-aware epoch ordering: numeric epochs
    (and numeric strings) order by VALUE (2 < 10 -- the lexical
    str() order sorts "10" < "2"); non-numeric labels sort
    lexically after all numeric ones."""
    try:
        return (0, float(e), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(e))
```

### `motion_ego_rigidity/ego_cohort.py:41-83` — def `_founding_cohort`

```python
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
```

### `motion_ego_rigidity/keyframe.py:140-142` — class `AnchorResult`

```python
class AnchorResult:
    status: Status
    anchored_ids: tuple = ()
```

### `motion_ego_rigidity/keyframe.py:175-269` — class `KeyframeController`

```python
class KeyframeController:
    def __init__(self, ports, sigma_px, patch_radius, P0=None, tau_res=1.0, tau_mi=0.5,
                 min_parallax=np.radians(2), cooldown=3, max_reject=5):
        self.ports, self.sigma = ports, sigma_px
        self.P0 = np.eye(6) if P0 is None else P0
        self.tau_res, self.tau_mi = tau_res, tau_mi
        self.min_parallax, self.cooldown, self.max_reject = min_parallax, cooldown, max_reject
        self.bins, self.patches = ViewBins(), PatchMap(patch_radius)
        self.ledger, self.life, self.live = NoveltyLedger(), Lifecycle(), Liveness()
        self.reset()

    def reset(self):
        for x in (self.bins, self.patches, self.ledger, self.live):
            x.reset()
        self.life = Lifecycle(self.life.ttl)
        self.drift, self.pose, self.wait, self.rejects = {}, {}, {}, {}

    def _patch_info(self, o):
        info, members = {}, {}
        for pid, q in o.info.items():
            if pid in o.canon:
                k = self.patches.key(o.part_id, o.canon[pid])
                if k is not None and np.isfinite(q):
                    info[k] = max(q, info.get(k, 0.0))
                    members.setdefault(k, []).append(pid)
        return info, members

    def step(self, parts):
        tracked = {p for o in parts for p in o.info}
        gone = self.life.tick(tracked)
        for d in self.drift.values():
            d.forget(gone)

        for o in parts:
            p = o.part_id
            for pid in o.info:
                if pid not in self.life.state:
                    self.life.born(pid, o.parents.get(pid))
            key, settled = None, False
            if o.R_cam_part is not None and o.c_cam is not None:
                key, settled = self.bins.observe(p, o.R_cam_part, o.c_cam, o.ref_dist)
            drift = self.drift.setdefault(p, Drift())
            pose = self.pose.setdefault(p, PoseInfo(self.P0))
            info, members = self._patch_info(o)
            novel = self.ledger.novel(p, key, info) if settled else set()

            reasons = []
            _dres = getattr(o, "drift_residual_px", None)
            if drift.update(_dres if _dres is not None
                            else o.residual_px) >= self.tau_res * self.sigma:
                reasons.append("drift")
            if pose.mi(o.J_new, self.sigma) >= self.tau_mi:
                reasons.append("information")
            if novel:
                reasons.append("novel_view")
            if self.wait.get(p, 0) > 0:
                self.wait[p] -= 1
                continue
            if not reasons:
                continue

            res = self.ports.anchor(o, reasons, o.parallax_rad >= self.min_parallax)
            if res.status is Status.ACCEPTED:
                self.rejects[p] = 0
                self.life.anchor(res.anchored_ids)
                drift.m.clear()
                pose.commit(o.J_new, self.sigma)
                if novel:
                    ids = {i: o.info[i] for k in novel for i in members[k]}
                    self.ports.accumulate(p, key, ids)
                    self.ledger.commit(p, key, info, novel)
            elif res.status is Status.REFRESHED_2D:
                drift.m.clear()
                self.live.alive()
                # [Build Z hook] opt-in 2D sink: log novel-view info
                # WITHOUT ledger/pose commit, so a later 3D anchor
                # may still count this view.  The same view may be
                # logged repeatedly -- treat as a log, not evidence.
                if novel and self.ports.accumulate_2d:
                    self.ports.accumulate_2d(
                        p, key, {i: o.info[i] for k in novel for i in members[k]})
            else:
                self.wait[p] = self.cooldown
                if res.status is Status.REJECTED:
                    self.rejects[p] = self.rejects.get(p, 0) + 1

        st = [self.life.state[i] for i in tracked]
        failing = sum(len(o.info) for o in parts
                      if self.rejects.get(o.part_id, 0) >= self.max_reject)
        why = self.live.update(st.count(Birth.ANCHORED), st.count(Birth.UNATTACHED),
                               len(tracked), failing / max(len(tracked), 1))
        if why:
            self.reset()
            self.ports.reinit(why)
        return why
```

### `motion_ego_rigidity/keyframe.py:122-136` — class `PartObs`

```python
class PartObs:
    part_id: str
    info: Dict[str, float]                  # persistent track id -> quality in [0,1]
    residual_px: Dict[str, np.ndarray] = field(default_factory=dict)
    R_cam_part: Optional[np.ndarray] = None
    c_cam: Optional[np.ndarray] = None
    canon: Dict[str, np.ndarray] = field(default_factory=dict)   # id -> part-frame xyz
    parents: Dict[str, str] = field(default_factory=dict)        # newborn -> parent
    J_new: Optional[np.ndarray] = None      # (2m,6)
    parallax_rad: float = 0.0
    ref_dist: Optional[float] = None
    #: [Build S] anchor-predicted residuals for Drift (obs minus the
    #: rigid prediction from anchor geometry -- see Drift).  None
    #: falls back to residual_px (legacy callers/tests).
    drift_residual_px: Optional[Dict[str, np.ndarray]] = None
```

### `motion_ego_rigidity/keyframe.py:166-172` — class `Ports`

```python
class Ports:
    anchor: Callable        # (PartObs, reasons, allow_3d) -> AnchorResult
    accumulate: Callable    # (part_id, bin_key, {track_id: quality})
    reinit: Callable        # (reason); must also reset the L5 evidence
    # [Build Z hook] opt-in SEPARATE 2D evidence sink (its own
    # Evidence instance); never mixed into 3D ACCEPTED totals.
    accumulate_2d: Optional[Callable] = None
```

### `motion_ego_rigidity/keyframe.py:15-19` — class `Status`

```python
class Status(Enum):
    ACCEPTED = 1
    REJECTED = 2
    ABSTAINED = 3       # not enough to judge
    REFRESHED_2D = 4    # 2D keyframe refresh; no L5
```

### `motion_ego_rigidity/keyframe.py:146-162` — class `TopDownBelief`

```python
class TopDownBelief:
    """[Build Z3] gated top-down object belief (off by default).

    ``active`` is strictly False unless confidence clears the
    runner's threshold (>= 0.6) AND the belief was confirmed within
    the last ``max_stale`` frames (runner decays confidence x0.7 per
    unconfirmed frame).  When inactive, suppression/points/labels
    are sanitized to empty by the runner -- no stale mask persists.
    """
    active: bool = False
    source: str = "abstain"          # "3d_verified"|"2d_common_fate"|"abstain"
    object_id: Optional[str] = None
    confidence: float = 0.0          # [0, 1]
    expected_fg_points: Tuple[Tuple[float, float], ...] = ()
    expected_fg_bbox: Optional[Tuple[float, float, float, float]] = None
    part_labels: Dict[Any, str] = field(default_factory=dict)   # tid -> part_id
    suppress_from_ego: Tuple[Any, ...] = ()                     # object tids
```

### `motion_ego_rigidity/projectors.py:23-35` — class `Ortho`

```python
class Ortho:
    is_perspective = False

    def __init__(self, scale, cx=0.0, cy=0.0):
        self.s, self.c = scale, np.array([cx, cy], float)

    def project(self, X):
        return self.s * X[:, :2] + self.c

    def jacobian(self, X):
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.s
        return J
```

### `motion_ego_rigidity/projectors.py:6-20` — class `Pinhole`

```python
class Pinhole:
    is_perspective = True

    def __init__(self, f, cx=0.0, cy=0.0):
        self.f, self.c = f, np.array([cx, cy], float)

    def project(self, X):
        return self.f * X[:, :2] / np.maximum(X[:, 2:], 1e-6) + self.c

    def jacobian(self, X):
        Z = np.maximum(X[:, 2], 1e-6)
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.f / Z
        J[:, :, 2] = -self.f * X[:, :2] / Z[:, None] ** 2
        return J
```

### `motion_ego_rigidity/projectors.py:57-112` — def `fit_pose`

```python
def fit_pose(X, cov, uv, proj, sigma, R, t, iters=50):
    """Returns R, t, chi2, rank (number of observable pose DOF).

    [Build Q guards] empty input returns (R0, t0, inf, 0); the LM
    damping lam is clamped to [1e-12, 1e12] (previously unbounded
    growth could overflow to inf/nan on divergent residuals); a
    singular (H + lam*D) solve escalates lam instead of crashing,
    and a linearise failure stops the loop keeping the current
    estimate.  Rank-deficient subsets (n=4 seams) therefore return
    cleanly.  Numerics on well-posed inputs are unchanged."""
    X = np.asarray(X, float)
    if len(X) == 0:
        return np.array(R, float), np.array(t, float), float("inf"), 0
    R, t, lam = np.array(R, float), np.array(t, float), 1e-3
    I = np.tile(np.eye(3), (len(X), 1, 1))

    def linearise(R, t):
        Xr = X @ R.T
        W, J = whitener(Xr + t, R @ cov @ R.T, proj, sigma)
        r = np.einsum("nij,nj->ni", W, uv - proj.project(Xr + t)).ravel()
        dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x
        A = (W @ J @ np.concatenate([dw, I], 2)).reshape(-1, 6)
        return W, r, A

    r = A = None
    for _ in range(iters):
        try:
            W, r, A = linearise(R, t)
        except np.linalg.LinAlgError:
            break
        H = A.T @ A
        D = np.diag(np.diag(H) + 1e-6)
        try:
            step = np.linalg.solve(H + lam * D, A.T @ r)
        except np.linalg.LinAlgError:
            if lam >= 1e12:
                break
            lam = min(lam * 10, 1e12)
            continue
        R1 = Rotation.from_rotvec(step[:3]).as_matrix() @ R
        t1 = t + step[3:]
        r1 = np.einsum("nij,nj->ni", W, uv - proj.project(X @ R1.T + t1)).ravel()
        if r1 @ r1 < r @ r:
            R, t, lam = R1, t1, max(lam / 3, 1e-12)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam = min(lam * 10, 1e12)
    if A is None:
        return R, t, float("inf"), 0
    try:
        _, r, A = linearise(R, t)
    except np.linalg.LinAlgError:
        return R, t, float(r @ r), 0
    sv = np.linalg.svd(A, compute_uv=False)
    return R, t, float(r @ r), int((sv > 1e-7 * sv[0]).sum())
```

### `motion_ego_rigidity/rigidity.py:78-90` — class `Persist`

```python
class Persist:
    """Act on a verdict only after `n` consecutive repeats; 'unknown' holds."""

    def __init__(self, n=3):
        self.n, self.state, self._c, self._k = n, "unknown", None, 0

    def update(self, v):
        if v != "unknown":
            self._k = self._k + 1 if v == self._c else 1
            self._c = v
            if self._k >= self.n:
                self.state = v
        return self.state
```

### `motion_ego_rigidity/rigidity.py:36-58` — def `perspective_relief_px`

```python
def perspective_relief_px(xy_px, centre_px, z, Z_mean):
    """90th-percentile perspective relief (px).

    [Build V] was np.max: a single outlier depth pin inflated the
    relief-scaled acceptance gate arbitrarily (measured: one z=30
    pin -> _staged_accept 26.2px = 20% of image width).  p90 keeps
    the relief magnitude of the bulk surface while ignoring the
    extreme tail.  Non-finite pins are dropped; a non-positive or
    non-finite Z_mean (only possible when callers pass un-offset
    orbit z -- see runner._build_inputs) returns 0.0 so callers
    fall back to their absolute acceptance floor instead of an
    exploded/infinite gate."""
    z = np.asarray(z, float)
    Z_mean = float(Z_mean)
    if not np.isfinite(Z_mean) or Z_mean <= 0:
        return 0.0
    ok = np.isfinite(z)
    if not ok.any():
        return 0.0
    r = np.linalg.norm(np.asarray(xy_px, float)[ok]
                       - np.asarray(centre_px, float), axis=1)
    vals = np.abs(r * (z[ok] - float(z[ok].mean())) / Z_mean)
    return float(np.percentile(vals, 90)) if len(vals) else 0.0
```

### `motion_ego_rigidity/rigidity.py:11-33` — def `reference_cov`

```python
def reference_cov(X_ref, f, baseline, sigma_px):
    """Pinhole two-view covariance from REFERENCE geometry only.

    [Build S] rows with non-finite or non-positive metric Z (cannot
    occur for enrolled visible points, but CAN under Ortho/relative-z
    callers) get a consistent isotropic fallback instead of ray=None
    division blowups: finite, PD, and honestly wide."""
    X_ref = np.asarray(X_ref, float)
    Z = X_ref[:, 2]
    f = max(float(f), 1e-9)
    baseline = max(float(baseline), 1e-9)
    ok = np.isfinite(Z) & (Z > 1e-9)
    Zc = np.where(ok, Z, float(np.median(Z[ok])) if ok.any() else 1.0)
    ray = X_ref / Zc[:, None]
    sz = Zc ** 2 * np.sqrt(2) * sigma_px / (f * baseline)
    C = sz[:, None, None] ** 2 * ray[:, :, None] * ray[:, None, :]
    lat = (Zc * sigma_px / f) ** 2
    C[:, 0, 0] += lat
    C[:, 1, 1] += lat
    if not ok.all():
        bad_var = lat + sz ** 2
        C[~ok] = np.eye(3)[None] * bad_var[~ok][:, None, None]
    return C
```

### `motion_ego_rigidity/rigidity.py:248-337` — def `rigidity_2d_test`

```python
def rigidity_2d_test(part_id, xy_ref, xy_cur, track_ids, persist, *, sigma_px=2.0,
                     alpha=0.01, min_motion_px=2.0, dorsal_scene=None, fold_priors=None,
                     place_to_tid: Optional[Mapping] = None, epochs=None):
    """Use one Persist per part. Non-planar relief under large rotation can read non-rigid.

    [Build Z9.5 F15] ``epochs`` (optional, aligned with track_ids):
    the anchor-epoch label of each track's REFERENCE position.  A
    single affine fit is only meaningful within one reference
    snapshot; when epochs are supplied the test restricts itself
    to the largest common-epoch cohort (ties -> smallest label)
    and other-epoch tracks are excluded from fit AND labels.
    Legacy callers (single-snapshot reference dicts) pass None."""
    ref, cur = np.asarray(xy_ref, float), np.asarray(xy_cur, float)
    ids = list(track_ids)
    m = np.isfinite(ref).all(1) & np.isfinite(cur).all(1)
    ref, cur, ids = ref[m], cur[m], [i for i, k in zip(ids, m) if k]
    if epochs is not None:
        ep = [e for e, k in zip(list(epochs), m) if k]
        if len(ep) != len(ids):
            raise ValueError("epochs must align with track_ids")
        _counts = {}
        for e in ep:
            _counts[e] = _counts.get(e, 0) + 1
        if _counts:
            # [Phase A3b] numeric epoch ordering for the tie-break:
            # str(e) sorts "10" < "2", silently preferring a LATER
            # epoch cohort on ties.  Numeric epochs (and numeric
            # strings) order by value; non-numeric labels fall
            # back to lexical order after all numeric ones.
            def _epoch_order(e):
                try:
                    return (0, float(e), "")
                except (TypeError, ValueError):
                    return (1, 0.0, str(e))
            _best = min(_counts,
                        key=lambda e: (-_counts[e], _epoch_order(e)))
            _cm = np.array([e == _best for e in ep], bool)
            ref, cur = ref[_cm], cur[_cm]
            ids = [i for i, k in zip(ids, _cm) if k]

    def no(reason, motion=0.0):
        persist.update("unknown")
        return Rigidity2DResult(part_id, "unknown", False, 0.0, reason, motion_px=motion)

    n = len(ids)
    if n < 6:
        return no("fewer_than_6_tracks")
    motion = float(np.quantile(np.linalg.norm(cur - ref, axis=1), 0.9))
    if motion < min_motion_px:
        return no("insufficient_motion", motion)
    _, sv, Vt = np.linalg.svd(ref - ref.mean(0), full_matrices=False)
    if sv[1] <= 0.05 * sv[0]:
        return no("collinear_reference", motion)

    c_one, n_keep_one = _affine_cost(ref, cur, sigma_px)
    p = float(chi2.sf(c_one, 2 * n_keep_one - 6))
    verdict = "non_rigid" if p < alpha else "rigid"
    confirmed = persist.update(verdict)
    labels = {}
    if verdict == "non_rigid":
        s = (ref - ref.mean(0)) @ Vt[0]
        masks = [s <= b for b in np.unique(np.quantile(s, np.linspace(0.2, 0.8, 7)))]
        for comp in getattr(dorsal_scene, "components", ()):
            # [Build Z fix] components carry place_ids; map to track
            # ids through place_to_tid when supplied (identity else).
            member = {str((place_to_tid or {}).get(pid, pid))
                      for pid in comp.place_ids}
            masks.append(np.array([str(i) in member for i in ids]))
        passing = []
        for lo in masks:
            if lo.sum() < 4 or (~lo).sum() < 4:
                continue
            (ca, ka), (cb, kb) = (_affine_cost(ref[g], cur[g], sigma_px)
                                  for g in (lo, ~lo))
            coherent = all(chi2.sf(c, 2 * k - 6) >= alpha
                           for c, k in ((ca, ka), (cb, kb)))
            if coherent and c_one - ca - cb > 7 * np.log(2 * n) + 6:
                gap = np.linalg.norm(ref[lo][:, None] - ref[~lo][None], axis=2)
                border = [ids[i] for i in np.flatnonzero(lo)[gap.min(1) <= 1.5 * gap.min()]]
                prior = np.mean([(fold_priors or {}).get(i, 0.0) for i in border]) \
                    if border else 0.0
                passing.append((ca + cb, float(prior), lo))
        if passing:
            best = min(x[0] for x in passing)
            lo = max((x for x in passing if x[0] <= best + 4), key=lambda x: (x[1], -x[0]))[2]
            labels = {i: int(not k) for i, k in zip(ids, lo)}
    conf = float(min(1.0, motion / (3 * min_motion_px)))
    return Rigidity2DResult(part_id, verdict, True, conf, p_value=p, motion_px=motion,
                            split_ready=bool(labels) and confirmed == "non_rigid",
                            labels=labels)
```

### `motion_ego_rigidity/rigidity.py:61-75` — def `rigidity_test`

```python
def rigidity_test(X_ref, cov, uv, visible, proj, sigma, R0, t0, observable_z,
                  relief_px=None, alpha=0.01):
    """'rigid' | 'non_rigid' | 'unknown'."""
    if not observable_z:
        return "unknown"
    if not proj.is_perspective and (relief_px is None or relief_px > sigma):
        return "unknown"            # deformation and projection error not separable
    m = visible & np.isfinite(uv).all(1) & np.isfinite(X_ref).all(1)
    if m.sum() < 4:
        return "unknown"
    s = np.linalg.svd(X_ref[m] - X_ref[m].mean(0), compute_uv=False)
    if s[1] <= 1e-3 * s[0]:
        return "unknown"
    _, _, c, rank = fit_pose(X_ref[m], cov[m], uv[m], proj, sigma, R0, t0)
    return "non_rigid" if chi2.sf(c, 2 * m.sum() - rank) < alpha else "rigid"
```

### `motion_ego_rigidity/rigidity.py:102-166` — def `seam_test`

```python
def seam_test(X, cov, uv, s, proj, sigma, R0, t0, widths=(0.15, 0.35),
              margin=6.0, band_margin=6.0):
    """Shared-visible, finite points only. Prismatic joints are not modelled.

    ``margin`` penalises deformable models (hinge/band) against the
    rigid fit; ``band_margin`` [Build S] separately penalises "band"
    against "hinge" in model selection -- raising ``margin`` to
    suppress rigid false splits must not misclassify smooth
    deformation as a sharp hinge (the pre-S code charged the full
    rigid margin against band in BOTH comparisons).

    [Build Q note] The whitener W is frozen at the rigid fit
    (computed once from the rigid pose/covariances and reused for
    every hinge/band candidate). At large hinge angles the true
    per-point covariances rotate with the parts, so W goes stale;
    the shipped 35deg hinge test passes comfortably, but very
    large-angle hinge scores should be read as approximate. The
    n=4 split-subset fits rely on projectors.fit_pose's Build Q
    guards (lam clamp + LinAlgError handling) to return cleanly on
    rank-deficient subsets instead of throwing.
    """
    n = len(X)
    span = np.ptp(s) if n else 0
    if n < 8 or span <= 0:
        return SeamResult("unknown")
    R, t, c_rigid, _ = fit_pose(X, cov, uv, proj, sigma, R0, t0)
    W, _ = whitener(X @ R.T + t, R @ cov @ R.T, proj, sigma)
    size, pen = np.ptp(X, axis=0).max(), np.log(2 * n)
    best = {}
    for b in np.unique(np.quantile(s, np.linspace(0.2, 0.8, 7))):
        lo = s <= b
        if lo.sum() < 4 or (~lo).sum() < 4:
            continue
        Ra, ta = fit_pose(X[lo], cov[lo], uv[lo], proj, sigma, R, t)[:2]
        Rb = fit_pose(X[~lo], cov[~lo], uv[~lo], proj, sigma, R, t)[0]
        rv = Rotation.from_matrix(Ra.T @ Rb).as_rotvec()
        p0 = X[np.argsort(np.abs(s - b))[:4]].mean(0)
        for wd in (0.0, *widths):
            if wd == 0:
                w = (s > b).astype(float)
            else:
                g = np.clip((s - b) / (wd * span) + 0.5, 0, 1)
                w = g * g * (3 - 2 * g)

            def res(q):
                base = Rotation.from_rotvec(q[:3]).as_matrix() @ Ra
                Y = Rotation.from_rotvec(w[:, None] * q[6:9]).apply(X - q[9:]) + q[9:]
                r = np.einsum("nij,nj->ni", W, uv - proj.project(Y @ base.T + q[3:6]))
                return np.concatenate([r.ravel(), (q[9:] - p0) / (10 * size)])

            for start in (rv, np.zeros(3)):
                q0 = np.concatenate([np.zeros(3), ta, start, p0])
                q = least_squares(res, q0, x_scale="jac", max_nfev=60).x
                c = float((res(q)[:2 * n] ** 2).sum())
                name, k = ("hinge", 12) if wd == 0 else ("band", 13)
                score = c + k * pen
                if name not in best or score < best[name][0]:
                    best[name] = (score, float(b), float(wd), q[9:], q[6:9])
    if not best:
        return SeamResult("unknown")
    name = min(best, key=lambda k: best[k][0]
               + (band_margin if k == "band" else 0.0))
    if best[name][0] + margin >= c_rigid + 6 * pen:
        return SeamResult("rigid")
    return SeamResult(name, *best[name][1:])
```

### `motion_ego_rigidity/tracking_view.py:60-463` — def `tracked_view_input`

```python
def tracked_view_input(prev_graph: Any, image: np.ndarray,
                       positions: Mapping[Any, Sequence[float]],
                       keep_ids: Any = None,
                       live_ids: Any = None,
                       support_radius: Any = None,
                       ego_sim: Any = None
                       ) -> frontend.ViewInput:
    """Zero-Gabor tracked snapshot: previous graph, moved anchors.

    The dense field is EMPTY (no Gabor bank is built); readouts are
    re-pooled from ``image`` at the moved anchor positions by
    `build_place_map`.  ``positions`` maps graph node id -> (x, y) in
    the new frame; nodes absent from the map keep their old anchor
    (the caller controls the tracked population).

    [Phase B/Addendum-1] position validity: measured updates
    landing out of frame are NEVER clipped -- the node is marked
    stale and removed.  Sidecar displacement borrowing is capped
    at 1 support radius (enrollment geometry); farther points
    take the ego similarity ``ego_sim`` ((s, R, t) from
    ``fit_similarity_2d`` on background tracks) instead of a
    dragged neighbour displacement, and are marked stale when
    ego abstains (``ego_sim=None``) or the result leaves the
    frame.  Untracked anchored nodes ego-transform when ego
    measured (stale if that leaves the frame) and keep the F2
    legacy position when ego abstains.
    [Cleanup-3 transparency] this ego-abstain legacy-keep is a
    deliberate compromise to preserve 3 older F2 pins: when ego_sim
    abstains we cannot honestly transform untracked anchors, yet
    staling them all broke the F2 population contracts.  The cost
    is documented frozen positions on ego-abstain frames; revisit
    only with those pins renegotiated, never silently.

    [Phase B/Addendum-2] ``object`` is decoupled from ``what
    moves``: the F2 anchored-dead prune no longer lets motion
    membership veto a place.  Colour/surface continuity PROPOSES
    still connected parts (patch-colour match within 1 support
    radius of a LIVE anchor, capped at 20% of live count);
    proposals are recorded in ``graph.b2_proposers``, excluded
    from derive's frame computation, sig-demoted in selection,
    and never feed back as motion evidence.  Ego abstain -> no
    proposal (legacy prune).

    ``keep_ids`` [Build S]: when given, non-kept nodes are PRUNED
    from the copied graph (child re-slicing), so the built map
    cannot carry parent/sibling Places.

    [Build Z9.5 F2] scene-graph population is now LIVE-tracking
    driven, decoupled from foreground identity: position entries
    for nodes absent from the previous graph (replenished
    ``nid < 0`` Shi-Tomasi tracks) are ADDED as live anchors at
    their current coordinates instead of being silently dropped, and
    when ``live_ids`` is given, previous-graph nodes explained by
    NO live track are pruned as genuinely dead -- floored so the
    remaining anchor count never drops below ``PLACE_MIN`` (an
    fg-only `positions` dict must never starve the scene graph).
    Callers that cannot enumerate every live track pass
    ``live_ids=None`` (legacy: update-only, no prune)."""
    graph = copy.deepcopy(prev_graph)
    anchors = getattr(graph.subgraph, "anchor_of_node", None)
    # [Build Z9.5 CP3 regression fix for CP1 F2] unseen ids are
    # ADDED only on the live-tracking path (live_ids given, int
    # track ids from step_frame).  The legacy path restores the
    # Z9 update-only guard: _reslice_child passes str(nid) keys
    # that must never be inserted alongside int node ids (mixed
    # types crashed downstream sorting in build_place_map --
    # test_build_s reslice regression).
    _add_new = live_ids is not None

    def _legacy_key(mapping, nid):
        # [p6ext audit] legacy path (never _add_new): a str(nid)
        # key from _reslice_child resolves to the live int node id
        # when -- and only when -- that int key already exists in
        # the mapping; unseen ids are never inserted (mixed
        # str/int keys crashed downstream sorting).
        if nid in mapping:
            return nid
        if isinstance(nid, str):
            try:
                _ik = int(nid)
            except (TypeError, ValueError):
                return None
            if _ik in mapping:
                return _ik
        return None

    _disp_old = dict(anchors) if anchors else {}
    # [Phase B/Addendum-1] frame bounds + ego transform + stale set.
    _img_arr = np.asarray(image)
    _fh, _fw = _img_arr.shape[:2]
    _cap = float(support_radius) if support_radius else max(
        8.0, max(_fw, _fh) / 8.0)

    def _in_frame(_x, _y):
        return 0.0 <= float(_x) < _fw and 0.0 <= float(_y) < _fh

    def _ego_xy(_x, _y):
        if ego_sim is None:
            return None
        try:
            _s, _Rm, _tv = ego_sim
            _pv = _s * (_Rm @ np.array([float(_x), float(_y)])) + _tv
            return float(_pv[0]), float(_pv[1])
        except Exception:
            return None

    _stale = set()
    _updated_keys = set()

    def _drift_ok(_k, _fx, _fy):
        """[Commit D] firm max-drift cap on MEASURED updates: a track
        jumping more than 2 support radii from its reference (ego-
        predicted position when ego measured, else its previous
        anchor) is a correspondence failure, not motion -- the node
        goes stale instead of teleporting the anchor population
        (and every place pooled on it) across the frame."""
        _old = _disp_old.get(_k)
        if _old is None:
            return True
        _ref = _ego_xy(float(_old[0]), float(_old[1]))
        if _ref is None:
            _ref = (float(_old[0]), float(_old[1]))
        return math.hypot(_fx - _ref[0], _fy - _ref[1]) <= 2.0 * _cap

    if anchors is not None:
        for nid, xy in positions.items():
            _fx, _fy = float(xy[0]), float(xy[1])
            _k = nid if _add_new else _legacy_key(anchors, nid)
            if _k is None:
                continue
            if not _in_frame(_fx, _fy) or not _drift_ok(_k, _fx, _fy):
                _stale.add(_k)
                continue
            anchors[_k] = (_fx, _fy)
            _updated_keys.add(_k)
    node_positions = getattr(graph, "node_positions", None)
    if node_positions:
        for nid, xy in positions.items():
            _fx, _fy = float(xy[0]), float(xy[1])
            _k = nid if _add_new else _legacy_key(node_positions, nid)
            if _k is None:
                continue
            if not _in_frame(_fx, _fy) or not _drift_ok(_k, _fx, _fy):
                _stale.add(_k)
                continue
            node_positions[_k] = (_fx, _fy)
            _updated_keys.add(_k)
    #: [S2.2-5] propagate tracked anchor motion to UNANCHORED
    #: sidecar nodes (border-ownership / end-stopped / corner /
    #: junction detections riding node_positions + the t/vertex
    #: position lists; no anchor_of_node entry, hence no track):
    #: they previously froze at enrollment coordinates while the
    #: anchors (and the places sampling them) moved on, silently
    #: zeroing BOUNDARY[24/26/28/30] in tracked maps (X-ray z4
    #: dead slots).  Each sidecar point takes the displacement of
    #: its nearest tracked anchor in enrollment geometry;
    #: signatures stay stale by design (zero-Gabor refresh).
    _disp_src = []
    _disp_vec = []
    for _nid, _xy in positions.items():
        _k = _nid if _add_new else _legacy_key(_disp_old, _nid)
        if _k is not None and _k in _disp_old and _k not in _stale:
            _ox, _oy = _disp_old[_k]
            _disp_src.append((float(_ox), float(_oy)))
            _disp_vec.append((float(_xy[0]) - float(_ox),
                              float(_xy[1]) - float(_oy)))
    if _disp_src:
        from scipy.spatial import cKDTree as _KDTree
        _tree = _KDTree(np.asarray(_disp_src, dtype=np.float64))
        _dvec = np.asarray(_disp_vec, dtype=np.float64)

        def _shift(_xy):
            # [Phase B/Addendum-1] borrow only within 1 support
            # radius; beyond it follow ego only; None = stale.
            _xyv = np.asarray(_xy, dtype=np.float64)
            _d, _i = _tree.query(_xyv)
            if float(_d) <= _cap:
                _sx = float(_xyv[0] + _dvec[int(_i)][0])
                _sy = float(_xyv[1] + _dvec[int(_i)][1])
            else:
                _e = _ego_xy(float(_xyv[0]), float(_xyv[1]))
                if _e is None:
                    return None
                _sx, _sy = _e
            if not _in_frame(_sx, _sy):
                return None
            return (_sx, _sy)

        if node_positions:
            for _nid in list(node_positions):
                if anchors is not None:
                    _nk = (_nid if _add_new
                           else _legacy_key(anchors, _nid))
                    if _nk is not None and _nk in anchors:
                        continue  # anchored: moved (or consistently stale)
                _sh = _shift(node_positions[_nid])
                if _sh is None:
                    _stale.add(_nid)
                    continue
                node_positions[_nid] = _sh
        _tj = getattr(graph, "t_junction_positions", None)
        if _tj:
            _new_tj = []
            for r in _tj:
                if len(r) >= 2:
                    _sh = _shift((float(r[0]), float(r[1])))
                    if _sh is not None:
                        _new_tj.append(_sh + tuple(r[2:]))
                else:
                    _new_tj.append(r)
            graph.t_junction_positions = _new_tj
        _vj = getattr(graph, "vertex_junction_positions", None)
        if _vj:
            _new_vj = []
            for r in _vj:
                if len(r) >= 3:
                    _sh = _shift((float(r[1]), float(r[2])))
                    if _sh is not None:
                        _new_vj.append((r[0], _sh[0], _sh[1])
                                       + tuple(r[3:]))
                else:
                    _new_vj.append(r)
            graph.vertex_junction_positions = _new_vj
    # [Phase B/Addendum-1] anchored nodes with no measured update
    # this frame: follow ego when ego measured (never frozen at
    # enrollment coords under a moving camera); an ego result
    # out of frame is stale.  When ego abstains the F2 legacy
    # contract stands (keep old anchor -- the caller controls
    # the population via positions/live_ids); stale-on-abstain
    # applies to the capped-borrowing sidecar population above.
    if anchors is not None:
        for _nid in list(anchors):
            if _nid in _updated_keys or _nid in _stale:
                continue
            _ox, _oy = anchors[_nid]
            _e = _ego_xy(float(_ox), float(_oy))
            if _e is None:
                continue
            if not _in_frame(_e[0], _e[1]):
                _stale.add(_nid)
                continue
            anchors[_nid] = _e
            if node_positions is not None and _nid in node_positions:
                node_positions[_nid] = _e
    if live_ids is not None and anchors is not None:
        _live = set(live_ids)
        _n_keep = sum(1 for _n in anchors if _n in _live)
        from channels_placemap.placemap_v2_precompute import PLACE_MIN as _PLACE_MIN
        if _n_keep >= int(_PLACE_MIN):
            _anchored = set(anchors)
            _dead = [n for n in anchors if n not in _live]
            # [Phase B/Addendum-2] motion no longer vetoes places:
            # an anchored-but-idle node (its track read as
            # background/still this frame) is KEPT when
            # colour/surface continuity PROPOSES it -- its current
            # patch colour matches (mean |dRGB| <= 20) a LIVE
            # anchor within 1 support radius, proposals capped
            # at 20% of the live count, best matches first
            # (single step; chained variants flooded ~2000
            # anchors/frame on cat1 and starved figure seeds --
            # measured, see commit).  The proposal is
            # recorded on the graph (b2_proposers); proposed
            # places keep their ego/legacy position and never
            # count back as motion evidence.  Ego abstain ->
            # no proposal -> legacy prune (abstention, not yes).
            _proposed = {}
            if _dead and ego_sim is not None:
                _img3 = _img_arr
                if _img3.ndim == 3 and _img3.shape[2] >= 3:
                    _img3 = _img3[:, :, :3]
                def _patch_col(_xy):
                    _cx = int(round(float(_xy[0])))
                    _cy = int(round(float(_xy[1])))
                    _x0 = max(0, _cx - 2); _x1 = min(_fw, _cx + 3)
                    _y0 = max(0, _cy - 2); _y1 = min(_fh, _cy + 3)
                    if _x1 <= _x0 or _y1 <= _y0:
                        return None
                    _pat = _img3[_y0:_y1, _x0:_x1]
                    _org = _pat.reshape(-1, _pat.shape[-1]) \
                        if _pat.ndim == 3 else _pat.reshape(-1, 1)
                    return _org.astype(np.float64).mean(axis=0)
                _src_ids = [n for n in anchors if n in _live]
                _src_pos = {}
                _src_col = {}
                for _n in _src_ids:
                    _c = _patch_col(anchors[_n])
                    if _c is not None:
                        _src_pos[_n] = (float(anchors[_n][0]),
                                        float(anchors[_n][1]))
                        _src_col[_n] = _c
                _cand = {}
                for _n in _dead:
                    _c = _patch_col(anchors[_n])
                    if _c is not None:
                        _cand[_n] = (float(anchors[_n][0]),
                                     float(anchors[_n][1]), _c)
                from scipy.spatial import cKDTree as _KD2
                # [Phase B/Addendum-2 fix] single-step proposals
                # only (no chaining/snap search -- measured on
                # cat1 those flooded ~2000 anchors/frame and
                # starved figure seeds): a dead anchor proposes
                # only if it sits within 1 support radius of a
                # LIVE anchor with patch-colour diff <= 20, and
                # total proposals are capped at 20% of the live
                # count (best colour matches first).
                if _src_pos:
                    _sids = list(_src_pos)
                    _tree2 = _KD2(np.array([_src_pos[n]
                                            for n in _sids]))
                    _cids = sorted(_cand)
                    _dd, _ii = _tree2.query(
                        np.array([_cand[n][:2] for n in _cids]))
                    _scored = []
                    for _k, _n in enumerate(_cids):
                        if float(_dd[_k]) > _cap:
                            continue
                        _ref = _src_col[_sids[int(_ii[_k])]]
                        _diff = float(np.abs(_cand[_n][2] - _ref)
                                      .mean())
                        if _diff <= 20.0:
                            _scored.append((_diff, _n))
                    _scored.sort()
                    # [Cleanup-3] floor of 8 must never exceed the
                    # live count itself (tiny-live frames: proposals
                    # bounded by construction, not just by the 20%
                    # rule at normal counts).
                    _max_prop = min(len(_src_ids),
                                    max(8, len(_src_ids) // 5))
                    for _diff, _n in _scored[:_max_prop]:
                        _proposed[_n] = "colour_surface"
            _prune = [n for n in _dead if n not in _proposed]
            for _nid in _prune:
                del anchors[_nid]
            if _proposed:
                try:
                    graph.b2_proposers = dict(_proposed)
                except Exception:
                    pass
                # demote: drop stale sigs so derive_place_map ranks
                # proposals at the lowest family priority ("sample")
                # -- they fill unclaimed slots, never displacing a
                # measured anchor at ego-approximate positions.
                _sigs = getattr(graph, "sigs", None)
                if isinstance(_sigs, dict):
                    for _n in _proposed:
                        _sigs.pop(_n, None)
                        _sigs.pop(str(_n), None)
            if node_positions:
                #: [S2.2-5] unanchored sidecar detections (border
                #: ownership / end-stopped / corner / junction:
                #: node_positions without an anchor_of_node entry)
                #: are not tracks and never appear in live_ids;
                #: deleting their positions here zeroed
                #: BOUNDARY[24/26/28/30] in every runner tracked map
                #: (they ride the propagation above instead).
                #: Anchored-but-dead nodes are still pruned.
                for _nid in [n for n in node_positions
                             if n not in _live and n in _anchored
                             and n not in _proposed]:
                    del node_positions[_nid]
    if _stale:
        if anchors is not None:
            for _nid in _stale:
                anchors.pop(_nid, None)
        if node_positions:
            for _nid in _stale:
                node_positions.pop(_nid, None)
    if keep_ids is not None or _stale:
        _sub_nodes = getattr(graph.subgraph, "nodes", ()) or ()
        # [Commit 2] live-tracking additions (nid<0 replenishments)
        # ride anchors/node_positions but were never subgraph members;
        # the stale prune used to seed _keep from _sub_nodes alone, so
        # ANY single stale node wiped every newly added node via
        # _restrict_graph_nodes.  Surviving new keys now join the keep
        # set (and the node set, so their positions survive restrict);
        # genuinely stale keys are still removed below, and an
        # explicit keep_ids still wins outright.
        _live_new = ((_updated_keys - _stale)
                     if (_add_new and keep_ids is None) else set())
        _keep = (set(keep_ids) if keep_ids is not None
                 else set(_sub_nodes) | _live_new)
        _stale_str = {str(_s) for _s in _stale}
        _keep = {k for k in _keep
                 if k not in _stale and str(k) not in _stale_str}
        if _keep:
            import dataclasses as _dc
            if _dc.is_dataclass(graph):
                if _live_new:
                    graph = _dc.replace(
                        graph, subgraph=_dc.replace(
                            graph.subgraph,
                            nodes=frozenset(set(_sub_nodes)
                                            | (_live_new & _keep)
                                            | (set(_sub_nodes) & _keep))))
                graph = _restrict_graph_nodes(graph, _keep)
            elif getattr(graph.subgraph, "nodes", None) is not None:
                # plain-namespace graphs (unit-test fakes are not
                # dataclasses): restrict the node set in place.
                graph.subgraph.nodes = frozenset(
                    n for n in (set(graph.subgraph.nodes) | _live_new)
                    if n in _keep or str(n) in _keep)
    empty_dense = DenseField(nodes=(), maps={}, stats={})
    return frontend.ViewInput(
        frontend.ViewFields(np.asarray(image), empty_dense), graph)
```

### `similarity_scoring/correspondence.py:44-45` — class `NoCorrespondence`

```python
class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""
```
