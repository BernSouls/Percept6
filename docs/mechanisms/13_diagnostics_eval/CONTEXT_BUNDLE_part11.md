### `p6ext/figure.py:400-699` — def `filter_seed_points`

```python
def filter_seed_points(points, pair_cos=None, point_lab=None, *,
                       belief_mask=None, belief_lab=None, shape=None,
                       point_enc=None, is_cold=None,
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
                               "reason": "ok"}
    if n == 0:
        info["reason"] = "empty_candidates"
        return np.zeros((0, 2), float), info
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
        keep &= dist <= float(cfg.lab_gate)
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

### `p6ext/figure.py:1765-1771` — def `mask_bbox`

```python
def mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) inclusive bbox of a mask, or None if empty."""
    m = np.asarray(mask, bool)
    if m.ndim != 2 or not m.any():
        return None
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
```

### `p6ext/figure.py:1751-1762` — def `place_capture_rate`

```python
def place_capture_rate(anchors: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of place anchors falling inside the figure mask
    (0.0 when there are no anchors).  Report-only: F never moves
    places, this audits how the 150-place sample sits vs the figure."""
    a = np.asarray(anchors, float)
    m = np.asarray(mask, bool)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0 or m.ndim != 2:
        return 0.0
    h, w = m.shape
    xs = np.clip(np.round(a[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(a[:, 1]).astype(int), 0, h - 1)
    return float(np.mean(m[ys, xs]))
```

### `p6ext/figure.py:2006-2084` — def `rasterize_depth_order`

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
    rows, rhs, wts = [], [], []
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
        wts.append(w)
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

### `p6ext/figure.py:276-288` — def `seeds_from_points`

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

### `p6ext/memory_attention.py:80-174` — class `AttentionConfig`

```python
class AttentionConfig:
    """Every knob of the memory-attention rule (Z5 literals retired
    to here: relax 0.66 -> tau_relax_median, veto 0.50 ->
    tau_veto_median, coast horizon 90 stays a runner gate-age
    concern, pair floor 8 -> min_pairs)."""
    min_places: int = 8
    min_pairs: int = 8
    coast_horizon_calls: int = 90
    min_cues: int = 3
    tau_relax_median: float = 0.62
    tau_relax_mean: float = 0.645
    # [Build Z7b] half-width of the borderline abstain band around
    # tau_relax_median: entry medians inside
    # [tau_relax_median - abstain_band, tau_relax_median + abstain_band]
    # abstain ("borderline_band") instead of knife-edge relaxing or
    # blindly holding.  Default 0.0 = disabled (Z6 contract preserved
    # bit-for-bit); the runner enables 0.04.  Width evidence (Z7a
    # traces, slot-0-relative): healthy-hold minima cat1 0.706 /
    # cat5 0.655, historical wrong-pm point 0.61; untouched cat3 was
    # NOT used to tune this (its 0.607 minimum is a check, not a fit).
    abstain_band: float = 0.0
    # [Build Z7f] bottom-up information-content floor for slot-0
    # freezing: freeze_anchor defers (returns False, counted on
    # MemoryAttention.deferred_low_info) while the candidate gated
    # build's snapshot_richness is below this floor, instead of
    # permanently locking slot 0 onto the first gated build even
    # when it spans a flat, low-information uniform surface.
    # Default 0.0 = disabled (Z6/Z7e contract preserved bit-for-bit:
    # richness is below 0.0 never); the live runner opts in.
    # Threshold evidence (fitted on synthetic archetypes + cat1/
    # cat5 gated builds ONLY; cat3/white measured afterwards as
    # untouched checks): with the audit-revised metric (stripped
    # COLOUR MAD + local BOUNDARY variation) accepted freeze
    # builds score cat1 t41 3.43 / cat5 t5 3.24; full gated-series
    # minima 2.86 (cat1) / 2.44 (cat5).  The runner floor sits
    # between the textured-flat synthetic archetype and the
    # weakest gated cat build (see tests for the archetype values
    # under this metric).
    freeze_min_info: float = 0.0
    # [Build Z7f audit revision] provisional warm-up: when the
    # floor is enabled, slot 0 freezes only after this many
    # CONSECUTIVE gated, richness-clearing frames whose stripped-
    # COLOUR prototypes stay within freeze_proto_gate of the
    # streak's first frame (common-fate/fg coherence proxy from
    # existing mats).  A low-info gated frame or a prototype jump
    # restarts the streak.  [Build Z7g bug #5] an UNGATED frame
    # also resets it (note_ungated_frame, called by the runner):
    # Z7f's neutral ungated handling let non-consecutive gated
    # builds complete the streak.  Inert when freeze_min_info == 0
    # (legacy).
    # Consecutive-frame prototype distances on cat1/cat5 gated
    # series: median ~0.9, p90 ~4-5, max 13.7 -- gate 15.0 sits
    # just above the genuine-motion max.
    freeze_warmup_frames: int = 3
    freeze_proto_gate: float = 15.0
    # [Build Z8d L7] pre-pop enclosure-contrast floor for slot-0
    # freezing: when > 0, freeze_anchor additionally defers while
    # the same-frame enclosure contrast at the candidate snapshot
    # anchors (median enc_map at anchors minus frame-border
    # median, measured by the RUNNER on the current frame -- never
    # a stale t-1 map, never an F-mask enc-delta that cannot exist
    # before the first pop) is below this floor.  Default 0.0 =
    # disabled (legacy bit-for-bit); the live runner opts in at
    # 0.05, calibrated from measured freeze-attempt contrasts:
    # cat1 attempts 0.063-0.161 (its gated-snapshot contrast p50
    # is ~0.01, so any floor >= ~0.1 would block slot 0
    # indefinitely), cat5 >= 0.318, cat3 >= 0.485, white >= 0.912.
    # The witness only ever DEFERS (streak reset, counted on
    # deferred_low_enc); it never loosens the richness floor or
    # the gating/warm-up guards, and an unmeasured contrast
    # (None) never defers.
    freeze_min_enc_contrast: float = 0.0
    # [L7 completion; Part 4 split] the fg-motion enclosure rescue
    # and the 10-frame provisional revocation (note_slot0_verdict)
    # are UNCONDITIONAL.  The border-fraction deferral and the
    # periodic-regularity (``median_reg``/L5c) deferral are DELETED:
    # both blocked legitimate freezes (border-touching subjects;
    # tabby fur rating 0.99 periodic).
    tau_veto_median: float = 0.55
    tau_veto_mean: float = 0.60
    min_low_cues: int = 2
    warn_floors: Tuple[Tuple[str, float], ...] = (
        ("COLOUR", 0.80), ("SURFACE", 0.70), ("BOUNDARY", 0.60),
        ("STRUCTURE", 0.55), ("COVERAGE", 0.62))
    slot0_floor_median: float = 0.50
    nonanchor_hold_median: float = 0.72
    # keyframe bank
    max_keyframes: int = 5
    admit_median_min: float = 0.80
    admit_mean_min: float = 0.78
    admit_slot0_median_min: float = 0.65
    admit_distinct_min: float = 0.15
    # memory-verified region expansion (defect-2 repair)
    expand_min_median: float = 0.60
    expand_pair_structure_min: float = 0.30
```

### `p6ext/memory_attention.py:720-1202` — class `MemoryAttention`

```python
class MemoryAttention:
    """Pose-safe keyframe bank + multi-cue verdicts."""

    def __init__(self, cfg: Optional[AttentionConfig] = None):
        self.cfg = cfg or AttentionConfig()
        self._bank: list = []
        # [Build Z7f] freeze-guard observability: last candidate
        # richness seen by freeze_anchor and how many gated
        # candidates were deferred as low-information.
        self.last_freeze_info: Optional[float] = None
        self.deferred_low_info: int = 0
        # [Build Z8d L7] enclosure-witness observability (mirror).
        self.last_freeze_enc: Optional[float] = None
        self.deferred_low_enc: int = 0
        # [Build Z7f audit revision] warm-up streak observability.
        self.freeze_streak: int = 0
        self.deferred_warmup: int = 0
        self._streak_proto: Optional[np.ndarray] = None
        # [Part 4] provisional-revocation state (slot-0 age in frames
        # since freeze, consecutive veto streak, revocation count).
        # (deferred_border_frac / deferred_periodic_reg counters
        # deleted with their guards.)
        self.revoked_provisional: int = 0
        self._slot0_age: int = 0
        self._slot0_veto_streak: int = 0

    # -- bank management -------------------------------------------------
    @property
    def bank_size(self) -> int:
        return len(self._bank)

    @property
    def has_anchor(self) -> bool:
        return bool(self._bank)

    def freeze_anchor(self, snap: PlaceSnapshot,
                      enc_contrast: Optional[float] = None, *,
                      fg_motion_frac: Optional[float] = None) -> bool:
        """Slot 0: frozen forever from the first verified seeded
        build; never overwritten (anti-ratchet).

        [Build Z7f] when ``cfg.freeze_min_info > 0`` the candidate
        must also clear the bottom-up information-content floor
        (:func:`snapshot_richness`): a low-information gated build
        (places spanning one flat uniform surface) is DEFERRED --
        counted on ``deferred_low_info``, richness recorded on
        ``last_freeze_info`` -- and slot 0 stays open for a later,
        richer seeded build instead of locking forever onto the
        blanket.  Default floor 0.0 disables the guard entirely
        (legacy behaviour bit-for-bit)."""
        if self._bank or snap is None or not snap.gated:
            return False
        _floor = float(getattr(self.cfg, "freeze_min_info", 0.0) or 0.0)
        _efloor = float(getattr(
            self.cfg, "freeze_min_enc_contrast", 0.0) or 0.0)
        _info = None
        if _floor > 0.0 or _efloor > 0.0:
            _info = snapshot_richness(snap)
            self.last_freeze_info = _info
        # [p6ext audit] _as_float hoisted above its first use so
        # enc_contrast gets the same bool/finite guard as the
        # other guard kwargs (was a raw float()).
        def _as_float(_v):
            # [Audit fix 4] bool is an int subclass (True -> 1.0
            # would spuriously defer/rescue) and inf/nan are not
            # measurements: both read as unmeasured (None).
            if _v is None or isinstance(_v, bool):
                return None
            try:
                _val = float(_v)
            except (TypeError, ValueError):
                return None
            return _val if math.isfinite(_val) else None

        _enc_f = _as_float(enc_contrast)
        if _enc_f is not None:
            self.last_freeze_enc = _enc_f
        # [Part 4] border-fraction and periodic-regularity (L5c)
        # deferrals DELETED (see AttentionConfig note).  Unparseable
        # guard kwargs read as unmeasured (None): they never rescue
        # and must not raise out of freeze_anchor.
        # [Build Z8d L7] independent enclosure witness: a
        # near-zero-contrast candidate (anchors in open,
        # unenclosed surface) defers slot 0 exactly like a
        # low-information one.  Unmeasured (None) never defers.
        # [L7 completion] OR-branch rescue: strong moving-foreground
        # anchor coverage (>= 0.40) overrides the enclosure deferral
        # (the candidate is anchored on the moving subject even
        # though the frame enclosure contrast is low).
        _enc_low = (_efloor > 0.0 and _enc_f is not None
                    and _enc_f < _efloor)
        _fmf = _as_float(fg_motion_frac)
        _enc_rescue = (_fmf is not None and _fmf >= 0.40)  # [Part 4] unconditional
        if _enc_low and not _enc_rescue:
            self.deferred_low_enc += 1
            self.freeze_streak = 0
            self._streak_proto = None
            return False
        if _floor > 0.0:
            if _info < _floor:
                self.deferred_low_info += 1
                self.freeze_streak = 0
                self._streak_proto = None
                return False
            # [Build Z7f audit revision] provisional warm-up:
            # require freeze_warmup_frames consecutive gated,
            # richness-clearing frames with coherent stripped-
            # COLOUR prototypes before the permanent freeze.
            _warm = int(getattr(self.cfg, "freeze_warmup_frames", 3)
                        or 0)
            if _warm > 1:
                _proto = _colour_prototype(snap)
                _pgate = float(getattr(self.cfg, "freeze_proto_gate",
                                       15.0))
                if (_proto is not None and self._streak_proto is not None
                        and float(np.linalg.norm(
                            _proto - self._streak_proto)) > _pgate):
                    # view changed under the streak: restart here
                    self._streak_proto = _proto
                    self.freeze_streak = 1
                else:
                    if self._streak_proto is None and _proto is not None:
                        self._streak_proto = _proto
                    self.freeze_streak += 1
                if self.freeze_streak < _warm:
                    self.deferred_warmup += 1
                    return False
        self._bank.append(snap)
        # [L7 completion] the provisional-revocation clock starts
        # at freeze (10 frames to prove slot 0, then permanent).
        self._slot0_age = 0
        self._slot0_veto_streak = 0
        return True

    def note_slot0_verdict(self, verdict) -> bool:
        """[L7 completion] once-per-frame slot-0 verdict ageing.

        The runner calls this AT MOST once per frame (never from
        code paths that can run 0-2x per frame).  While the bank
        is non-empty and the slot-0 age is under 10 frames, each
        call ages slot 0 by one frame; at age 10 slot 0 is
        permanent and verdicts have no effect.  Within the
        provisional window: three CONSECUTIVE vetoes revoke the
        provisional freeze (bank cleared, streak/age/proto reset,
        ``revoked_provisional`` incremented, True returned so the
        runner can drop dependent state immediately); a hold
        resets the veto streak; an abstain neither increments nor
        resets it (absence of evidence is not evidence either
        way).  Inert (False, no state change) when the bank is empty.
        [Part 4] unconditional (the L7 flag is deleted)."""
        if not self._bank:
            return False
        if self._slot0_age >= 10:
            return False                       # permanent after frame 10
        self._slot0_age += 1
        action = getattr(verdict, "action", None)
        if action == "veto":
            self._slot0_veto_streak += 1
            if self._slot0_veto_streak >= 3:
                self._bank.clear()
                self.freeze_streak = 0
                self._streak_proto = None
                self._slot0_age = 0
                self._slot0_veto_streak = 0
                self.revoked_provisional += 1
                return True
        elif action == "hold":
            self._slot0_veto_streak = 0
        # abstain / unknown: streak untouched, never revokes here
        return False

    def note_ungated_frame(self) -> None:
        """[Build Z7g bug #5 fix] reset the provisional freeze
        warm-up streak.  The warm-up requires CONSECUTIVE gated,
        richness-clearing frames; Z7f left ungated frames neutral
        (neither advancing nor resetting), so gated builds
        separated by ungated frames could still complete a
        'consecutive' streak.  The runner calls this on every
        ungated frame before slot 0 freezes.  Once the bank is
        frozen the streak is meaningless and untouched."""
        if not self._bank:
            self.freeze_streak = 0
            self._streak_proto = None

    def distinctness(self, cand: PlaceSnapshot) -> float:
        """Fraction of candidate anchors with no bank anchor within
        one support radius (0 when the bank is empty/unmeasured)."""
        if not self._bank or cKDTree is None:
            return 0.0
        sup = float(cand.support_radius
                    or self._bank[0].support_radius or 0.0)
        if sup <= 0.0:
            return 0.0
        bank_anchors = np.vstack([e.anchors for e in self._bank])
        tree = cKDTree(bank_anchors)
        dist, _ = tree.query(cand.anchors, distance_upper_bound=sup)
        return float((~np.isfinite(dist)).mean())

    def consider_admission(
            self, cand: PlaceSnapshot
    ) -> Tuple[bool, AttentionVerdict, float]:
        """Admit ``cand`` as a new keyframe iff it clearly verifies
        against the bank AND is sufficiently distinct in layout.
        Slot 0 must never be bypassed: with an empty bank this only
        freezes the anchor (via :meth:`freeze_anchor` callers)."""
        verdict = self.verify(cand)
        distinct = self.distinctness(cand)
        cfg = self.cfg
        ok = (cand.gated and self._bank
              and len(self._bank) < cfg.max_keyframes
              and verdict.median_score is not None
              and verdict.median_score >= cfg.admit_median_min
              and (verdict.combined_score or 0.0) >= cfg.admit_mean_min
              and (verdict.slot0_median is None
                   or verdict.slot0_median >= cfg.admit_slot0_median_min)
              and distinct >= cfg.admit_distinct_min)
        if ok:
            self._bank.append(cand)
        return bool(ok), verdict, distinct

    # -- verification ------------------------------------------------------
    def _score_bank(self, cand: PlaceSnapshot) -> list:
        return [score_against(entry, cand, self.cfg)
                for entry in self._bank]

    def verify(self, cand: Optional[PlaceSnapshot]) -> AttentionVerdict:
        """Best-entry multi-cue verdict for a candidate snapshot."""
        cfg = self.cfg
        base = AttentionVerdict(action="abstain", combined_score=None,
                                median_score=None,
                                cue_scores={c: None for c in ALL_CUES},
                                active_kf_count=len(self._bank))
        if cand is None:
            base.reason = "bad_snapshot"
            return base
        if not self._bank:
            base.reason = "no_bank"
            return base
        # [Build Z7e regime contract] A gated/ungated candidate
        # mismatch no longer abstains wholesale.  Bank entries are
        # frozen/admitted gated-only (descriptor regime pure), but
        # LIVE builds are legitimately ungated whenever the motion
        # gate abstains (cold start, still subject, caller fg mask)
        # -- that is a production regime, not an error, and the Z7d
        # harness's post-hoc snapshot-flag flips were papering over
        # exactly this.  score_against abstains per-cue where the
        # descriptor spaces genuinely differ (STRUCTURE: object
        # frame + landmark-population density), while the patch-local
        # cues (COLOUR/SURFACE/BOUNDARY) and COVERAGE remain
        # comparable -- measured on same-image gated-vs-ungated
        # builds: COLOUR 0.84 / SURFACE 1.00 / BOUNDARY 0.82.
        # The verdict still carries regime_guarded=True whenever the
        # surviving report was scored cross-regime, and min_cues /
        # min_pairs abstentions below still apply unchanged.
        # Cross-regime HOLDs are honoured; veto/relax downgrade to
        # abstain further below (destructive actions need full-cue
        # evidence).
        scored = self._score_bank(cand)
        slot0 = scored[0]
        best_i, best = 0, slot0
        for i, ps in enumerate(scored):
            if ps.median is not None and (
                    best.median is None or ps.median > best.median):
                best_i, best = i, ps
        avail = [best.cue_scores[c] for c in ALL_CUES
                 if best.cue_scores.get(c) is not None]
        base.cue_scores = dict(best.cue_scores)
        base.n_matched = best.n_matched
        base.best_kf = best_i if best.n_matched else None
        base.slot0_median = slot0.median
        base.regime_guarded = best.regime_guarded
        base.active_kf_count = len(self._bank)
        if best.n_matched < cfg.min_pairs:
            base.reason = "too_few_pairs"
            return base
        if len(avail) < cfg.min_cues:
            base.reason = "too_few_cues"
            return base
        # Anti-hostage combine across entries: the frozen anchor
        # holds on its own verdict.  A non-anchor keyframe may
        # rescue a pose the anchor no longer recognises only with
        # a STRONG match (median >= nonanchor_hold_median) and
        # only while the anchor does not egregiously disagree --
        # a merely-adequate extra entry (cat5 wrong lock vs the
        # legitimately admitted t49 keyframe: median 0.638 vs
        # slot-0 0.607) must not vouch for a false lock.  An
        # abstaining anchor (no measurable overlap, e.g. a rotated
        # pose) does not block a strong keyframe rescue.
        # [p6ext audit] an under-cued slot 0 (fewer available cues
        # than cfg.min_cues -- a cross-regime or partially scored
        # frozen anchor) abstains as too_few_cues without _classify:
        # it must neither hold on its own nor veto/block a valid
        # keyframe rescue via the floor-median test below.  A fully
        # cued slot 0 keeps the _classify verdict (and its veto).
        slot0_avail = [slot0.cue_scores[c] for c in ALL_CUES
                       if slot0.cue_scores.get(c) is not None]
        slot0_under_cued = len(slot0_avail) < cfg.min_cues
        if slot0_under_cued:
            slot0_action, slot0_reason = "abstain", "too_few_cues"
        else:
            slot0_action, slot0_reason = _classify(slot0, cfg)
        best_action, best_reason = _classify(best, cfg)
        report, report_i = best, best_i
        if slot0_action == "hold":
            action, reason = "hold", "verified"
            report, report_i = slot0, 0
        elif best_action == "hold" and best_i != 0 \
                and best.median is not None \
                and best.median >= cfg.nonanchor_hold_median \
                and (slot0_under_cued or slot0.median is None
                     or slot0.median >= cfg.slot0_floor_median):
            action, reason = "hold", "verified_keyframe"
        elif slot0_action == "veto" and best_action == "veto":
            action, reason = "veto", "multi_cue_veto"
        elif slot0_action == "abstain" and best_action == "abstain":
            if "borderline_band" in (slot0_reason, best_reason):
                # [Build Z7b] scored but borderline: keep the best
                # report (median/cues stay visible to consumers such
                # as memory-verified seeding expansion).
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "unscorable"
                report = None
        elif slot0_action == "abstain" and best_action == "hold":
            # [Build Z7a fix] unscorable anchor + merely-adequate
            # non-anchor entry: neither verifies nor refutes --
            # abstain honestly instead of falling through to relax.
            # [Build Z7b] a borderline (band) anchor abstention is
            # labelled as such rather than as unscorable.
            if slot0_reason == "borderline_band":
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "anchor_unscorable_weak_keyframe"
        elif slot0_action == "veto":
            # [Build Z7f audit fix] the frozen anchor vetoes and no
            # keyframe met the rescue bar above: the anchor's veto
            # stands.  (Previously this fell into the generic else
            # and emitted relax/"verified" -- _classify's hold
            # reason leaking through a veto override.)
            action, reason = "veto", "slot0_floor_failed"
        else:
            action, reason = "relax", best_reason
        # [Build Z7e regime contract, safety half] cross-regime
        # evidence may HOLD (positive match on the comparable cues)
        # but may not VETO or RELAX: those are the destructive /
        # region-releasing actions consumers act on (the motion
        # gate clears its coasted region on veto), and they must
        # rest on full-cue evidence.  A cross-regime veto/relax is
        # downgraded to an honest abstention (median/cues stay
        # visible for diagnostics; matched-anchor expansion is
        # separately gated on hold, see matched_anchors).
        if cand.gated != self._bank[0].gated \
                and action in ("veto", "relax"):
            action, reason = "abstain", "regime_guarded_abstain"
        if report is not None:
            base.cue_scores = dict(report.cue_scores)
            base.n_matched = report.n_matched
            base.best_kf = report_i if report.n_matched else None
            base.regime_guarded = report.regime_guarded
            base.median_score = report.median
            base.combined_score = report.mean
        else:
            base.median_score = None
            base.combined_score = None
        base.action = action
        base.reason = reason
        return base

    def matched_anchors(self, cand: Optional[PlaceSnapshot],
                        verdict: Optional[AttentionVerdict] = None
                        ) -> Optional[np.ndarray]:
        """Current-map anchors verified against the bank (best
        entry's greedy pairs, STRUCTURE-cosine gated when available)
        -- the memory-verified cloud for region seeding.  None when
        the candidate does not verify (never expand on faith)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z7e] cross-regime expansion requires an actual
        # hold (borderline-band medians stay visible for same-
        # regime consumers; cross-regime pairs have no STRUCTURE
        # gate, so the verdict itself must carry the verification).
        # [Build Z9.5 F4] hold required UNCONDITIONALLY: same-regime
        # pairs DO have a STRUCTURE gate, but a same-regime veto /
        # relax / abstain verdict means the bank entry contradicts
        # the candidate -- expanding on it seeds the figure from a
        # rejected snapshot (slot0 veto 0.301 must not expand kf1).
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
            idx = ps.cand_idx[keep]
        else:
            idx = ps.cand_idx
        if len(idx) < self.cfg.min_pairs:
            return None
        return cand.anchors[idx]

    def matched_anchor_pairs(
            self, cand: Optional[PlaceSnapshot],
            verdict: Optional[AttentionVerdict] = None,
            with_idx: bool = False
            ) -> Optional[Tuple]:
        """[Build Z7e] :meth:`matched_anchors` plus the per-pair
        multi-cue descriptor cosine (median over the cues that
        scored for that pair; STRUCTURE abstains cross-regime).

        Returns ``(anchors, pair_cos)`` aligned row-for-row (plus
        candidate-snapshot row indices when ``with_idx=True``, for
        callers that intersect the pairs with a per-place mask
        such as current-frame foreground identity), or ``None``
        exactly when :meth:`matched_anchors` would return ``None``
        (same verdict gates, same STRUCTURE pair gate).
        The figure seed filter consumes ``pair_cos`` as its
        appearance evidence (see ``figure.filter_seed_points``), so
        the production path computes it here instead of callers
        recomputing descriptor cosines ad hoc -- and, crucially,
        with honest snapshot regime flags (no flag mutation)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z9.5 F4] hold required unconditionally (see
        # matched_anchors); regime_guarded only affects cue gating.
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        ref = self._bank[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
        else:
            keep = np.ones(len(ps.cand_idx), bool)
        idx = np.flatnonzero(keep)
        if len(idx) < self.cfg.min_pairs:
            return None
        # per-pair median cosine over the scored descriptor cues
        cols = []
        for cue in DESCRIPTOR_CUES:
            if ps.regime_guarded and cue == "STRUCTURE":
                continue  # cross-regime: not comparable (see verify)
            if cue == "COLOUR" and ref.mats[cue].shape[1] == 8:
                # [Build Z7f audit fix] same v2 masking as
                # score_against: metadata slots excluded, pairs
                # without a chromatic measurement on both sides
                # contribute NaN (nanmedian over remaining cues).
                # [Phase A] v2-stub-only, as in score_against:
                # production v1 COLOUR (61 dims) has no metadata
                # tail and takes the plain full-width cosine.
                _, cos = _median_cosine(
                    ref.mats[cue], cand.mats[cue],
                    ps.ref_idx, ps.cand_idx, 1,
                    use_cols=slice(0, 6),
                    pair_valid=_colour_pair_valid(
                        ref.mats[cue], cand.mats[cue],
                        ps.ref_idx, ps.cand_idx))
            else:
                _, cos = _median_cosine(ref.mats[cue], cand.mats[cue],
                                        ps.ref_idx, ps.cand_idx, 1)
            cols.append(cos)
        if not cols:
            return None
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            pair_cos = np.nanmedian(np.vstack(cols), axis=0)
        pair_cos = np.where(np.isfinite(pair_cos), pair_cos, 0.0)
        sel = idx
        if with_idx:
            return (cand.anchors[ps.cand_idx[sel]], pair_cos[sel],
                    ps.cand_idx[sel])
        return cand.anchors[ps.cand_idx[sel]], pair_cos[sel]
```
