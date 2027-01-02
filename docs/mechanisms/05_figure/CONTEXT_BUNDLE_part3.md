    if _close_r > 0 and region.any():
        _rys, _rxs = np.nonzero(region)
        _by0 = max(0, int(_rys.min()) - _close_r)
        _by1 = min(shape[0], int(_rys.max()) + _close_r + 1)
        _bx0 = max(0, int(_rxs.min()) - _close_r)
        _bx1 = min(shape[1], int(_rxs.max()) + _close_r + 1)
        _crop = region[_by0:_by1, _bx0:_bx1]
        _closed_crop = binary_closing(
            _crop, structure=_kernel_x, iterations=_close_r)
        closed = np.zeros(shape, bool)
        closed[_by0:_by1, _bx0:_bx1] = _closed_crop
        closed |= region
    elif region.any():
        closed = region.copy()
    else:
        closed = region.copy()
    filled = binary_fill_holes(closed)
    #: [G5/CF-14] cap hole-fill additions: a sparse grown rim that
    #: happens to close a large loop must not flood the enclosed
    #: area into the figure (cat5 pre-cap mask: 1787 filled px vs
    #: 426 seed px).  Additions are capped at
    #: max(3x closed_px, 8x seed_px) -- generous for legit donut /
    #: interior closure (measured thin-ring donut additions
    #: 2.0x closed pass; probeG5) while rejecting loop-floods.
    #: Rejection keeps the closed mask and is recorded.
    _fill_add_px = int((filled & ~closed).sum())
    _fill_cap_px = max(3 * int(closed.sum()), 8 * int(n_seed))
    _fill_rejected = bool(_fill_add_px > _fill_cap_px)
    if _fill_rejected:
        filled = closed.copy()
    if _wall.any():
        # Exterior-connected background in the closed set.  Wall
        # additions within the closing radius of that background
        # are an exterior rind/bridge and are removed; wall pixels
        # sealing an enclosed interior stripe are farther than
        # that from exterior background and survive hole-fill.
        _bg_lab, _n_bg = label(~closed)
        if _n_bg:
            _border_labels = np.unique(np.concatenate([
                _bg_lab[0, :], _bg_lab[-1, :],
                _bg_lab[:, 0], _bg_lab[:, -1]]))
            _border_labels = _border_labels[_border_labels > 0]
            if _border_labels.size:
                _ext_bg = np.isin(_bg_lab, _border_labels)
                _near_ext = binary_dilation(
                    _ext_bg, structure=_kernel_x,
                    iterations=max(1, _close_r))
                filled &= ~(_wall & _near_ext)
    _par_stripped_px = 0
    if par_hard is not None:
        _filled_pre_par = filled.copy()
        if _par_eroded is not None:
            #: [I1b] strip with the SAME inside-definition as growth
            #: (the _par_inside arbitration above): strong-enclosure
            #: interior counts as inside, so the strip cannot remove
            #: fill additions the waiver deliberately admitted
            #: (measured cat1 t15: 251 truly-removed torso px the
            #: eroded-only strip took out of `filled` while growth
            #: had admitted them; synthetic hole-band px likewise).
            #: Corroborated depth edges still strip everywhere --
            #: the corroboration term is unchanged.
            # [Stage1/N1] SAME inside-definition as growth: under
            # par_waive_connected the waiver reads the seed-connected
            # deep-enclosure mask, so the strip must too -- an
            # unconnected deep pocket's ridge must strip here even
            # though raw enc >= 0.85, or closing/fill re-admits what
            # growth rejected.
            _par_inside_full = _par_eroded | (
                _enc_deep_conn if _enc_deep_conn is not None
                else (enclosure >= 0.85))
            filled = filled & (~(par_hard
                                 & (~_par_inside_full | _par_corr)))
        else:
            filled = filled & (~par_hard)
        _par_stripped_px = int((_filled_pre_par & ~filled).sum())
    lab_img, _ = label(filled)
    keep = np.unique(lab_img[seed_mask])
    keep = keep[keep > 0]
    # [p6ext audit] when the par_hard strip removed EVERY seed's
    # component, `keep` is empty: under a parallax veto nothing may
    # leak in (the disconnected filled region was previously
    # unioned wholesale).  With par_hard=None the legacy behaviour
    # (filled kept whole) is bit-identical.
    if keep.size:
        added = np.isin(lab_img, keep) & filled
    elif par_hard is not None:
        added = np.zeros(shape, bool)
    else:
        added = filled
    # Union with the grown region: closing may erode border tendrils,
    # and grown pixels are never removed.  The component restriction
    # applies to ADDED pixels only, which is what stops a
    # closing-bridged parallax crossing from becoming a leak.
    mask = region | added
    n_filled = int((mask & ~region).sum())
    if int(mask.sum()) <= n_seed:
        return _abstain("growth_empty")

    contour = mask & ~binary_erosion(mask)
    prob_growth = np.clip(gaussian_filter(mask.astype(np.float64),
                                          float(cfg.soft_sigma),
                                          mode="nearest"),
                          0.0, 1.0)
    # [Build Z7c] border-ownership gain fusion (read-only gain layer;
    # the binary mask above stays the measured consistency region).
    # [Build Z7f audit fix] corrected fusion: enclosure [0,1] as
    # unipolar support, growth [0,1] as the bipolar backbone
    # (see _fuse_gain); the signed map is not retained.
    prob = _fuse_gain(enclosure, prob_growth, dord,
                      tuple(cfg.ownership_weights))
    barrier = _barrier_weight(layers, cfg, par)
    contrib: Dict[str, float] = {}
    cc = np.asarray(layers.cause)[contour]
    for code, name in ((CAUSE_MULTI, "multi_cue"),
                       (CAUSE_COLOUR_ONLY, "colour_only"),
                       (CAUSE_TEXTURE_ONLY, "texture_only"),
                       (CAUSE_MOTION_ONLY, "motion_only"),
                       (CAUSE_LUMINANCE_ONLY, "luminance_only")):
        contrib[f"contour_{name}"] = float(np.mean(cc == code)) \
            if cc.size else 0.0
    contrib["barrier_mean_on_contour"] = float(barrier[contour].mean()) \
        if contour.any() else 0.0
    if par is not None:
        contrib["parallax_mean_on_contour"] = float(par[contour].mean()) \
            if contour.any() else 0.0
    contrib["interior_colour_dist_median"] = float(np.median(d_glob[mask]))
    contrib["interior_b_texture_median"] = float(np.median(tex[mask]))
    contrib["interior_local_std_median"] = float(np.median(lstd[mask]))
    contrib["filled_hole_pixels"] = float(n_filled)
    contrib["seed_pixels"] = float(n_seed)
    contrib["enclosure_mean_in_mask"] = float(enclosure[mask].mean()) \
        if mask.any() else 0.0
    # [Build Z7d] enclosure saturation audit: percentiles, the
    # fraction clipped at exactly 1.0, and in/out contrast (the Z7c
    # barrier saturated ~95% of real frames; contrast near 0 with a
    # clip fraction near 1 flags a saturated field honestly).
    _enc_out = enclosure[~mask]
    contrib["enclosure_mean_out_mask"] = float(_enc_out.mean()) \
        if _enc_out.size else 0.0
    contrib["enclosure_contrast"] = contrib["enclosure_mean_in_mask"] \
        - contrib["enclosure_mean_out_mask"]
    contrib["enclosure_frac_at_1"] = float(np.mean(enclosure >= 1.0 - 1e-6))
    _ep = np.percentile(enclosure, (10.0, 50.0, 90.0))
    contrib["enclosure_p10"] = float(_ep[0])
    contrib["enclosure_p50"] = float(_ep[1])
    contrib["enclosure_p90"] = float(_ep[2])
    contrib["ownership_mean_in_mask"] = float(prob[mask].mean()) \
        if mask.any() else 0.0
    _shadow = getattr(layers, "shadow", None)
    if _shadow is not None and contour.any():
        contrib["shadow_mean_on_contour"] = float(
            np.asarray(_shadow, float)[contour].mean())
    if dord is not None:
        contrib["depth_order_mean_in_mask"] = float(dord[mask].mean()) \
            if mask.any() else 0.0
        contrib["depth_order_mean_on_seeds"] = float(dord[seed_mask].mean()) \
            if n_seed else 0.0
    _si = dict(seed_info or {})
    _si["par_hard_px"] = int(par_hard.sum()) if par_hard is not None else 0
    _si["par_frontier_vetoes"] = int(_par_frontier_vetoes)
    _si["dispute_admitted_px"] = int(_dispute_admitted_px)
    _si["dispute_colour_only_px"] = int(_dispute_colour_only_px)
    _si["dispute_texture_only_px"] = int(_dispute_texture_only_px)
    _si["frontier_evals"] = int(_frontier_evals)
    _si["rej_colour_px"] = int(_rej_colour_px)
    _si["rej_texture_px"] = int(_rej_texture_px)
    _si["rej_both_px"] = int(_rej_both_px)
    _si["rej_witness_px"] = int(_rej_witness_px)
    _si["rej_ridge_px"] = int(_rej_ridge_px)
    _si["fill_additions_px"] = int(_fill_add_px)
    _si["fill_rejected"] = bool(_fill_rejected)
    _si["par_stripped_px"] = int(_par_stripped_px)
    if _dbg:
        debug_out.update({
            "dispute_colour_only_enc_ge_065": int(_dbg_co_enc65),
            "dispute_colour_only_enc_eq_050": int(_dbg_co_enc50),
            "par_waived_by_enc_gt_085": int(_dbg_par_waived85),
            "depth_resets": int(_dbg_depth_resets),
            "depth_resets_surrounded_by_disputed": int(
                _dbg_depth_resets_surrounded),
            "disputed_crossing_strong_wall": int(
                _dbg_disputed_strong_wall),
            "global_ok": np.asarray(global_ok, bool).copy(),
            "near_ok": _dbg_near_dense.copy(),
            "shade_dir_ok": np.asarray(_shade_dir_ok, bool).copy(),
            "par_hard": (None if par_hard is None
                         else np.asarray(par_hard, bool).copy()),
            "disp_depth": np.asarray(_disp_depth).copy(),
            "disp_mask": np.asarray(_disp_mask, bool).copy(),
            "seed_mask": np.asarray(seed_mask, bool).copy(),
            "region_pre_fill": np.asarray(region, bool).copy(),
            "d_glob": np.asarray(d_glob, float).copy(),
        })
    return FigureRegion(mask=mask, prob=prob, contour=contour,
                        abstain_reason=None, available=available,
                        contributions=contrib, seed_pixels=n_seed,
                        mask_pixels=int(mask.sum()),
                        enclosure=enclosure, ownership=prob,
                        seed_source=seed_source,
                        seed_info=_si)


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


def mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) inclusive bbox of a mask, or None if empty."""
    m = np.asarray(mask, bool)
    if m.ndim != 2 or not m.any():
        return None
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


# ----------------------------------------------------------------------
# [Build Z7e] verified temporal F persistence + dorsal parallax raster
# ----------------------------------------------------------------------
def _sample_bilinear(field: np.ndarray, xs: np.ndarray,
                     ys: np.ndarray) -> np.ndarray:
    """Bilinear sample of a 2D field at float (xs, ys).

    [Build Z7f audit fix] sample positions outside
    [0, w-1] x [0, h-1] return 0.0 -- a warped mask pixel whose
    source left the frame is ABSENT, not smeared in from the
    border.  (Previously coordinates were clipped to the edge,
    dragging border values inward and inventing mask support
    along the frame rim during fast pans.)"""
    f = np.asarray(field, float)
    h, w = f.shape[:2]
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    inside = (xs >= 0.0) & (xs <= w - 1.0) & (ys >= 0.0) & (ys <= h - 1.0)
    xs_c = np.clip(xs, 0.0, w - 1.0)
    ys_c = np.clip(ys, 0.0, h - 1.0)
    x0 = np.floor(xs_c).astype(int)
    y0 = np.floor(ys_c).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = xs_c - x0
    fy = ys_c - y0
    sampled = ((1 - fx) * (1 - fy) * f[y0, x0] + fx * (1 - fy) * f[y0, x1]
               + (1 - fx) * fy * f[y1, x0] + fx * fy * f[y1, x1])
    return np.where(inside, sampled, 0.0)


def corroboration_ok(cold_pts, n_kept, cold_lab_median=None,
                       ref_lab=None, lab_gate=34.0, min_cold=3,
                       min_frac=0.20, strong_cold=6) -> bool:
    """[Build Z8d Part 1 #4] cold-corroboration witness for the
    temporal-persistence TTL reset.

    A pop corroborates (resets TTL + overwrites the stored mask
    with a fresh prototype) only when ALL hold:
    * at least ``min_cold`` cold-verified kept seed points;
    * cold corroboration is substantial: cold points are at
      least ``min_frac`` of all kept seeds OR at least
      ``strong_cold`` independent cold points survive.  (A
      3-point cold minority riding a 90%-temporal cluster --
      the cat5 tree-lock measured at t236: fg_cold=3 of 51
      candidates, 27 kept, 10 inside the true cat mask -- must
      not reset the clock; but 6+ cold points at ~12% share on a
      temporal-dominated still-cat pop (cat5 t99: 6/51) are
      genuine tracked-foreground corroboration -- the pure
      frac>=0.20 form aged those TTLs into coverage loss.)
    * when a stored pure prototype exists, the median Lab at the
      cold points lies within ``lab_gate`` of it (cold points on
      a drifted surface must not re-anchor the track).
    Genuine still-cat persistence passes (cold pool is the
    tracked foreground identity, on-prototype by the seed
    filter's own belief gate).  Non-corroborated pops take the
    temporal-validation path instead (geometry refresh only,
    prototype preserved, TTL ages) -- never a hard abstain."""
    n_cold = 0 if cold_pts is None else len(cold_pts)
    if n_cold < int(min_cold):
        return False
    #: [G5/CF-16] no kept seeds (n_kept 0/None) means nothing exists
    #: to corroborate: the fraction test below must not be skipped
    #: into a True by its `if n_kept` guard.  (cold_pts=None already
    #: abstains via n_cold=0 above.)
    if not n_kept:
        return False
    if n_kept and n_cold < int(strong_cold) \
            and n_cold / float(n_kept) < float(min_frac):
        return False
    if cold_lab_median is not None and ref_lab is not None:
        if float(np.linalg.norm(
                np.asarray(cold_lab_median, float)
                - np.asarray(ref_lab, float))) > float(lab_gate):
            return False
    return True


@dataclass
class TemporalFigurePersistence:
    """Verified-F temporal seed persistence (second seed source).

    Holds the last VERIFIED F mask plus its interior Lab prototype.
    Per frame the caller warps the mask forward with backward-map
    flow (cur->prev) and samples interior core points; those points
    enter :func:`filter_seed_points` gated by the CURRENT frame's
    enclosure and by Lab consistency to the stored prototype, so
    drift onto blanket/blinds/shelf self-terminates.  ``ttl`` bounds
    consecutive unpopped frames: exceeding it drops the state and
    the caller abstains (no coordinate coasting, no Z4-style
    hacks).  Refresh happens ONLY through :meth:`store` on a
    verified pop.  Cold start (no state): no temporal candidates --
    the caller seeds from matched anchors only.
    """
    mask: Optional[np.ndarray] = None
    lab: Optional[np.ndarray] = None
    age: int = 0
    ttl: int = 5

    @property
    def active(self) -> bool:
        return self.mask is not None and bool(np.asarray(self.mask).any())

    def clear(self) -> None:
        self.mask = None
        self.lab = None
        self.age = 0

    def store(self, mask: np.ndarray, image: np.ndarray,
              lab_points: Optional[np.ndarray] = None,
              preserve_lab: bool = False) -> bool:
        """Record a verified F mask + interior Lab prototype.
        Returns False (state untouched) if the mask has no interior
        to prototype from.

        Prototype purity [Build Z7e]: when ``lab_points`` (the
        cold-verified kept seed points of this frame) are given,
        the prototype is the median Lab AT THOSE POINTS -- never
        over the grown mask, whose frontier may have leaked onto
        blanket/blinds (a contaminated prototype would then gate
        temporal points IN instead of out, self-sustaining the
        leak).  Temporal-only pops pass ``preserve_lab=True`` to
        refresh the mask geometry while keeping the pure
        prototype; drifted points then fail the Lab gate and the
        track self-terminates."""
        m = np.asarray(mask, bool)
        if m.ndim != 2 or not m.any():
            return False
        if np.ndim(image) == 3 and np.shape(image)[2] == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab = np.stack(_rgb_to_lab(np.asarray(image)), axis=-1)
        elif np.ndim(image) == 2:
            # [p6ext audit] greyscale: CIE L* prototype (a/b = 0)
            # via the same _rgb_to_lab path -- raw grey medians are
            # NOT L* and gated every temporal point out.
            lab = np.stack(_rgb_to_lab(np.repeat(
                np.asarray(image)[..., None], 3, axis=-1)), axis=-1)
        else:
            lab = None
        proto = None
        if preserve_lab and self.lab is not None:
            proto = self.lab
        elif lab_points is not None and len(lab_points) and lab is not None:
            h, w = m.shape
            pts = np.asarray(lab_points, float)
            xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
            ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
            proto = np.median(lab[ys, xs], axis=0)
        if proto is None:
            core = binary_erosion(m, structure=np.ones((3, 3), bool),
                                  iterations=2)
            src = core if core.any() else m
            if lab is not None:
                proto = np.median(lab[src], axis=0)
            else:
                proto = np.array(
                    [float(np.median(np.asarray(image, float)[src])),
                     0.0, 0.0])
        # [Build Z7e prototype freeze] a later cold refresh may
        # only move the prototype when the new seed Lab agrees
        # with the stored reference (within the seed filter's Lab
        # gate); a far-off candidate (drifted surface) preserves
        # the verified reference instead of re-anchoring onto it.
        if (lab_points is not None and len(lab_points)
                and self.lab is not None and not preserve_lab):
            if float(np.linalg.norm(
                    np.asarray(proto, float) - self.lab)) \
                    > float(SeedFilterConfig().lab_gate):
                proto = self.lab
        self.mask = m.copy()
        self.lab = np.asarray(proto, float)
        # NOTE: age is NOT reset here -- the caller reports the
        # outcome via note_outcome (cold-corroborated pops reset;
        # temporal-only pops age toward TTL expiry).
        return True

    def warp_forward(self, flow_cur_to_prev: np.ndarray) \
            -> Optional[np.ndarray]:
        """Warp the stored mask onto the current grid.  ``flow`` is
        dense backward-map flow (H, W, 2): the prev-frame location
        of current pixel (x, y) is (x + fx, y + fy)."""
        if not self.active:
            return None
        fl = np.asarray(flow_cur_to_prev, float)
        h, w = self.mask.shape
        if fl.shape != (h, w, 2):
            raise ValueError(f"flow shape {fl.shape} != mask {(h, w, 2)}")
        yy, xx = np.mgrid[0:h, 0:w]
        sampled = _sample_bilinear(self.mask.astype(float),
                                   xx + fl[..., 0], yy + fl[..., 1])
        return sampled > 0.5

    def core_points(self, warped: np.ndarray,
                    max_points: int = 48) -> np.ndarray:
        """Interior core candidate points (x, y) from a warped mask:
        eroded-region samples (distance-peak fallback for thin
        masks), stride-capped deterministically."""
        m = np.asarray(warped, bool)
        if m.ndim != 2 or not m.any():
            return np.zeros((0, 2), float)
        core = binary_erosion(m, structure=np.ones((3, 3), bool),
                              iterations=2)
        if not core.any():
            dist = distance_transform_edt(m)
            core = dist >= max(1.0, 0.7 * float(dist.max()))
        ys, xs = np.nonzero(core)
        n = len(xs)
        if n > int(max_points):
            sel = np.linspace(0, n - 1, int(max_points)).round().astype(int)
            xs, ys = xs[sel], ys[sel]
        return np.column_stack([xs.astype(float), ys.astype(float)])

    def note_outcome(self, popped: bool,
                     corroborated: bool = False) -> bool:
        """Age the state by one frame; returns True while it
        survives.

        [Build Z7e decay] only a COLD-CORROBORATED pop (the frame
        contributed bank-matched kept seeds) resets the TTL clock.
        A temporal-only pop -- the stored mask carrying itself --
        ages the state exactly like a failure: after ``ttl``
        consecutive uncorroborated frames the state is dropped and
        the caller abstains, instead of coasting a drifted mask
        forever (measured on cat3: a 29-frame temporal-only carry
        onto the white blanket)."""
        if not self.active:
            return False
        if popped and corroborated:
            self.age = 0
            return True
        self.age += 1
        if self.age > int(self.ttl):
            self.clear()
            return False
        return True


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

### `channels_placemap/placemap_v2_precompute.py:330-380` — def `_rgb_to_lab`

```python
def _rgb_to_lab(rgb: np.ndarray, *, grey_world: bool = False,
                border_illuminant: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sRGB (uint8 / float 0-255 / float 0-1) -> CIELAB (D65), vectorized.

    [Build F3 / #3] Input scale is normalised by the single ``_rgb01``
    helper (integer or float-max>1.5 -> /255; float [0, 1] untouched), so
    a uint8 frame and its float [0, 1] twin produce identical Lab.
    After illuminant gains, linear values above 1.0 (possible where a
    gain > 1 amplifies a bright sample) are kept as-is on the
    ``border_illuminant`` path [Build H]: clipping them saturates a
    gain-dependent (hence view-dependent) pixel set and distorts a*, b*
    asymmetrically between views of one object.  This is deliberately
    NOT a global ``lin /= lin.max()`` rescale either, which would
    multiply every (including unsaturated) pixel by 1/max and shift
    a*, b* exposure-dependently.  [Build F3b doc check] The
    ``grey_world`` branch below keeps its per-pixel ``np.clip(lin, 0, 1)``
    saturation handling -- no peak rescale anywhere.
    [Build L / #14 audit] the asymmetry is intentional and pinned by
    tests/test_m70_frontend_isolation.py: keep both behaviours as-is.
    """
    #: [Commit B/F8] 2-D grayscale guard: a single-channel frame is
    #: replicated to RGB (grey in = grey Lab out, a*=b*=0) instead of
    #: crashing / mis-broadcasting downstream in srgb_to_linear.
    _rgb_in = np.asarray(rgb)
    if _rgb_in.ndim == 2:
        _rgb_in = np.stack([_rgb_in, _rgb_in, _rgb_in], axis=-1)
    a = _rgb01(_rgb_in)
    from fixed_features.filters import M_srgb_to_xyz, srgb_to_linear

    lin = srgb_to_linear(a)
    if grey_world:
        # Illuminant gains act on linear light, not gamma-coded samples.
        means = lin.mean(axis=(0, 1))
        lin = lin * (float(means.mean()) / np.maximum(means, 1e-4))
        lin = np.clip(lin, 0.0, 1.0)
    elif border_illuminant:
        # No global peak rescale: forcing highlights below 1.0 would
        # multiply every channel by k and shift a*, b* by ~k^(1/3).
        # [Build H] NO per-pixel saturation clip after gains: gains are
        # view-dependent (e.g. R x2.8 on a dark blue backdrop), so clipping
        # at 1.0 saturates DIFFERENT pixel sets in different views of the
        # same object -- a view-dependent a*/b* distortion measured on
        # ETH-80 warm pairs.  Linear light > 1 is legitimate radiance
        # (scene-referred); the cube-root Lab branch handles t > 1.
        # Sensor saturation belongs to the image itself, upstream.
        #: [S2.2-4] gains estimated over measurable border pixels
        #: only (per-channel linear clip/shadow rule, same family
        #: as _snr_valid_mask) so a clipped border cannot skew them.
        lin = lin * _border_illuminant_gains(
            lin, valid=_illuminant_valid_mask(lin))
    return _lab_from_linear(lin)
```

### `consensus/consensus.py:179-241` — class `BoundaryLayers`

```python
class BoundaryLayers:
    """Dense typed boundary output.  ``motion`` is None when motion
    was unobservable (flow not supplied); ``colour`` likewise for
    greyscale input.  All other arrays are always measured."""
    cause: np.ndarray             # int8 HxW cause codes (CAUSE_*)
    strength: np.ndarray          # float32 HxW summed capped cue ratios
    luminance: np.ndarray         # activity_lum ratio map (max over scales)
    colour: Optional[np.ndarray]  # activity_col ratio map, or None
    texture: np.ndarray           # two-sided local-std difference:
                                  #   max(|E(x+d)-E(x-d)|,
                                  #       |E(y+d)-E(y-d)|) / (2d),
                                  #   E = gaussian local std of L*
                                  #   (sigma=texture_sigma), d=texture_offset
    motion: Optional[np.ndarray]  # flow gradient norm, or None
    available: Dict[str, bool]    # per-cue observability
    # [Build Z7c] two-part physical shadow likelihood in [0,1] (edge-
    # gated): high where a luminance edge is consistent with a cast
    # shadow (chromaticity preserved AND uniform multiplicative
    # attenuation on the darker side).  A tag, never a deletion: raw
    # cue maps and causes are unchanged; downstream F/ownership may
    # down-weight shadow-consistent edges.
    shadow: Optional[np.ndarray] = None
    # [Build Z7d] pre-ridge-assignment activity maps (before the
    # thin ridge assignment that produces `luminance`/`colour`;
    # [G6] the retired 5x5 maximum_filter pooling and its import
    # were removed -- assignment is _thin_ridge_assign since 6b):
    # crisp centre-surround flank peaks, exposed so downstream
    # consumers (F's enclosure barrier) can use a non-dilated edge
    # map through interior_field's own normalisation instead of the
    # blocky pooled map.  B typing still reads ONLY the pooled maps
    # (unchanged bit-for-bit); these fields are read-only exports.
    luminance_pre: Optional[np.ndarray] = None
    colour_pre: Optional[np.ndarray] = None
    # [Cleanup-2] per-pixel 3-state motion observability: True where
    # the motion cue is MEASURED trustworthy, False where the FB
    # check abstains (pair doesn't close / unverifiable border).
    # None when no flow was supplied.  ``motion`` itself stays
    # zeroed at abstains (backwards-compatible cause typing), so
    # without this mask can't-tell is indistinguishable from a
    # measured zero gradient.
    motion_valid: Optional[np.ndarray] = None
    # [Phase 3] unsuppressed typing exports: cause/strength recomputed
    # from the RAW pooled luminance map (periodic suppression off).
    # Figure's exterior wall cap reads these when present, so
    # periodic suppression (typing/display only) cannot demote
    # walls.  None when periodic_strength == 0 (cause/strength are
    # already the raw typing then).  periodic_mask marks pixels
    # where suppression was applied (ridge groups >= min_groups).
    cause_raw: Optional[np.ndarray] = None
    strength_raw: Optional[np.ndarray] = None
    periodic_mask: Optional[np.ndarray] = None
    # [Stage D1] read-only hue-pair fields (NO gating change):
    # per-pixel max over horizontal/vertical flank pairs (offset
    # = texture_offset) of the Lab unit-chroma-direction distance
    # |du| where BOTH flanks carry chroma >= hue_cmin, and the
    # paired min-side chroma magnitude.  Zero where either flank
    # is low-chroma (abstain: white/grey/dark-safe).  Conventions
    # mirror figure.py's direction witnesses (shade_dir_cmin=5.0,
    # |du| bounds 0.12 shadow-step / 0.25 drift).  None for
    # greyscale input.  Raw specialist maps and cause typing are
    # untouched; consumers may read these for veto evidence.
    hue_disagree: Optional[np.ndarray] = None
    chroma_pair_strength: Optional[np.ndarray] = None
```

### `consensus/consensus.py:89-89` — const `CAUSE_COLOUR_ONLY`

```python
CAUSE_COLOUR_ONLY = 2
```

### `consensus/consensus.py:88-88` — const `CAUSE_LUMINANCE_ONLY`

```python
CAUSE_LUMINANCE_ONLY = 1
```

### `consensus/consensus.py:91-91` — const `CAUSE_MOTION_ONLY`

```python
CAUSE_MOTION_ONLY = 4
```

### `consensus/consensus.py:92-92` — const `CAUSE_MULTI`

```python
CAUSE_MULTI = 5
```

### `consensus/consensus.py:90-90` — const `CAUSE_TEXTURE_ONLY`

```python
CAUSE_TEXTURE_ONLY = 3
```

### `enclosure/enclosure.py:315-369` — def `_enclosure_map`

```python
def _enclosure_map(arr: np.ndarray, is_colour: bool,
                   layers: BoundaryLayers,
                   texture_ridge: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Dense enclosure from a *normalised* composed barrier (HxW
    retained — never collapsed to a scalar here; see
    :func:`_diffuse_enclosure` for why the diffusion is driven
    directly).  Returns (interior [0,1], signed [-1,1]).

    Barrier = max(luminance edge, chroma edge), each normalised to
    [0,1] against the frame's own noise floor + p90 scale:
    ``_edge_magnitude(lum)`` for luminance, and — colour frames —
    ``_normalise_magnitude`` over the *pre-dilation* ``act_col`` map
    (``layers.colour_pre``; pooled ``layers.colour`` only as a
    pre-Z7d fallback).  The Z7c version fed the pooled act_col map
    clipped to [0,1], bypassing all normalisation: cost flooded and
    the enclosure clipped to 1.0 across ~95% of real frames.
    Greyscale frames have no chroma barrier: luminance edge only."""
    if is_colour:
        pl = planes_from_rgb(arr, linear_chroma=True)
        if pl is not None and "lum" in pl:
            lum = np.asarray(pl["lum"], float)
        else:
            # [p6ext audit] fallback: reduce RGB to 2D luminance
            # (_edge_magnitude takes 2D) and scale by dtype BEFORE
            # dividing -- unconditional /255 crushed [0, 1] floats.
            _fb = np.asarray(arr, float)
            if _fb.ndim == 3:
                _fb = _fb.mean(axis=-1)
            if np.asarray(arr).dtype == np.uint8 or \
                    (_fb.size and float(_fb.max()) > 1.5):
                _fb = _fb / 255.0
            lum = _fb
        lum = np.asarray(lum, float)
        edge = _edge_magnitude(lum)
        act = getattr(layers, "colour_pre", None)
        if act is None:
            act = layers.colour  # pre-Z7d layers: pooled fallback
        if act is not None:
            e_col = _normalise_magnitude(np.asarray(act, float))
            edge = np.maximum(edge, e_col)
    else:
        lum = np.asarray(arr, float)
        if np.asarray(arr).dtype == np.uint8 or \
                (lum.size and float(lum.max()) > 1.5):
            lum = lum / 255.0
        edge = _edge_magnitude(lum)
    if texture_ridge:
        # [Build Z8b L6a] ridge-gated texture barrier augmentation.
        # Explicit flag: callers can compute/inspect raw (False) and
        # augmented (True) enclosures independently; raw layers are
        # never mutated.  NEVER raw texture/lstd into the barrier.
        edge = np.maximum(edge, _texture_ridge(arr, layers))
    interior = _diffuse_enclosure(arr.shape[:2], np.clip(edge, 0.0, 1.0))
    signed = (2.0 * interior - 1.0).astype(np.float32)
    return interior, signed
```

### caller `orchestrator/runner.py:78-106` (references `build_figure`)

```python
                     for k, v in corr.items() if k in by]
        if not pairs:
            return by, np.zeros((0, 3)), np.zeros((0, 2))
        return (by, np.array([a for a, _b in pairs], float),
                np.array([b for _a, b in pairs], float))
    except Exception:
        return None, None, None


def _stamp_wall_union(par_map, layers, fig_cfg):
    """[Stage A/M3] seed-stamp clipping wall = parallax-hard wall
    UNION strong typed wall.  Previously an if/elif at the call
    site made them mutually exclusive -- on a
    parallax-present frame the typed wall never clipped the stamp
    (and vice versa), although build_figure's growth gates read
    both evidences independently.  Either evidence absent -> the
    other alone; both absent -> None (no clipping)."""
    _swall = None
    if par_map is not None:
        _swall = np.asarray(par_map, float) \
            >= float(fig_cfg.parallax_hard)
    if layers is not None:
        from figure.figure import strong_typed_wall as _stw
        _typed = _stw(layers, float(fig_cfg.strength_norm))
        _swall = _typed if _swall is None else (_swall | _typed)
    return _swall


# --------------------------------------------------------------- track map
```

### caller `orchestrator/runner.py:570-598` (references `filter_seed_points`)

```python
        self._pred2d: Dict[Any, Tuple[float, float]] = {}
        #: [Build Z3] loop-closing state (all opt-in, default OFF).
        #: [Build Z4 opt-in] debug-loop fixes; ALL default False so
        #: legacy behaviour is bit-identical.  cf spatial smoothing,
        #: robust belief bbox, local-only ordinal edges, maintained
        #  _ref2d population, motion-gated tracked places.
        #: [Build Z5 opt-in] channel-geometry fixes (additive boundary
        #: cues, typed STRUCTURE enumeration/selection, local COLOUR
        #: step threshold, coverage-fill place pool).  Default OFF ->
        #: legacy geometry emission bit-identical.
        #: [Build Z7e] read-only F (figure) gain layer.  Default OFF:
        #: Stage-1 behaviour above is bit-identical.  When ON, each
        #: frame additionally computes B layers + a verified-seed F
        #: region (cold matched anchors and/or verified-F temporal
        #: persistence, both through figure.filter_seed_points) and
        #: stores it on ``last_figure_region``.  F NEVER writes back
        #: into the tracked map, evidence, or any raw channel map
        #: (Roelfsema et al. 1998 gain-layer contract); depth order
        #: from the real dorsal parallax cue modulates ownership
        #: gain only (near != figure).
        # [Build Z8d L10] cold-corroborated F_{t-1} exclusion from
        # the ego background witness set (opt-in; default off =
        # legacy bg_eff bit-for-bit).
        #: [L11/L13/L15a] last positive roadmap links, ALL opt-in
        #: (default OFF -> legacy behaviour bit-identical):
        #:  * ``enable_anisotropic_kp``: keypoint dim/anisotropic
        #:    covariance side-car threaded into the Phase-B deform
        #:    step (metadata only; PlaceMap descriptors/STRUCTURE
        #:    are never mutated).  The correspondence/memory APIs
```

### caller `orchestrator/runner.py:2804-2832` (references `filter_seed_points`)

```python
        if _attn is None:
            return
        _verdict = self._attn_verify_pm(getattr(self, "_pm", None))
        if _attn.note_slot0_verdict(_verdict):
            self._z4_last_region = None

    def _update_figure_gain(self, image: np.ndarray):
        """[Build Z7e] read-only F layer for this frame.

        [Part 4] unconditional (``enable_figure_gain`` deleted).  Seeds:
        cold memory-matched anchor pairs (honest snapshot regime
        flags; cross-regime verify scores the comparable cues) and,
        when a verified F exists, temporal-persistence core points
        from the warped previous verified mask -- both pools enter
        ``figure.filter_seed_points`` jointly (enclosure gate +
        belief-Lab gate against the stored prototype + coherence),
        so drift onto background self-terminates and lost tracks
        abstain after the persistence TTL.  Depth order comes from
        rasterizing this frame's real dorsal ``motion_parallax``
        CueResult (``last_cue_results``); when the ego sign is
        unobservable the cue abstains and ``depth_order=None`` is
        passed (honest).  Raw maps are never touched: everything
        here only reads ``self._pm`` / ``image`` and writes
        ``last_figure_region``."""
        # [Part 4] figure gain unconditional; the RW/FB/log-ratio
        # sidecar companions are DELETED (dead/metadata-only or a
        # risky secondary solver -- see figure.py notes).
        # [p6ext audit] drop last frame's static_matched witness up
        # front (before every early return): it is re-added below
```

### caller `scripts/inspect_channels.py:1156-1184` (references `build_figure`)

```python
    out = Path(outdir) / f"consensus_{tag}_t{t:04d}.png"
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out)
    plt.close(fig)
    return out


def panel_figure(pm_z4, img, prev_img, bbox, stats_out, tag, t, outdir,
                 fig_region=None):
    """[Build Z7b; Phase B/Addendum-7] object-level figure F(x,y)
    rendered from the REAL runner (Stage1Runner.last_figure_region
    captured in run_capture at this frame -- bank/temporal/
    provisional seeds through the production seed filter and
    growth).  The previous toy harness (farthest-point motion
    seeds + offline build_figure) is DELETED: it never matched
    the runner's figure and must never be judged as it.  When the
    runner abstained (or produced no region) the panel shows the
    honest abstention.  The 150-place web is read-only (capture
    rate reported)."""
    from figure.figure import mask_bbox, place_capture_rate
    anch = pm_z4["anchors"]
    if fig_region is None:
        class _FR:  # minimal abstention record (runner had no region)
            mask = np.zeros(img.shape[:2], bool)
            prob = np.zeros(img.shape[:2], np.float32)
            contour = np.zeros(img.shape[:2], bool)
            enclosure = None
            abstain_reason = "no_runner_region"
            seed_source = "none"
```

### caller `scripts/inspect_channels.py:1195-1223` (references `place_capture_rate`)

```python
        F = _FR2()
        F.mask = fig_region["mask"]
        F.prob = fig_region["prob"]
        F.contour = fig_region["contour"]
        F.enclosure = fig_region["enclosure"]
        F.abstain_reason = fig_region["abstain_reason"]
        F.seed_source = fig_region["seed_source"]
        F.seed_info = fig_region["seed_info"]
        F.available = fig_region["available"]
        F.contributions = fig_region["contributions"]
        F.seed_pixels = fig_region["seed_pixels"]
        F.mask_pixels = fig_region["mask_pixels"]
        seed_pts = [(float(x), float(y)) for x, y in
                    (F.seed_info.get("seed_points") or [])]
    capture = place_capture_rate(anch, F.mask)
    fig, axes = plt.subplots(1, 5, figsize=(19, 5.2), dpi=150)
    fig.suptitle(
        f"{tag} t={t}: REAL runner figure F(x,y) — "
        f"seed_source={F.seed_source} ({len(seed_pts)} kept seed pts) "
        f"· {_tracked_mode()}", fontsize=13)
    ax = axes[0]
    _base(ax, img, "RGB + F silhouette contour (red)")
    if F.contour.any():
        ys, xs = np.nonzero(F.contour)
        ax.scatter(xs, ys, s=2, c="red", alpha=0.8)
    for (px, py) in seed_pts:
        ax.scatter([px], [py], s=60, marker="x", c="cyan")
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax = axes[1]
```

### caller `scripts/inspect_channels.py:1243-1271` (references `mask_bbox`)

```python
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax = axes[4]
    _base(ax, img, "F mask + 150-place web (capture audit)")
    if F.mask.any():
        ys, xs = np.nonzero(F.contour)
        ax.scatter(xs, ys, s=2, c="red", alpha=0.8)
    ax.scatter(anch[:, 0], anch[:, 1], s=14, c="white", alpha=0.85)
    _bbox_rect(ax, bbox)
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    if F.abstain_reason:
        _text(ax, f"F ABSTAINED: {F.abstain_reason}\n"
                  f"seed_source: {F.seed_source}")
    else:
        _text(ax, f"mask frac={float(F.mask.mean()):.3f} "
                  f"bbox={mask_bbox(F.mask)}\n"
                  f"place capture={capture:.3f} ({len(anch)} places)")
    contrib = "; ".join(f"{k}={v:.3f}" for k, v in
                        F.contributions.items())
    fig.text(0.01, 0.005,
             f"contributions: {contrib}",
             fontsize=8, family="monospace")
    key = f"{tag}_t{t:04d}"
    #: [H2] figure growth diagnostics from build_figure's seed_info
    #: (G1 per-gate counters + G5/CF-14 fill cap), wired for ALL tags
    #: incl. white.  On coldstart-flooded frames the runner empties
    #: the mask but seed_info (incl. coldstart_gate) survives, and
    #: contributions carry the pre_cap_* relabels -- both recorded
    #: here so flooded frames stay fully auditable in stats.
    #: NB: contributions['filled_hole_pixels'] (= n_filled =
```

### caller `scripts/eval_figure_iou.py:15-43` (references `filter_seed_points`)

```python
    first GT mask's eroded core (labelled GT-seeded), then the
    production temporal-persistence protocol (warped previous
    verified F, enclosure + Lab gates).  Readiness smoke test.

--dir IMAGES MASKS
    Per-frame ORACLE seeding: seeds are the eroded core of that
    frame's GT mask (upper-bound diagnostic for the growth rule,
    NOT deployable performance -- always reported as "oracle").
    Drop-in for any directory of ``<stem>.png`` images with
    same-stem binary GT masks (SegTrackv2 layout on disk).

--trace PKL --video MOV --masks DIR
    Realistic protocol replaying a recorded runner trace (snapshots
    + gated bank, honest regime flags since Z7e): cold seeds from
    memory-matched anchor pairs through ``filter_seed_points`` plus
    verified-F temporal persistence.  Frame indices in the trace
    must line up with ``<index>.png`` masks in MASKS.

All modes sweep ``SeedFilterConfig.enc_min`` (default
0.15/0.25/0.30/0.40) and report per-frame IoU, median/IQR, pop rate,
and median enclosure contrast (mean_in_mask - mean_out_of_mask).

[Build Z9.5 F16] parity notes: seed filter + growth run the
runner's FigureConfig/SeedFilterConfig bindings (support-bound
link_radius, texture-ridge enclosure, eroded belief core).
Residual divergences needing live runner state, deliberately NOT
replayed: the ego-compensated parallax veto maps, the fused
depth-order gain raster, and the static_matched seed pool.
Trace-mode link_radius uses the recorded snapshot's
```

### caller `scripts/eval_figure_iou.py:53-81` (references `SeedFilterConfig`)

```python

    python scripts/eval_figure_iou.py --dir <balloon_rgb_dir> <balloon_mask_dir> --json bonn_balloon_iou.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from consensus.consensus import compute_boundary_layers
from figure.figure import SeedFilterConfig, TemporalFigurePersistence, build_figure, clip_seed_stamp, filter_seed_points, lab_gate_trim, resolve_store_mask, seeds_from_points, strong_typed_wall
from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from enclosure.enclosure import _enclosure_map


# ----------------------------------------------------------------------
# IoU core (pure functions -- unit tested exactly)
# ----------------------------------------------------------------------
def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-union of two binary masks.  Two empty
    masks score 1.0 (perfect agreement on absence); empty vs
    non-empty scores 0.0."""
    p = np.asarray(pred, bool)
    g = np.asarray(gt, bool)
    if p.shape != g.shape:
```

### caller `scripts/eval_figure_iou.py:108-136` (references `FigureRegion`)

```python
        raise IOError(f"cannot read mask {path}")
    return m > 127


def _sample(field, pts, shape):
    h, w = shape
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return field[ys, xs]


def _run_frame(image, flow, cand_pts, cand_pc, belief_mask, belief_lab,
               enc_min, origins=None, link_radius=None):
    """One F frame through the production seed filter + growth.
    Returns the FigureRegion (abstains honestly on empty seeds)."""
    layers = compute_boundary_layers(image, flow=flow)
    shape = image.shape[:2]
    # [F4/S3] an empty belief mask is belief-ABSENT (runner
    # parity): never pass an empty gating belief.
    if belief_mask is not None and not np.asarray(belief_mask).any():
        belief_mask = None
    kept = np.zeros((0, 2), float)
    finfo = {"reason": "empty_candidates"}
    if cand_pts is not None and len(cand_pts):
        # [Build Z9.5 F16] production parity: the runner's frame
        # enclosure is computed WITH the texture ridge
        # (runner._frame_enc_map); the eval previously used the
        # unridged map, so seed-filter enclosure gating replayed
        # a different F than production.
```

### caller `scripts/f1_probe.py:1-18` (references `build_figure`)

```python
"""[F1] Baseline floor-spill attribution probe.

Drives the REAL runner via scripts/inspect_channels.run_capture
(bit-exact parity by construction) with figure.figure.build_figure
wrapped to pass the F1 ``debug_out`` hook, plus a passthrough
recorder on orchestrator.runner.provisional_seed_points.

Parity gate: for white + cat1 the capture is run twice (hook OFF
vs ON) and figure masks/probs/seed_info at targets must be
identical. Metrics are then computed from the ON run.

Outputs: docs/verification/f1_baseline.json + f1_baseline.md
"""
import json
import sys
import time
from pathlib import Path

```

### caller `scripts/f1_probe.py:19-47` (references `SeedFilterConfig`)

```python
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import figure.figure as FF  # noqa: E402
import orchestrator.runner as RUN  # noqa: E402
import inspect_channels as IC  # noqa: E402
from attention_memory.provisional_seeds import provisional_pop_is_flood  # noqa: E402

REAL_BUILD = FF.build_figure
REAL_PROV = RUN.provisional_seed_points
LINK_RADIUS = float(FF.SeedFilterConfig().link_radius)
COLOUR_GATE = float(FF.FigureConfig().colour_gate)

BUILD_RECS = []
PROV_RECS = []


def wrapped_build(*args, **kwargs):
    dbg = {}
    kwargs["debug_out"] = dbg
    out = REAL_BUILD(*args, **kwargs)
    rec = dict(dbg)
    layers = kwargs.get("layers", args[1] if len(args) > 1 else None)
    rec["_layers"] = None
    if layers is not None:
```

### caller `scripts/f1_probe.py:61-89` (references `build_figure`)

```python
    if bg_tracks is not None:
        try:
            rec["bg_tracks"] = tuple(
                np.asarray(x).copy() for x in list(bg_tracks)[:3])
        except Exception:
            rec["bg_tracks"] = None
    rec["frame_idx"] = len(BUILD_RECS)
    PROV_RECS.append(rec)
    return out


def run_tag(tag, path, targets, hook):
    BUILD_RECS.clear()
    PROV_RECS.clear()
    FF.build_figure = wrapped_build if hook else REAL_BUILD
    RUN.provisional_seed_points = wrapped_prov if hook else REAL_PROV
    try:
        frames = IC.load_frames(str(path), stride=CAPTURE_STRIDE)
        caps, _v0, _r = IC.run_capture(
            tag, frames, targets, f"/tmp/f1_{tag}_{'on' if hook else 'off'}")
    finally:
        FF.build_figure = REAL_BUILD
        RUN.provisional_seed_points = REAL_PROV
    return caps, list(BUILD_RECS), list(PROV_RECS)


def prov_metrics(rec, mask):
    try:
        if rec is None:
```

### caller `scripts/f3_ablate.py:1-17` (references `FigureConfig`)

```python
"""[F3 audit] Ablate F2/F3 toggles on white via the live runner.

Monkeypatches figure.figure.FigureConfig with a subclass applying
toggle overrides (the runner imports it at call time), and/or
contracts._text params for F2. Reports mask_frac at white targets.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import contracts._text as P
import figure.figure as FF
```

### caller `scripts/f3_ablate.py:19-47` (references `FigureConfig`)

```python

REAL_CFG = FF.FigureConfig


def patched(over):
    class CfgPatched(REAL_CFG):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            for k, v in over.items():
                object.__setattr__(self, k, v)
    return CfgPatched


def run_white(over_cfg, over_p, label):
    FF.FigureConfig = patched(over_cfg) if over_cfg else REAL_CFG
    saved = {}
    for k, v in over_p.items():
        saved[k] = getattr(P, k, None)
        setattr(P, k, v)
    # interior_field module cache keyed by fingerprint: param
    # changes alter the fingerprint, but the _CACHE may still hold
    # entries under old keys -- keys differ, so safe.
    try:
        frames = IC.load_frames(
            str(ROOT / "zds_32c2f85789855cc883a8483279c75f99.mp4"))
        caps, _v, _r = IC.run_capture(
            "white", frames, [15, 30], f"/tmp/f3abl_{label}")
    finally:
        FF.FigureConfig = REAL_CFG
```

### caller `scripts/make_traces_z95.py:28-56` (references `border_appearance_modes`)

```python
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2  # noqa: E402
cv2.setNumThreads(1)
import numpy as np  # noqa: E402
from inspect_channels import load_frames  # noqa: E402
import pc_eval_video as PEV  # noqa: E402
from motion_ego_rigidity.accumulate import Evidence
import orchestrator.runner as R

MODE = os.environ.get('Z95_MODE', 'unp')
ABLATE = os.environ.get('ABLATE', '')

if MODE == 'boff':
    import figure.figure as _fig
    _fig.border_appearance_modes = lambda *a, **k: None

if ABLATE == 'F1':
    def _legacy_greedy(pred_pts, anchors, radius):
        """Pre-F1 assignment: nearest anchor per row, many-to-one,
        unbounded (radius ignored)."""
        out = {}
        if not len(anchors) or not len(pred_pts):
            return out
        A = np.asarray(anchors, float)
        for k, pp in enumerate(pred_pts):
            d = np.hypot(A[:, 0] - float(pp[0]), A[:, 1] - float(pp[1]))
            out[k] = int(np.argmin(d))
        return out
    R.greedy_place_assignment = _legacy_greedy
```

### caller `scripts/make_traces_z95.py:222-239` (references `border_appearance_modes`)

```python
          f'crashes={crashes} total={time.time() - t0:.0f}s -> {pkl}',
          flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('usage: make_traces_z95.py <unp|pro|boff> <tag> [...]',
              file=sys.stderr)
        raise SystemExit(2)
    MODE = sys.argv[1]
    assert MODE in ('unp', 'pro', 'boff'), MODE
    # re-apply mode patches that depend on argv (boff) in-process
    if MODE == 'boff':
        import figure.figure as _fig
        _fig.border_appearance_modes = lambda *a, **k: None
    for tag in sys.argv[2:]:
        run(tag)
    print('ALL TRACES DONE', flush=True)
```

### caller `scripts/make_xray_z8b.py:296-324` (references `build_figure`)

```python

def render_parallax_strip():
    """[Build Z8a.1 #1] synthetic parallax honesty strip:
    (a) lateral two-plane pan + VERIFIED EgoObs -> parallel flow
    ABSTAINS yaw_translation_ambiguity, 0 edges (the Z8a shortcut
    is closed: ego fit alone cannot witness no-rotation);
    (b) same flow + independent gyro witness -> observable,
    near>far sign-correct (raster shown);
    (c) convergent radial two-plane flow -> observable sign-
    correct WITHOUT any gyro witness (FOE branch);
    (d) pure yaw -> ego PLANAR_2D, dorsal abstains (0 false edges)."""
    from contracts.contracts import Place, PlaceMap, PlaceReadouts
    from motion_ego_rigidity.dorsal import MotionField, Flow, GlobalMotion, motion_parallax_order, tracked
    from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime
    from figure.figure import build_figure, rasterize_depth_order, seeds_from_points
    rng = np.random.default_rng(7)
    near = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    far = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    prev = np.vstack([near, far]); cur = prev.copy()
    cur[:30] += [12., 0.]; cur[30:] += [4., 0.]
    cur += rng.normal(0, 0.08, cur.shape)
    obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool), (640, 480), noise_px=0.35)
    ids = [f"p{i}" for i in range(60)]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)), (320., 240.), 200., 0., 0., 0., 0., 3, 8) for i, a in zip(ids, prev))
    ro = tuple(PlaceReadouts(i, (0.,)*17, (0.,)*8, (0.,)*10, (0.,)*24) for i in ids)
    pm = PlaceMap("v", "o", (320., 240.), 200., 30., places, ro)
    disp = {ids[i]: tuple(cur[i]-prev[i]) for i in range(60)}
    field = tracked(pm, disp)
    fw0 = {p: 0.0 for p in ids}
```

### caller `scripts/make_xray_z8b.py:330-358` (references `rasterize_depth_order`)

```python
        for e in cue.ordinal_edges:
            i, j = int(e.near_id[1:]), int(e.far_id[1:]); tot += 1; ok += int(i < 30 and j >= 30)
        return ok, tot
    ok_g, tot_g = _sign(cue_gyro)
    dord = rasterize_depth_order(cue_gyro, pm.places, (480, 640), support_radius=30.) if cue_gyro.observable else None
    # (c) convergent radial two-plane flow about the centre
    cen = np.array([320., 240.])
    cur_r = prev.copy()
    cur_r[:30] = cen + 1.05 * (prev[:30] - cen)
    cur_r[30:] = cen + 1.015 * (prev[30:] - cen)
    cur_r += rng.normal(0, 0.08, cur_r.shape)
    field_r = tracked(pm, {ids[i]: tuple(cur_r[i]-prev[i]) for i in range(60)})
    cue_rad = motion_parallax_order(pm, field_r, GlobalMotion((320., 240.)), obs, fg_weights=fw0)
    ok_r, tot_r = _sign(cue_rad)
    dord_r = rasterize_depth_order(cue_rad, pm.places, (480, 640), support_radius=30.) if cue_rad.observable else None
    # (d) pure yaw
    th = 0.02; Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    prev_y = prev[:40].copy()
    cur_y = (prev_y-cen)@Rm.T + cen + np.array([2., 0.]) + rng.normal(0, 0.08, prev_y.shape)
    obs_y = classify_ego_regime(prev_y, cur_y, np.ones(40, bool), (640, 480), noise_px=0.35)
    ids_y = [f"p{i}" for i in range(40)]
    pm_y = PlaceMap("v", "o", (320., 240.), 200., 30., places[:40], ro[:40])
    field_y = tracked(pm_y, {ids_y[i]: tuple(cur_y[i]-prev_y[i]) for i in range(40)})
    cue_y = motion_parallax_order(pm_y, field_y, GlobalMotion((320., 240.)), obs_y, fg_weights={p: 0.0 for p in ids_y})
    fig, axs = plt.subplots(1, 4, figsize=(19, 5))
    axs[0].set_facecolor("black")
    for i, a in enumerate(prev):
        c = "red" if i < 30 else "cyan"
        axs[0].plot(a[0], a[1], "o", color=c, ms=4)
```

## Pin tests (index only — bodies live in tests/)

- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_audit_fixes_i.py`: `test_f2_normalise_no_denominator_collapse`, `test_resolve_store_mask_policy`, `test_s6_eval_stamp_clip_real_layers`, `test_s6_runner_source_uses_cause_and_clipped_seeds`, `test_texture_ridge_chroma_dither_immune`
- `tests/test_build_a1_contracts.py`: `test_absent_is_not_clamped_to_zero_in_texture_contrast`, `test_build_graph_mints_nodes_without_binder_edges`, `test_carrier_to_tangent_matches_gabor_bar_axis`, `test_contour_peak_slot_order_and_endpoint_clamping`, `test_curve_complex_template_hits_skip_absent_sequence_slots`, `test_junction_lens_absent_gaps_are_sentinel_and_none`, `test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize`, `test_population_distance_soft_bumps_are_not_uniform_for_small_axes`, `test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius`, `test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys`, `test_wrapped_bin_distance_wraps_before_min`
- `tests/test_build_a2_place.py`: `test_a2_canonical_frame_surface_and_colour_invariant_to_90deg`, `test_a2_cluttered_border_abstains_with_weight_one`, `test_a2_place_stability_under_rotation_and_brightness`, `test_a2_real_pipeline_place_stability`, `test_a2_uniform_border_soft_figure_weight_prefers_object`
- `tests/test_build_a3_edges_correspondence.py`: `test_a3_amodal_link_surface_fold_border_ownership_symmetry`, `test_a3_arc_with_20deg_tangents_emits_cocircular`, `test_a3_border_ownership_does_not_swallow_vertex_or_amodal_cues`, `test_a3_collinear_corner_junction_and_graded_single_flag`, `test_a3_default_is_hungarian_dustbin_occlusion`, `test_a3_figure_weight_modulates_edges_and_pair_score`, `test_a3_fit_block_sign_contract`, `test_a3_geometry_only_conf_is_rotation_tolerant_and_feature_independent`, `test_a3_local_consistency_beats_single_global_affine_on_piecewise_depth`, `test_a3_parallel_lines_emit_parallel_not_cocircular`, `test_a3_r_geom_drops_on_noisy_alignment_and_conf_is_independent`, `test_a3_sparse_long_range_edges_and_decoupled_geom_photo_fields`, `test_a3_structure_survives_90_degree_rotation`, `test_a3_t_junction_and_vertex_reach_place_flags_and_family`, `test_a3_termination_is_capped_and_part_offset_has_no_agr_gate`
- `tests/test_build_b2_repetition_motifs_query.py`: `test_b2_motif_blend_raises_score_without_overwriting_raw_evidence`, `test_b2_query_weighting_uses_only_query_self_evidence`, `test_b2_repetition_sharing_does_not_inflate_ten_duplicates`, `test_b2_three_place_motif_recurrence_cross_channel_and_perturbation`
- `tests/test_build_b3_wiring_eval.py`: `test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts`, `test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline`, `test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills`, `test_eth80_builder_split_and_view_cache`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_f_channel_independence.py`: `test_active_channels_gates_proposals_and_feature`, `test_build_place_map_v1_dims_and_gates`, `test_channel_independence_for_readouts_edges_and_repetition`, `test_collapsed_channel_does_not_collapse_default_proposals`, `test_colour_constancy_is_clutter_gated`, `test_descriptor_no_nan_on_flat_empty_and_tiny_patches`, `test_isoluminant_colour_stripes_do_not_change_non_colour_readouts`, `test_linear_fusion_keeps_dissenting_channel`, `test_match_pair_smoke_v1`, `test_retrieval_and_bag_work_for_v1`, `test_struct_floor_does_not_damp_other_channels_by_default`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_j.py`: `test_channel_llr_curves_fit_dead_channel_flat`, `test_cloud_depth_order_edges_live_and_pose_transported`, `test_combo_weights_do_not_double_count_correlated_duplicate`, `test_condition_confidence_signed_llr_suppression`, `test_decide_channel_scales_all_channels_and_guard`, `test_llr_profile_roundtrip_and_legacy_backcompat`, `test_lm_refine_never_increases_robust_cost`, `test_part1a_coverage_cliff_flip_and_ablation`, `test_pipeline_unified_wiring_bypasses_knob`, `test_pose_floors_unchanged`, `test_ransac_recovers_at_matcher_noise_floor`, `test_ransac_recovers_pose_with_gross_outliers`, `test_stored_object_weights_enrollment_only_and_shrunk`, `test_unified_sum_formula_and_nonstacking`, `test_verify_accepts_correspondences_from_nonref_view`, `test_vsim_bad_dims_fail_loud`, `test_vsim_v1_bit_identical_and_roundtrip`, `test_vsim_v1_fit_and_eval`
- `tests/test_build_k.py`: `test_l3_mean_one_normalization_and_differentiation`, `test_l3_saturation_guard_and_counts_audit`, `test_l4_nonstacking_invariant_k3_modes`, `test_l4_reliability_only_and_smoothed_agreement`, `test_multiview_pool_parity_constants`, `test_smoothed_llr_monotone_bounded_and_ramped`, `test_smoothed_llr_zero_signal_neutral_and_legacy_default`
- `tests/test_build_l.py`: `test_chain_formation_type_hints_resolve`, `test_condition_confidence_finite_guards`, `test_decide_channel_scales_finite_filter`, `test_fit_channel_weights_default_mean_normalized`, `test_fit_combo_weights_bounded_lbfgsb`, `test_pose_known_diag_out_finite_and_efficient`, `test_query_self_weights_colour_view_guard`, `test_ring_order_cache_keys_link_order`, `test_run_query_single_pass_unified`, `test_unified_skips_coverage_multiply_and_modifiers`, `test_verify3d_planar_z0_recovers_and_depth_disambiguates`, `test_verify3d_rejects_nonfinite_cloud`, `test_verify3d_tilted_arbitrary_plane_recovers`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_commitB_selection_masks_scale.py`: `test_F10F23_form_cues_from_readout_slot_with_dedup`, `test_F13_fold_step_normal_agree_only_when_coherent`, `test_F14_per_place_scale_not_view_extent`, `test_F16_curvature_soft_saturation_and_floor`, `test_F1_ranked_selection_prefers_landmarks_and_dead_block_gone`, `test_F20_surface_activity_masked_background`, `test_F22_amodal_requires_tangent_chord_alignment`, `test_F2F3_masked_smoothing_no_shadow_bleed_clip_keeps_gradients`, `test_F4_emit_colour_valid_col_guard_and_abstain`, `test_F5_mirror_candidates_radius_filter_before_truncation`, `test_F6_single_border_gate_verdict`, `test_F7_parallel_both_endpoints_and_cocircular_chord_required`, `test_F8_guards_rgb_push_sample`
- `tests/test_commitD_tracked_frames.py`: `test_F15_antipodal_midpoint_perpendicular_slerp`, `test_F15_directed_frame_continuous_in_coherence`, `test_F17_frame_prior_blends_and_provenance_reported`, `test_F17_objectness_excludes_dense_samples_on_cluttered_border`, `test_F24_border_gate_hysteresis_band`, `test_drift_cap_stales_teleporting_tracks`
- `tests/test_commitE_ownership_vectors.py`: `test_F21_chord_test_classifies_canonical_geometry`, `test_F21_figure_weight_vector_projection`, `test_F21_graph_flags_aggregates_owner_vector`, `test_F21_place_vec_roundtrip_and_legacy_fallback`, `test_F21_v2_emit_appends_owner_direction_slots`
- `tests/test_dorsal_seam_cut.py`: `test_hinge_link_overrides_seam_cut_for_that_pair_only`, `test_legacy_none_parity`, `test_seam_cut_stops_blind_merge_and_tags_provenance`, `test_seam_cut_validation`, `test_seam_keep_vote_cannot_create_or_remove_links`, `test_singleton_fragment_preserved_only_when_opted_in`, `test_spatial_singleton_fragment_tagged_under_preserve`
- `tests/test_f3_growth.py`: `test_f3_s1_border_witness_depth_cap`, `test_f3_s4_proto_from_eroded_core`, `test_f3_s5a_depth_4conn_diagonal_chain`, `test_f3_s5b_grounded_reset_only`, `test_f3_wall_gate_disputed_only`
- `tests/test_f4_seeds.py`: `test_f4_border_witness_enc_exemption`, `test_f4_s2_lab_gate_trim_seed_connected`, `test_f4_s3_belief_presence_predicate`, `test_f4_s6_clip_seed_stamp`, `test_f4_s7_par_waiver_seed_connected_only`
- `tests/test_h3b_par_enclosure.py`: `test_exterior_par_ridge_still_seals_outside_enclosure`, `test_interior_par_blob_no_longer_stalls_growth_inside_enclosure`
- `tests/test_i1_strip_par_consistency.py`: `test_corroborated_ridge_blocks_growth_and_strip`, `test_hole_fill_par_px_inside_enclosure_retained`, `test_strip_agrees_with_waiver_growth_no_strip_inside_enclosure`
- `tests/test_i4_provisional_dedup.py`: `test_fallback_return_has_no_duplicates`, `test_minority_trigger_uses_unique_strong_count`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m36_audit_fixes.py`: `test_anchor_bands_are_disjoint_and_the_lookups_missed`, `test_anchor_bytes_numpy_scalar_is_the_same_bytes`, `test_chain_and_region_anchors_resolve_through_their_producer`, `test_circularity_moves_with_shape`, `test_endstopped_claims_mask_low_energy_channels`, `test_filters_handle_grayscale_and_rgba_shapes`, `test_identical_population_scores_one`, `test_image_area_comes_from_the_frame_shape`, `test_keypoint_variances_are_the_two_axes`, `test_observation_and_dense_field_accept_grayscale`, `test_regularity_is_periodicity_not_brightness_or_smoothness`, `test_roughness_is_normalised_entropy_not_var_times_100`, `test_texture_contrast_is_not_a_two_valued_slot`, `test_texture_richness_guards_absent_and_nonfinite_slots`
- `tests/test_m37_mission.py`: `test_b7b_colour_activity_sees_an_isoluminant_edge`, `test_d6_no_shipped_module_imports_the_harness`
- `tests/test_m57_divisive_selective.py`: `test_an_orthogonal_orientation_barely_suppresses_an_isotropic_pool_suppresses_it_fully`, `test_the_divisor_at_a_channel_depends_on_where_the_activity_sits`, `test_the_scaling_of_the_response_depends_on_the_pool`, `test_the_two_arms_are_different_fields`, `test_the_two_arms_respond_differently_to_a_contrast_range`
- `tests/test_m57_endstop_strength.py`: `test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin`, `test_the_strength_the_lens_reports_is_continuous`, `test_two_sharpnesses_give_different_endstopped_signatures`
- `tests/test_m57_polarity_split.py`: `test_the_on_and_off_halves_are_separated_and_reach_the_class`, `test_the_reading_is_taken_at_the_subpixel_position`, `test_the_two_sides_of_a_stripe_have_opposite_polarity`
- `tests/test_m57_scale_invariance.py`: `test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size`, `test_the_endstopped_flank_length_scales_with_the_frame`, `test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size`
- `tests/test_m57_surface_hue.py`: `test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues`, `test_the_flank_reports_its_own_hue_and_the_hue_step`, `test_the_surface_hue_population_follows_the_measured_hue`
- `tests/test_m57_texture_colour_roles.py`: `test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role`, `test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role`, `test_the_two_roles_carry_their_own_class_and_unit_table`
- `tests/test_m63_d14_elongation_arm.py`: `test_unmeasured_elongation_preserves_peak_with_absent_slot`
- `tests/test_m63_p0_chroma_wiring.py`: `test_chroma_credit_combined_with_luminance`
- `tests/test_m64_phase2_2_chroma_polarity.py`: `test_polarity_uses_rich_summary_before_field`
- `tests/test_m64c_c5_mask_isolation.py`: `test_no_production_module_reads_masks`
- `tests/test_m70_audit_fixes.py`: `test_aniso_params_rejects_bool_components`, `test_batch3_bag_channel_weights`, `test_batch3_boundary_upgrades`, `test_batch3_build_place_map_hooks`, `test_batch3_continuity_and_correspondence_hooks`, `test_batch3_continuity_knn_and_missing_edges`, `test_batch3_retrieval_and_pooling`, `test_border_ownership_edge_emits_opposite_signs_only`, `test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance`, `test_dense_field_cache_invalidates_same_path_rewrite`, `test_depth_frame_roundtrip_and_mixed_frame_rejection`, `test_epipolar_band_width_scales_to_map_b_pixels`, `test_estimate_orthographic_pose_tilted_planar_regression`, `test_estimate_orthographic_pose_vertical_plane_regression`, `test_extra_agreement_dtheta_wrap_and_signed_border_own`, `test_extract_motifs_frame_aligned_bearings`, `test_fit_evidence_drops_nonfinite_rows`, `test_item2_hungarian_c_out_validation_and_no_drop`, `test_item2_rel_holdout_guard`, `test_item4_continuity_knn_duplicate_anchors_zero_self_loops`, `test_item6_surface_lum_only_dark_background_guard`, `test_modulation_rejects_nonfinite_confidence`, `test_parallax_parallel_flow_admits_near_zero_negative_rho`, `test_place_bool_and_observable_depth_contract`, `test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts`, `test_place_channel_scores_and_discrimination_run`, `test_refine_stable_ties_and_edge_denominators`, `test_reliability_rejects_nonfinite_auc`, `test_reliability_requires_every_channel`, `test_score_colour_query_weights_sliced_to_features`, `test_score_zero_agreement_edge_counts_evaluated`, `test_structure_mirror_sector_reflection_mapping`, `test_veto_weights_preserve_mean_and_all_veto_abstains`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_m70_v2_synthetic.py`: `test_border_ownership_opposite_detections_cancel_to_zero`, `test_channel_similarity_and_modulation_are_bounded_and_monotone`, `test_coarse_gate_region_restricts_query_places`, `test_coarse_gate_ties_are_deterministic`, `test_continuity_emit_mode_validates_and_hard_is_default`, `test_edge_similarity_weights_and_co_present_signal`, `test_edge_terms_are_real_four_component_dict_not_composite_label`, `test_every_m70_module_is_covered_by_the_code_digest`, `test_explicit_vsim_mode_overrides_learned_static_profile_mode`, `test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object`, `test_fit_edge_parameters_prefers_discriminative_term`, `test_fit_edge_parameters_zero_signal_and_low_support_uniform`, `test_fovea_region_isolates_frame_scale_and_summary`, `test_geometry_only_edge_weights_and_co_presence_are_selectable`, `test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts`, `test_independent_per_channel_vote_unaffected_by_vetoing_channels`, `test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic`, `test_missing_edge_rows_do_not_poison_geometric_edge_terms`, `test_per_channel_voting_converges_to_one_shared_alignment`, `test_readouts_for_rejects_mismatched_nodes_and_dense_pts`, `test_refine_rollback_keeps_pairs_and_affine_in_sync`, `test_robust_affine_downweights_outliers_and_bounds_reject`, `test_signed_border_ownership_flips_with_figure_side`, `test_soft_edge_kind_compat_and_modes`, `test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact`, `test_variable_similarity_is_bounded_and_shrinks_toward_uniform`, `test_variable_similarity_low_support_and_zero_signal_return_uniform`, `test_vote_conflict_metric_behaves_sensibly`, `test_vsim_outputs_exposed_separately_and_raw_node_untouched`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_periodic_wall_separation.py`: `test_default_off_exports_none_and_bitidentical`, `test_figure_mask_identical_with_suppression_separated`, `test_isolated_step_untouched`, `test_legacy_layers_without_raw_fallback`, `test_suppressed_exports_raw_bitidentical_to_off`, `test_wall_evidence_raw_equals_off_typed_demoted`
- `tests/test_phaseB_figure.py`: `test_b3_fallback_excludes_neutral_abstain`, `test_disputed_head_admitted_by_enclosure_witness`, `test_disputed_witness_border_abstain_is_neutral`, `test_enclosure_abstains_at_frame_borders`, `test_fb_consistency_abstains_motion`, `test_motion_valid_mask_distinguishes_abstain`, `test_periodic_suppression_synthetic_and_default_off`, `test_phaseD_white_skip_and_stats_flush`, `test_phaseD_xray_harness_titles_axes_white`, `test_thin_ridge_assign_no_isotropic_widening`, `test_wall_blocks_disputed_head`, `test_xray_figure_panel_renders_runner_region`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_remediationR2_f21_serial.py`: `test_R2_chord_test_symmetric_no_orthogonal_false_fire`, `test_R2_continuity_dist_extent_gapn_support`, `test_R2_graph_flags_vec_denominator_vec_only`, `test_R2_place_figure_weight_uniform_clip_and_abstain`, `test_R2_placemap_serialization_roundtrip`, `test_R2_v2_zero_signed_emits_zero_vector`
- `tests/test_remediationR3_validity_flags.py`: `test_f10_dorsal_occlusion_reads_readout_slots`, `test_f10_inspect_flags_from_readout_slots`, `test_f20_coarse_chroma_masked`, `test_f20_shade_gradient_abstains_deep_invalid`, `test_f6_border_inlier_abstains_without_valid_pixels`, `test_f6_figure_weight_map_valid_only_border`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_stage1_fixes.py`: `test_n1_par_strip_connected_removes_ridge_px`, `test_n2_completion_wall_includes_texture_only`, `test_n2_strong_typed_wall_reads_raw_typing`, `test_n4_trim_prototype_fallback`, `test_n7_strength_norm_is_parameterised`
- `tests/test_stage3_fixes.py`: `test_belief_lab_with_mask_still_gates`, `test_belief_lab_without_mask_does_not_gate`, `test_n5_provisional_union_uses_unique_fg_count`, `test_n6_f1_probe_gt_uses_source_index`, `test_n6_f1_probe_stride_matches_loader`
- `tests/test_stage4_fixes.py`: `test_deep_exemption_uses_seed_connected_mask`
- `tests/test_stageA_fixes.py`: `test_m1_corner_block_valid_only_when_rows_exact`, `test_m1_quiet_frame_floor_parity`, `test_m2_cast_shadow_stamp_survives_clipping`, `test_m2_shadow_edge_is_not_a_typed_wall`, `test_m3_stamp_wall_union_parallax_and_typed`, `test_m6_resolve_store_mask_returns_trim_itself`, `test_stats_metadata_fallback_and_recorded_keys`
- `tests/test_stageB_fixes.py`: `test_m4_clipped_stamp_pocket_stays_connected_via_centres`, `test_m4_unclipped_connected_control`, `test_m5_deep_threshold_is_gte_085_everywhere`, `test_m7_clutter_candidate_not_border_exempt_when_connected`, `test_m7_connected_interior_points_helper`
- `tests/test_stageD1_huepair.py`: `test_d1_achromatic_step_abstains`, `test_d1_cast_shadow_hue_stable`, `test_d1_gamma_cast_shadow_hue_stable`, `test_d1_greyscale_fields_none`, `test_d1_low_chroma_side_abstains`, `test_d1_material_hue_step_disagrees`
- `tests/test_stageD2_hueveto.py`: `test_d2_hue_agreement_never_vetoes`, `test_d2_hue_veto_blocks_opposite_hue_region`, `test_d2_low_chroma_abstains`
- `tests/test_stageD3_completion.py`: `test_d3_enclosed_island_survives_fill_with_hue_on`, `test_d3_f9_textured_shadow_crosses_with_hue_on`
- `tests/test_stageE_contracts.py`: `test_e1_rank_cost_orders_by_gaussian_nll_not_proximity`, `test_e2_kernel_distance_bounded`, `test_e2_sigma_band_and_logdet_band`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z7b_figure.py`: `test_abstain_band_borderline_and_default_off`, `test_activity_col_isoluminant_centreline`, `test_brown_on_blue_silhouette_typed_at_centreline`, `test_figure_unites_moving_head_still_torso`, `test_flat_empty_honest_abstention_and_typed_errors`, `test_flat_field_all_none_and_motion_abstains`, `test_greyscale_figure_seals_step`, `test_interior_stripe_filled_in_f_preserved_in_b`, `test_parallax_seals_and_abstains_honestly`, `test_place_capture_and_bbox`, `test_same_colour_different_texture_separates`, `test_shadow_centreline_is_luminance_only`
- `tests/test_z7c_reconcile.py`: `test_abstain_band_borderline_z7c`, `test_act_col_brown_on_blue_and_isoluminant`, `test_depth_order_near_is_not_figure`, `test_interior_field_dense_act_col_barrier`, `test_moving_head_still_torso_united_stripe_in_f_not_b`, `test_noncat_object_and_empty_scene_abstention`, `test_parallax_unobservable_and_invalid_inputs_abstain`, `test_shadow_hue_change_fails_part1`, `test_shadow_pure_cast_shadow_passes_both_parts`, `test_shadow_specular_highlight_and_flat`, `test_shadow_textured_dark_material_fails_part2`
- `tests/test_z7d_enclosure_seeding.py`: `test_filter_seed_points_appearance_gate_and_abstentions`, `test_filter_seed_points_enclosure_gate_stops_poisoned_belief`, `test_filter_seed_points_rejects_off_object_distractors`, `test_fuse_gain_no_flood_when_consistency_negative`, `test_fuse_gain_vectorised_matches_scalar_reference`, `test_near_not_figure_regression`, `test_shadow_two_part_regressions`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z7h_fixes.py`: `test_build_figure_precomputed_enclosure_bit_parity`, `test_colour_prototype_requires_two_valid_rows`, `test_runner_enclosure_exactly_once`, `test_screened_poisson_probe_table`, `test_temporal_validation_empty_clears_prob_and_ownership`
- `tests/test_z8a1_fixes.py`: `test_z8a1_1_gyro_witness_recovers_correct_edges`, `test_z8a1_1_parallel_flow_abstains_without_gyro_witness`, `test_z8a1_1_translate_plus_yaw_centred_near_never_inverts`, `test_z8a1_2_common_fate_not_gated_on_drift_valid`, `test_z8a1_3_place_matching_uses_cur_xy`, `test_z8a1_4_visibility_nan_clamps_zero_and_stays_finite`, `test_z8a1_4_visibility_never_reduces_positive_llr`, `test_z8a1_6_border_app_absent_without_modes`, `test_z8a1_6_border_app_abstains_subject_fills_frame`, `test_z8a1_6_border_app_applies_at_plurality_share`, `test_z8a1_6_border_app_fallback_keeps_all_matching_subject`, `test_z8a1_6_border_app_rejects_dominant_border_seeds`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8b_phase2a.py`: `test_l2b_moving_disk_sealed_same_appearance`, `test_l2b_moving_tail_same_fur_not_sliced`, `test_l4_cast_shadow_allowance_crosses_when_lstd_ablated`, `test_l4_neutral_and_material_steps_stay_sealed`, `test_l4_smooth_ramp_walks_with_widened_drift`, `test_l5a_ramp_and_step_own_side_not_vetoed`, `test_l6a_ridge_flag_augments_without_flooding`, `test_l8_stays_unwired_after_flood_measurement`, `test_raw_specialist_maps_unmodified_by_build_figure`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
