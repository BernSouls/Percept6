### `p6ext/enclosure.py:115-198` — def `_diffuse_enclosure`

```python
def _diffuse_enclosure(shape: Tuple[int, int],
                       edge: np.ndarray) -> np.ndarray:
    """Screened-Poisson enclosure over a caller-composed barrier.

    [Build Z7h] replaces the Z7f nearest-border chamfer difference
    and the Z7g 4-wall chamfer excess.  Both propagated geodesic
    cost on the block-MAX coarse grid; the 4-wall min removed the
    midline wall-switch cliff but its axis-aligned propagation
    painted sharp rectangular "Mondrian" box shadows on real
    frames (Panel 4, cat1 t40/52/53, cat3 t100, cat5 t236/239 in
    xray_z7g) at 8 chamfer passes per frame.  Here the border is a
    heat source (``v = 1`` on all four frame borders) screened by
    ``-div(c . grad v) + lam*v = 0`` with conductivity
    ``c = 1/(1 + _SP_KAPPA*clip(edge,0,1))`` (mapped edges are
    near-insulating) and ``lam = _SP_K_LAM/min(Hw,Ww)^2`` (diffusion
    length ``min(Hw,Ww)/6``).  A sealed interior keeps ``v_edge``
    low; open space matches the free-space solve (``c = 1``,
    cached by ``(Hw, Ww, lam)`` -- one sparse solve per frame in
    steady state).  The output ``clip(1 - v_edge/max(v_free,1e-9),
    0, 1)`` divides out the border-distance decay; by the maximum
    principle ``v_edge <= v_free`` pointwise, so the field is
    bounded and smooth -- no Voronoi switch, no box shadow, no
    wake behind a bar beyond the screening length.

    [Build Z7d, retained] F drives the diffusion directly from a
    barrier composed through the module's noise-floor
    normalisation (luminance + chroma only), never via
    ``interior_field(edge=...)``, which unconditionally maxes in
    the raw texture-orientation barrier that floods textured
    frames (see :func:`_enclosure_map`).  Down/upsampling reuses
    ``perception.interior_field``'s block-MAX ``_downsample`` and
    bilinear ``_upsample`` verbatim; the work floor is local
    (``_SP_WORK``), not ``INTERIOR_WORK_SIZE``.
    """
    h, w = int(shape[0]), int(shape[1])
    if h < 3 or w < 3:
        return np.zeros((h, w), np.float32)
    e, ycen, xcen, _f = _downsample(np.asarray(edge, np.float64),
                                    _SP_WORK)
    hw, ww = e.shape
    if min(hw, ww) < 3:
        return np.zeros((h, w), np.float32)
    lam = _SP_K_LAM / float(min(hw, ww)) ** 2
    cond = 1.0 / (1.0 + _SP_KAPPA * np.clip(e, 0.0, 1.0))
    cond[0, :] = cond[-1, :] = cond[:, 0] = cond[:, -1] = 1.0
    A, rhs = _sp_assemble(cond, lam)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MatrixRankWarning)
        v_edge = spsolve(A, rhs)
    if not np.isfinite(v_edge).all():
        return np.zeros((h, w), np.float32)
    v_edge = v_edge.reshape(hw, ww)
    key = (hw, ww, float(lam))
    v_free = _SP_FREE_CACHE.get(key)
    if v_free is None:
        Af, rhsf = _sp_assemble(np.ones((hw, ww)), lam)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MatrixRankWarning)
            _vf = spsolve(Af, rhsf)
        if not np.isfinite(_vf).all():
            return np.zeros((h, w), np.float32)
        v_free = _vf.reshape(hw, ww)
        # [Build Z9.5 F22] bound the free-solve cache (pure memo;
        # keys are work-grid shapes x lam, practically a handful).
        if len(_SP_FREE_CACHE) >= 32:
            _SP_FREE_CACHE.clear()
        _SP_FREE_CACHE[key] = v_free
    enc = np.clip(1.0 - v_edge / np.maximum(v_free, 1e-9), 0.0, 1.0)
    if enc.shape != (h, w):
        enc = np.clip(_upsample(enc, ycen, xcen, h, w), 0.0, 1.0)
    # [Phase B/Addendum-5] frame-border ABSTENTION: where the free
    # solve is border-dominated (v_free >= 0.9, ~4px at cat1 scale,
    # scaling with the diffusion length) the ratio carries no
    # enclosure evidence -- a contour touching the frame edge is
    # indistinguishable from open space there.  Encode can't-tell
    # as the neutral midpoint 0.5 (signed field 0.0): threshold
    # gates calibrated below/above abstain-pass / witness-absent
    # respectively instead of voting "open" (0.0).
    _vf_full = v_free
    if _vf_full.shape != (h, w):
        _vf_full = _upsample(_vf_full, ycen, xcen, h, w)
    enc = np.asarray(enc, np.float64)
    enc[_vf_full >= 0.9] = 0.5
    return enc.astype(np.float32)
```

### `p6ext/enclosure.py:250-304` — def `_enclosure_map`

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

### `p6ext/enclosure.py:55-112` — def `_sp_assemble`

```python
def _sp_assemble(cond: np.ndarray, lam: float):
    """Screened-Poisson operator ``-div(c grad v) + lam*v`` on the
    coarse grid, 5-point stencil, Dirichlet ``v = 1`` on the four
    frame borders (border rows are identity; couplings into border
    nodes fold into the rhs).  ``cond`` is the per-node conductivity
    with border nodes already forced to 1.0 by the caller; link
    weights are the harmonic mean ``2*c_a*c_b/(c_a+c_b+1e-12)``.
    Returns ``(A_csc, rhs)``."""
    hw, ww = cond.shape

    def _harm(a, b):
        return 2.0 * a * b / (a + b + 1e-12)

    wh = _harm(cond[:, :-1], cond[:, 1:])
    wv = _harm(cond[:-1, :], cond[1:, :])
    border = np.zeros((hw, ww), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    bf = border.ravel()
    idx = np.arange(hw * ww).reshape(hw, ww)
    diag = np.full((hw, ww), float(lam))
    diag[:, :-1] += wh
    diag[:, 1:] += wh
    diag[:-1, :] += wv
    diag[1:, :] += wv
    diag[border] = 1.0
    rhs = border.ravel().astype(np.float64)
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    data = [diag.ravel()]
    for a2, b2, w2 in ((idx[:, :-1], idx[:, 1:], wh),
                       (idx[:-1, :], idx[1:, :], wv)):
        a = a2.ravel()
        b = b2.ravel()
        wgt = w2.ravel()
        # [Build Z8a pre-step] off-diagonal couplings ONLY between
        # interior nodes: a border coupling is folded into rhs
        # (v[border]=1) AND kept in diag -- adding the -wgt matrix
        # entry into the border column as well double-counted it
        # (border-adjacent interior pixels reached v=1.291 > 1).
        m = ~bf[a] & ~bf[b]
        rows.append(a[m])
        cols.append(b[m])
        data.append(-wgt[m])
        sel = ~bf[a] & bf[b]
        np.add.at(rhs, a[sel], wgt[sel])
        m2 = ~bf[b] & ~bf[a]
        rows.append(b[m2])
        cols.append(a[m2])
        data.append(-wgt[m2])
        # [Build Z8b Bug 0.1] sel2 must be ~bf[b] & bf[a]: the Z8a
        # form `m2 & bf[a]` was identically False (m2 carries
        # ~bf[a]), dropping every top/left Dirichlet rhs fold.
        sel2 = ~bf[b] & bf[a]
        np.add.at(rhs, b[sel2], wgt[sel2])
    A = csc_matrix((np.concatenate(data),
                    (np.concatenate(rows), np.concatenate(cols))),
                   shape=(hw * ww, hw * ww))
    return A, rhs
```

### `p6ext/enclosure.py:201-247` — def `_texture_ridge`

```python
def _texture_ridge(arr: np.ndarray,
                     layers: BoundaryLayers) -> np.ndarray:
    """[Build Z8b L6a] high-coherence NMS ridge on ``layers.texture``
    in [0, 1]: texture magnitude (p99.5-normalised) gated by the
    luminance structure-tensor coherence (x1.5 ramp) and thinned to
    local maxima.  Raw ``layers.texture`` is never mutated; this is
    a derived specialist view for the enclosure barrier only.
    Measured: isoluminant stripe ring closes with or without it
    (inside 0.969 raw / 0.971 ridge); uniform tabby field rises to
    mean 0.087 (bounded, no flooding); cat1_t53 enclosure mean
    +0.051 when augmented -- hence the explicit opt-in flag."""
    tex = getattr(layers, "texture", None)
    # [p6ext audit] capture uint8 BEFORE the float cast: a dark
    # uint8 frame (max <= 1) defeated the max > 1.5 heuristic and
    # its luminance ridge was computed on the raw 0-255 scale.
    is_u8 = np.asarray(arr).dtype == np.uint8
    a = np.asarray(arr, float)
    h, w = a.shape[:2]
    if tex is None:
        return np.zeros((h, w), float)
    tex = np.asarray(tex, float)
    if tex.shape != (h, w):
        return np.zeros((h, w), float)
    lum = a.mean(axis=-1) if a.ndim == 3 else a
    if is_u8 or (lum.size and float(lum.max()) > 1.5):
        lum = lum / 255.0
    from scipy.ndimage import gaussian_filter as _gf, maximum_filter as _mf
    sm = _gf(lum, 1.0, mode="nearest")
    gy, gx = np.gradient(sm)
    jxx = _gf(gx * gx, 2.0, mode="nearest")
    jyy = _gf(gy * gy, 2.0, mode="nearest")
    jxy = _gf(gx * gy, 2.0, mode="nearest")
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) \
        / np.maximum(jxx + jyy, 1e-12)
    coh = np.clip(coh, 0.0, 1.0)
    # [Build Z9.5 F10] noise floor BEFORE p99.5 normalisation:
    # on a near-flat frame a 2/255 ripple (tex ~0.039, far below
    # the consensus texture threshold 0.7 L*/px) became a 1.0
    # enclosure wall.  Gate at 1/10 of that threshold (0.07).
    _tex_floor = 0.07
    tn = np.where(tex >= _tex_floor,
                  np.clip(tex / max(float(np.percentile(tex, 99.5)),
                                    1e-9), 0.0, 1.0),
                  0.0)
    ridge = tn * np.clip(coh * 1.5, 0.0, 1.0)
    nms = ridge >= _mf(ridge, size=3, mode="nearest") - 1e-12
    return np.where(nms, ridge, 0.0)
```

### `perception/chain_flanks.py:107-146` — def `planes_from_rgb`

```python
def planes_from_rgb(rgb: Any, *, linear_chroma: bool = False) -> Optional[Dict[str, Any]]:
    #: [Build L / #13 audit] the ``linear_chroma=False`` default is
    #: DELIBERATE: the lens consumers (lenses/v2.py, lenses/v4.py) and
    #: tests/test_m57_surface_hue.py call this with the default and
    #: were built on gamma-coded opponent channels, while
    #: local_difference._planes passes ``linear_chroma=True``
    #: explicitly.  Flipping the default here would silently change
    #: every lens flank plane; consumers that want linear chroma must
    #: say so (as local_difference does).
    """The front-end planes, from ONE luminance path, for every flank consumer.

    Before this existed, chain geometry came from
    `luminance_adapt(opponent_channels(rgb)[..., 0])` while the flank
    samplers read `compute_opponent_retinex(rgb)['lum_comp']`. Measured
    directly, those two planes differ by up to 0.95 in absolute value
    (retinex mean -0.06 / min -0.53 / max 0.87; adapted mean 0.48 / range
    0.40-0.60). A flank therefore had its contrast measured on a plane the
    chain it belongs to was never derived from.

    Both now use the SAME adapted luminance, so a flank's two samples and
    the contour linking them live on one plane. The opponent channels stay
    raw and signed: `luminance_adapt` is a Weber-regime divisive transform
    defined for luminance, and applying it to a signed red-green axis would
    map it into [0,1) and destroy the sign that ownership is computed from.
    """
    if rgb is None:
        return None
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    from perception.filters import luminance_adapt, opponent_channels
    opp = opponent_channels(a.astype(np.float32), linear_chroma=linear_chroma)
    lum = luminance_adapt(opp[..., 0])
    if np.asarray(lum).ndim != 2 or np.asarray(lum).size == 0:
        return None
    return {"lum": np.asarray(lum, dtype=np.float64),
            "rg": np.asarray(opp[..., 1], dtype=np.float64),
            "by": np.asarray(opp[..., 2], dtype=np.float64)}
```

### caller `p6ext/runner.py:540-568` (references `filter_seed_points`)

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

### caller `p6ext/runner.py:2705-2733` (references `filter_seed_points`)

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

### caller `p6ext/runner.py:2734-2762` (references `seeds_from_points`)

```python
        # only when this frame's witnessed points are non-empty --
        # otherwise a stale entry kept reporting a static
        # association that no longer exists.
        _p2d = getattr(self, "_parts2d", None)
        if _p2d is not None:
            _p2d.pop("static_matched:%s" % str(
                getattr(self, "_cur_part_id", "part")), None)
        import cv2
        from matching.m70.placemap import _rgb_to_lab
        from .consensus import compute_boundary_layers
        from .figure import (FigureConfig, SeedFilterConfig,
                             TemporalFigurePersistence,
                             _enclosure_map, build_figure,
                             filter_seed_points, rasterize_depth_order,
                             seeds_from_points)
        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            return None
        h, w = arr.shape[:2]
        prev = getattr(self, "_z7e_prev_image", None)
        flow = flow_bwd = None

        def _to_u8(a):
            # [Build Z7f audit fix] cv2 colour conversion and
            # Farneback require uint8; float frames ([0,1] or
            # [0,255]) cast safely instead of raising/scaling
            # silently.  uint8 input passes through bit-identical.
            a = np.asarray(a)
            if a.dtype == np.uint8:
```

### caller `scripts/inspect_channels.py:1087-1115` (references `build_figure`)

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
    from p6ext.figure import mask_bbox, place_capture_rate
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

### caller `scripts/inspect_channels.py:1126-1154` (references `place_capture_rate`)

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

### caller `scripts/inspect_channels.py:1174-1202` (references `mask_bbox`)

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
    stats_out[key] = {
        "abstain_reason": F.abstain_reason,
        "seed_source": F.seed_source,
        "mask_frac": float(F.mask.mean()),
        "bbox": mask_bbox(F.mask),
        "place_capture_rate": capture,
        "n_places": int(len(anch)),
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

from p6ext.consensus import compute_boundary_layers          # noqa: E402
from p6ext.figure import (SeedFilterConfig,                   # noqa: E402
                          TemporalFigurePersistence, build_figure,
                          filter_seed_points, seeds_from_points)
from p6ext.figure import _enclosure_map, _rgb_to_lab          # noqa: E402


# ----------------------------------------------------------------------
# IoU core (pure functions -- unit tested exactly)
# ----------------------------------------------------------------------
def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-union of two binary masks.  Two empty
    masks score 1.0 (perfect agreement on absence); empty vs
    non-empty scores 0.0."""
    p = np.asarray(pred, bool)
    g = np.asarray(gt, bool)
```

### caller `scripts/eval_figure_iou.py:109-137` (references `FigureRegion`)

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
    kept = np.zeros((0, 2), float)
    finfo = {"reason": "empty_candidates"}
    if cand_pts is not None and len(cand_pts):
        # [Build Z9.5 F16] production parity: the runner's frame
        # enclosure is computed WITH the texture ridge
        # (runner._frame_enc_map); the eval previously used the
        # unridged map, so seed-filter enclosure gating replayed
        # a different F than production.
        enc_map, _ = _enclosure_map(image, image.ndim == 3, layers,
                                    texture_ridge=True)
        penc = _sample(enc_map, cand_pts, shape)
        plab = None
```

### caller `scripts/make_traces_z95.py:28-56` (references `border_appearance_modes`)

```python
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2  # noqa: E402
cv2.setNumThreads(1)
import numpy as np  # noqa: E402
from inspect_channels import load_frames  # noqa: E402
import pc_eval_video as PEV  # noqa: E402
from p6ext.accumulate import Evidence  # noqa: E402
import p6ext.runner as R  # noqa: E402

MODE = os.environ.get('Z95_MODE', 'unp')
ABLATE = os.environ.get('ABLATE', '')

if MODE == 'boff':
    import p6ext.figure as _fig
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

### caller `scripts/make_traces_z95.py:213-230` (references `border_appearance_modes`)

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
        import p6ext.figure as _fig
        _fig.border_appearance_modes = lambda *a, **k: None
    for tag in sys.argv[2:]:
        run(tag)
    print('ALL TRACES DONE', flush=True)
```

### caller `scripts/make_xray_z8b.py:295-323` (references `build_figure`)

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
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts
    from matching.m70.dorsal import MotionField, Flow, GlobalMotion, motion_parallax_order, tracked
    from p6ext.ego import EgoRegime, classify_ego_regime
    from p6ext.figure import build_figure, rasterize_depth_order, seeds_from_points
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

### caller `scripts/make_xray_z8b.py:329-357` (references `rasterize_depth_order`)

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

### caller `scripts/z9_grower_ablation.py:1-17` (references `build_figure`)

```python
"""[Build Z9 Part 4] competing-label grower ablation (offline).

Compares the production grower (`p6ext/figure.py` build_figure,
masks taken from LIVE Part 3 traces) against GrabCut graph-cut
labelling seeded with the SAME real kept seed points the grower
received (trace `seed_info.seed_points`, rasterized identically
with radius 2).  Sure-bg for GrabCut: 4px frame border + pixels
>45px from every fg seed (no production prob map used -- no
leakage).  Oracle-seed GrabCut (points sampled inside the
corrected GT mask) is diagnostic only.

Primary rows are LIVE real seeds, unprompted and prompted kept
apart.  Production grower replacement requires a clear win on
real seeds across cat1/cat5 without hurting cat3*/white*; this
script only measures.  Outputs grower_ablation.json + overlay
sheets under docs/verification/xray_z9/.
"""
```

### caller `scripts/z9_grower_ablation.py:57-85` (references `seeds_from_points`)

```python
    return (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)


def oracle_seeds(gt, n):
    # deterministic interior points: stride over GT pixels whose
    # distance-to-background >= 3
    dist_in = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(gt & (dist_in >= 3.0))
    if len(ys) == 0:
        ys, xs = np.nonzero(gt)
    if len(ys) == 0:
        return np.zeros(gt.shape, bool)
    step = max(1, len(ys) // max(1, n))
    pts = list(zip(xs[::step].tolist(), ys[::step].tolist()))
    return seeds_from_points(pts, gt.shape, radius=2)


def sheet(tag, regime, t, img, gt, prod, gc):
    h, w = gt.shape

    def outline(base, m, color):
        cnts, _ = cv2.findContours(m.astype(np.uint8),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(base, cnts, -1, color, 1)
        return base

    panels = []
    for name, m, col in (('GT', gt, (0, 255, 255)),
```

### caller `scripts/z9_grower_ablation.py:150-178` (references `seeds_from_points`)

```python
                                f'iou_masks/{tag}/t{t:04d}.png',
                                cv2.IMREAD_GRAYSCALE) > 127
                fig = (d.get('figures') or {}).get(t) or {}
                prod = fig.get('mask')
                prod = np.asarray(prod, bool) if prod is not None else None
                si = fig.get('seed_info') or {}
                kept = si.get('seed_points') or []
                row = {'t': t, 'n_kept_seeds': int(len(kept)),
                       'prod_status': ('popped' if prod is not None and prod.any()
                                       else 'abstain')}
                row['prod_iou'] = iou(prod, gt) if prod is not None else 0.0
                gc_iou = None
                gc_mask = None
                if len(kept):
                    smask = seeds_from_points(
                        [(float(x), float(y)) for x, y in kept],
                        gt.shape, radius=2)
                    gc_mask = grabcut(frames[t], smask)
                    gc_iou = iou(gc_mask, gt)
                row['grabcut_real_iou'] = gc_iou
                # oracle diagnostic (same seed count budget)
                omask = oracle_seeds(gt, max(1, len(kept)))
                if omask.any():
                    row['grabcut_oracle_iou'] = iou(grabcut(frames[t], omask), gt)
                else:
                    row['grabcut_oracle_iou'] = None
                rows.append(row)
                if tag in ('cat1', 'cat5') and gc_mask is not None:
                    sheet(tag, regime, t, frames[t], gt,
```

## Pin tests (index only — bodies live in tests/)

- `tests/test_build_a2_place.py`: `test_a2_canonical_frame_surface_and_colour_invariant_to_90deg`, `test_a2_cluttered_border_abstains_with_weight_one`, `test_a2_place_stability_under_rotation_and_brightness`, `test_a2_real_pipeline_place_stability`, `test_a2_uniform_border_soft_figure_weight_prefers_object`
- `tests/test_build_a3_edges_correspondence.py`: `test_a3_amodal_link_surface_fold_border_ownership_symmetry`, `test_a3_arc_with_20deg_tangents_emits_cocircular`, `test_a3_border_ownership_does_not_swallow_vertex_or_amodal_cues`, `test_a3_collinear_corner_junction_and_graded_single_flag`, `test_a3_default_is_hungarian_dustbin_occlusion`, `test_a3_figure_weight_modulates_edges_and_pair_score`, `test_a3_fit_block_sign_contract`, `test_a3_geometry_only_conf_is_rotation_tolerant_and_feature_independent`, `test_a3_local_consistency_beats_single_global_affine_on_piecewise_depth`, `test_a3_parallel_lines_emit_parallel_not_cocircular`, `test_a3_r_geom_drops_on_noisy_alignment_and_conf_is_independent`, `test_a3_sparse_long_range_edges_and_decoupled_geom_photo_fields`, `test_a3_structure_survives_90_degree_rotation`, `test_a3_t_junction_and_vertex_reach_place_flags_and_family`, `test_a3_termination_is_capped_and_part_offset_has_no_agr_gate`
- `tests/test_build_b2_repetition_motifs_query.py`: `test_b2_motif_blend_raises_score_without_overwriting_raw_evidence`, `test_b2_query_weighting_uses_only_query_self_evidence`, `test_b2_repetition_sharing_does_not_inflate_ten_duplicates`, `test_b2_three_place_motif_recurrence_cross_channel_and_perturbation`
- `tests/test_build_b3_wiring_eval.py`: `test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts`, `test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline`, `test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills`, `test_eth80_builder_split_and_view_cache`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_f_channel_independence.py`: `test_active_channels_gates_proposals_and_feature`, `test_build_place_map_v1_dims_and_gates`, `test_channel_independence_for_readouts_edges_and_repetition`, `test_collapsed_channel_does_not_collapse_default_proposals`, `test_colour_constancy_is_clutter_gated`, `test_descriptor_no_nan_on_flat_empty_and_tiny_patches`, `test_isoluminant_colour_stripes_do_not_change_non_colour_readouts`, `test_linear_fusion_keeps_dissenting_channel`, `test_match_pair_smoke_v1`, `test_retrieval_and_bag_work_for_v1`, `test_struct_floor_does_not_damp_other_channels_by_default`
- `tests/test_build_j.py`: `test_channel_llr_curves_fit_dead_channel_flat`, `test_cloud_depth_order_edges_live_and_pose_transported`, `test_combo_weights_do_not_double_count_correlated_duplicate`, `test_condition_confidence_signed_llr_suppression`, `test_decide_channel_scales_all_channels_and_guard`, `test_llr_profile_roundtrip_and_legacy_backcompat`, `test_lm_refine_never_increases_robust_cost`, `test_part1a_coverage_cliff_flip_and_ablation`, `test_pipeline_unified_wiring_bypasses_knob`, `test_pose_floors_unchanged`, `test_ransac_recovers_at_matcher_noise_floor`, `test_ransac_recovers_pose_with_gross_outliers`, `test_stored_object_weights_enrollment_only_and_shrunk`, `test_unified_sum_formula_and_nonstacking`, `test_verify_accepts_correspondences_from_nonref_view`, `test_vsim_bad_dims_fail_loud`, `test_vsim_v1_bit_identical_and_roundtrip`, `test_vsim_v1_fit_and_eval`
- `tests/test_build_k.py`: `test_l3_mean_one_normalization_and_differentiation`, `test_l3_saturation_guard_and_counts_audit`, `test_l4_nonstacking_invariant_k3_modes`, `test_l4_reliability_only_and_smoothed_agreement`, `test_multiview_pool_parity_constants`, `test_smoothed_llr_monotone_bounded_and_ramped`, `test_smoothed_llr_zero_signal_neutral_and_legacy_default`
- `tests/test_build_l.py`: `test_chain_formation_type_hints_resolve`, `test_condition_confidence_finite_guards`, `test_decide_channel_scales_finite_filter`, `test_fit_channel_weights_default_mean_normalized`, `test_fit_combo_weights_bounded_lbfgsb`, `test_pose_known_diag_out_finite_and_efficient`, `test_query_self_weights_colour_view_guard`, `test_ring_order_cache_keys_link_order`, `test_run_query_single_pass_unified`, `test_unified_skips_coverage_multiply_and_modifiers`, `test_verify3d_planar_z0_recovers_and_depth_disambiguates`, `test_verify3d_rejects_nonfinite_cloud`, `test_verify3d_tilted_arbitrary_plane_recovers`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l13_amodal_metadata_only_and_gates`, `test_l13_flank_grade_dim0_is_luminance`, `test_l13_flank_tip_dim0_is_luminance_arithmetic_mean`, `test_l13_flank_tip_incoherent_values_do_not_abstain`, `test_l13_flank_tip_skipped_tip_member_keeps_all`, `test_l13_flank_tip_steps_back_one_member`, `test_l13_flat_flank_abstains_never_grade_one`, `test_l13_tangent_mismatch_rejects`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m36_audit_fixes.py`: `test_anchor_bands_are_disjoint_and_the_lookups_missed`, `test_anchor_bytes_numpy_scalar_is_the_same_bytes`, `test_chain_and_region_anchors_resolve_through_their_producer`, `test_circularity_moves_with_shape`, `test_endstopped_claims_mask_low_energy_channels`, `test_filters_handle_grayscale_and_rgba_shapes`, `test_identical_population_scores_one`, `test_image_area_comes_from_the_frame_shape`, `test_keypoint_variances_are_the_two_axes`, `test_observation_and_dense_field_accept_grayscale`, `test_regularity_is_periodicity_not_brightness_or_smoothness`, `test_roughness_is_normalised_entropy_not_var_times_100`, `test_texture_contrast_is_not_a_two_valued_slot`, `test_texture_richness_guards_absent_and_nonfinite_slots`
- `tests/test_m57_divisive_selective.py`: `test_an_orthogonal_orientation_barely_suppresses_an_isotropic_pool_suppresses_it_fully`, `test_the_divisor_at_a_channel_depends_on_where_the_activity_sits`, `test_the_scaling_of_the_response_depends_on_the_pool`, `test_the_two_arms_are_different_fields`, `test_the_two_arms_respond_differently_to_a_contrast_range`
- `tests/test_m70_audit_fixes.py`: `test_aniso_params_rejects_bool_components`, `test_batch3_bag_channel_weights`, `test_batch3_boundary_upgrades`, `test_batch3_build_place_map_hooks`, `test_batch3_continuity_and_correspondence_hooks`, `test_batch3_continuity_knn_and_missing_edges`, `test_batch3_retrieval_and_pooling`, `test_border_ownership_edge_emits_opposite_signs_only`, `test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance`, `test_dense_field_cache_invalidates_same_path_rewrite`, `test_depth_frame_roundtrip_and_mixed_frame_rejection`, `test_epipolar_band_width_scales_to_map_b_pixels`, `test_estimate_orthographic_pose_tilted_planar_regression`, `test_estimate_orthographic_pose_vertical_plane_regression`, `test_extra_agreement_dtheta_wrap_and_signed_border_own`, `test_extract_motifs_frame_aligned_bearings`, `test_fit_evidence_drops_nonfinite_rows`, `test_item2_hungarian_c_out_validation_and_no_drop`, `test_item2_rel_holdout_guard`, `test_item4_continuity_knn_duplicate_anchors_zero_self_loops`, `test_item6_surface_lum_only_dark_background_guard`, `test_modulation_rejects_nonfinite_confidence`, `test_parallax_parallel_flow_admits_near_zero_negative_rho`, `test_place_bool_and_observable_depth_contract`, `test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts`, `test_place_channel_scores_and_discrimination_run`, `test_refine_stable_ties_and_edge_denominators`, `test_reliability_rejects_nonfinite_auc`, `test_reliability_requires_every_channel`, `test_score_colour_query_weights_sliced_to_features`, `test_score_zero_agreement_edge_counts_evaluated`, `test_structure_mirror_sector_reflection_mapping`, `test_veto_weights_preserve_mean_and_all_veto_abstains`
- `tests/test_m70_v2_synthetic.py`: `test_border_ownership_opposite_detections_cancel_to_zero`, `test_channel_similarity_and_modulation_are_bounded_and_monotone`, `test_coarse_gate_region_restricts_query_places`, `test_coarse_gate_ties_are_deterministic`, `test_continuity_emit_mode_validates_and_hard_is_default`, `test_edge_similarity_weights_and_co_present_signal`, `test_edge_terms_are_real_four_component_dict_not_composite_label`, `test_every_m70_module_is_covered_by_the_code_digest`, `test_explicit_vsim_mode_overrides_learned_static_profile_mode`, `test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object`, `test_fit_edge_parameters_prefers_discriminative_term`, `test_fit_edge_parameters_zero_signal_and_low_support_uniform`, `test_fovea_region_isolates_frame_scale_and_summary`, `test_geometry_only_edge_weights_and_co_presence_are_selectable`, `test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts`, `test_independent_per_channel_vote_unaffected_by_vetoing_channels`, `test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic`, `test_missing_edge_rows_do_not_poison_geometric_edge_terms`, `test_per_channel_voting_converges_to_one_shared_alignment`, `test_readouts_for_rejects_mismatched_nodes_and_dense_pts`, `test_refine_rollback_keeps_pairs_and_affine_in_sync`, `test_robust_affine_downweights_outliers_and_bounds_reject`, `test_signed_border_ownership_flips_with_figure_side`, `test_soft_edge_kind_compat_and_modes`, `test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact`, `test_variable_similarity_is_bounded_and_shrinks_toward_uniform`, `test_variable_similarity_low_support_and_zero_signal_return_uniform`, `test_vote_conflict_metric_behaves_sensibly`, `test_vsim_outputs_exposed_separately_and_raw_node_untouched`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_phaseB_figure.py`: `test_b3_fallback_excludes_neutral_abstain`, `test_disputed_head_admitted_by_enclosure_witness`, `test_disputed_witness_border_abstain_is_neutral`, `test_enclosure_abstains_at_frame_borders`, `test_fb_consistency_abstains_motion`, `test_motion_valid_mask_distinguishes_abstain`, `test_periodic_suppression_synthetic_and_default_off`, `test_phaseD_white_skip_and_stats_flush`, `test_phaseD_xray_harness_titles_axes_white`, `test_thin_ridge_assign_no_isotropic_widening`, `test_wall_blocks_disputed_head`, `test_xray_figure_panel_renders_runner_region`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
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
