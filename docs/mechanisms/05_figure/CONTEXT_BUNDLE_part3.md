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

### `p6ext/figure.py:1055-1107` — _fuse_gain (enclosure+growth -> figure prob fusion)

```python
def _fuse_gain(enclosure: np.ndarray, growth: np.ndarray,
               depth_order: Optional[np.ndarray],
               weights: Tuple[Tuple[str, float], ...]) -> np.ndarray:
    """Per-pixel border-ownership gain fusion (read-only layer).

    ``enclosure`` in [0, 1] (dense interior field), ``growth`` in
    [0, 1] (soft F-consistency region, 1 inside the grown mask),
    ``depth_order`` signed [-1, 1] or None.  Output prob in [0, 1].

    [Build Z7f audit fix] the previous symmetric log-odds fusion
    let a saturated enclosure (``enc=1.0`` -> +7.60) exactly cancel
    an absent figure (``cons=-1`` -> -7.60), painting the whole
    enclosed background at prob 0.50 (the orange glow), and let
    ``enc=0.0`` (-7.60) punch holes through grown interior.  The
    corrected fusion treats the three cues by their actual type:

    - ``consistency`` (from ``growth``) is the bipolar backbone,
      clipped to [-0.95, +0.95] before logit -- bounded evidence,
      so no single cue can veto the grown region;
    - ``enclosure`` is UNIPOLAR positive support: clipped to
      [0, 0.85] and scaled by 2 (max +1.7 logit at weight 1), never
      negative -- an unenclosed interior pixel loses nothing, and
      an enclosed exterior gains nothing once the growth gate
      (``growth > 0.01``) is off;
    - ``depth_order`` modulates only where growth already exists
      (``growth > 0.05``), preserving ``near != figure``.

    Exterior plateau (growth 0, enclosure 1) now reads
    sigmoid(-2.94) ~= 0.05; grown interior at enclosure 0 reads
    sigmoid(+2.94) ~= 0.95.  Unknown weight names are skipped;
    ``None`` depth order abstains on that cue.  Vectorised;
    scalar-reference parity is unit-tested (< 1e-6)."""
    wmap = dict(weights)
    enc = np.clip(np.asarray(enclosure, np.float64), 0.0, 1.0)
    gro = np.clip(np.asarray(growth, np.float64), 0.0, 1.0)
    cons = np.clip(2.0 * gro - 1.0, -0.95, 0.95)
    lo = np.zeros(enc.shape, np.float64)
    if "consistency" in wmap:
        lo = lo + float(wmap["consistency"]) \
            * np.log((1.0 + cons) / (1.0 - cons))
    if "enclosure" in wmap:
        lo = lo + np.where(
            gro > 0.01,
            float(wmap["enclosure"]) * np.clip(enc, 0.0, 0.85) * 2.0,
            0.0)
    if depth_order is not None and "parallax" in wmap:
        lo = lo + np.where(
            gro > 0.05,
            float(wmap["parallax"])
            * np.clip(np.asarray(depth_order, np.float64), -1.0, 1.0),
            0.0)
    lo = np.clip(lo, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-lo))).astype(np.float32)
```

### `matching/m70/placemap.py:768-812` — def `_rgb_to_lab`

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
    a = _rgb01(rgb)
    from perception.filters import M_srgb_to_xyz, srgb_to_linear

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

### `p6ext/consensus.py:172-210` — class `BoundaryLayers`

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
    # [Build Z7d] pre-ridge-assignment activity maps (before the 5x5
    # maximum_filter pooling that produces `luminance`/`colour`):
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
```

### `p6ext/consensus.py:91-91` — const `CAUSE_COLOUR_ONLY`

```python
CAUSE_COLOUR_ONLY = 2
```

### `p6ext/consensus.py:90-90` — const `CAUSE_LUMINANCE_ONLY`

```python
CAUSE_LUMINANCE_ONLY = 1
```

### `p6ext/consensus.py:93-93` — const `CAUSE_MOTION_ONLY`

```python
CAUSE_MOTION_ONLY = 4
```

### `p6ext/consensus.py:94-94` — const `CAUSE_MULTI`

```python
CAUSE_MULTI = 5
```

### `p6ext/consensus.py:92-92` — const `CAUSE_TEXTURE_ONLY`

```python
CAUSE_TEXTURE_ONLY = 3
```

### `parameters/_text.py:497-497` — const `INTERIOR_EDGE_PENALTY`

```python
INTERIOR_EDGE_PENALTY: float = 6.0
```

### `parameters/_text.py:499-499` — const `INTERIOR_ENCLOSURE_SCALE`

```python
INTERIOR_ENCLOSURE_SCALE: float = 3.0
```

### `parameters/_text.py:501-501` — const `INTERIOR_WORK_SIZE`

```python
INTERIOR_WORK_SIZE: int = 64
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

### `perception/interior_field.py:206-226` — def `_downsample`

```python
def _downsample(arr: np.ndarray, work: int):
    """Block MAX over valid pixels to a grid whose longest side is <= work.

    Returns (coarse, y_centres, x_centres, f), centres in fine-pixel units.
    MAX, not mean: a barrier anywhere inside a block bars the block, so the
    crossing cost does not shrink as 1/f when the image is larger than the work
    grid (block-mean made the same scene read enclosure 1.00 / 0.78 / 0.39 at
    256 / 512 / 1024 px). No zero padding enters partial edge blocks.
    """
    h, w = arr.shape
    f = max(1, int(np.ceil(max(h, w) / max(1, work))))
    if f == 1:
        return (arr.astype(np.float64), np.arange(h, dtype=np.float64),
                np.arange(w, dtype=np.float64), 1)
    ys = np.arange(0, h, f)
    xs = np.arange(0, w, f)
    mx = np.maximum.reduceat(
        np.maximum.reduceat(arr.astype(np.float64), ys, axis=0), xs, axis=1)
    cy = np.diff(np.append(ys, h))
    cx = np.diff(np.append(xs, w))
    return mx, ys + (cy - 1) / 2.0, xs + (cx - 1) / 2.0, f
```

### `perception/interior_field.py:130-149` — def `_edge_magnitude`

```python
def _edge_magnitude(lum: np.ndarray) -> np.ndarray:
    """Gradient magnitude in [0, 1] with a MEASURED noise floor.

    floor = median + k * 1.4826 * MAD of the gradient magnitude -- the frame's own
    noise level at k-sigma significance (k=2: the largest k whose
    boundary floor still admits a contour of ~3x the texture amplitude; k=3
    put the floor ON such a boundary and the enclosure leaked) (INTERIOR_EDGE_NOISE_K, default 2).
    scale = INTERIOR_EDGE_SCALE_PCT (default 90) percentile of the magnitudes ABOVE
    the floor, i.e. what real edges look like in THIS frame.

    The previous pair (floor = p95, scale = p95) had a span of exactly zero, so the
    map collapsed to a binary 'top 5% of pixels by rank' whatever the image held:
    0.5% luminance noise put barriers on 5% of the background. Here nothing is
    forced to occupy a fixed fraction of the frame, and the output is continuous.
    """
    from scipy.ndimage import gaussian_filter

    sm = gaussian_filter(lum.astype(np.float64), sigma=1.0, mode="nearest")
    gy, gx = np.gradient(sm)
    return _normalise_magnitude(np.hypot(gx, gy))
```

### `perception/interior_field.py:84-105` — def `_normalise_magnitude`

```python
def _normalise_magnitude(mag: np.ndarray) -> np.ndarray:
    """A raw gradient magnitude -> [0, 1], against the FRAME'S OWN noise floor and edge scale."""
    mag = np.asarray(mag, dtype=np.float64)
    if mag.size == 0:
        return np.zeros_like(mag)
    k = float(getattr(P, "INTERIOR_EDGE_NOISE_K", 2.0))
    top = float(getattr(P, "INTERIOR_EDGE_SCALE_PCT", 90.0))
    med = float(np.median(mag))
    mad = float(np.median(np.abs(mag - med)))
    #: [M38 / F8] THE FLOOR HAS AN ABSOLUTE ANCHOR.  `median + k*1.4826*MAD` is RELATIVE: on a
    #: plane with no gradient at all (an isoluminant frame, luminance span 1.5e-8) it still ranks
    #: the float rounding errors and normalises the largest of them to a FULL-STRENGTH barrier --
    #: measured: `edge.max() = 1.000` and 10 % of the frame above half scale on an image whose
    #: luminance is constant.  Half a grey level is the smallest gradient this data can express,
    #: so nothing below it is an edge, whatever the frame's own spread says.
    floor = max(med + k * 1.4826 * mad,
                float(getattr(P, "INTERIOR_EDGE_ABS_MIN", 0.5 / 255.0)))
    above = mag[mag > floor]
    if above.size == 0:
        return np.zeros_like(mag)
    scale = float(np.percentile(above, top))
    return np.clip((mag - floor) / max(scale - floor, 1e-12), 0.0, 1.0)
```

### `perception/interior_field.py:229-246` — def `_upsample`

```python
def _upsample(coarse: np.ndarray, ycen: np.ndarray, xcen: np.ndarray,
              h: int, w: int) -> np.ndarray:
    """Bilinear sample of a coarse grid whose node (i, j) sits at
    (ycen[i], xcen[j]) fine pixels (scipy.zoom aligned corners instead, which
    shifted the field by up to ~f/2 px and more at partial blocks)."""
    def axis(c: np.ndarray, n: int):
        p = np.arange(n, dtype=np.float64)
        if len(c) < 2:
            z = np.zeros(n, dtype=np.int64)
            return z, z, np.zeros(n)
        i1 = np.clip(np.searchsorted(c, p, side="right"), 1, len(c) - 1)
        i0 = i1 - 1
        den = np.where(c[i1] - c[i0] == 0, 1.0, c[i1] - c[i0])
        return i0, i1, np.clip((p - c[i0]) / den, 0.0, 1.0)
    y0, y1, ty = axis(ycen, h)
    x0, x1, tx = axis(xcen, w)
    r = coarse[y0, :] * (1 - ty)[:, None] + coarse[y1, :] * ty[:, None]
    return r[:, x0] * (1 - tx)[None, :] + r[:, x1] * tx[None, :]
```

### caller `p6ext/runner.py:1016-1044` (references `filter_seed_points`)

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

### caller `p6ext/runner.py:2079-2107` (references `_enclosure_map`)

```python
            _r2 = 0.5 * float(_extent)
            _yy, _xx = np.ogrid[:_img.shape[0], :_img.shape[1]]
            _m = ((_xx - float(_c[0])) ** 2
                  + (_yy - float(_c[1])) ** 2) <= _r2 * _r2
            if 0.02 <= float(_m.mean()) <= 0.85:
                fgm = _m
        # gate stays False: the region alone restricts candidates;
        # the mask only restricts STRUCTURE annulus voting.
        return region, fgm, False

    def _l8_interior_map(self):
        """[L8] enclosure interior map for tracked builds.

        [Part 4] unconditional, re-wired to the shared per-frame
        enclosure cache (``_frame_enc_map`` -> figure._enclosure_map:
        noise-floored p90-normalised luminance + pre-dilation chroma
        barrier + texture ridge).  The previous raw
        interior_field_for(luminance-only) field saturated at
        frac@1 = 0.80-0.82 on cluttered frames (interior/exterior
        contrast +0.11..0.15, IoU ~0.23 vs GT fg on dense_harness
        clutter); the enclosure map measures frac@1 = 0.000,
        contrast +0.32..0.46, IoU 0.39..0.55 on the same frames
        (clean frame IoU 0.90 vs 0.46).  Returns None when the
        current frame (``self._image``) is unavailable or the
        computation fails -- the placemap then abstains to
        figure_weight 1.0 on non-uniform borders, exactly like
        legacy."""
        try:
            _img = getattr(self, "_image", None)
```

### caller `p6ext/runner.py:3154-3182` (references `_enclosure_map`)

```python
            _claimed_n.add(_bn)
        return obs_uv

    # ------------------------------------------------------------- one frame
    def _frame_enc_map(self, arr):
        """[Build Z8d L7] this frame's enclosure map, computed
        once and cached identity-keyed on the frame array (the
        freeze witness and _update_figure_gain share it within
        the frame; a new frame array always misses).  Raw layers
        are never mutated (boundary layers are a fresh read)."""
        _cached = getattr(self, "_enc_cache", None)
        if _cached is not None and _cached[0] is arr:
            return _cached[1]
        from .consensus import compute_boundary_layers
        from .figure import _enclosure_map
        _layers = compute_boundary_layers(arr)
        _enc, _ = _enclosure_map(arr, arr.ndim == 3, _layers,
                                 texture_ridge=True)
        self._enc_cache = (arr, _enc)
        return _enc

    def _freeze_enc_contrast(self, snap):
        """[Build Z8d L7] same-frame pre-pop enclosure contrast
        at candidate snapshot anchors: median enc_map at anchors
        minus the 2px frame-border median.  None (witness absent,
        never a deferral) when the current frame or anchors are
        unavailable or anything raises."""
        try:
            _arr = getattr(self, "_image", None)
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

### caller `scripts/make_xray_z8b.py:19-47` (references `_diffuse_enclosure`)

```python
counters (par_hard_px / par_frontier_vetoes / par_stripped_px)
are aggregated per clip when the trace generation recorded
them (Z8a.1+ traces; earlier traces report 0 with
frames_with_par_report=0)."""
import sys, os, json, pickle, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO); sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2; cv2.setNumThreads(1)
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inspect_channels import load_frames
from p6ext.consensus import compute_boundary_layers
from p6ext.figure import _diffuse_enclosure, _enclosure_map
from collections import Counter

_ap = argparse.ArgumentParser()
_ap.add_argument('--trace-prefix', default='/tmp/z8b_trace_')
_ap.add_argument('--out', default=os.path.join(_REPO, 'docs/verification/xray_z8b'))
_ap.add_argument('--z7h-stats', default=os.path.join(_REPO, 'docs/verification/xray_z7h/stats.json'))
_args = _ap.parse_args()
OUT = _args.out
os.makedirs(OUT, exist_ok=True)
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}
SHEETS = {'cat1': [15,26,28,38,40,52,53,54], 'cat5': [51,236,239],
          'cat3': [100], 'white': [5,60,115]}
CLIPS = {'cat1': (12,58), 'cat5': (232,244), 'cat3': (90,100), 'white': (0,120)}
```

### caller `scripts/make_xray_z8b.py:127-155` (references `_enclosure_map`)

```python
            _ce[_k] += int(_v)
    stats[f'cue_edges_{tag}'] = {'edge_totals': dict(_ce),
        'frames_with_any': sum(1 for _f in figs.values()
                               if any(((_f.get('seed_info') or {}).get('cue_edges', {}) or {}).values())),
        'frames': len(figs)}
    # sheets
    for t in SHEETS[tag]:
        f = figs.get(t)
        if f is None:
            print(f'  !! {tag} t{t} no figure'); continue
        img = frames[t]
        lay = compute_boundary_layers(img, flow=flow_of(frames[t-1], img) if t>0 else None)
        enc = f.get('enclosure')
        if enc is None:
            enc, _ = _enclosure_map(img, True, lay)
        enc = np.asarray(enc, float)
        mask = f['mask']; frac = float(mask.mean())
        pl = places.get(t)
        cap = float(np.mean(mask[pl[:,1].astype(int).clip(0,mask.shape[0]-1),
                                 pl[:,0].astype(int).clip(0,mask.shape[1]-1)])) if pl is not None and len(pl) else 0.0
        es = enc_stats(enc, mask if f['abstain_reason'] is None else None)
        si = f['seed_info'] or {}
        pooled = np.asarray(lay.colour, float) if getattr(lay,'colour',None) is not None else np.zeros(mask.shape)
        pre = np.asarray(lay.colour_pre, float) if getattr(lay,'colour_pre',None) is not None else np.zeros(mask.shape)
        # [Build Z7g] share at the ACTIVE threshold tau: fraction
        # of pooled-support pixels (colour >= tau) whose pre-pool
        # value also reaches tau.  (Z7f counted >0, which reads
        # ~1.00 everywhere because smoothed opponents are rarely
        # exactly zero.)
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
