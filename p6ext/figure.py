"""[Build Z7b] Object-level figure region ``F(x,y)``.

Where the channels talk to decide what IS the object.  ``B(x,y)``
(``p6ext.consensus``) types physical discontinuities per pixel and
deliberately deletes nothing; ``F`` consumes B plus verified seeds
and decides figure vs ground:

* **Seeds** come from the caller and must be *verified* evidence —
  memory-anchored places (matched Z6 bank anchors) and/or verified
  foreground motion at the current gate.  Unverified sway is the
  caller's responsibility NOT to seed (Z6 bank distinctness exists
  precisely so sway poses never enter the bank).
* **Interior consistency** drives growth: a frontier pixel joins
  when its Lab colour stays within ``colour_gate`` of the running
  region prototype (and within twice that of the seed prototype,
  bounding drift) and its local surface statistic (local L* std,
  the SURFACE channel) stays within ``texture_gate`` of the region
  surface mean in its neighbourhood.  This is what keeps a still
  torso attached to a moving head (same fur, different motion)
  while rejecting same-mean-colour background of a different
  material.  An outline stops growth because pixels beyond it fail
  consistency (a colour or material step), not because B typed it.
* **B barriers are reported, not used as walls** — by measured
  necessity: a furry interior saturates B's texture/activity cues
  (median strength ~2.5 on synthetic fur; 36–48% of interior pixels
  above a hard barrier under every cause weighting tried), so a
  pixelwise barrier stop seals the inside of textured objects
  before it ever reaches their outline.  The barrier map
  (cause-weighted, ``luminance_only`` down-weighted) instead
  attributes the grown contour per cue in ``contributions``.
  Documented limitation: a camouflage outline visible ONLY as a
  motion discontinuity (same colour, same surface both sides) is
  typed by B (`motion_only`) but not sealed by F, because growth
  stops are consistency gates only — using B barriers as walls
  reintroduces the interior-saturation failure above.
* **Parallax cues (optional, two distinct maps):** a [0,1]
  depth-*separation* map (``parallax``; pixels at/above
  ``parallax_hard`` are hard depth edges growth never crosses) and a
  signed depth-*order* map (``depth_order`` in [-1,1], +1 = the
  depth order of the seeded surface relative to the boundary).
  HARD RULE (Nadler / Angelaki / DeAngelis: parallax has meaning
  only relative to a self-motion reference): **near != figure.**
  Depth order never labels the figure — it enters only the
  border-ownership fusion below (an order flip across a boundary is
  seam evidence).  Production depth order comes from
  ``matching.m70.dorsal.motion_parallax_order`` (ego-gated; abstains
  unless the regime is translation-parallax); callers rasterize it.
  ``None`` for either map = unobservable = clean abstention.
* **Enclosure reconciliation:** the dense ``interior_field`` map
  (``perception.interior_field``, retained H×W — not collapsed to a
  per-place scalar as in the lens path) is computed with the clean
  ``act_col`` chroma barrier alongside its texture-orientation
  barrier and exposed as ``FigureRegion.enclosure``.  It reconciles
  with the consistency growth in the gain fusion; it does not gate
  the mask (the mask is the measured consistency region).
* **Border-ownership gain fusion:** the soft output ``prob`` is a
  read-only gain layer (Roelfsema, Lamme & Spekreijse 1998: gain
  spread across a figure without overwriting raw feature maps)
  fused through ``perception.ownership`` (``ownership_logodds`` +
  ``ownership_probability``) from per-pixel cues: enclosure sign,
  consistency sign, and parallax depth order when supplied.  This is
  the dense analogue of border-ownership assignment (Zhou, Friedman
  & von der Heydt 2000) with contour-completion-side support in the
  spirit of the association field (Field, Hayes & Hess 1993); the
  hole-filling/closing here is engineering pooling, NOT literal
  isomorphic BCS/FCS filling-in.  Raw maps (B, COLOUR, SURFACE,
  STRUCTURE, the 150-place sample) are never modified.
* **Stripe suppression lives here:** an interior reflectance stripe
  (fur band, brightness stripe *inside* the figure's outline) fails
  the consistency gates and becomes a hole — hole-filling then
  marks it interior to F, while the same pixels remain fully typed
  in B.  (A shadow band that cuts the object edge-to-edge can still
  split growth; F is an apparent-surface region, and the split is
  the honest output for that evidence.)

Pure function of its inputs; typed errors only.  The 150-place
coverage sample is untouched (F reads places, never writes them) —
``place_capture_rate`` only *reports* how many sampled places fall
inside the figure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation,
                           binary_erosion, binary_fill_holes,
                           gaussian_filter, label, uniform_filter)

from matching.m70.placemap import _rgb_to_lab
from perception.chain_flanks import planes_from_rgb
from perception.interior_field import (_texture_orientation_barrier,
                                       interior_field)
from perception.ownership import (ownership_logodds,
                                  ownership_probability)
from p6ext.consensus import (CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY,
                             CAUSE_MOTION_ONLY, CAUSE_MULTI,
                             CAUSE_TEXTURE_ONLY, BoundaryLayers)

# cause code -> reporting barrier weight multiplier (luminance down)
_CAUSE_W = {
    CAUSE_MULTI: 1.0,
    CAUSE_COLOUR_ONLY: 0.85,
    CAUSE_TEXTURE_ONLY: 0.85,
    CAUSE_MOTION_ONLY: 0.85,
    CAUSE_LUMINANCE_ONLY: 0.25,
}


@dataclass(frozen=True)
class FigureConfig:
    """All thresholds of F.

    ``colour_gate``: Lab distance from the running region prototype a
    frontier pixel may have and still join (22 Lab units ~ a clearly
    different surface; measured fur-vs-seed spreads are <10).
    ``texture_gate``: allowance, in L* units, on |local-std(pixel) -
    local region mean local-std| (default 3.0; measured: within-fur
    deviation from local mean p90 ≈ 2, flat-vs-noisy material step
    ≈ 8 — see growth comment).
    ``close_radius``: morphological closing radius (px) bridging
    narrow rejected channels in the surround before hole-filling
    (interior stripe completion).
    ``texture_window``: neighbourhood size (px) of the local texture
    reference.
    ``parallax_hard``: parallax evidence at/above which a pixel is a
    hard depth edge that growth never crosses.
    ``strength_norm``: B.strength value treated as full weight in
    the REPORTING barrier map.
    ``ownership_weights``: per-cue weights of the border-ownership
    gain fusion (enclosure / consistency / parallax depth order).
    """
    colour_gate: float = 22.0
    texture_gate: float = 3.0
    texture_window: int = 7
    close_radius: int = 2
    parallax_hard: float = 0.8
    parallax_report_weight: float = 0.5
    min_seed_pixels: int = 5
    soft_sigma: float = 1.0         # prob-edge softening (px)
    strength_norm: float = 2.0
    ownership_weights: Tuple[Tuple[str, float], ...] = (
        ("enclosure", 1.0), ("consistency", 1.0), ("parallax", 0.7))


@dataclass
class FigureRegion:
    """Typed F output.  ``mask`` is always an HxW bool array (all
    False when abstaining); ``abstain_reason`` is None iff a region
    was actually grown.  ``available`` records per-cue observability
    (parallax False when no evidence map was supplied)."""
    mask: np.ndarray                       # bool HxW figure mask
    prob: np.ndarray                       # float32 HxW soft F in [0,1]
    contour: np.ndarray                    # bool HxW silhouette pixels
    abstain_reason: Optional[str] = None
    available: Dict[str, bool] = field(default_factory=dict)
    contributions: Dict[str, float] = field(default_factory=dict)
    seed_pixels: int = 0
    mask_pixels: int = 0
    # [Build Z7c] reused dense interior_field enclosure ([0,1] HxW,
    # computed even when F abstains) and the ownership-fused gain map
    # (== prob when fusion ran; None on abstention).
    enclosure: Optional[np.ndarray] = None
    ownership: Optional[np.ndarray] = None


def _validate_seeds(seeds, shape: Tuple[int, int]) -> np.ndarray:
    if seeds is None:
        raise TypeError("seeds is None")
    s = np.asarray(seeds)
    if s.dtype == bool:
        out = s
    elif s.dtype == np.uint8:
        out = s.astype(bool)
    else:
        raise TypeError(
            f"seeds must be bool (or uint8) mask, got {s.dtype}")
    if out.shape != shape:
        raise ValueError(f"seeds shape {out.shape} != image shape {shape}")
    return out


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


def _barrier_weight(layers: BoundaryLayers, cfg: FigureConfig,
                    parallax: Optional[np.ndarray]) -> np.ndarray:
    """Reporting barrier map: per-cause weight x clipped strength,
    parallax added softly.  Used for contour attribution only (see
    module docstring for why barriers are not growth walls).
    [Build Z7c] luminance_only pixels are further down-weighted by
    B's physical shadow likelihood (a shadow-consistent edge is a
    weaker candidate outline), without touching raw measurements."""
    w = np.zeros(layers.cause.shape, np.float64)
    sfac = np.clip(np.asarray(layers.strength, float) / cfg.strength_norm,
                   0.3, 1.0)
    shadow = getattr(layers, "shadow", None)
    for code, cw in _CAUSE_W.items():
        m = layers.cause == code
        if m.any():
            w[m] = cw * sfac[m]
            if code == CAUSE_LUMINANCE_ONLY and shadow is not None:
                w[m] = w[m] * (1.0 - 0.75
                               * np.clip(np.asarray(shadow, float)[m],
                                         0.0, 1.0))
    if parallax is not None:
        w = w + float(cfg.parallax_report_weight) \
            * np.asarray(parallax, float)
    return w


def _enclosure_map(arr: np.ndarray, is_colour: bool,
                   layers: BoundaryLayers) -> Tuple[np.ndarray, np.ndarray]:
    """Dense ``interior_field`` enclosure fed with the clean ``act_col``
    chroma barrier alongside the texture-orientation barrier
    (``perception.interior_field`` reused, HxW retained — never
    collapsed to a scalar here).  Returns (interior [0,1], signed
    [-1,1]).  Greyscale frames fall back to the field's own luminance
    edge (``edge=None``) since there is no chroma barrier to feed."""
    if is_colour:
        pl = planes_from_rgb(arr, linear_chroma=True)
        lum = np.asarray(pl["lum"], float) if pl is not None and "lum" in pl \
            else np.asarray(arr, float) / 255.0
        tex_bar = _texture_orientation_barrier(np.asarray(lum, float))
        if layers.colour is not None:
            act_bar = np.clip(np.asarray(layers.colour, float), 0.0, 1.0)
            edge = np.clip(np.maximum(act_bar, tex_bar), 0.0, 1.0)
        else:
            edge = np.clip(tex_bar, 0.0, 1.0)
        field = interior_field(np.asarray(lum, float), edge=edge)
    else:
        lum = np.asarray(arr, float)
        if lum.size and float(lum.max()) > 1.5:
            lum = lum / 255.0
        field = interior_field(lum)
    return (np.asarray(field["interior"], np.float32),
            np.asarray(field["signed"], np.float32))


def _fuse_gain(enc_signed: np.ndarray, cons_signed: np.ndarray,
               depth_order: Optional[np.ndarray],
               weights: Tuple[Tuple[str, float], ...]) -> np.ndarray:
    """Per-pixel border-ownership fusion routed through
    ``perception.ownership`` (``ownership_logodds`` -> raw log-odds
    evidence, ``ownership_probability`` -> calibrated reading; the
    sign is carried explicitly because that probability depends on
    |evidence|).  ``None`` cues are omitted per pixel, never read as
    votes — the module's own combine contract."""
    wmap = dict(weights)
    shape = enc_signed.shape
    enc = np.asarray(enc_signed, float).ravel()
    cons = np.asarray(cons_signed, float).ravel()
    par = None if depth_order is None \
        else np.asarray(depth_order, float).ravel()
    out = np.zeros(shape[0] * shape[1], np.float32)
    for i in range(out.size):
        cues: Dict[str, Optional[float]] = {
            "enclosure": float(enc[i]), "consistency": float(cons[i])}
        if par is not None:
            cues["parallax"] = float(par[i])
        lo = ownership_logodds(cues, wmap)
        out[i] = ownership_probability(lo) if lo >= 0.0 \
            else 1.0 - ownership_probability(lo)
    return out.reshape(shape)


def build_figure(image, layers: BoundaryLayers, seeds,
                 parallax: Optional[np.ndarray] = None,
                 depth_order: Optional[np.ndarray] = None, *,
                 cfg: Optional[FigureConfig] = None) -> FigureRegion:
    """Grow the figure region F from verified seeds.

    ``image``: (H,W,3) RGB or (H,W) grey (same conventions as B).
    ``layers``: BoundaryLayers for the same frame.
    ``seeds``: bool HxW verified-seed mask (see module contract).
    ``parallax``: optional [0,1] depth-separation evidence map with
    the same shape; None abstains on that cue.
    ``depth_order``: optional signed [-1,1] depth-ORDER map (+1 =
    same order as the seeded surface); consumed only by the
    ownership gain fusion — never as a figure label.  None abstains.
    """
    cfg = cfg or FigureConfig()
    if layers is None:
        raise TypeError("layers is None")
    arr = np.asarray(image)
    is_colour = False
    if arr.ndim == 2:
        shape = arr.shape
        lab_l = arr.astype(float)
        lab_a = np.zeros(shape)
        lab_b = np.zeros(shape)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_colour = True
        shape = arr.shape[:2]
        lab_l, lab_a, lab_b = (np.asarray(c, float)
                               for c in _rgb_to_lab(arr.astype(float)))
    else:
        raise ValueError(f"expected (H,W) grey or (H,W,3) RGB, got {arr.shape}")
    if layers.cause.shape != shape:
        raise ValueError(
            f"layers shape {layers.cause.shape} != image shape {shape}")
    seed_mask = _validate_seeds(seeds, shape)
    par: Optional[np.ndarray] = None
    if parallax is not None:
        par = np.asarray(parallax, float)
        if par.shape != shape:
            raise ValueError(f"parallax shape {par.shape} != {shape}")
        if not np.isfinite(par).all():
            raise ValueError("parallax contains non-finite values")
        par = np.clip(par, 0.0, 1.0)
    dord: Optional[np.ndarray] = None
    if depth_order is not None:
        dord = np.asarray(depth_order, float)
        if dord.shape != shape:
            raise ValueError(f"depth_order shape {dord.shape} != {shape}")
        if not np.isfinite(dord).all():
            raise ValueError("depth_order contains non-finite values")
        dord = np.clip(dord, -1.0, 1.0)

    # [Build Z7c] dense enclosure first: it is a frame-level reused
    # measurement (available even when F abstains on seeds).
    enclosure, enc_signed = _enclosure_map(arr, is_colour, layers)

    n_seed = int(seed_mask.sum())
    available = {"consistency": True, "enclosure": True,
                 "parallax": (par is not None or dord is not None),
                 "shadow": bool((layers.available or {}).get("shadow",
                                                             False))}

    def _abstain(reason: str) -> FigureRegion:
        z = np.zeros(shape, bool)
        return FigureRegion(mask=z, prob=z.astype(np.float32),
                            contour=z.copy(), abstain_reason=reason,
                            available=available, contributions={},
                            seed_pixels=n_seed, mask_pixels=0,
                            enclosure=enclosure, ownership=None)

    if n_seed < int(cfg.min_seed_pixels):
        return _abstain("insufficient_seeds")

    tex = np.asarray(layers.texture, float)
    # Material-value field for the consistency test: local L* std in
    # a 5x5 window.  B.texture itself cannot serve (it is a two-sided
    # boundary-DIFFERENCE field: it ramps across a material step, so
    # a local test on it walks across; measured leak 0.99).  Local std
    # is ~constant within a material and steps at its edge.
    _m1 = uniform_filter(lab_l, size=5, mode="nearest")
    _m2 = uniform_filter(lab_l * lab_l, size=5, mode="nearest")
    lstd = np.sqrt(np.maximum(_m2 - _m1 * _m1, 0.0))
    proto = np.array([np.median(lab_l[seed_mask]),
                      np.median(lab_a[seed_mask]),
                      np.median(lab_b[seed_mask])])
    d_glob = np.sqrt((lab_l - proto[0]) ** 2 + (lab_a - proto[1]) ** 2
                     + (lab_b - proto[2]) ** 2)
    global_ok = d_glob <= (2.0 * float(cfg.colour_gate))
    par_hard = (par >= float(cfg.parallax_hard)) if par is not None else None

    # Frontier growth with a running region prototype (median Lab +
    # median texture over the current region).  A gradual shading or
    # material drift is tracked by the updating prototype; an abrupt
    # step cannot be crossed because every frontier pixel at the
    # step is far from the current prototype.  The global-vs-seed
    # gate bounds total drift.  Per-pixel rejection does not stop
    # growth around the pixel (the frontier is a ring), so isolated
    # interior outliers become fillable holes, not walls.
    region = seed_mask.copy()
    kernel = np.ones((3, 3), bool)
    win = int(cfg.texture_window)
    for _ in range(max(shape)):
        frontier = binary_dilation(region, structure=kernel) & ~region
        if not frontier.any():
            break
        ys, xs = np.nonzero(frontier)
        pl = float(np.median(lab_l[region]))
        pa = float(np.median(lab_a[region]))
        pb = float(np.median(lab_b[region]))
        dloc = np.sqrt((lab_l[ys, xs] - pl) ** 2 + (lab_a[ys, xs] - pa) ** 2
                       + (lab_b[ys, xs] - pb) ** 2)
        # Local surface reference: mean of the local-std field over
        # the ERODED region (interior, excluding the 2px frontier
        # band) part of a small window around each frontier pixel.
        # Within one material the local std is ~constant, so the
        # interior reference agrees with a same-material frontier
        # pixel; across a material step the interior reference still
        # carries the old material's std while the step pixel's std
        # has already crossed, so they disagree by more than the
        # gate.  Erosion is essential: referencing the full region
        # lets admitted ramp pixels drag the reference across the
        # step (measured leak 1.00); referencing a global median
        # fails oppositely (within-material spread exceeds the
        # between-material difference — measured stall).
        interior = binary_erosion(region, structure=kernel, iterations=2)
        ref_src = interior if interior.any() else region
        cnt = uniform_filter(ref_src.astype(np.float64), size=win,
                             mode="nearest") * (win * win)
        tsum = uniform_filter(np.where(ref_src, lstd, 0.0), size=win,
                              mode="nearest") * (win * win)
        tref = np.where(cnt >= 3.0, tsum / np.maximum(cnt, 1e-9),
                        float(np.median(lstd[ref_src])))
        ok = (dloc <= float(cfg.colour_gate)) & global_ok[ys, xs] \
            & (np.abs(lstd[ys, xs] - tref[ys, xs])
               <= float(cfg.texture_gate))
        if par_hard is not None:
            ok = ok & (~par_hard[ys, xs])
        if not ok.any():
            break
        region[ys[ok], xs[ok]] = True

    # Stripe completion: closing bridges narrow rejected channels in
    # the surround (a few px of out-of-gate fur must not leave an
    # interior stripe connected to the exterior), hole-fill then
    # marks enclosed rejected pixels (stripes) interior.  Closing
    # adds at most a ``close_radius`` rind on the exterior boundary.
    # Parallax-hard pixels are removed afterwards and only
    # seed-connected components survive, so closing can never bridge
    # a depth edge into a leak.
    closed = binary_closing(region, structure=kernel,
                            iterations=int(cfg.close_radius))
    filled = binary_fill_holes(closed)
    if par_hard is not None:
        filled = filled & (~par_hard)
    lab_img, _ = label(filled)
    keep = np.unique(lab_img[seed_mask])
    keep = keep[keep > 0]
    added = (np.isin(lab_img, keep) & filled) if keep.size else filled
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
    cons_signed = (2.0 * prob_growth - 1.0).astype(np.float32)
    prob = _fuse_gain(enc_signed, cons_signed, dord,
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
    return FigureRegion(mask=mask, prob=prob, contour=contour,
                        abstain_reason=None, available=available,
                        contributions=contrib, seed_pixels=n_seed,
                        mask_pixels=int(mask.sum()),
                        enclosure=enclosure, ownership=prob)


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
