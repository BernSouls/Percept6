"""[Build Z7b] Object-level figure region ``F(x,y)``.

Where the channels talk to decide what IS the object.  ``B(x,y)``
(``p6ext.consensus``) types physical discontinuities per pixel and
deliberately deletes nothing; ``F`` consumes B plus verified seeds
and decides figure vs ground:

* **Seeds** come from the caller and must be *verified* evidence —
  memory-anchored places (matched Z6 bank anchors) and/or verified
  foreground motion at the current gate.  Unverified sway is the
  caller's responsibility NOT to seed (Z6 bank distinctness exists
  precisely so sway poses never enter the bank).  [Build Z7d]
  :func:`filter_seed_points` is the production-shaped gate between
  candidate verified anchors and this builder: memory-match
  appearance, belief-appearance (Lab vs the tracked belief
  prototype), and spatial core-interiority, with explicit
  abstention when no coherent core cluster survives — off-object
  camera-motion anchors (blanket/blinds) are rejected there rather
  than seeded raw.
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
* **Enclosure reconciliation:** the dense enclosure map (retained
  H×W — not collapsed to a per-place scalar as in the lens path) is
  exposed as ``FigureRegion.enclosure``.  [Build Z7d] its barrier is
  composed from noise-floor-normalised components (luminance edge +
  pre-dilation ``act_col``) and diffused with
  ``perception.interior_field``'s own chamfer machinery — the raw
  texture-orientation barrier that ``interior_field()`` injects
  internally is measured to flood textured frames and is excluded
  (see :func:`_diffuse_enclosure`).  It reconciles with the
  consistency growth in the gain fusion; it does not gate the mask
  (the mask is the measured consistency region).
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
                           distance_transform_edt, gaussian_filter, label,
                           uniform_filter)

from matching.m70.placemap import _rgb_to_lab
from perception.chain_flanks import planes_from_rgb
from perception.interior_field import (_chamfer, _downsample,
                                       _edge_magnitude, _normalise_magnitude,
                                       _params, _upsample)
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
    # [Build Z7e] which seed source produced this frame's seeds:
    # "cold_anchors" (memory-matched anchors through the seed
    # filter), "temporal_F" (interior core of the warped previous
    # VERIFIED F mask), "both", or "none" (nothing survived).
    # Recorded on every region, popped or abstaining, so sheets and
    # stats can report the source honestly.
    seed_source: str = "cold_anchors"
    # filter_seed_points info dict for this frame (gate counts +
    # abstention reason), when the caller ran the filter.
    seed_info: Dict[str, object] = field(default_factory=dict)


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


@dataclass(frozen=True)
class SeedFilterConfig:
    """Knobs of the verified-seed core filter (see
    :func:`filter_seed_points`).  ``app_cos_min``: minimum per-pair
    multi-cue descriptor cosine vs the matched bank anchor.
    ``lab_gate``: Lab distance to the belief prototype a candidate
    may have (same units family as FigureConfig.colour_gate, wider
    because a single place sample is noisier than the region median
    it is compared against).  ``link_radius``: single-linkage
    clustering radius (px) for spatial coherence — callers pass the
    place web's support radius (the same scale memory matching
    uses for pairing; adjacent places sit ~one support radius
    apart).  ``core_frac_min``: fraction of a cluster's points that
    must fall inside the warped belief mask for the cluster to count
    as core.  ``dominance_min``: cold-start (no belief)
    largest-cluster share of survivors (strict).  ``border_frac``:
    frame-border strip (fraction of W/H) rejected when enough
    interior candidates remain (runner Z5 precedent).
    ``min_cluster_points``/``min_kept_points``: abstention floors —
    3 points ≈ 39 seed pixels at the default disc radius, above
    build_figure's own 5-pixel floor with margin for one bad point.
    ``enc_min``: minimum enclosure value at a seed point
    (enclosure-supported interior evidence; calibrated on cat1/cat5
    candidate distributions — legitimate kept points measure
    >= 0.33, border/background junk <= 0.12 — cat3 was NOT used)."""
    app_cos_min: float = 0.45
    enc_min: float = 0.30
    lab_gate: float = 34.0
    link_radius: float = 28.0
    core_frac_min: float = 0.5
    dominance_min: float = 0.5
    border_frac: float = 0.02
    min_cluster_points: int = 3
    min_kept_points: int = 3


def filter_seed_points(points, pair_cos=None, point_lab=None, *,
                       belief_mask=None, belief_lab=None, shape=None,
                       point_enc=None,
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
    info: Dict[str, object] = {"n_cand": n, "n_app_ok": n, "n_enc_ok": n,
                               "n_lab_ok": n, "n_border_rejected": 0,
                               "n_survivors": n, "n_clusters": 0,
                               "cluster_sizes": [], "kept": 0,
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
    if shape is not None:
        # Border-strip rejection (runner Z5 precedent): camera pans
        # drag frame-edge tracks along the border; a coherent chain
        # of them along one edge otherwise wins cold-start dominance
        # (measured: cat1 t52 candidates are mostly a bottom-edge
        # chain).  Border points are dropped only when enough
        # interior survivors remain — a subject genuinely at the
        # border keeps all its points.
        shp = tuple(int(s) for s in shape)
        if len(shp) != 2:
            raise ValueError(f"shape must be (H, W), got {shape}")
        bh, bw = shp
        mx = float(cfg.border_frac) * bw
        my = float(cfg.border_frac) * bh
        border = (pts[:, 0] < mx) | (pts[:, 0] > (bw - 1) - mx) \
            | (pts[:, 1] < my) | (pts[:, 1] > (bh - 1) - my)
        interior_keep = keep & ~border
        if int(interior_keep.sum()) >= int(cfg.min_cluster_points):
            info["n_border_rejected"] = int((keep & border).sum())
            keep = interior_keep
            info["n_lab_ok"] = int(keep.sum())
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
        kept_idx: list = []
        for g in groups:
            if len(g) < int(cfg.min_cluster_points):
                continue
            if float(inside[g].mean()) >= float(cfg.core_frac_min):
                kept_idx.extend(g)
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

    if len(kept_idx) < int(cfg.min_kept_points):
        info["reason"] = "too_few_after_filter"
        return np.zeros((0, 2), float), info
    kept_idx.sort()
    out = surv[np.asarray(kept_idx, int)]
    info["kept"] = int(len(out))
    info["reason"] = "ok"
    return out.astype(np.float64), info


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


def _diffuse_enclosure(shape: Tuple[int, int],
                       edge: np.ndarray) -> np.ndarray:
    """Bounded-diffusion enclosure over a composed barrier, reusing
    ``perception.interior_field``'s own machinery verbatim — its
    ``_params`` (penalty/scale/work-size), block-MAX downsample,
    corner-cut chamfer geodesic, and bilinear upsample: the tail of
    ``interior_field()`` itself, starting from a caller-composed
    edge map.  Returns interior [0,1] at ``shape``.

    [Build Z7d] F drives the diffusion directly rather than calling
    ``interior_field(edge=...)`` because that entry point
    unconditionally maxes in the RAW texture-orientation barrier
    (``INTERIOR_TEXTURE_BARRIER=True``), whose p99 self-normalisation
    has no noise floor: measured on real cat frames the raw texture
    barrier averages 0.31-0.36 (median ~0.3, 14-20% of pixels > 0.5),
    which alone clips ~81% of the enclosure to 1.0 no matter what
    edge is composed — the Z7c saturation had this cause as well as
    the pooled-act_col one.  Composing every barrier component
    through the module's noise-floor normalisation (``_edge_magnitude``
    / ``_normalise_magnitude``) and then diffusing with the module's
    own chamfer is the fix; the diffusion math is unchanged.  The
    texture-orientation term, even re-normalised, measured *worse*
    (far-field enclosure up 0.10 -> 0.22 synthetic, p50 0.58 -> 0.77
    cat1 t26), so F's production barrier is luminance + chroma only;
    the texture variant is reported in the Z7d harness diagnostics.
    """
    h, w = int(shape[0]), int(shape[1])
    if h < 3 or w < 3:
        return np.zeros((h, w), np.float32)
    penalty, enclose_scale, work, _cache, _floor = _params()
    e, ycen, xcen, _f = _downsample(np.asarray(edge, np.float64), int(work))
    cost = 1.0 + float(penalty) * e
    enc = np.clip((_chamfer(cost) - _chamfer(np.ones_like(cost)))
                  / max(float(enclose_scale), 1e-6), 0.0, 1.0)
    if enc.shape != (h, w):
        enc = np.clip(_upsample(enc, ycen, xcen, h, w), 0.0, 1.0)
    return enc.astype(np.float32)


def _enclosure_map(arr: np.ndarray, is_colour: bool,
                   layers: BoundaryLayers) -> Tuple[np.ndarray, np.ndarray]:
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
        lum = np.asarray(pl["lum"], float) if pl is not None and "lum" in pl \
            else np.asarray(arr, float) / 255.0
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
        if lum.size and float(lum.max()) > 1.5:
            lum = lum / 255.0
        edge = _edge_magnitude(lum)
    interior = _diffuse_enclosure(arr.shape[:2], np.clip(edge, 0.0, 1.0))
    signed = (2.0 * interior - 1.0).astype(np.float32)
    return interior, signed


def _fuse_gain(enc_signed: np.ndarray, cons_signed: np.ndarray,
               depth_order: Optional[np.ndarray],
               weights: Tuple[Tuple[str, float], ...]) -> np.ndarray:
    """Per-pixel border-ownership fusion routed through
    ``perception.ownership`` (``ownership_logodds`` -> raw log-odds
    evidence, ``ownership_probability`` -> calibrated reading; the
    sign is carried explicitly because that probability depends on
    |evidence|).  ``None`` cues are omitted, never read as votes —
    the module's own combine contract.

    [Build Z7d] vectorised.  The Z7c version called the ownership
    readers once per pixel in a Python loop (H*W dict constructions);
    the math is elementwise, so it is computed here with the *same*
    operations in the same order — per-cue clip to [-0.999, 0.999],
    weighted ``log((1+v)/(1-v))`` sum in (enclosure, consistency,
    parallax) order, then ``ownership_probability``'s
    ``sigmoid(|lo|)`` with its |z|>=60 saturation guard, sign applied
    explicitly.  Equivalence to the scalar readers is unit-tested
    (< 1e-6); unknown weight names are skipped exactly as the
    scalar ``cues.get`` lookup skips them."""
    wmap = dict(weights)
    shape = np.asarray(enc_signed).shape
    cue_maps = {"enclosure": enc_signed, "consistency": cons_signed,
                "parallax": depth_order}
    lo = np.zeros(shape, np.float64)
    for name in ("enclosure", "consistency", "parallax"):
        m = cue_maps[name]
        if m is not None and name in wmap:
            v = np.clip(np.asarray(m, np.float64), -0.999, 0.999)
            lo = lo + float(wmap[name]) * np.log((1.0 + v) / (1.0 - v))
    alo = np.abs(lo)
    p = np.ones_like(alo)
    mid = alo < 60.0
    p[mid] = 1.0 / (1.0 + np.exp(-alo[mid]))
    out = np.where(lo >= 0.0, p, 1.0 - p)
    return out.astype(np.float32)


def build_figure(image, layers: BoundaryLayers, seeds,
                 parallax: Optional[np.ndarray] = None,
                 depth_order: Optional[np.ndarray] = None, *,
                 cfg: Optional[FigureConfig] = None,
                 seed_source: str = "cold_anchors",
                 seed_info: Optional[Dict[str, object]] = None
                 ) -> FigureRegion:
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
                            enclosure=enclosure, ownership=None,
                            seed_source=seed_source,
                            seed_info=dict(seed_info or {}))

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
    return FigureRegion(mask=mask, prob=prob, contour=contour,
                        abstain_reason=None, available=available,
                        contributions=contrib, seed_pixels=n_seed,
                        mask_pixels=int(mask.sum()),
                        enclosure=enclosure, ownership=prob,
                        seed_source=seed_source,
                        seed_info=dict(seed_info or {}))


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
    """Bilinear sample of a 2D field at float (xs, ys); border pixels
    clamp (zero motion evidence outside the frame, never wrap)."""
    f = np.asarray(field, float)
    h, w = f.shape[:2]
    xs = np.clip(np.asarray(xs, float), 0.0, w - 1.0)
    ys = np.clip(np.asarray(ys, float), 0.0, h - 1.0)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = xs - x0
    fy = ys - y0
    return ((1 - fx) * (1 - fy) * f[y0, x0] + fx * (1 - fy) * f[y0, x1]
            + (1 - fx) * fy * f[y1, x0] + fx * fy * f[y1, x1])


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
        arr = np.asarray(image, float)
        if arr.ndim == 3 and arr.shape[2] == 3:
            lab = np.stack(_rgb_to_lab(arr), axis=-1)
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
    if used.all():
        return None
    _, inds = distance_transform_edt(seed, return_indices=True)
    out = aval[tuple(inds)]
    sigma = max(1.0, 0.35 * float(support_radius)) \
        if support_radius else 2.0
    out = gaussian_filter(out, sigma=sigma, mode="nearest")
    return np.clip(out, -1.0, 1.0).astype(np.float32)
