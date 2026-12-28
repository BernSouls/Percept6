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
  pre-dilation ``act_col``) and diffused with a screened-Poisson
  solver [Build Z7h] (see :func:`_diffuse_enclosure`) — the raw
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
import warnings

import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation,
                           binary_erosion, binary_fill_holes,
                           distance_transform_edt, gaussian_filter, label,
                           sobel, uniform_filter)

from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from matching.m70.placemap import _rgb_to_lab
from perception.chain_flanks import planes_from_rgb
from perception.interior_field import (_downsample, _edge_magnitude,
                                       _normalise_magnitude, _upsample)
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
    ``step_l_gate`` / ``shade_l_gate`` [Build Z7f audit revision]:
    the shading admission pair.  ``step_l_gate`` bounds the L* step
    between the candidate and the MEAN of its admitted 3x3
    neighbours [Build Z7g: the Z7f all-neighbours ``&=`` test let
    one speckle fur pixel veto every valid neighbour; the mean
    keeps the step seal while diluting single-pixel outliers]
    (~15 L*; chroma neighbours are bounded by ``colour_gate``)
    -- a sharp material step seals at the first pixel while a
    gradual ramp walks.  ``shade_l_gate`` bounds cumulative
    |L* - L*_seed| (~35; never > 100), and [Build Z7g] cumulative
    chroma drift from the seed prototype is bounded by the same
    ``colour_gate``: a shading walk may traverse L* but never
    walks hue onto another material.  There is deliberately NO
    global luminance down-weight: the audit showed loosening all
    L* steps everywhere also loosens them at object boundaries.
    ``texture_coh_hi`` / ``texture_coh_min`` [Build Z7f audit
    revision]: the energy-gated ridge block.  A frontier pixel with
    coherence > ``texture_coh_hi`` AND trace above the interior
    noise floor is blocked when its orientation is incoherent with
    the admitted interior neighbourhood (double-angle resultant <
    ``texture_coh_min``).  Dominant-angle matching is absent by
    design.  ``texture_window`` neighbourhoods are read at TWO
    scales for local std (3x3 fine, 9x9 coarse), both gated by
    ``texture_gate``.
    """
    colour_gate: float = 22.0
    texture_gate: float = 3.0
    step_l_gate: float = 15.0
    shade_l_gate: float = 35.0
    texture_coh_hi: float = 0.75
    texture_coh_min: float = 0.35
    texture_window: int = 7
    close_radius: int = 2
    parallax_hard: float = 0.8
    parallax_report_weight: float = 0.5
    min_seed_pixels: int = 5
    soft_sigma: float = 1.0         # prob-edge softening (px)
    strength_norm: float = 2.0
    # [Build Z8b Phase 2A] specialist gates (measure-first; see
    # docs/verification/xray_z8b/findings.md probe tables).
    # L5a PARKED (Build Z8b Step 1 unwind): spectrum_gate=None
    # disables the gate entirely (zero behaviour change, zero
    # compute).  The clean simple form is kept behind this opt-in;
    # stacked abstention heuristics around it (median spike filter,
    # dilated edge bands, hybrid local/global reference,
    # energy-rise abstention) were rolled back -- they were tuned
    # against one synthetic with no real-frame IoU check and two of
    # them measurably flooded z7f/z7g seam scenes.  Re-enable only
    # on measured IoU improvement.
    spectrum_gate: Optional[float] = None  # L5a: L1 tau on normalised 3-band DoG signature; None = parked/off
    spectrum_sigma: float = 1.0           # L5a: bands at (s, 2s, 4s), placemap.py:1518 construction
    spectrum_energy_min: float = 0.1      # L5a: flat-flat pairs abstain from the gate
    # [Build Z9.5 F9] floor 0.8 -> 0.5: on TEXTURED subjects the
    # consensus likelihood at the crossing pixel measures 0.5-0.7
    # (its Part-2 uniformity term is depressed by texture
    # variance), so the 0.8 floor sealed every textured cast
    # shadow while clean flat scenes read 0.985+.  The allowance
    # stays layered: |du| stability + chroma ratio bounds +
    # seed drift still gate every crossing pixel, and material
    # steps (shadow ~0, chromaticity fails consensus Part 1)
    # stay sealed -- pinned by test.
    shadow_step_shadow_min: float = 0.5   # L4: cast-shadow step allowance, shadow-likelihood floor
    shadow_step_du_max: float = 0.12      # L4: unit-chroma-direction stability for the step allowance
    shade_dir_du_max: float = 0.25        # L4: hue-direction match to seed for drift widening
    shade_dir_cmin: float = 5.0           # L4: chroma-magnitude floor for direction witnesses
    enc_texture_ridge: bool = False       # L6a: enclosure texture-ridge augmentation (runner opts in)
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
    >= 0.33, border/background junk <= 0.12 — cat3 was NOT used).
    ``cold_reacq_cos`` / ``cold_reacq_frac`` [Build Z7g]: a cluster
    OUTSIDE the warped belief mask may still re-acquire when it is
    a verified COLD foreground cluster (see
    :func:`filter_seed_points` step 5)."""
    app_cos_min: float = 0.45
    enc_min: float = 0.30
    lab_gate: float = 34.0
    link_radius: float = 28.0
    core_frac_min: float = 0.5
    dominance_min: float = 0.5
    border_frac: float = 0.02
    min_cluster_points: int = 3
    min_kept_points: int = 3
    cold_reacq_cos: float = 0.65
    cold_reacq_frac: float = 0.80
    # [Build Z8a.1 #6] frame-border "not figure" APPEARANCE witness:
    # the caller summarises the frame-border strip as dominant
    # appearance MODES (greedy cover, each >= border_mode_min_share
    # of strip pixels, medians in Lab).  Candidates within
    # ``border_app_gate`` of any mode match the border background.
    # A single median + dispersion was measured WRONG for this
    # (cat1/cat5 borders are multi-surface: dispersion 17-30 yet
    # uniformly background except a small subject touch), hence
    # modes.  Abstentions: no modes -> absent; one mode covering
    # >= border_fill_share (0.75: dominance, not plurality) of the
    # strip AND matching >= that share of survivors -> the subject
    # likely fills the frame, abstain.  [Measured on cat1 t53: top
    # share 0.51 with a background-majority candidate pool tripped
    # a 0.5 threshold and blocked a correct application; true
    # fills-frame borders are >=0.75 one appearance, and the
    # min_cluster_points fallback below is the second guard.]
    border_app_gate: float = 18.0
    border_mode_min_share: float = 0.15
    border_fill_share: float = 0.75


def border_appearance_modes(lab_img, shape, cfg=None):
    """[Build Z8a.1 #6] dominant frame-border appearance modes.

    Greedy cover of the border-strip Lab pixels of ``lab_img``
    (HxWx3): repeatedly take the median of the remainder, keep its
    inliers within ``border_app_gate``; a mode is recorded when its
    share of the whole strip reaches ``border_mode_min_share``.
    Returns a list of (median Lab (3,), share) or None when the
    strip is degenerate.  Shared by the production runner and the
    IoU evaluator so the witness sees identical inputs."""
    cfg = cfg or SeedFilterConfig()
    arr = np.asarray(lab_img, float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    h, w = int(shape[0]), int(shape[1])
    if arr.shape[:2] != (h, w):
        return None
    sw = max(1, int(round(float(cfg.border_frac) * w)))
    sh = max(1, int(round(float(cfg.border_frac) * h)))
    # [Build Z8d Part 1 #3a] mask assembly (corners counted once;
    # the old concatenation double-counted the four corners across
    # the top/bottom and left/right strips, biasing mode shares).
    _smask = np.zeros((h, w), bool)
    _smask[:sh] = True
    _smask[-sh:] = True
    _smask[:, :sw] = True
    _smask[:, -sw:] = True
    strip = arr[_smask]
    total = len(strip)
    if total < 8:
        return None
    modes = []
    rem = strip
    for _ in range(4):
        if len(rem) < max(8, 0.05 * total):
            break
        med = np.median(rem, axis=0)
        d = np.sqrt(((rem - med[None, :]) ** 2).sum(axis=1))
        inl = d <= float(cfg.border_app_gate)
        if float(inl.mean()) < 0.05:
            break
        share = float(inl.mean()) * (len(rem) / max(total, 1))
        if share >= float(cfg.border_mode_min_share):
            modes.append((np.median(rem[inl], axis=0), share))
        rem = rem[~inl]
    return modes or None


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


def _bilateral_lstd(lab_l: np.ndarray, lab_a: np.ndarray,
                    lab_b: np.ndarray, size: int = 5,
                    sigma: float = 20.0) -> np.ndarray:
    """Edge-aware local std of L*: 5x5 window moments weighted by
    exp(-dE^2 / 2 sigma^2) in Lab distance to the centre pixel.

    [Build Z7f audit revision] replaces the plain uniform-filter
    local std for the fine texture scale.  A plain window straddling
    a material edge reads a variance spike (the two materials'
    means differ), vetoing own-side candidates within the window
    radius of every strong edge; the bilateral window reads the
    centre pixel's own side, so own-side texture matches the
    interior reference right up to the edge, while a candidate
    that has crossed into a different texture still mismatches
    (its bilateral std is the new material's).  Same-colour
    texture seams (dE ~ 0 across) keep unit weights and behave
    like the plain window, preserving the texture gate's
    same-colour separation duty.  Computed once per frame
    (25 shifted taps), no new feature bank."""
    L = np.asarray(lab_l, float)
    A = np.asarray(lab_a, float)
    B = np.asarray(lab_b, float)
    h, w = L.shape
    r = int(size) // 2
    Lp = np.pad(L, r, mode="edge")
    Ap = np.pad(A, r, mode="edge")
    Bp = np.pad(B, r, mode="edge")
    wsum = np.zeros((h, w))
    s1 = np.zeros((h, w))
    s2 = np.zeros((h, w))
    inv = 1.0 / (2.0 * float(sigma) * float(sigma))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            sh_L = Lp[r + dy:r + dy + h, r + dx:r + dx + w]
            sh_A = Ap[r + dy:r + dy + h, r + dx:r + dx + w]
            sh_B = Bp[r + dy:r + dy + h, r + dx:r + dx + w]
            d2 = (sh_L - L) ** 2 + (sh_A - A) ** 2 + (sh_B - B) ** 2
            wt = np.exp(-d2 * inv)
            wsum += wt
            s1 += wt * sh_L
            s2 += wt * sh_L * sh_L
    mean = s1 / np.maximum(wsum, 1e-12)
    var = s2 / np.maximum(wsum, 1e-12) - mean * mean
    return np.sqrt(np.maximum(var, 0.0))


# [Build Z7h] screened-Poisson enclosure constants, dedicated to
# this solver -- deliberately NOT perception.interior_field's
# INTERIOR_EDGE_PENALTY / INTERIOR_ENCLOSURE_SCALE, whose chamfer
# cost/scale semantics they do not share (interior_field itself is
# untouched).  Calibration (synthetics only, probe table in
# docs/verification/xray_z7h/findings.md): at kappa=60, k_lam=36 --
# empty max 0; single-bar behind-region p95 0.000; closed rings
# r6/r15/r28 interior means 0.69/0.83/0.86 with p95-p5 plateau
# spread <= 0.01 and outside max 0.000; off-centre ring flat with
# out mean 0.004 / out p95 0.021; open-C clearly below closed;
# soft rings (e=0.5/0.25) contrasts 0.67/0.49; 3px-gap and
# border-touch rings honest with no cliff; speckle clutter
# (e=0.15-0.30) mean 0.018 / p95 0.060 (background not inflated).
# Work size 128 vs 96 benchmarked at 720x1280: 128 steady-state
# ~50-70 ms/frame (free solve cached) with clutter out-mean 0.053
# vs 96 at ~32-44 ms but out-mean 0.085 -- 128 keeps the Z7f
# resolution floor at chamfer-parity cost (Z7g 4-wall chamfer
# measured 80-84 ms on the same scenes).
_SP_KAPPA = 60.0
_SP_K_LAM = 36.0
_SP_WORK = 128
_SP_FREE_CACHE: Dict[Tuple[int, int, float], np.ndarray] = {}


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
    return enc.astype(np.float32)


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


def _enclosure_map(arr: np.ndarray, is_colour: bool,
                   layers: BoundaryLayers,
                   texture_ridge: bool = False) -> Tuple[np.ndarray, np.ndarray]:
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


def _lab_of(image) -> Optional[np.ndarray]:
    """HxWx3 float Lab for an RGB/grey frame, mirroring
    :func:`build_figure`'s input handling exactly (grey enters as
    R=G=B through the same ``_rgb_to_lab`` normalisation).  None
    for any other shape."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        _g3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_g3)[0], float)
        return np.stack([lab_l, np.zeros_like(lab_l),
                         np.zeros_like(lab_l)], axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.stack([np.asarray(c, float)
                         for c in _rgb_to_lab(arr)], axis=-1)
    return None


def fb_occlusion_mask(flow_fwd, flow_bwd, abs_thr_px: float = 1.5,
                      rel_thr: float = 0.25) -> Optional[np.ndarray]:
    """[Opt-in] Forward-backward flow-consistency occlusion barrier.

    Pure function.  ``flow_fwd`` maps prev->cur pixels, ``flow_bwd``
    cur->prev (both HxWx2, OpenCV Farneback convention: the vector
    at pixel p points from p toward its match).  ``flow_bwd`` lives
    on the CURRENT-frame grid, so the forward vector belonging to
    a current pixel q is ``flow_fwd`` sampled at the backward
    match ``q + flow_bwd[q]`` (in the previous frame).  The FB
    error ``||flow_bwd + flow_fwd(q + flow_bwd)||`` is ramped
    above ``max(abs_thr_px, rel_thr * (||flow_bwd|| +
    ||flow_fwd_sampled||))`` onto [0, 1] (linear from the threshold
    to twice the threshold).  Sampling uses ``cv2.remap``
    (float32, INTER_LINEAR, BORDER_CONSTANT 0); only strictly
    interior sample points with finite operands are valid --
    invalid pixels yield 0 (no barrier evidence, never invented).

    Returns a float32 HxW barrier in [0, 1], or None when either
    flow is missing or the shapes mismatch / are malformed.
    Note: no residual-motion suppression is applied -- a
    disocclusion rim keeps its barrier (callers may still use
    ``||v_res||``-style evidence elsewhere; this map deliberately
    does not erase the rim)."""
    if flow_fwd is None or flow_bwd is None:
        return None
    try:
        ff = np.asarray(flow_fwd, np.float32)
        fb = np.asarray(flow_bwd, np.float32)
    except (TypeError, ValueError):
        return None
    if ff.ndim != 3 or fb.ndim != 3 or ff.shape != fb.shape \
            or ff.shape[2] != 2:
        return None
    h, w = ff.shape[:2]
    if h < 3 or w < 3:
        return np.zeros((h, w), np.float32)
    try:
        import cv2
    except ImportError:
        return None
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xx + fb[..., 0]
    sy = yy + fb[..., 1]
    warped = cv2.remap(ff, sx, sy, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    valid = (sx > 0.0) & (sx < float(w - 1)) \
        & (sy > 0.0) & (sy < float(h - 1)) \
        & np.isfinite(sx) & np.isfinite(sy) \
        & np.isfinite(fb).all(axis=-1) \
        & np.isfinite(warped).all(axis=-1)
    err = np.hypot(fb[..., 0] + warped[..., 0],
                   fb[..., 1] + warped[..., 1])
    mag_b = np.hypot(fb[..., 0], fb[..., 1])
    mag_f = np.hypot(warped[..., 0], warped[..., 1])
    thr = np.maximum(float(abs_thr_px),
                     float(rel_thr) * (mag_b + mag_f))
    barrier = np.clip((err - thr) / np.maximum(thr, 1e-9), 0.0, 1.0)
    barrier = np.where(valid, barrier, 0.0)
    return barrier.astype(np.float32)


def random_walker_figure(image, fg_seeds, bg_seeds, *,
                         beta: float = 0.08, region=None,
                         col_pre=None, fb_barrier=None,
                         w_min: float = 1e-6) -> Optional[np.ndarray]:
    """[Opt-in] Random-walker figure probability from fg/bg seeds.

    Pure function: solves the classic Grady random-walker harmonic
    system on the 4-neighbour grid.  Edge weights are
    ``w = exp(-beta * ||dLab||^2)`` between adjacent pixels (Lab
    from ``image`` via the same normalisation as
    :func:`build_figure`; a supplied ``col_pre`` HxWx3 -- e.g.
    ``layers.colour_pre`` stacked with luminance -- replaces the
    appearance field).  An optional ``fb_barrier`` HxW in [0, 1]
    (see :func:`fb_occlusion_mask`) attenuates each edge by
    ``1 - mean(barrier at endpoints)``.  Weights are floored at
    ``w_min``; any non-finite weight abstains.  Raw
    ``layers.texture`` is NEVER an input here (Do-NOT-Connect #4):
    appearance weights come from Lab / colour_pre only.

    Seeds are clamped: fg = 1, bg = 0; pixels seeded as both are
    dropped from both sets.  Abstains (None) when either seed set
    is empty after the drop, on shape mismatch, or on a
    non-finite / singular solve.  ``region=(y0, y1, x0, x1)``
    restricts the solve to that crop (both seed sets must lie
    inside it); output is 0 outside the crop.  Returns float32
    HxW probability clipped to [0, 1] with seeds exact."""
    lab = _lab_of(image)
    if lab is None:
        return None
    h, w = lab.shape[:2]
    try:
        fg = np.asarray(fg_seeds, bool)
        bg = np.asarray(bg_seeds, bool)
    except (TypeError, ValueError):
        return None
    if fg.shape != (h, w) or bg.shape != (h, w):
        return None
    # [Audit fix] strip the TRUE overlap from both sets first:
    # sequential fg &= ~bg / bg &= ~fg would let bg win every
    # contested pixel (and, for near-full overlap, leave one set
    # wrongly non-empty).  Contested pixels become free unknowns.
    ov = fg & bg
    fg = fg & ~ov
    bg = bg & ~ov
    if not fg.any() or not bg.any():
        return None
    appear = lab
    if col_pre is not None:
        try:
            cp = np.asarray(col_pre, float)
        except (TypeError, ValueError):
            return None
        if cp.ndim == 2 and cp.shape == (h, w):
            cp = cp[..., None]
        if cp.ndim != 3 or cp.shape[:2] != (h, w):
            return None
        appear = cp
    barr = None
    if fb_barrier is not None:
        try:
            barr = np.asarray(fb_barrier, float)
        except (TypeError, ValueError):
            return None
        if barr.shape != (h, w):
            return None
        barr = np.clip(barr, 0.0, 1.0)
    y0, y1, x0, x1 = 0, h, 0, w
    if region is not None:
        try:
            y0, y1, x0, x1 = (int(v) for v in region)
        except (TypeError, ValueError):
            return None
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
            return None
        if fg[:y0].any() or fg[y1:].any() \
                or fg[:, :x0].any() or fg[:, x1:].any() \
                or bg[:y0].any() or bg[y1:].any() \
                or bg[:, :x0].any() or bg[:, x1:].any():
            return None
    A_img = appear[y0:y1, x0:x1]
    fg_c = fg[y0:y1, x0:x1]
    bg_c = bg[y0:y1, x0:x1]
    b_c = None if barr is None else barr[y0:y1, x0:x1]
    hc, wc = fg_c.shape
    if hc < 2 or wc < 2:
        return None

    def _edge_w(d, ba, bb):
        wgt = np.exp(-float(beta) * d)
        if ba is not None:
            wgt = wgt * np.clip(1.0 - 0.5 * (ba + bb), 0.0, 1.0)
        return np.clip(wgt, float(w_min), None)

    wh = _edge_w(((A_img[:, 1:] - A_img[:, :-1]) ** 2).sum(axis=-1),
                 None if b_c is None else b_c[:, :-1],
                 None if b_c is None else b_c[:, 1:])
    wv = _edge_w(((A_img[1:] - A_img[:-1]) ** 2).sum(axis=-1),
                 None if b_c is None else b_c[:-1, :],
                 None if b_c is None else b_c[1:, :])
    if not (np.isfinite(wh).all() and np.isfinite(wv).all()):
        return None
    free = ~fg_c & ~bg_c
    fidx = -np.ones((hc, wc), np.int64)
    fidx[free] = np.arange(int(free.sum()))
    nf = int(free.sum())
    if nf == 0:
        out_c = fg_c.astype(np.float32)
        prob = np.zeros((h, w), np.float32)
        prob[y0:y1, x0:x1] = out_c
        return prob
    idx = fidx
    diag = np.zeros((hc, wc))
    diag[:, :-1] += wh
    diag[:, 1:] += wh
    diag[:-1, :] += wv
    diag[1:, :] += wv
    rhs = np.zeros(nf)
    rows = [idx[free]]
    cols = [idx[free]]
    data = [diag[free]]
    for a2, b2, w2 in ((idx[:, :-1], idx[:, 1:], wh),
                       (idx[:-1, :], idx[1:, :], wv)):
        both = (a2 >= 0) & (b2 >= 0)
        rows.append(a2[both])
        cols.append(b2[both])
        data.append(-w2[both])
        rows.append(b2[both])
        cols.append(a2[both])
        data.append(-w2[both])
    # seed couplings fold into rhs (fg seeds pull toward 1)
    fgh = fg_c[:, 1:]
    sel = (idx[:, :-1] >= 0) & fgh
    np.add.at(rhs, idx[:, :-1][sel], wh[sel])
    sel = (idx[:, 1:] >= 0) & fg_c[:, :-1]
    np.add.at(rhs, idx[:, 1:][sel], wh[sel])
    sel = (idx[:-1, :] >= 0) & fg_c[1:, :]
    np.add.at(rhs, idx[:-1, :][sel], wv[sel])
    sel = (idx[1:, :] >= 0) & fg_c[:-1, :]
    np.add.at(rhs, idx[1:, :][sel], wv[sel])
    # bg seeds contribute 0 to rhs but their weights stay in diag
    A = csc_matrix((np.concatenate(data),
                    (np.concatenate(rows), np.concatenate(cols))),
                   shape=(nf, nf))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MatrixRankWarning)
        try:
            sol = spsolve(A, rhs)
        except (RuntimeError, ValueError):
            return None
    if sol is None or not np.isfinite(sol).all():
        return None
    out_c = np.zeros((hc, wc), np.float32)
    out_c[fg_c] = 1.0
    out_c[free] = np.clip(sol, 0.0, 1.0).astype(np.float32)
    prob = np.zeros((h, w), np.float32)
    prob[y0:y1, x0:x1] = out_c
    return prob


def _norm01_lum(a) -> Optional[np.ndarray]:
    """Normalise a luminance-like array to [0, 1] (linear scale):
    uint8 / [0, 255] inputs rescale by 255, [0, 1] floats pass
    clipped.  None on non-finite input."""
    try:
        # [p6ext audit] uint8 captured BEFORE the float cast (a
        # dark uint8 frame with max <= 1 missed the > 1.5 test).
        is_u8 = np.asarray(a).dtype == np.uint8
        arr = np.asarray(a, np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.size == 0:
        return None
    if not np.isfinite(arr).all():
        return None
    if is_u8 or float(arr.max()) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def update_log_ratio_surface(prev_lum, cur_lum, prev_surface,
                             warp_flow=None, decay: float = 0.7,
                             eps: float = 1e-3,
                             gain_norm: bool = True
                             ) -> np.ndarray:
    """[Opt-in] Decayed log-luminance-ratio change surface.

    Pure function.  ``prev_lum`` / ``cur_lum`` are normalised to
    [0, 1] linear luminance (see :func:`_norm01_lum`).
    ``warp_flow`` is a BACKWARD flow on the current grid (for each
    current pixel, the vector to its previous-frame source), used
    to warp previous luminance and surface into the current
    frame.  The signed ``dlog = log(cur+eps) - log(warped_prev+eps)``
    has its median gain removed over valid, non-clipped pixels
    (global illumination gain normalisation; falls back to no
    subtraction when too few such pixels exist), and the surface
    updates as ``max(decay * warped_prev_surface, |dlog|)`` on
    valid pixels only -- a persistent, decaying trace of where
    the linear-light luminance actually changed.

    Abstains with a zeros surface (current-frame shape) when the
    warp flow is missing, any input is missing/malformed, or the
    shapes disagree.  Non-finite warped values invalidate their
    pixel.  Returns float32 HxW."""
    cur = _norm01_lum(cur_lum) if cur_lum is not None else None
    if cur is None:
        return np.zeros((0, 0), np.float32)
    h, w = cur.shape
    abstain = np.zeros((h, w), np.float32)
    prev = _norm01_lum(prev_lum) if prev_lum is not None else None
    if prev is None or prev.shape != (h, w) or warp_flow is None:
        return abstain
    try:
        surf = np.asarray(prev_surface, np.float64)
    except (TypeError, ValueError):
        return abstain
    if surf.shape != (h, w) or not np.isfinite(surf).all():
        return abstain
    try:
        fl = np.asarray(warp_flow, np.float64)
    except (TypeError, ValueError):
        return abstain
    if fl.ndim != 3 or fl.shape != (h, w, 2):
        return abstain
    from scipy.ndimage import map_coordinates as _mapc
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    sx = xx + fl[..., 0]
    sy = yy + fl[..., 1]
    valid = (sx > 0.0) & (sx < float(w - 1)) \
        & (sy > 0.0) & (sy < float(h - 1)) \
        & np.isfinite(sx) & np.isfinite(sy) \
        & np.isfinite(fl).all(axis=-1)
    coords = [sy, sx]
    wprev = _mapc(prev, coords, order=1, mode="constant", cval=0.0)
    wsurf = _mapc(surf, coords, order=1, mode="constant", cval=0.0)
    valid = valid & np.isfinite(wprev) & np.isfinite(wsurf)
    if not valid.any():
        return abstain
    dlog = np.log(cur + float(eps)) - np.log(wprev + float(eps))
    if gain_norm:
        nonclip = valid & (wprev > 1e-3) & (wprev < 1.0 - 1e-3) \
            & (cur > 1e-3) & (cur < 1.0 - 1e-3)
        if int(nonclip.sum()) >= 16:
            dlog = dlog.copy()
            dlog[valid] -= float(np.median(dlog[nonclip]))
    delta = np.abs(dlog)
    out = np.where(valid,
                   np.maximum(float(decay) * wsurf, delta),
                   0.0)
    return out.astype(np.float32)


def build_figure(image, layers: BoundaryLayers, seeds,
                 parallax: Optional[np.ndarray] = None,
                 depth_order: Optional[np.ndarray] = None, *,
                 cfg: Optional[FigureConfig] = None,
                 seed_source: str = "cold_anchors",
                 seed_info: Optional[Dict[str, object]] = None,
                 enclosure: Optional[np.ndarray] = None,
                 parallax_eroded_mask: Optional[np.ndarray] = None,
                 parallax_corroborated: Optional[np.ndarray] = None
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
    ``enclosure``: optional precomputed [0,1] dense enclosure map
    (see :func:`_enclosure_map`); when given it is used verbatim
    (after validation) instead of recomputing -- the runner passes
    the map it already diffused this frame [Build Z7h].  None
    computes it internally.
    """
    cfg = cfg or FigureConfig()
    if layers is None:
        raise TypeError("layers is None")
    arr = np.asarray(image)
    is_colour = False
    if arr.ndim == 2:
        shape = arr.shape
        # [Build Z7f audit fix] greyscale enters in CIE L* [0,100]
        # through the SAME _rgb_to_lab normalisation as colour
        # frames (grey read as R=G=B): uint8 [0,255] and float
        # [0,1] inputs now agree, and a max=1 uint8 frame reads
        # near-black (L* < 1) instead of L=1.0 on a 0-255 scale
        # that silently loosened every L* gate by 2.55x.
        _grey3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_grey3)[0], float)
        lab_a = np.zeros(shape)
        lab_b = np.zeros(shape)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_colour = True
        shape = arr.shape[:2]
        # raw input (uint8 preserved where given): _rgb01 inside
        # _rgb_to_lab owns the single scale normalisation.
        lab_l, lab_a, lab_b = (np.asarray(c, float)
                               for c in _rgb_to_lab(arr))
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
    if enclosure is not None:
        # [Build Z7h] caller-precomputed enclosure (the runner
        # already diffused this exact map for its temporal
        # publish; recomputing it here ran the enclosure twice
        # per frame).  Validated like parallax/depth_order and
        # normalised to the production float32 dtype, so a passed
        # map is bit-identical to the internally computed one.
        enclosure = np.asarray(enclosure)
        if enclosure.shape != shape:
            raise ValueError(
                f"enclosure shape {enclosure.shape} != {shape}")
        if not np.isfinite(enclosure).all():
            raise ValueError("enclosure contains non-finite values")
        enclosure = np.clip(enclosure, 0.0, 1.0).astype(np.float32,
                                                         copy=False)

    # [Build Z7c] dense enclosure first: it is a frame-level reused
    # measurement (available even when F abstains on seeds).
    if enclosure is None:
        enclosure, _enc_signed = _enclosure_map(
            arr, is_colour, layers,
            texture_ridge=bool(cfg.enc_texture_ridge))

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
    # [Build Z8b L5a PARKED] 3-band DoG spectral signature --
    # clean simple form, opt-in only (cfg.spectrum_gate=None parks
    # it: zero compute, zero behaviour change).  Bands (B0,B1,B2)
    # at (sigma, 2*sigma, 4*sigma) on L* -- same construction as
    # matching/m70/placemap.py:1518 surface_maps (asserted there);
    # s = B/(sum+eps) is scale-free texture character (fine grain
    # in B0, coarse blotch in B2; measured median L1 separation
    # 1.23 at matched lstd9).  s_ref is the median windowed
    # signature over the eroded interior; flat-flat pairs abstain.
    # Known limitation (why parked): the sigma=4 B2 step response
    # contaminates windowed s ~12px from a sharp step and stalls
    # own-side growth there (measured grey-step recall 0.625);
    # stacked abstention fixes for this were unwound in Step 1 --
    # re-enable only against real-frame IoU.
    _spec_on = cfg.spectrum_gate is not None
    _S0w_full = _S1w_full = _S2w_full = _Ew_full = None
    if _spec_on:
        from scipy.ndimage import gaussian_filter as _gaussf
        _sig = float(cfg.spectrum_sigma)
        _g0 = _gaussf(lab_l, _sig, mode="nearest")
        _g1 = _gaussf(lab_l, 2.0 * _sig, mode="nearest")
        _g2 = _gaussf(lab_l, 4.0 * _sig, mode="nearest")
        _B0 = np.abs(lab_l - _g0)
        _B1 = np.abs(_g0 - _g1)
        _B2 = np.abs(_g1 - _g2)
        _Eband = _B0 + _B1 + _B2
        _S0 = _B0 / (_Eband + 1e-9)
        _S1 = _B1 / (_Eband + 1e-9)
        _S2 = _B2 / (_Eband + 1e-9)
        _S0w_full = uniform_filter(_S0, size=int(cfg.texture_window),
                                   mode="nearest")
        _S1w_full = uniform_filter(_S1, size=int(cfg.texture_window),
                                   mode="nearest")
        _S2w_full = uniform_filter(_S2, size=int(cfg.texture_window),
                                   mode="nearest")
        _Ew_full = uniform_filter(_Eband,
                                  size=int(cfg.texture_window),
                                  mode="nearest")
    # Material-value field for the consistency test: local L* std in
    # a 5x5 window.  B.texture itself cannot serve (it is a two-sided
    # boundary-DIFFERENCE field: it ramps across a material step, so
    # a local test on it walks across; measured leak 0.99).  Local std
    # is ~constant within a material and steps at its edge.
    # [Build Z7f audit revision] EDGE-AWARE (bilateral) local std
    # for the fine scale: window weights fall off with Lab distance
    # to the centre pixel (sigma 20 -- plain-like within a material
    # and across same-material seams where dE <= ~20, excluding
    # other-material neighbours at dE >= ~40; a smaller sigma was
    # measured to let the window follow a creeping candidate's own
    # side and reopen the iso|stripe seam), so a window straddling a
    # material edge reads the CENTRE side's variance instead of a
    # straddle spike.  The plain windowed std spiked within 2 px
    # of every strong edge and vetoed own-side candidates there
    # (measured stall: 61% of the stalled frontier on a shaded-
    # brown scene failed dt3 at the disk arc; coverage capped
    # ~0.58-0.75 despite colour gates passing).  Creep protection
    # is preserved: a candidate across a seam gets its own side's
    # std (bilateral window follows the centre pixel), which still
    # mismatches the interior reference when the materials'
    # textures differ; same-colour texture seams keep weight ~1
    # (dE~0) and behave exactly as the plain window did.
    # [Build Z9.5 F9b] windowed luminance-step map for the shadow
    # lstd bypass (see _shadow_bypass in the growth loop).  The
    # +-4px opposite difference matches the lstd9 window radius:
    # approach candidates up to 4px before the step already carry
    # straddle-inflated readings (measured flat-scene stall at
    # x=43 with a +-2px witness, edge at 48).
    _Ls9 = gaussian_filter(lab_l, 1.0, mode="nearest")
    _Lp = np.pad(_Ls9, 4, mode="edge")
    _lstep2 = np.maximum(
        np.abs(_Lp[4:-4, 8:] - _Lp[4:-4, :-8]),
        np.abs(_Lp[8:, 4:-4] - _Lp[:-8, 4:-4]))
    lstd = _bilateral_lstd(lab_l, lab_a, lab_b)
    proto = np.array([np.median(lab_l[seed_mask]),
                      np.median(lab_a[seed_mask]),
                      np.median(lab_b[seed_mask])])
    d_glob = np.sqrt((lab_l - proto[0]) ** 2 + (lab_a - proto[1]) ** 2
                     + (lab_b - proto[2]) ** 2)
    global_ok = d_glob <= (2.0 * float(cfg.colour_gate))
    par_hard = (par >= float(cfg.parallax_hard)) if par is not None else None
    # [Build Z8b L4] shadow/shading witnesses (measure-first):
    # the unit chroma direction u=(a,b)/||(a,b)|| is stable under
    # multiplicative shading (synthetic linear-multiply cast shadow
    # |du|=0.008-0.018, smooth ramp |du|~0.018) while a/L*
    # normalised chromaticity is not (|du| 0.38-0.42 on the ramp);
    # a material change moves u by 0.205 and a neutral step has no
    # measurable direction at all.  Direction witnesses therefore
    # require chroma magnitude >= shade_dir_cmin on BOTH sides.
    _Cmag = np.hypot(lab_a, lab_b)
    _Ua = np.where(_Cmag > 1e-9, lab_a / np.maximum(_Cmag, 1e-9), 0.0)
    _Ub = np.where(_Cmag > 1e-9, lab_b / np.maximum(_Cmag, 1e-9), 0.0)
    _seed_dir = None
    _sd_ok = seed_mask & (_Cmag >= float(cfg.shade_dir_cmin))
    if _sd_ok.any():
        _seed_dir = np.array([np.median(_Ua[_sd_ok]),
                              np.median(_Ub[_sd_ok])])
    _shade_dir_ok = np.zeros(shape, bool)
    if _seed_dir is not None:
        _shade_dir_ok = (_Cmag >= float(cfg.shade_dir_cmin)) & (
            np.hypot(_Ua - _seed_dir[0], _Ub - _seed_dir[1])
            <= float(cfg.shade_dir_du_max))
    # [Build Z9.5 F9] the shadow likelihood is an EDGE property
    # ridge-assigned by consensus; on textured subjects it is
    # spotty exactly at the frontier pixel (measured row profile
    # 0.008/0.234 at the crossing columns vs 0.965 two px on).
    # Pool 5x5 so a candidate within 2px of shadow-consistent
    # edge pixels can use the witness (same 5x5 pooling consensus
    # applies to its own activity maps).
    if layers.shadow is None:
        _shadow_map = np.zeros(shape, float)
    else:
        from scipy.ndimage import maximum_filter as _mf5
        _shadow_map = _mf5(np.asarray(layers.shadow, float),
                           size=5, mode="nearest")
    # [Build Z8b Step 1 unwind] the dilated strong-edge abstention
    # bands (for the lstd pair and for the spectrum gate) were
    # rolled back: at material seams their footholds poisoned the
    # ridge-block resultant (measured stripe flood 0.96 on the
    # z7f/z7g seam scenes; band-off seals).  L4 keeps only the
    # shadow-step allowance + shading-drift widening.
    _dc_seed = np.hypot(lab_a - proto[1], lab_b - proto[2])
    _shade_l_wide = min(100.0, 2.0 * float(cfg.shade_l_gate))
    # Shading-walk widening on global_ok: hue-direction-matched,
    # chroma-seed-strict pixels may traverse L* up to the wide bound.
    # [Build Z9.5 F9] under a linear multiply, Lab chroma scales
    # ~s^(1/3) together with L*: an absolute |dc| bound rejects a
    # strong cast shadow on a chromatic material even when the hue
    # direction is perfectly preserved.  Accept the scale-aware
    # alternative (direction-stable + magnitude ratio in bounds);
    # the absolute bound stays for the non-directional path.
    _C_seed = float(np.hypot(proto[1], proto[2]))
    _Cr_seed = _Cmag / max(_C_seed, 1e-9)
    _dc_ok_seed = (_dc_seed <= float(cfg.colour_gate)) | (
        (_Cr_seed >= 0.2) & (_Cr_seed <= 5.0))
    global_ok = global_ok | (_shade_dir_ok
                             & _dc_ok_seed
                             & (np.abs(lab_l - proto[0]) <= _shade_l_wide))
    # [Build Z8b L2b] parallax arbitration maps: None eroded-mask
    # keeps the legacy unconditional par_hard behaviour.
    _par_eroded = None
    _par_corr = None
    if par_hard is not None and parallax_eroded_mask is not None:
        _par_eroded = np.asarray(parallax_eroded_mask, bool)
        if _par_eroded.shape != shape:
            raise ValueError(
                f"parallax_eroded_mask shape {_par_eroded.shape} != {shape}")
        _par_corr = (np.zeros(shape, bool)
                     if parallax_corroborated is None
                     else np.asarray(parallax_corroborated, bool))
        if _par_corr.shape != shape:
            raise ValueError(
                f"parallax_corroborated shape {_par_corr.shape} != {shape}")

    # [Build Z7f audit revision] shading gate: NO global luminance
    # down-weight anywhere.  Admission requires ALL of:
    #   (a) STRICT ADJACENT step [Build Z7g: vs the MEAN of admitted
    #       3x3 neighbours]: the mean admitted neighbour agrees
    #       with the candidate in BOTH L* (|dL*| <= step_l_gate, ~15)
    #       AND chroma (hypot(da*, db*) <= chroma_gate); a step edge can
    #       only be admitted one pixel past the line and then the
    #       next frontier row always has the far side as a neighbour,
    #       so a black-on-grey boundary seals at the first pixel --
    #       while a gradual shading ramp (adjacent steps ~2-3 L*,
    #       chroma ~0) walks freely;
    #   (b) BOUNDED CUMULATIVE drift from the SEED prototype
    #       |L* - L*_seed| <= shade_l_gate (~35, half the legacy
    #       global 2*colour_gate, never > 100) plus the unchanged
    #       global colour gate: a ramp can cross a wide shaded
    #       cosphere but cannot wander into a different material.
    # This is the audit's calibrated replacement for the v1 global
    # lum_weight (which loosened every L* step everywhere, including
    # at sharp object boundaries).
    _seed_proto = np.array([float(np.median(lab_l[seed_mask])),
                            float(np.median(lab_a[seed_mask])),
                            float(np.median(lab_b[seed_mask]))])
    _step_l = float(cfg.step_l_gate)
    _step_c = float(cfg.colour_gate)
    _shade_l = float(cfg.shade_l_gate)

    # [Build Z7f audit revision] texture consistency vs the eroded
    # interior (excluding the 2px frontier band):
    #   (a) multi-scale local std of L*: 3x3 (fine grain) AND 9x9
    #       (coarse grain) both compared to the interior reference
    #       at cfg.texture_gate -- two materials matched at one
    #       window size rarely match at both, and fine-scale-only
    #       tests creep across fur/blinds grain changes;
    #   (b) energy-gated high-coherence ridge block: a candidate
    #       whose ENTERED material is a strongly oriented
    #       (coh > texture_coh_hi) energetic ridge (trace above the
    #       interior noise floor) incoherent with the admitted
    #       interior neighbourhood is blocked -- a linear ridge
    #       (blinds slat, carpet stripe) cannot creep into
    #       isotropic fur, while a smooth shading ramp (high coh,
    #       ~zero energy) is never blocked.  Dominant-angle
    #       MATCHING (candidate angle vs seed angle) is deliberately
    #       absent: seed-side orientation is unstable on sub-pixel
    #       seeds and fur orientation varies within one subject
    #       (audit B.3).  Orientation ahead of the candidate is
    #       read by an outward probe (see the block below) because
    #       the candidate pixel's own tensor straddles the seam.
    # Structure tensor on CIE L*, no new feature bank.
    _gx = sobel(lab_l, axis=1, mode="nearest")
    _gy = sobel(lab_l, axis=0, mode="nearest")
    # 9x9 integration support: a 5x5 tensor is incoherent within
    # +-2 px of a material boundary (the frontier band itself), so
    # a ridge candidate there reads coh~0.5 and slips the block;
    # at 9x9 the stripe side reads coh=1.0 from its core to a few
    # px of its edge while isotropic fur stays ~0.29.
    _jxx = uniform_filter(_gx * _gx, size=9, mode="nearest")
    _jyy = uniform_filter(_gy * _gy, size=9, mode="nearest")
    _jxy = uniform_filter(_gx * _gy, size=9, mode="nearest")
    _ori_energy = _jxx + _jyy
    _den = _ori_energy + 1e-12
    _ori_ux = (_jxx - _jyy) / _den
    _ori_uy = (2.0 * _jxy) / _den
    _ori_coh = np.sqrt(_ori_ux ** 2 + _ori_uy ** 2)
    _lstd3 = lstd
    # [Build Z7g] coarse scale is BILATERAL too (9x9, sigma 20):
    # the plain window spiked within 4 px of every edge, and the
    # Z7f workaround -- abstaining on a 4-iteration dilated typed
    # -edge band -- disabled lstd9 on ~90-98% of cluttered frames
    # (white belly-shadow leak, cat1 paw->blanket creep).  The
    # bilateral window reads the centre pixel's own side at BOTH
    # scales, so lstd9 now stays active everywhere with no edge
    # holes; cross-material candidates still mismatch because
    # their own-side std is the new material's.
    lstd9 = _bilateral_lstd(lab_l, lab_a, lab_b, size=9, sigma=20.0)

    # Frontier growth with a running region prototype (median Lab +
    # median texture over the current region) for the legacy local
    # colour term, plus the audit's LOCAL ADJACENT terms above.  A
    # gradual shading drift is tracked by the updating prototype; an
    # abrupt step cannot be crossed because every frontier pixel at
    # the step is far from the current prototype AND fails the
    # adjacent-step test against its admitted neighbours.  Per-pixel
    # rejection does not stop growth around the pixel (the frontier
    # is a ring), so isolated interior outliers become fillable
    # holes, not walls.
    # [Build Z7g] the Z7f dilated typed-edge abstention band for
    # the 9x9 term is GONE (see lstd9 above): bilateral windows
    # need no hole, and the band had disabled the coarse texture
    # test on nearly whole cluttered frames.
    region = seed_mask.copy()
    # [Build Z8a.1 #5] par_hard reporting counters (read-only;
    # surfaced via seed_info for stats/x-ray provenance).
    _par_frontier_vetoes = 0
    # [Build Z9.5 F17] 4-connected (cross) morphology for the
    # growth frontier + closing: the old 3x3 ones kernel let the
    # frontier leak diagonally through corner-touching 1px
    # barriers (diagonal seam pixels touch only at corners; an
    # 8-connected dilation steps across the corner onto
    # same-material pixels beyond, and square closing bridges
    # the same gap at mask stage).  The interior-reference
    # erosion keeps the legacy 3x3 square: applying the cross
    # there was measured to break the ridge-block seal on
    # iso->stripes scenes (seal 0.00 -> creep 0.98) -- the
    # diamond erosion admits seam-straddling rind pixels into
    # ref_src, poisoning the orientation resultant.
    kernel = np.ones((3, 3), bool)
    _kernel_x = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    win = int(cfg.texture_window)
    # [Build Z7g perf] coordinate grids hoisted out of the ring
    # loop (Z7f rebuilt two full-frame mgrid arrays per ring).
    _yy_g, _xx_g = np.mgrid[0:shape[0], 0:shape[1]]
    # Scale-normalized outward probe distances [Build Z7g]: the
    # Z7f literals (6 / 16 px) were tuned at one resolution.
    # The fractions scale the probes with frame size; the floors
    # are the calibrated literals themselves -- measured on the
    # Z7f synthetics, a near probe below 6 px lands inside the
    # 9x9 tensor straddle band (coh 0.5-0.7 vs 1.0 at +6 px) and
    # a far probe below 16 px stays on a shading slope (blocking
    # legitimate ramps), so at/below the reference scale the
    # probes are exactly the Z7f distances and grow only on
    # larger frames.
    _p_near = max(6.0, 0.04 * float(min(shape)))
    _p_far = max(16.0, 0.08 * float(min(shape)))
    # [Build Z7g] iteration cap H*W (a frontier ring can need at
    # most one step per mask pixel -- e.g. a long thin winding
    # limb); the loop still breaks the moment the frontier is
    # empty or admits nothing.
    for _ in range(shape[0] * shape[1]):
        frontier = binary_dilation(region, structure=_kernel_x) & ~region
        if not frontier.any():
            break
        ys, xs = np.nonzero(frontier)
        pl = float(np.median(lab_l[region]))
        pa = float(np.median(lab_a[region]))
        pb = float(np.median(lab_b[region]))
        dloc = np.sqrt((lab_l[ys, xs] - pl) ** 2
                       + (lab_a[ys, xs] - pa) ** 2
                       + (lab_b[ys, xs] - pb) ** 2)
        # (a) adjacent-step test vs the MEAN of admitted 3x3
        # neighbours [Build Z7g]: the Z7f &= over every neighbour
        # let a single admitted speckle fur pixel (one outlier
        # inside `region`) veto all valid neighbours of a frontier
        # pixel.  The mean keeps the sharp-step seal (a candidate
        # just past a material step differs from its admitted
        # neighbours' mean by the step) while one outlier among
        # several admitted neighbours dilutes instead of vetoing.
        _ys0 = np.clip(ys, 0, shape[0] - 1)
        _xs0 = np.clip(xs, 0, shape[1] - 1)
        _n_cnt = np.zeros(len(ys), np.float64)
        _sum_l = np.zeros(len(ys), np.float64)
        _sum_a = np.zeros(len(ys), np.float64)
        _sum_b = np.zeros(len(ys), np.float64)
        for _dy in (-1, 0, 1):
            for _dx in (-1, 0, 1):
                if _dy == 0 and _dx == 0:
                    continue
                _qy = np.clip(ys + _dy, 0, shape[0] - 1)
                _qx = np.clip(xs + _dx, 0, shape[1] - 1)
                _in = region[_qy, _qx]
                _n_cnt += _in
                _sum_l += np.where(_in, lab_l[_qy, _qx], 0.0)
                _sum_a += np.where(_in, lab_a[_qy, _qx], 0.0)
                _sum_b += np.where(_in, lab_b[_qy, _qx], 0.0)
        _den_nn = np.maximum(_n_cnt, 1e-9)
        _near_ok = (_n_cnt > 0) \
            & (np.abs(lab_l[_ys0, _xs0] - _sum_l / _den_nn) <= _step_l) \
            & (np.hypot(lab_a[_ys0, _xs0] - _sum_a / _den_nn,
                        lab_b[_ys0, _xs0] - _sum_b / _den_nn) <= _step_c)
        # [Build Z8b L4] cast-shadow step allowance: a SHARP luminance
        # step may be crossed only when the shadow specialist flags
        # the candidate (shadow >= 0.8; synthetic linear-multiply
        # shadow reads 0.985-0.990 at the edge, real strong steps
        # read ~0), the unit chroma direction is stable vs the
        # admitted-neighbour mean (|du| <= 0.12; cast shadow
        # 0.008-0.018 vs material change 0.205), BOTH chromas are
        # measurable (>= 5), and the adjacent chroma step stays
        # within colour_gate.  Neutral steps never qualify
        # (C < 5 and shadow == 0); cat1 fur->blanket stays sealed
        # (blanket chroma ~1.8, shadow ~0 at the seam).
        _mCa = _sum_a / _den_nn
        _mCb = _sum_b / _den_nn
        _mC = np.hypot(_mCa, _mCb)
        _mUa = np.where(_mC > 1e-9, _mCa / np.maximum(_mC, 1e-9), 0.0)
        _mUb = np.where(_mC > 1e-9, _mCb / np.maximum(_mC, 1e-9), 0.0)
        # [Build Z9.5 F9] scale-aware chroma: Lab chroma scales
        # with the shadow multiply, so the old absolute step bound
        # rejected strong shadows on chromatic materials.  Ratio
        # bound + |du| + consensus shadow>=0.8 (which itself
        # verifies chromaticity preservation) layer instead.
        _shadow_step = (_n_cnt > 0) \
            & (_shadow_map[_ys0, _xs0]
               >= float(cfg.shadow_step_shadow_min)) \
            & (_Cmag[_ys0, _xs0] >= float(cfg.shade_dir_cmin)) \
            & (_mC >= float(cfg.shade_dir_cmin)) \
            & (_Cmag[_ys0, _xs0] / np.maximum(_mC, 1e-9) >= 0.2) \
            & (_Cmag[_ys0, _xs0] / np.maximum(_mC, 1e-9) <= 5.0) \
            & (np.hypot(_Ua[_ys0, _xs0] - _mUa,
                        _Ub[_ys0, _xs0] - _mUb)
               <= float(cfg.shadow_step_du_max))
        # (b) bounded cumulative drift from the seed prototype:
        # |L* - L*_seed| <= shade_l_gate AND cumulative chroma
        # hypot(a*-a*_seed, b*-b*_seed) <= colour_gate [Build Z7g].
        # A shading walk may traverse L* (<=35) but never drifts
        # hue onto another material (the cat1 blanket walk and
        # cat5 horn leak walked chroma step-by-step under Z7f).
        _drift_l_bound = np.where(_shade_dir_ok[ys, xs],
                                  _shade_l_wide, _shade_l)
        _drift_ok = (np.abs(lab_l[ys, xs] - _seed_proto[0])
                     <= _drift_l_bound) \
            & ((np.hypot(lab_a[ys, xs] - _seed_proto[1],
                         lab_b[ys, xs] - _seed_proto[2]) <= _step_c)
               # [Build Z9.5 F9] hue-stable scaled chroma (shadow
               # multiply) is not cumulative hue drift.
               | (_shade_dir_ok[ys, xs]
                  & (_Cr_seed[ys, xs] >= 0.2) & (_Cr_seed[ys, xs] <= 5.0)))
        # Local surface reference: mean of the local-std fields over
        # the ERODED region (interior, excluding the 2px frontier
        # band) part of a small window around each frontier pixel.
        # Erosion is essential (see git history): referencing the
        # full region lets admitted ramp pixels drag the reference
        # across a material step.
        interior = binary_erosion(region, structure=kernel, iterations=2)
        # [Build Z7f audit hygiene] the seed core belongs to the
        # reference from iteration 0.  Before the grown region is
        # large enough to have a two-pixel erosion, falling back to
        # the whole frontier lets the first admitted rind define
        # the texture/orientation references; the seed is the only
        # evidence known to be interior at that point.
        ref_src = interior | seed_mask
        # [Build Z7g perf] per-ring uniform_filters run on the
        # active crop (region+frontier bbox padded by win+4)
        # instead of the whole frame.  The pad exceeds every
        # window radius used here (win and 3), so values sampled
        # at frontier pixels are IDENTICAL to the full-frame
        # computation (mode="nearest" edge replication cannot
        # reach win+4 px inward).
        _pad = int(win) + 4
        _rys2, _rxs2 = np.nonzero(region)
        _cy0 = max(0, int(_rys2.min()) - _pad)
        _cy1 = min(shape[0], int(_rys2.max()) + _pad + 1)
        _cx0 = max(0, int(_rxs2.min()) - _pad)
        _cx1 = min(shape[1], int(_rxs2.max()) + _pad + 1)
        _sl = (slice(_cy0, _cy1), slice(_cx0, _cx1))
        _win_n = float(win * win)

        def _uf(field, size):
            return uniform_filter(field[_sl], size=size,
                                  mode="nearest")
        # [Build Z9.5 F9] reference samples shadow-excluded: ref
        # pixels within the (pooled) shadow edge band carry
        # bilateral-lstd readings inflated by the window
        # straddling the multiply step (measured 13.7 vs clean
        # medians 5.6 lit / 2.9 shadow), biasing tref so neither
        # side's candidates match.  Clean-sided refs only; fall
        # back to all refs if exclusion would empty the pool.
        _ref_clean = ref_src & (_shadow_map
                                < float(cfg.shadow_step_shadow_min))
        _ref_use = _ref_clean if int(_ref_clean.sum()) >= 3 else ref_src
        cnt_c = _uf(_ref_use.astype(np.float64), size=win) * _win_n
        tsum3_c = _uf(np.where(_ref_use, _lstd3, 0.0), size=win) * _win_n
        tsum9_c = _uf(np.where(_ref_use, lstd9, 0.0), size=win) * _win_n
        _oys = ys - _cy0
        _oxs = xs - _cx0
        cnt = cnt_c[_oys, _oxs]
        tref3 = np.where(cnt >= 3.0,
                         tsum3_c[_oys, _oxs] / np.maximum(cnt, 1e-9),
                         float(np.median(_lstd3[_ref_use])))
        tref9 = np.where(cnt >= 3.0,
                         tsum9_c[_oys, _oxs] / np.maximum(cnt, 1e-9),
                         float(np.median(lstd9[_ref_use])))
        # [Build Z8b L5a PARKED] simple spectral-signature gate:
        # candidate windowed signature vs the eroded-interior
        # median signature; flat-flat pairs abstain (a normalised
        # direction on ~zero energy is meaningless).  Parked
        # (all-pass) unless cfg.spectrum_gate is set.
        if _spec_on:
            _sref_g = np.array([np.median(_S0w_full[ref_src]),
                                np.median(_S1w_full[ref_src]),
                                np.median(_S2w_full[ref_src])])
            _refE = float(np.median(_Ew_full[ref_src]))
            _spec_dist = (np.abs(_S0w_full[ys, xs] - _sref_g[0])
                          + np.abs(_S1w_full[ys, xs] - _sref_g[1])
                          + np.abs(_S2w_full[ys, xs] - _sref_g[2]))
            _spec_ok = (_spec_dist <= float(cfg.spectrum_gate)) | (
                (_refE < float(cfg.spectrum_energy_min))
                & (_Ew_full[ys, xs]
                   < float(cfg.spectrum_energy_min)))
        else:
            _spec_ok = np.ones(len(ys), bool)
        # [Build Z7f audit revision] the adjacent-step test stands
        # ALONGSIDE the legacy local term as an alternative path:
        # admission needs the legacy gate against the running
        # median OR (adjacent steps all within gate AND bounded
        # seed drift).  The OR is essential -- the running median
        # is dominated by the majority-bright side of a shaded
        # cosphere, so the legacy term alone stalls shading at the
        # median while the adjacent test walks it (measured: legacy
        # replica stalls at x~72 on the sigma=2 ramp scene;
        # adjacent-only crosses, cv2 Lab round-trip quantisation
        # notwithstanding).  The global seed-prototype gate bounds
        # total departure on both paths.
        # [Build Z9.5 F9] a shadow-crossing candidate's bilateral
        # lstd pair is not comparable to the lit-side reference
        # (the window straddles the multiply step; measured stall
        # at the default gate on textured shadow scenes).  The
        # _shadow_step witness (consensus shadow + |du| + ratio)
        # already vetted this pixel; neutralise the lstd pair
        # for it.  Interior growth past the edge re-references
        # against the windowed eroded interior as usual.
        # [Build Z9.5 F9b] the neutralisation additionally requires
        # an actual LUMINANCE STEP vs the admitted neighbours: a
        # same-colour texture seam fires the shadow witness
        # (chromaticity preserved, seam shadow likelihood measured
        # 0.84) yet has no multiply step -- there the lstd pair is
        # exactly the gate that must seal (measured leak 5.3 cols
        # without this condition on the z7b texture scene).
        _lstd_ok = (np.abs(_lstd3[ys, xs] - tref3)
                    <= float(cfg.texture_gate)) \
            & (np.abs(lstd9[ys, xs] - tref9)
               <= float(cfg.texture_gate))
        # [Build Z9.5 F9b] approach-side candidates (2px before
        # the step) also straddle: their own dL* vs admitted
        # neighbours is ~0 but the step sits inside their lstd
        # window -- witness it with the precomputed windowed
        # step map (smoothed L*, +-2px opposite difference).
        _shadow_bypass = _shadow_step & (
            (np.abs(lab_l[_ys0, _xs0] - _sum_l / _den_nn)
             > 0.35 * _step_l)
            | (_lstep2[_ys0, _xs0] > _step_l))
        ok = global_ok[ys, xs] \
            & (_lstd_ok | _shadow_bypass) \
            & ((dloc <= float(cfg.colour_gate))
               | ((_near_ok | _shadow_step) & _drift_ok)) \
            & _spec_ok
        # energy-gated high-coherence ridge block [audit B.3]:
        # a candidate is blocked when the material it is ENTERING
        # is a high-coherence energetic ridge AND the admitted
        # interior is orientation-INCOHERENT (double-angle
        # resultant of the eroded interior neighbourhood below
        # texture_coh_min).  No dominant-angle matching anywhere:
        # a coherently-oriented admitted interior (striped fur,
        # a shading ramp) is never blocked by this term, so
        # subject-internal orientation variation (rotating tabby
        # bands) still unites; an isotropic interior (plain fur)
        # cannot creep into a linear ridge (blinds slat, carpet
        # stripe).  Two measured refinements over the naive
        # reading:
        #   * the resultant is taken over the ERODED interior
        #     (ref_src), not the frontier band -- a frontier-band
        #     mean is poisoned within a few iterations by the
        #     first creeping ridge pixels (resultant 0.14 -> 0.98
        #     measured), which then "agree" with the probe and
        #     open the floodgate; the eroded interior stays pure;
        #   * the candidate's own coherence is contaminated at a
        #     material seam (the 9x9 tensor straddles both sides;
        #     boundary candidates read coh<0.75 for ~4 px past the
        #     seam), so coherence/energy are probed a
        #     frame-scaled near distance (_p_near) OUTWARD
        #     (away from the admitted-neighbour centroid) into
        #     candidate-side material.  Isotropic fur ahead reads
        #     coh~0.25 (never strong); a smooth shading ramp reads
        #     high coh at ~zero trace (below the noise floor --
        #     never strong); a linear ridge ahead reads coh=1.0
        #     at full trace.
        # noise floor = 10% of the interior median trace (the
        # audit's trace>noise_floor): a median floor would never
        # fire -- matched-std stripes carry ~the same trace as fur
        # (measured 2150 vs 2400) -- while a smooth ramp's trace
        # (~8) sits two orders below the floor.
        _e_ref = 0.1 * float(np.median(_ori_energy[ref_src]))
        # NOTE: the candidate pixel's OWN coherence is deliberately
        # not a term: within +-4 px of ANY strong edge (including
        # the object's own boundary) the 9x9 tensor straddles the
        # edge and reads coh~1, so an own-pixel test carves a dead
        # band inside every boundary (measured: own-term walls at
        # 4 px inside a greyscale step; small-object capture
        # 0.35).  The outward sustained probe reads candidate-side
        # material clear of the seam instead.
        # [Build Z7g perf] _yy_g/_xx_g hoisted before the loop;
        # the 3x3 centroid sums run on the same active crop.
        _cnt3_c = _uf(region.astype(np.float64), size=3) * 9.0
        _mx3_c = _uf(_xx_g * region, size=3) * 9.0
        _my3_c = _uf(_yy_g * region, size=3) * 9.0
        _dc = np.maximum(_cnt3_c[_oys, _oxs], 1e-9)
        _odx = xs - _mx3_c[_oys, _oxs] / _dc
        _ody = ys - _my3_c[_oys, _oxs] / _dc
        _olen = np.hypot(_odx, _ody)
        _has_dir = _olen > 1e-6
        _pxs = np.clip(np.round(xs + np.where(_has_dir,
                        _p_near * _odx / np.maximum(_olen, 1e-9), 0.0))
                       .astype(int), 0, shape[1] - 1)
        _pys = np.clip(np.round(ys + np.where(_has_dir,
                        _p_near * _ody / np.maximum(_olen, 1e-9), 0.0))
                       .astype(int), 0, shape[0] - 1)
        # sustained-coherence requirement: a single step EDGE also
        # reads coh~1 in the tensor band +-4 px around it, and a
        # probe landing on the object's OWN boundary would block
        # growth ~6 px early (measured: greyscale step coverage
        # stalls at a vertical wall 8 px before the step).  A
        # stripe FIELD stays coherent _p_far-p_near further along the same
        # outward ray; a step does not.  Require both probes.
        _pxs2 = np.clip(np.round(xs + np.where(_has_dir,
                        _p_far * _odx / np.maximum(_olen, 1e-9), 0.0))
                        .astype(int), 0, shape[1] - 1)
        _pys2 = np.clip(np.round(ys + np.where(_has_dir,
                        _p_far * _ody / np.maximum(_olen, 1e-9), 0.0))
                        .astype(int), 0, shape[0] - 1)
        _probe_strong = _has_dir \
            & (_ori_coh[_pys, _pxs] > float(cfg.texture_coh_hi)) \
            & (_ori_energy[_pys, _pxs] > _e_ref) \
            & (_ori_coh[_pys2, _pxs2] > float(cfg.texture_coh_hi)) \
            & (_ori_energy[_pys2, _pxs2] > _e_ref)
        _cand = _probe_strong
        if _cand.any():
            # [Build Z7g perf] cropped filter + offset sampling
            # (identical values at frontier pixels, see above).
            _nb_c = _uf(ref_src.astype(np.float64), size=win)
            _mx_c = _uf(_ori_ux * ref_src, size=win)
            _my_c = _uf(_ori_uy * ref_src, size=win)
            _cys = ys[_cand]
            _cxs = xs[_cand]
            _den_n = np.maximum(_nb_c[_cys - _cy0, _cxs - _cx0], 1e-9)
            _res = np.hypot(_mx_c[_cys - _cy0, _cxs - _cx0] / _den_n,
                            _my_c[_cys - _cy0, _cxs - _cx0] / _den_n)
            _block = _res < float(cfg.texture_coh_min)
            _idx = np.nonzero(_cand)[0]
            ok[_idx[_block]] = False

        if par_hard is not None:
            # [Build Z8b L2b] strong motion-residual ridges block
            # growth OUTSIDE the eroded warped belief mask directly;
            # INSIDE it they block only when corroborated -- the
            # runner's pre-loop cause/T-junction map, or here in-loop
            # when the colour step itself rejects the candidate
            # (~(_near_ok | _shadow_step)).  _near_ok is referenced
            # only inside this loop, by construction.
            if _par_eroded is not None:
                _par_block = par_hard[ys, xs] & (
                    ~_par_eroded[ys, xs] | _par_corr[ys, xs]
                    | (~(_near_ok | _shadow_step)))
                _par_frontier_vetoes += int((_par_block & ok).sum())
                ok = ok & (~_par_block)
            else:
                _par_frontier_vetoes += int(
                    (par_hard[ys, xs] & ok).sum())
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
    #
    # [Build Z7f audit hygiene] three caps keep that completion
    # from becoming an uncontrolled leak path:
    #   * run the morphology only in the grown region's bounding
    #     box expanded by the closing radius (the active bbox);
    #     pixels outside it cannot be created by completion;
    #   * strong, un-shadowed MULTI/COLOUR_ONLY typed walls are
    #     masked out of the final completion additions.  The mask
    #     is applied geometrically after hole-fill: a wall pixel
    #     added by closing/fill is removed when it lies within
    #     ``close_radius`` of background that is exterior-connected
    #     in the closed set.  Enclosed interior stripes are
    #     retained (their wall pixels are separated from exterior
    #     background by the grown figure), while an exterior
    #     material rind is not painted over merely because closing
    #     bridged a narrow channel.  Shadow-consistent luminance
    #     edges stay fillable, as before;
    #   * already-grown pixels are never removed by this cap: the
    #     wall mask is intersected with ``~region`` and the grown
    #     region is unioned back below.
    _close_r = int(cfg.close_radius)
    _cause = np.asarray(layers.cause)
    _shadow = (np.zeros(shape, float) if layers.shadow is None
               else np.asarray(layers.shadow, float))
    _wall = ((np.isin(_cause, (CAUSE_MULTI, CAUSE_COLOUR_ONLY)))
             & (np.asarray(layers.strength, float)
                >= float(cfg.strength_norm))
             & (_shadow < 0.5)
             & (~region))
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
            filled = filled & (~(par_hard
                                 & (~_par_eroded | _par_corr)))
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
    _si["par_stripped_px"] = int(_par_stripped_px)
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
