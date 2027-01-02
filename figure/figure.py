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

import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation,
                           binary_erosion, binary_fill_holes,
                           distance_transform_edt, gaussian_filter, label,
                           sobel, uniform_filter)

from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from consensus.consensus import CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY, CAUSE_MOTION_ONLY, CAUSE_MULTI, CAUSE_TEXTURE_ONLY, BoundaryLayers
from enclosure.enclosure import _enclosure_map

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
    # [Phase B/Addendum-4] disputed-admission third witness: when
    # the colour claim passes but the texture claim fails on a
    # frontier pixel [G1/CF-1: texture-only disagreement no longer
    # reaches the witness], the pixel is admitted only if
    # the enclosure wall measurement at the pixel says it sits on
    # the same side as the agreed core (enclosure >= this gate).
    # Both-pass admits as before; both-fail rejects.  texture_gate
    # itself is NOT loosened (measured cat3 floor flood at wider
    # gates).
    dispute_enc_min: float = 0.65
    # [Phase B/Addendum-4 fix] disputed chains are depth-capped:
    # a disputed pixel's chain depth (disputed-only rings from the
    # nearest both-claims-pass pixel) must stay <= this many px.
    # Measured necessities on cat1: the enclosure field saturates
    # (frac>=0.5 almost everywhere) and typed walls also line the
    # object's own outline, so neither alone arbitrates -- but
    # paw/head recoveries sit within a few px of the agreed core
    # while the t40 sofa flood chained tens of px of disputed-only
    # admissions.  Depth bounds the chain; hole-fill still closes
    # interiors beyond the admitted rim.  Calibrated on traces:
    # offline sweep favoured depth5+enc0.8 but that starved the
    # persist chain at t51; shipped depth7 + enc>=0.65 (cat1 mean
    # IoU 0.474->0.541, t40 FN 2715->1021; cat3 t50 IoU 0.233->0.448
    # with FP DOWN 8119->6082, hind leg recovered).
    dispute_max_depth: float = 7.0
    # [F3] growth-loop upgrades (each toggle off restores its
    # legacy behaviour exactly; see tests/test_f3_growth.py):
    # proto_eroded: running colour prototype from the eroded
    # interior reference (excl. disputed + shadow band) once the
    # interior exists, not the full admitted region incl. rind.
    proto_eroded: bool = True
    # depth_nb_4conn: disputed chain depth propagates over
    # 4-connected adjacency (the frontier kernel), not 8-connected.
    depth_nb_4conn: bool = True
    # depth_reset_grounded: both-claims-pass depth reset to 0 only
    # when 4-adjacent to the grounded (depth-0) core.
    depth_reset_grounded: bool = True
    # dispute_border_cap: the enc==0.5 border-abstain witness is
    # depth-capped (px from the both-pass core); enc>=0.65 keeps
    # dispute_max_depth.  Legacy == dispute_max_depth.
    dispute_border_cap: float = 2.0
    # dispute_wall_gate: disputed-only admissions blocked on
    # strong un-shadowed (MULTI|TEXTURE_ONLY) walls in the
    # contested enclosure band (enc<0.85; deep-interior px are
    # exempt -- see the F3.4 refinement note in the growth loop);
    # both-pass admissions are never gated.
    dispute_wall_gate: bool = True
    # hue_wall_override: [Stage D2, opt-in] disputed pixels with
    # strong hue disagreement (consensus hue_disagree >
    # shade_dir_du_max=0.25 with chroma_pair_strength >=
    # shade_dir_cmin=5.0, reusing the shade-direction witnesses)
    # are vetoed even at enc>=0.85 / inside _enc_deep_conn.  Both-
    # pass admissions unaffected; shadow pixels exempt.  [Stage
    # D3] the same veto joins the completion wall cap.
    # Default False (bit-identical legacy).
    hue_wall_override: bool = False
    # [F4/S7] the enc>=0.85 parallax waiver fires only inside
    # enclosure pockets seed-connected to the verified seeds
    # (legacy False: any enc>=0.85 frontier px waives).
    # [Stage B/M5] deep-interior threshold is >= 0.85 everywhere.
    par_waive_connected: bool = True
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
    # [Part 4] L5a DELETED: the 3-band DoG spectrum gate (parked
    # since the Step-1 unwind, then verified negative -- step bleed
    # collapsed cat3 recall to 0.000) plus its stacked abstention
    # heuristics are gone, not parked.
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
    # [Part 4] enc_texture_ridge removed: texture-ridge augmentation
    # is the sole enclosure path (was runner opt-in True).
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


def clip_seed_stamp(seeds_mask: np.ndarray, kept_points,
                    wall_mask: Optional[np.ndarray]) -> np.ndarray:
    """[F4/S6] boundary-aware radius-2 seed stamp: stamp pixels
    lying on a hard wall (par_hard / strong typed wall, caller
    composed) are clipped so iteration-0 growth cannot start
    across the wall; the centre pixel of every kept point is
    always preserved (kept points are filter-verified evidence,
    e.g. H3b interior seeds on par_hard inside enclosure).
    ``wall_mask=None`` is the identity (legacy stamp)."""
    seeds = np.asarray(seeds_mask, bool)
    if wall_mask is None:
        return seeds.copy()
    wall = np.asarray(wall_mask, bool)
    if wall.shape != seeds.shape or not wall.any():
        return seeds.copy()
    out = seeds & ~wall
    h, w = seeds.shape
    for (x, y) in (kept_points if kept_points is not None else []):
        xi, yi = int(round(float(x))), int(round(float(y)))
        if 0 <= xi < w and 0 <= yi < h:
            out[yi, xi] = True
    return out


def strong_typed_wall(layers, strength_norm: float = 2.0) -> np.ndarray:
    """Strong typed-wall mask (MULTI | TEXTURE_ONLY at strength >=
    ``strength_norm``) reading the UNSUPPRESSED typing
    (``cause_raw`` / ``strength_raw``) when consensus exported it,
    falling back to ``cause`` / ``strength``.  [Stage1/N2]
    Stamp-clip callers must use this: the ridge-assigned typing
    can demote/suppress walls the raw typing carries.

    [Bisect revert of Stage A/M2] The shadow<0.5 term added in
    Stage A is REMOVED.  Stamp clipping and the in-loop growth
    gate are different contracts: a cast-shadow edge is shading
    for GROWTH (the in-loop gate keeps its own ``_shadow < 0.5``
    term, untouched), but for a seed STAMP it is still a
    surface-region boundary (Lab differs across it), and
    unclipped stamps crossing it contaminated banked
    prototypes.  Bisect proof (docs/verification/
    stage1_bisect.md): removing the term at 8c52534 restores
    cat5 t236/t239 to 0.5981/0.5633 (exact borderOFF values);
    with the term they collapse to 0.4330/0.4138.  On the F9
    synthetic the term changed the wall by only 5px -- the
    harm was cumulative through banking on real frames."""
    _cause = np.asarray(layers.cause_raw
                        if getattr(layers, 'cause_raw', None) is not None
                        else layers.cause)
    _strength = np.asarray(
        layers.strength_raw
        if getattr(layers, 'strength_raw', None) is not None
        else layers.strength, float)
    return ((_cause == CAUSE_MULTI)
            | (_cause == CAUSE_TEXTURE_ONLY)) \
        & (_strength >= float(strength_norm))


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


def belief_present(persist_active: bool, warped: Optional[np.ndarray]) -> bool:
    """[F4/S3] a warped belief gates the seed filter only when
    persistence is active AND the warped mask is non-empty; an
    empty warp is belief-ABSENT (coldstart flood gate applies),
    never a gating belief."""
    return bool(persist_active and warped is not None
                and bool(np.asarray(warped).any()))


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
    # [F4] candidates with point_enc >= border_enc_exempt are
    # exempt from the border-appearance rejection (enclosure-deep
    # torso points must not be vetoed when the subject touches
    # the frame border; >= 2.0 disables the exemption = legacy).
    border_enc_exempt: float = 0.65
    # [Stage B/M7] opt-in connected exemption: additionally
    # require the candidate's enc>=border_enc_exempt component to
    # reach a deep core (enc>=0.85) -- pass point_enc_conn from
    # connected_interior_points.  Isolated moderately-enclosed
    # clutter (no interior core) then no longer exempts.  Default
    # False = legacy raw-threshold exemption, bit-identical.
    border_enc_connected: bool = False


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


def connected_interior_points(enc_map, pts, exempt_thr: float = 0.65,
                              deep_thr: float = 0.85) -> np.ndarray:
    """[Stage B/M7] per-point connected-interior evidence: the
    point's enc>=``exempt_thr`` component intersects an
    enc>=``deep_thr`` core.  Torso points inside a sealed subject
    reach the deep core; isolated clutter pockets (floor,
    furniture enclosures at enc~0.65-0.8 with no interior core)
    do not.  Pre-growth/seed-stage analogue of _enc_deep_conn:
    there are no verified seeds yet at filter time, so deep cores
    themselves anchor connectivity.  Returns bool (N,) aligned
    with ``pts`` (all-False on any degenerate input)."""
    arr = np.asarray(pts, float)
    out = np.zeros((len(arr),), bool)
    if enc_map is None or not len(arr):
        return out
    enc = np.asarray(enc_map, float)
    band = enc >= float(exempt_thr)
    if not band.any() or not (enc >= float(deep_thr)).any():
        return out
    _cc, _nc = label(band)
    _core = np.unique(_cc[enc >= float(deep_thr)])
    _core = _core[_core > 0]
    if not _core.size:
        return out
    _conn = np.isin(_cc, _core)
    h, w = enc.shape
    _xs = np.clip(np.round(arr[:, 0]).astype(int), 0, w - 1)
    _ys = np.clip(np.round(arr[:, 1]).astype(int), 0, h - 1)
    return _conn[_ys, _xs]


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


def build_figure(image, layers: BoundaryLayers, seeds,
                 parallax: Optional[np.ndarray] = None,
                 depth_order: Optional[np.ndarray] = None, *,
                 cfg: Optional[FigureConfig] = None,
                 seed_source: str = "cold_anchors",
                 seed_info: Optional[Dict[str, object]] = None,
                 enclosure: Optional[np.ndarray] = None,
                 parallax_eroded_mask: Optional[np.ndarray] = None,
                 parallax_corroborated: Optional[np.ndarray] = None,
                 debug_out: Optional[Dict[str, object]] = None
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
    ``debug_out``: [F1] optional diagnostics sink - when a dict is
    passed it is populated (post-growth) with read-only attribution
    counters and field copies for telemetry probes.  Purely
    additive: behaviour with/without the hook is identical.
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
            texture_ridge=True)  # [Part 4] sole path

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
    _dc_seed = np.hypot(lab_a - proto[1], lab_b - proto[2])
    #: [G2/CF-4] was min(100, 2.0*shade_l_gate) = DeltaL*<=70: combined
    #: with the chroma-ratio widening below that let a same-hue
    #: near-black/near-white pixel traverse as "shading".  1.5x
    #: (DeltaL*<=52.5) still covers a linear-multiply shadow
    #: (s=0.2: DeltaL* ~17-31 across the L* range).
    _shade_l_wide = min(100.0, 1.5 * float(cfg.shade_l_gate))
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
    #: [G2/CF-4] chroma-ratio widening bounds, was [0.2, 5.0]: under a
    #: linear shadow multiply s, Lab chroma scales ~s^(1/3), so real
    #: shading (s in [0.15, 1.8]) lands in ratio [0.53, 1.22]; the old
    #: bounds admitted same-hue materials at up to 5x the seed chroma.
    #: [0.35, 2.5] keeps ~2x margin over the physical range.  Applied
    #: at all three ratio sites (seed widening, drift alternative,
    #: shadow-step local ratio).
    _CR_LO, _CR_HI = 0.35, 2.5
    _dc_ok_seed = (_dc_seed <= float(cfg.colour_gate)) | (
        (_Cr_seed >= _CR_LO) & (_Cr_seed <= _CR_HI))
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
    # [F4/S7] seed-connected deep-enclosure mask for the waiver:
    # only pockets connected (through enc>=0.85 [Stage B/M5: the
    # deep threshold is >= 0.85 at every consumer -- contested
    # band is enc<0.85, deep is its complement]) to the verified
    # seeds count as inside; an unconnected enclosed pocket must
    # not waive the parallax veto at its frontier.
    # [Stage4 deep-exemption] computed whenever the connected
    # waiver is configured (no longer requires a parallax-eroded
    # mask): the disputed wall gate's deep-interior exemption
    # reads the same seed-connected definition, so an unconnected
    # enclosed pocket cannot exempt wall crossings into it even
    # on parallax-absent frames.  Consumers gate on their own
    # preconditions (waiver/strip still require _par_eroded).
    # [Stage B/M4] connectivity is anchored on the KEPT-POINT
    # CENTRES (seed_info["seed_points"], stamp-clipping always
    # preserves centres) unioned with the seed mask, instead of
    # the clipped seed_mask alone: a wall-clipped stamp could
    # sever the only stamp pixels inside a genuinely connected
    # deep pocket.  Design decision (pre-growth vs dynamic):
    # connectivity stays PRE-GROWTH, anchored on verified seed
    # evidence only.  A dynamic version (extending the connected
    # set as growth admits pixels) would let the frontier
    # self-certify: each admission extends the "inside" that
    # exempts the next crossing.  The cost -- pockets reachable
    # only through the growth path itself never become exempt --
    # is the conservative direction, kept deliberately.
    _enc_deep_conn = None
    if bool(getattr(cfg, 'par_waive_connected', False)) \
            and enclosure is not None:
        _deep = np.asarray(enclosure, float) >= 0.85
        if _deep.any() and seed_mask.any():
            _anchor = seed_mask
            _spts = (seed_info or {}).get("seed_points") \
                if isinstance(seed_info, dict) else None
            if _spts:
                try:
                    # [Stage2/M4 fix] 1-px CENTRES only (clamped
                    # round).  The previous radius=2 discs
                    # re-added UNCLIPPED stamp pixels around each
                    # kept point, bridging hard walls that
                    # clip_seed_stamp had just severed -- a centre
                    # 1-2px outside a deep pocket anchored the
                    # whole pocket.  Centres are the verified
                    # evidence; stamp extent is seed_mask's job.
                    _cmask = np.zeros(shape, bool)
                    for _x, _y in _spts:
                        _xi = min(shape[1] - 1,
                                  max(0, int(round(float(_x)))))
                        _yi = min(shape[0] - 1,
                                  max(0, int(round(float(_y)))))
                        _cmask[_yi, _xi] = True
                    _anchor = seed_mask | _cmask
                except Exception:
                    _anchor = seed_mask
            _cc_d, _nc_d = label(_deep)
            _keep_d = np.unique(_cc_d[_anchor])
            _keep_d = _keep_d[_keep_d > 0]
            _enc_deep_conn = np.isin(_cc_d, _keep_d) if _keep_d.size \
                else np.zeros(shape, bool)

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
    # the plain window spiked within 4 px of every edge.  The
    # bilateral window reads the centre pixel's own side at BOTH
    # scales ([Part 4] the old dilated typed-edge abstention band
    # that used to mask this term is deleted); cross-material
    # candidates still mismatch because their own-side std is the
    # new material's.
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
    region = seed_mask.copy()
    # [Phase B/Addendum-4] disputed chain depth per pixel (0 at
    # seeds and both-claims-pass admissions; +1 per disputed ring).
    _disp_depth = np.full(shape, -1, np.int16)
    _disp_depth[seed_mask] = 0
    # [Phase B/Addendum-4 fix] disputed-admitted pixels never enter
    # the texture/orientation references: admitted into a leaked
    # surround they would recolour the local reference sofa-like
    # within 2 rings and turn the flood both-claims-pass
    # (measured cat1 t40: FP 11845 with pollution, depth cap alone
    # powerless because depth resets at polluted both-pass px).
    _disp_mask = np.zeros(shape, bool)
    # [Build Z8a.1 #5] par_hard reporting counters (read-only;
    # surfaced via seed_info for stats/x-ray provenance).
    _par_frontier_vetoes = 0
    _dispute_admitted_px = 0
    #: [G1] per-gate frontier diagnostics (cumulative candidate
    #: evaluations per ring; a pixel rejected at one ring may be
    #: re-evaluated at later rings, so these count evaluations).
    _frontier_evals = 0
    _rej_colour_px = 0
    _rej_texture_px = 0
    _rej_both_px = 0
    _rej_witness_px = 0
    _rej_ridge_px = 0
    _dispute_colour_only_px = 0
    _dispute_texture_only_px = 0
    #: [F1] read-only attribution counters (debug_out only; the
    #: increments below never alter any gate/mask value).
    _dbg = debug_out is not None
    _dbg_co_enc65 = 0
    _dbg_co_enc50 = 0
    _dbg_par_waived85 = 0
    _dbg_depth_resets = 0
    _dbg_depth_resets_surrounded = 0
    _dbg_disputed_strong_wall = 0
    _dbg_near_dense = np.zeros(shape, bool) if _dbg else None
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
    # [F3] neighbour offsets: _offs4 aligns depth propagation and
    # the grounded-core test with the 4-connected frontier kernel.
    _offs4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
    _offs8 = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if (dy, dx) != (0, 0))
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
    # [F3] wall evidence hoisted out of the post-loop completion
    # cap so the in-loop disputed wall gate reads the identical
    # arrays (unsuppressed typing when exported).
    _cause = np.asarray(layers.cause_raw
                        if getattr(layers, 'cause_raw', None) is not None
                        else layers.cause)
    _strength_w = np.asarray(layers.strength_raw
                             if getattr(layers, 'strength_raw', None) is not None
                             else layers.strength, float)
    _shadow = (np.zeros(shape, float) if layers.shadow is None
               else np.asarray(layers.shadow, float))
    # [Stage D2] opt-in hue veto map (read-only consensus export):
    # high-chroma hue disagreement on BOTH flanks.  Asymmetric by
    # design -- agreement is never evidence here (camouflage-safe),
    # low chroma abstains (fields are 0 there by construction).
    _hue_veto = None
    if bool(getattr(cfg, 'hue_wall_override', False)):
        _hd = getattr(layers, 'hue_disagree', None)
        _cps = getattr(layers, 'chroma_pair_strength', None)
        if _hd is not None and _cps is not None:
            _hue_veto = ((np.asarray(_hd, float)
                          > float(cfg.shade_dir_du_max))
                         & (np.asarray(_cps, float)
                            >= float(cfg.shade_dir_cmin)))
    for _ in range(shape[0] * shape[1]):
        frontier = binary_dilation(region, structure=_kernel_x) & ~region
        if not frontier.any():
            break
        ys, xs = np.nonzero(frontier)
        #: [G1/CF-2] running colour prototype over the NON-DISPUTED
        #: admitted region: disputed-admitted pixels never enter the
        #: medians (they already never enter the texture/orientation
        #: references, _ref_nodisp below), so a disputed chain cannot
        #: recolour the reference and reclassify itself both-pass.
        #: Seed medians when fewer than 3 non-disputed pixels exist.
        # [F3/S4] the erosion is hoisted above the prototype
        # source so both read the same iteration-start region;
        # values are unchanged wherever `interior` was consumed.
        interior = binary_erosion(region, structure=kernel, iterations=2)
        _proto_src = region & (~_disp_mask)
        if bool(getattr(cfg, 'proto_eroded', False)) and interior.any():
            # Eroded interior reference (seeds included, disputed
            # excluded) minus the shadow band: the frontier rind
            # can no longer drag the running median onto the
            # neighbouring material.  Layered fallback keeps the
            # legacy source whenever exclusion would empty it.
            _src_e = (interior | seed_mask) & (~_disp_mask)
            _src_c = _src_e & (_shadow_map
                               < float(cfg.shadow_step_shadow_min))
            if int(_src_c.sum()) >= 3:
                _proto_src = _src_c
            elif int(_src_e.sum()) >= 3:
                _proto_src = _src_e
        if int(_proto_src.sum()) >= 3:
            pl = float(np.median(lab_l[_proto_src]))
            pa = float(np.median(lab_a[_proto_src]))
            pb = float(np.median(lab_b[_proto_src]))
        else:
            pl = float(_seed_proto[0])
            pa = float(_seed_proto[1])
            pb = float(_seed_proto[2])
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
        if _dbg:
            _dbg_near_dense[_ys0[_near_ok], _xs0[_near_ok]] = True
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
            & (_Cmag[_ys0, _xs0] / np.maximum(_mC, 1e-9) >= _CR_LO) \
            & (_Cmag[_ys0, _xs0] / np.maximum(_mC, 1e-9) <= _CR_HI) \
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
                  & (_Cr_seed[ys, xs] >= _CR_LO)
                  & (_Cr_seed[ys, xs] <= _CR_HI)))
        # Local surface reference: mean of the local-std fields over
        # the ERODED region (interior, excluding the 2px frontier
        # band) part of a small window around each frontier pixel.
        # Erosion is essential (see git history): referencing the
        # full region lets admitted ramp pixels drag the reference
        # across a material step.
        # [F3/S4] `interior` was computed at iteration head (same
        # region state); see the prototype-source block above.
        # [Build Z7f audit hygiene] the seed core belongs to the
        # reference from iteration 0.  Before the grown region is
        # large enough to have a two-pixel erosion, falling back to
        # the whole frontier lets the first admitted rind define
        # the texture/orientation references; the seed is the only
        # evidence known to be interior at that point.
        ref_src = interior | seed_mask
        _ref_nodisp = ref_src & (~_disp_mask)
        if int(_ref_nodisp.sum()) >= 3:
            ref_src = _ref_nodisp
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
        # [Phase B/Addendum-4] separate colour/texture CLAIMS
        # instead of AND-vetoing them: a frontier pixel is admitted
        # when both claims pass; when COLOUR passes but texture
        # fails [G1/CF-1] the third witness -- the enclosure wall
        # between the pixel and the agreed core (enclosure value AT
        # the pixel, same diffusion that gates the seed filter) --
        # arbitrates.  Texture-only disagreement no longer reaches
        # the witness.  Both-fail still rejects.  The ridge block
        # and par_hard vetoes below still apply to every path.
        #: [G2/CF-3] _drift_ok (cumulative bound vs the SEED prototype)
        #: gates BOTH admission paths now.  Previously the dloc path
        #: (within colour_gate of the RUNNING prototype) had no drift
        #: bound, so a gradual chroma walk following the moving median
        #: could leave the seed material step by step (bounded only
        #: by global_ok's 2*colour_gate).  _drift_ok's own shade
        #: alternative (hue-stable scaled chroma) still admits real
        #: shading walks.
        _colour_claim = global_ok[ys, xs] & _drift_ok \
            & ((dloc <= float(cfg.colour_gate))
               | _near_ok | _shadow_step)
        _texture_claim = _lstd_ok | _shadow_bypass
        #: [G1/CF-1] disputed = colour-pass/texture-fail ONLY.  The
        #: XOR form also admitted texture-pass/colour-fail pixels
        #: (same texture, wrong colour) through the enclosure
        #: witness up to dispute_max_depth -- e.g. flat blue beside
        #: red fur -- which then walked via prototype pollution.
        #: Texture-only pixels are NEVER admitted by the witness;
        #: both-fail still rejects.  Supersedes the Addendum-4
        #: texture-only head admission (its full-head admission
        #: depended on the polluted prototype reclassifying leaked
        #: pixels both-pass).
        _disputed = _colour_claim & (~_texture_claim)
        _nb_depth = np.full(len(ys), 10 ** 6, np.int64)
        for _dy, _dx in (_offs4 if bool(getattr(cfg, 'depth_nb_4conn', False))
                         else _offs8):
                _qy = np.clip(ys + _dy, 0, shape[0] - 1)
                _qx = np.clip(xs + _dx, 0, shape[1] - 1)
                _in = region[_qy, _qx]
                _nb_depth = np.where(
                    _in,
                    np.minimum(_nb_depth,
                               _disp_depth[_qy, _qx].astype(np.int64)),
                    _nb_depth)
        # [Cleanup-1] B5 border can't-tell is encoded as the
        # neutral enclosure 0.5 (exact float; only the encoder
        # writes it).  Silent treatment as < dispute_enc_min made
        # can't-tell act as a NO vote.  Now: abstain waives the
        # enclosure-LEVEL requirement (the depth cap below still
        # governs) -- the pixel is neither walled-off nor walled-in
        # by the border band; chain depth from both-pass remains
        # the binding constraint.
        _enc_vals = enclosure[ys, xs]
        # [F3/S1] the enc==0.5 border abstain waives the LEVEL
        # only within dispute_border_cap px of the both-pass core;
        # deeper border chains need real enclosure evidence.
        # dispute_border_cap == dispute_max_depth restores legacy.
        _border_ok = (_enc_vals == 0.5) & (
            (_nb_depth + 1) <= int(getattr(cfg, 'dispute_border_cap',
                                           cfg.dispute_max_depth)))
        _third_witness = ((_enc_vals >= float(cfg.dispute_enc_min))
                          | _border_ok) \
            & ((_nb_depth + 1) <= int(cfg.dispute_max_depth))
        ok = (_colour_claim & _texture_claim) \
            | (_disputed & _third_witness)
        _frontier_evals += int(len(ys))
        _rej_colour_px += int((~_colour_claim).sum())
        _rej_texture_px += int((~_texture_claim).sum())
        _rej_both_px += int((~_colour_claim & ~_texture_claim).sum())
        _rej_witness_px += int((_disputed & ~_third_witness).sum())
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
            _rej_ridge_px += int(ok[_idx[_block]].sum())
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
                #: [H3b] strong-enclosure interior counts as "inside"
                #: for this arbitration.  Measured cat1 t15: the
                #: eroded warped-belief mask is EMPTY on coldstart
                #: frames while par_hard fires inside the closed
                #: enclosure (11.7% of enc>=0.85 vs 4.1% outside;
                #: 164/508 seed px par_hard) -- nonrigid subject
                #: motion, not a depth edge -- so the ~eroded term
                #: vetoed the whole torso frontier (mask 0.0681
                #: against an enclosure covering 87% unclaimed px;
                #: parallax ablation alone recovers 0.415, every
                #: colour/texture gate variant stalls).
                #: Deep-interior pixels (enc>=0.85, past the diffusion
                #: front the dispute witness reads at 0.65) are
                #: inside by the current frame's own boundary
                #: evidence: the veto there then requires the
                #: corroboration map or a colour-step rejection,
                #: exactly as inside the eroded belief.  Outside
                #: enc>=0.85 the veto is unchanged (replay: cat3
                #: mask/capture identical, white t30 capture
                #: identical; synthetic ridge-seal fixture).
                _enc_wv = (_enc_deep_conn[ys, xs]
                           if _enc_deep_conn is not None
                           else (_enc_vals >= 0.85))
                _par_inside = _par_eroded[ys, xs] | _enc_wv
                _par_block = par_hard[ys, xs] & (
                    ~_par_inside | _par_corr[ys, xs]
                    | (~(_near_ok | _shadow_step)))
                if _dbg:
                    _dbg_par_waived85 += int((
                        par_hard[ys, xs] & ok & (~_par_block)
                        & _enc_wv
                        & (~_par_corr[ys, xs])).sum())
                _par_frontier_vetoes += int((_par_block & ok).sum())
                ok = ok & (~_par_block)
            else:
                _par_frontier_vetoes += int(
                    (par_hard[ys, xs] & ok).sum())
                ok = ok & (~par_hard[ys, xs])
        if bool(getattr(cfg, 'dispute_wall_gate', False)):
            # [F3.4] disputed-only admissions never cross a strong
            # un-shadowed typed wall (MULTI|TEXTURE_ONLY at full
            # strength) -- colour-only agreement is not evidence
            # the far side is the same surface.  Both-pass pixels
            # (not _disputed) are deliberately untouched.
            # [F3.4 refinement, measured] the literal gate
            # (strength>=strength_norm alone) removed 18-32% of
            # the white mask and ~50% of cat3's: 83-90% of white's
            # legitimate disputed admissions sit on MULTI-strong
            # pixels (subject texture is typed wall -- the
            # Addendum-4 finding that typed walls line the
            # object's own outline), strength p50 3.86 there.
            # Enclosure separates where strength cannot: px at
            # enc>=0.85 are deep-interior by the field's own
            # boundary evidence (the H3b "inside" arbitration
            # threshold) and are exempt; the gate fires in the
            # contested witness band enc<0.85, which is where a
            # chain actually crosses out of the subject.
            # [Stage4 deep-exemption] the exemption reads the
            # seed-connected deep mask (S7/N1 canonical "inside"),
            # not raw enc>=0.85: an unconnected enclosed pocket is
            # not interior evidence for THIS figure, so its strong
            # typed walls gate disputed crossings like the
            # contested band does.  Falls back to enc>=0.85 when the
            # connected mask is unavailable (legacy cfg / no
            # enclosure), bit-identical to the previous term.
            _deep_exempt = (_enc_deep_conn[ys, xs]
                            if _enc_deep_conn is not None
                            else (_enc_vals >= 0.85))
            _wall_f = (np.isin(_cause[ys, xs],
                               (CAUSE_MULTI, CAUSE_TEXTURE_ONLY))
                       & (_strength_w[ys, xs]
                          >= float(cfg.strength_norm))
                       & (_shadow[ys, xs] < 0.5)
                       & (~_deep_exempt))
            ok = ok & ~(_disputed & _wall_f)
            # [Stage D2] hue veto overrides BOTH the enc>=0.85
            # deep exemption AND the _enc_deep_conn exemption:
            # strong hue disagreement across the disputed
            # crossing means a different material, however enclosed
            # it looks.  Shadow pixels are exempt (F9: hue stable
            # under cast shadow, but the shadow map stays the
            # authority).  Opt-in; bit-identical when off.
            if _hue_veto is not None:
                ok = ok & ~(_disputed & _hue_veto[ys, xs]
                            & (_shadow[ys, xs] < 0.5))
        if not ok.any():
            break
        _dispute_admitted_px += int((ok & _disputed).sum())
        _co_ok = ok & _colour_claim & ~_texture_claim
        _dispute_colour_only_px += int(_co_ok.sum())
        _dispute_texture_only_px += int(
            (ok & ~_colour_claim & _texture_claim).sum())
        if _dbg and _co_ok.any():
            _dbg_co_enc65 += int((_co_ok & (_enc_vals >= 0.65)).sum())
            _dbg_co_enc50 += int((_co_ok & (_enc_vals == 0.5)).sum())
            # [F3] aligned with the wall-gate evidence (raw typing,
            # strength>=strength_norm, shadow<0.5): now counts
            # colour-only admissions that still cross a gated wall
            # (both-pass pixels are not in _co_ok by construction).
            _strong_dbg = (np.isin(_cause[ys[_co_ok], xs[_co_ok]],
                                   (CAUSE_MULTI, CAUSE_TEXTURE_ONLY))
                           & (_strength_w[ys[_co_ok], xs[_co_ok]]
                              >= float(cfg.strength_norm))
                           & (_shadow[ys[_co_ok], xs[_co_ok]] < 0.5))
            _dbg_disputed_strong_wall += int(_strong_dbg.sum())
        #: [G1/CF-2] depth resets to 0 at both-claims-pass admissions
        #: (reconnection to the agreed core).  The reset is bounded
        #: by CF-1+CF-2: disputed pixels enter neither reference, so
        #: a both-pass re-root requires genuinely subject-like
        #: colour AND texture against clean references -- a leaked
        #: chain cannot manufacture its own both-pass pixels.
        if bool(getattr(cfg, 'depth_reset_grounded', False)):
            # [F3/S5b] grounded-core adjacency (4-connected): a
            # both-pass pixel resets chain depth only when it
            # touches the depth-0 core.  A both-pass pocket grown
            # out of a disputed halo keeps its inherited depth
            # label, so the chain beyond it stays budgeted --
            # admission itself is unchanged.
            _grounded = np.zeros(len(ys), bool)
            for _dy, _dx in _offs4:
                _gy = np.clip(ys + _dy, 0, shape[0] - 1)
                _gx = np.clip(xs + _dx, 0, shape[1] - 1)
                _grounded |= region[_gy, _gx] & (_disp_depth[_gy, _gx] == 0)
            # [F3/S5b refinement, z95 F9 shadow scene] a
            # shadow-bypass-witnessed both-pass pixel (consensus
            # shadow + hue-direction + chroma-ratio all vetted)
            # is itself grounded evidence: shadow-side pockets
            # grow surrounded by disputed px and must re-root
            # there (measured: depth-0-only grounding dropped
            # the F9 textured-shadow coverage 0.909 -> 0.39).
            _reset_ok = _grounded | _shadow_bypass
        else:
            _reset_ok = np.ones(len(ys), bool)
        _new_depth = np.where(_colour_claim & _texture_claim & _reset_ok, 0,
                              _nb_depth + 1)
        if _dbg:
            _bp_ok = ok & _colour_claim & _texture_claim
            _dbg_depth_resets += int(_bp_ok.sum())
            if _bp_ok.any():
                _rys, _rxs = ys[_bp_ok], xs[_bp_ok]
                _surr = np.zeros(len(_rys), bool)
                for _dy in (-1, 0, 1):
                    for _dx in (-1, 0, 1):
                        if _dy == 0 and _dx == 0:
                            continue
                        _surr |= _disp_mask[
                            np.clip(_rys + _dy, 0, shape[0] - 1),
                            np.clip(_rxs + _dx, 0, shape[1] - 1)]
                _dbg_depth_resets_surrounded += int(_surr.sum())
        _disp_depth[ys[ok], xs[ok]] = _new_depth[ok].astype(np.int16)
        _dm = ok & _disputed
        if _dm.any():
            _disp_mask[ys[_dm], xs[_dm]] = True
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
    # [Phase 3] wall-cap evidence reads the UNSUPPRESSED typing when
    # consensus exported it (periodic suppression is then free to
    # serve typing/display only -- it no longer demotes fur
    # MULTI-walls here; cf. the measured cat1 0.542 -> 0.340 flood).
    # [F3] _cause/_strength_w/_shadow hoisted pre-loop (identical
    # arrays; the completion wall cap below reads them unchanged).
    # [Stage1/N1 audit] TEXTURE_ONLY joins MULTI/COLOUR_ONLY here:
    # the in-loop disputed gate blocks strong TEXTURE_ONLY
    # crossings, so the completion cap must not re-add strong
    # texture-wall rinds the gate rejected (interior sealed
    # stripes remain protected by the near-exterior geometry).
    _wall = ((np.isin(_cause, (CAUSE_MULTI, CAUSE_COLOUR_ONLY,
                                CAUSE_TEXTURE_ONLY)))
             & (_strength_w >= float(cfg.strength_norm))
             & (_shadow < 0.5)
             & (~region))
    # [Stage D3] the D2 hue veto joins the completion wall cap
    # under the SAME opt-in toggle: completion additions on
    # strong-hue-disagreement px near exterior-connected
    # background are stripped like typed walls.  Enclosed interior
    # stripes keep the existing near-exterior protection (they
    # survive fill), so interior hue texture is never carved.
    # Seeds path deliberately NOT extended (see
    # docs/verification/stageD3_measurement.md).
    if _hue_veto is not None:
        _wall = _wall | (_hue_veto & (_shadow < 0.5) & (~region))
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
