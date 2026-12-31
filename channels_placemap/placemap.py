"""[M70 / Item 2] The master Place map: one shared map per view.

Salient landmarks (corners / junctions / blobs / peaks) plus non-redundant
sampling over the view's ACTIVE perception and dense-contrast structure --
``frontend.load_view`` graph anchors and ``dense_field`` nodes, never a
background-only scan and never an external mask.  Local patch support is
``SUPPORT_FRAC`` (12.5%, spec 10-15%) of the perception-derived active object
extent, pooled as polar rings x angular sectors in each Place's DIRECTED frame.

Frame provenance (Directed Frame Rule): ``frame_angle`` and ``theta`` are the
outward radial vector from the perception-derived centroid -- a directed axis
by construction, canonical [0, 2*pi).  Two frame modes are selectable:
``frame_mode="radial"`` (default, shipped behaviour) and
``frame_mode="polarity_gated"`` (opt-in ablation: gradient polarity wins at
EVERY radius when the local structure coherence clears the floor).

Fovea hook (M70 v2 / section 7): ``region=(cx, cy, extent)`` restricts the
active anchor population (and therefore ``object_frame``) to a disk of
radius ``extent / 2`` around ``(cx, cy)``. ``region=None`` uses the full view.

Readout layout (fixed; ``contracts.READOUT_DIMS`` pins the four separable
vectors and ``contracts.READOUT_SCALES`` the fixed physical cross-image scales):
  BOUNDARY  24 sector gradient densities + corner presence + junction
            presence + SIGNED figure-side border ownership + scale-
            normalized signed isophote curvature + T-junction (occlusion)
            presence + 3D-vertex (Y/L/ARROW) presence + contour termination
            presence + 8 axial oriented-energy bins                       = 39
  COLOUR    48 sector (a*, b*) pairs + circular chroma-EDGE orientation
            (cos 2theta, sin 2theta, coh; double-angle, rotated into the
            Place canonical frame) + anchor Lab (L, a*, b*) + coarse
            low-frequency colour (L* mean, L* contrast, coarse chroma mean)
                                                                        = 57
  SURFACE   24 sector dense-activity + roughness + isotropy + mean
            activity + mean coh + cos2phi/sin2phi (fold/chroma-edge
            orientation double-angle, also canonical-frame relative) +
            smooth-shading gradient (magnitude, frame-relative dir cos,
            dir sin)                                                    = 33
  STRUCTURE radius + axial canonical cos/sin + local landmark density +
            elongation + directional dispersion + radial alignment      = 7

[M70 v2] BOUNDARY slot 26 is now the SIGNED figure-side ownership in [-1, 1]
(mean decoded signed ownership of nearby BORDER_OWNERSHIP detections; +1 =
figure on the directed side, -1 = the named neighbour/ground side, 0.0 =
absent).  This changes slot semantics, so readout schema is v2 and every
cached PlaceMap, READOUT_SCALES-dependent artifact and the LLR profile are
intentionally stale until re-built/re-fit on fit32 (see M70_V2_DESIGN.md).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, Place, PlaceMap, PlaceReadouts


# --- Stage 2 Step 3: implementation split behind this facade. ---
# Constants + v2 precompute live in placemap_v2_precompute (lowest
# sibling); frame/anchor selection in placemap_frame; per-place
# readouts in placemap_readouts.  All names re-exported here so
# every existing `matching.m70.placemap.<name>` path is unchanged.
from channels_placemap.placemap_v2_precompute import TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SMOOTH_SIGMA_FRAC, POLARITY_COHERENCE_MIN, _FAMILY_PRIORITY
from channels_placemap.placemap_v2_precompute import _snr_valid_mask, _rgb_to_lab, colour_fields, _view_precompute
from channels_placemap.placemap_frame import figure_weight_map, _pixel_figure_frame, _moment_seed, _weighted_object_frame, _place_figure_weight, _in_region, object_frame, coverage
from channels_placemap.placemap_readouts import _sig_family, isophote_curvature, smoothed_grey_grad, _polarity_and_coherence, _directed_frame, _sample, surface_activity_map, _readouts_for, _near_mask, _sidecar_positions, _graph_flags
from channels_placemap.placemap_v2_precompute import GRID_SCALE_INDEX, GRID_SITE_FACTOR
from channels_placemap.placemap_v2_precompute import V2_LOG_EPS, V2_SHADOW_MIN, V2_CLIP_MAX, CURVATURE_GRAD_MIN


def _shade_floor_disk(sgx, sgy, support_r):
    """[H6] frame shade floor on the SAME statistic a place's q uses.

    Place q (placemap_readouts._readouts_for) is |mean of the signed
    shade gradient over the support disk| (polar-site quadrature,
    per-site disk pooling).  The pre-H6 floor pooled with a SQUARE
    box of side round(support_r) -- area support_r^2 vs the disk's
    pi*support_r^2 -- so the floor's med/MAD described a different
    (smaller-area) mean than the quantity it gates.  Measured on
    live builds (white t15 retained build + cat1 builds 0-19):
    disk-pooling moves the floor x1.18 on white (smooth shading:
    less cancellation over the larger area) and x0.89 on cat1
    (fur texture: more cancellation), while the place-population
    floor (med+1.25MAD of the q values themselves) agrees with the
    disk floor to ~2-4% on cat1 -- i.e. the disk field IS the
    matched statistic.  k=1.25 and the med+k*MAD form are unchanged
    (D3c swept k; E2 re-check below).  Returns (floor, field).
    """
    from fixed_features.noise_floor import measured_floor as _mfloor
    from scipy.ndimage import convolve as _conv
    r = max(1, int(round(float(support_r))))
    _yy, _xx = np.mgrid[-r:r + 1, -r:r + 1]
    _k = (_xx * _xx + _yy * _yy <= r * r).astype(np.float64)
    _k /= _k.sum()
    _field = np.hypot(_conv(np.asarray(sgx, np.float64), _k, mode="nearest"),
                      _conv(np.asarray(sgy, np.float64), _k, mode="nearest"))
    return float(_mfloor(_field, 1.25)[2]), _field


def build_place_map(path: str, *, view_id: str, object_id: str,
                    target: int = PLACE_TARGET,
                    region: Optional[Sequence[float]] = None,
                    pool_mode: str = "area",
                    frame_mode: str = "radial",
                    boundary_orient_mode: str = "hist8_soft",
                    boundary_flag_mode: str = "soft",
                                        colour_constancy: Optional[str] = None,
                    surface_lum_only: bool = True,
                    frame_source: str = "anchors",
                    structure_mode: str = "canonical_moments",
                    descriptor_version: str = CT.DEFAULT_DESCRIPTOR_VERSION,
                    view_input: Optional[frontend.ViewInput] = None,
                    support_radius: Optional[float] = None,
                    interior_map: Optional[np.ndarray] = None,
                    # [Commit D/F17+F24] tracked-lane inputs (fresh builds
                    # leave both None -> bit-identical legacy behaviour):
                    prev_uniform_border: Optional[bool] = None,
                    frame_prior=None) -> PlaceMap:
    """One view image -> its shared Place map + four-slot readouts.

    Sources are strictly
    ``frontend.load_view``: graph anchors, signatures and dense measurements,
    with no masks. A caller may supply that snapshot as ``view_input``.

    Readout and region options:
    * ``region`` -- fovea ROI ``(cx, cy, extent)``; only anchors inside it
      enter candidates and ``object_frame``.
    * ``pool_mode`` -- "area" (circular-disk area mean at each site, M5;
      default since Upgrade #4 falsification) or "point" (bilinear).
    * ``frame_mode`` -- "radial" (default) or "polarity_gated" (gradient
      polarity wins at every radius when local coherence clears the floor).
    * ``boundary_orient_mode`` -- "hist8_soft" (circular soft binning;
      default since Upgrade #4 [F19]), "hist8" (hard bins) or "fourier".
    * ``boundary_flag_mode`` -- "soft" (default, graded presence scaling
      matching FLAG_PRESENT_MIN=0.20) or "kernel" (saturated 1-exp(-count)).
    * ``colour_constancy`` -- None -> "border_illuminant" [1B.2 aligned
      default: same uniform-border-gated illuminant policy as the v3
      basis], or explicitly "none", "grey_world", "retinex",
      "border_illuminant".
      [Build F] Illuminant correction is applied ONLY on a uniform border;
      on a cluttered / non-uniform border it abstains (raw Lab is used).
    * ``surface_lum_only`` -- True (default; SURFACE never reads chromatic
      activity) or False for the old coupling ablation.
    * ``frame_source`` -- "anchors" (default) or "objectness".
    * ``structure_mode`` -- "image_polar" or "canonical_moments" (default, axial).
    * ``descriptor_version`` -- "v1" only (58/61/33/29).  The compact
      v2 descriptor, its fg_mask/typed_structure gating and the
      FgMaskAbstain candidate gate were deleted in Part 3 (superseded
      by the atoms v3 basis); other values raise fail-closed.
    * ``support_radius`` -- [Build Z5 opt-in] explicit pooling support
      (px) overriding ``SUPPORT_FRAC * extent``; ``None`` (default) is
      bit-identical.  The tracked lane pins this to the enrollment
      scale so region-gated rebuilds pool descriptors at the same
      scale as enrollment instead of the region-shrunk extent scale.
    * [Commit G2/F29] ``coverage_fill`` parameter removed: the
      grid-site phase always picks from ALL candidates (the former
      top-activity pool restriction is gone; sole path since Part 4).
    """
    if pool_mode not in ("point", "area"):
        raise ValueError("unknown pool_mode %r" % (pool_mode,))
    if frame_mode not in ("radial", "polarity_gated"):
        raise ValueError("unknown frame_mode %r" % (frame_mode,))
    if boundary_orient_mode not in ("hist8", "fourier", "hist8_soft"):
        raise ValueError("unknown boundary_orient_mode %r" % (boundary_orient_mode,))
    if boundary_flag_mode not in ("kernel", "soft"):
        raise ValueError("unknown boundary_flag_mode %r" % (boundary_flag_mode,))
    if (colour_constancy is not None
            and colour_constancy not in COLOUR_CONSTANCY_MODES):
        raise ValueError("unknown colour_constancy %r" % (colour_constancy,))
    if frame_source not in ("anchors", "objectness"):
        raise ValueError("unknown frame_source %r" % (frame_source,))
    if structure_mode not in ("image_polar", "canonical_moments"):
        raise ValueError("unknown structure_mode %r" % (structure_mode,))
    if descriptor_version not in CT.DESCRIPTOR_VERSIONS:
        raise ValueError("unknown descriptor_version %r" % (descriptor_version,))
    #: [Part 3] v1 keeps the historical explicit default "none"
    #: (the v2 border_illuminant default died with the v2 descriptor).
    #: [1B.2 aligned photometry] ONE default policy for m70 COLOUR
    #: and the v3 basis (_view_precompute): border-illuminant
    #: correction whenever the shared uniform-border gate supports
    #: it, raw Lab otherwise.  (Was "none" here vs unconditional
    #: correction in v3 -- the same frame measured under two
    #: photometries depending on the consumer.)
    if colour_constancy is None:
        colour_constancy = "border_illuminant"
    if colour_constancy not in COLOUR_CONSTANCY_MODES:
        raise ValueError("unknown colour_constancy %r" % (colour_constancy,))
    view = frontend.load_view(path) if view_input is None else view_input
    img, field, g = view.fields.image, view.fields.dense, view.graph
    nodes = getattr(field, "nodes", ())
    maps = dict(getattr(field, "maps", {}) or {})

    # --- active structure (the ONLY populations anchors/coverage read) -------
    anchors_u = getattr(g.subgraph, "anchor_of_node", {}) or {}
    gids = sorted(int(u) for u in anchors_u)
    graph_pts = np.asarray([(float(anchors_u[u][0]), float(anchors_u[u][1]))
                            for u in gids], dtype=np.float64)
    #: [v2.2] READ-ONLY side-car: positions of higher-tier detections that
    #: are present in the graph/node_positions but have no anchor_of_node entry
    #: (border ownership, contour peaks, corners, junctions, end-stopped,
    #: colour/texture boundaries, region shape).  anchor_of_node is untouched.
    _sc_ids, _sc_pts = _sidecar_positions(g)
    _anchor_set = set(gids)
    _keep_sc = [k for k, u in enumerate(_sc_ids) if u not in _anchor_set]
    side_ids = [_sc_ids[k] for k in _keep_sc]
    side_pts = (_sc_pts[_keep_sc] if _keep_sc
                else np.zeros((0, 2), dtype=np.float64))
    dense_pts = np.asarray([(float(n.x), float(n.y)) for n in nodes],
                           dtype=np.float64).reshape(-1, 2)
    if len(graph_pts) == 0:
        raise ValueError("view %r has no perception anchors" % (view_id,))
    #: [v2 fovea] filter the active populations to the ROI before the frame
    nodes = list(nodes)
    if region is not None:
        keep_g = _in_region(graph_pts, region)
        gids = [u for u, k in zip(gids, keep_g) if k]
        graph_pts = graph_pts[keep_g]
        if len(dense_pts):
            keep_d = _in_region(dense_pts, region)
            dense_pts = dense_pts[keep_d]
            nodes = [n for n, k in zip(nodes, keep_d) if k]
        if len(side_pts):
            keep_s = _in_region(side_pts, region)
            side_ids = [u for u, k in zip(side_ids, keep_s) if k]
            side_pts = side_pts[keep_s]
        if len(graph_pts) == 0:
            raise ValueError("view %r region has no perception anchors"
                             % (view_id,))
    #: [Build A2] mask-free soft figure map (uniform-border gated).
    #: [Commit D/F24] hysteresis: the tracked lane passes the previous
    #: map's border_uniform verdict; near-threshold borders keep it.
    fig_map, uniform_border = figure_weight_map(
        img, prev_uniform=prev_uniform_border)

    def _fig_vals(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if not len(pts):
            return np.zeros(0, dtype=np.float64)
        return np.clip(_sample(fig_map, pts[:, 0], pts[:, 1]), 0.0, 1.0)

    #: [Phase B/Addendum-2] colour-continuity PROPOSALS (graph
    #: b2_proposers, stamped by tracked_view_input) may become
    #: places but must NOT steer this frame: centroid / extent /
    #: core / seed orientation are computed from measured anchors
    #: only (helped results never count back as evidence).
    _b2_prop = getattr(g, "b2_proposers", None) or {}
    _b2_str = {str(k) for k in _b2_prop}
    if _b2_str and len(graph_pts):
        _frame_mask = np.array([str(u) not in _b2_str for u in gids])
        frame_pts = (graph_pts[_frame_mask]
                     if _frame_mask.any() else graph_pts)
    else:
        frame_pts = graph_pts
    pixel_frame = None
    _frame_origin = "graph"
    if frame_source == "objectness":
        #: [Commit D/F17] background dense `sample` nodes are excluded
        #: from the frame fallback on cluttered borders: without the
        #: figure gate to suppress them, whole-frame grid samples vote
        #: their activity into centroid/extent/seed and steer the
        #: frame by background texture.  Dense samples vote only on
        #: uniform borders (where figure weights suppress backdrop).
        _dense_vote = dense_pts if uniform_border else np.zeros((0, 2))
        if len(_dense_vote):
            all_pts = np.vstack([frame_pts, _dense_vote])
            d_acts = np.asarray([max(float(n.activity), 0.0) for n in nodes], dtype=np.float64)
            g_acts = np.ones(len(frame_pts), dtype=np.float64) * (float(d_acts.mean()) if len(d_acts) else 1.0)
            w_obj = np.concatenate([g_acts, d_acts])
            _frame_origin = "objectness"
        else:
            all_pts = frame_pts
            w_obj = np.ones(len(frame_pts), dtype=np.float64)
            _frame_origin = "objectness-graph"
        if uniform_border:
            w_obj = w_obj * _fig_vals(all_pts)
        w_sum = float(w_obj.sum())
        if w_sum > 1e-12:
            centroid = np.sum(all_pts * w_obj[:, None], axis=0) / w_sum
            r_all = np.linalg.norm(all_pts - centroid, axis=1)
            sort_idx = np.argsort(r_all)
            cum_w = np.cumsum(w_obj[sort_idx]) / w_sum
            p90_idx = np.searchsorted(cum_w, 0.90)
            p90 = float(r_all[sort_idx[min(p90_idx, len(sort_idx) - 1)]])
            extent = max(2.0 * p90, 8.0)
            core_r = p90 * OBJECT_CORE_FRAC
        else:
            centroid, extent, core_r = object_frame(frame_pts)
        seed_orientation = _moment_seed(frame_pts, centroid)
    else:
        #: [Build C1] prefer the pixel-level figure frame when the border gate
        #: produced real figure mass: it is invariant under a 90 deg turn and
        #: a 0.7x dim instead of riding the anchor-cloud sampling.
        pixel_frame = _pixel_figure_frame(
            img, fig_map, uniform_border, region=region)
        if pixel_frame is not None:
            centroid, extent, core_r, seed_orientation = pixel_frame
            _frame_origin = "pixel"
        else:
            if uniform_border:
                centroid, extent, core_r = _weighted_object_frame(
                    frame_pts, _fig_vals(frame_pts))
                _frame_origin = "weighted"
            else:
                centroid, extent, core_r = object_frame(frame_pts)
                _frame_origin = "graph"
            seed_orientation = _moment_seed(frame_pts, centroid)
    support_r = SUPPORT_FRAC * extent
    if support_radius is not None:
        #: [Build Z5] pinned pooling support (enrollment scale); every
        #: downstream consumer reads ``support_r``, so this single
        #: assignment rescales pooling without touching selection.
        _sr_pin = float(support_radius)
        if not (math.isfinite(_sr_pin) and _sr_pin > 0.0):
            raise ValueError("support_radius must be finite and > 0, "
                             "got %r" % (support_radius,))
        support_r = _sr_pin

    #: [Commit D/F17] frame anisotropy report: eigenvalue spread of the
    #: frame cloud's second moment (0 = isotropic cloud, seed axis
    #: meaningless; ->1 = strongly elongated).  -1 when degenerate.
    _frame_aniso = -1.0
    try:
        _fd = np.asarray(frame_pts, dtype=np.float64) - \
            np.asarray(centroid, dtype=np.float64)
        if len(_fd):
            _mu20 = float(np.mean(_fd[:, 0] ** 2)); _mu02 = float(np.mean(_fd[:, 1] ** 2))
            _mu11 = float(np.mean(_fd[:, 0] * _fd[:, 1]))
            _tr_m = _mu20 + _mu02
            if _tr_m > 1e-12:
                _frame_aniso = float(min(1.0, math.hypot(_mu20 - _mu02,
                                                         2.0 * _mu11) / _tr_m))
    except Exception:
        _frame_aniso = -1.0

    #: [Build C1] rotation-covariant seed orientation (already pixel-moment
    #: when the pixel frame is active, graph-moment otherwise).
    if structure_mode == "canonical_moments":
        canonical_orientation = seed_orientation
    else:
        canonical_orientation = 0.0

    core_graph = graph_pts[np.linalg.norm(graph_pts - centroid, axis=1) <= core_r]
    if len(dense_pts):
        dense_core_mask = np.linalg.norm(dense_pts - centroid, axis=1) <= core_r
    else:
        dense_core_mask = np.zeros(0, dtype=bool)
    dense_core = dense_pts[dense_core_mask] if len(dense_pts) else dense_pts
    #: the coverage population: active perception + dense-field anchors in core
    active = (np.vstack([core_graph, dense_core]) if len(dense_core)
              else core_graph)

    # --- per-view measurement fields ---------------------------------------
    #: [Build F] Illuminant correction is only trusted on a uniform border;
    #: cluttered borders make the estimate unreliable, so it abstains.
    effective_constancy = (colour_constancy if (colour_constancy == "none"
                                                or uniform_border) else "none")
    raw_L, raw_A, raw_B = _rgb_to_lab(img)
    L_map, A_map, B_map = ((raw_L, raw_A, raw_B)
                           if effective_constancy == "none"
                           else colour_fields(img, effective_constancy, uniform_gate=uniform_border))
    #: [AUDIT 3] scale-proportional smoothing: gradients/Hessians over
    #: sigma = support_r/8 grey, not raw 1-px noise.
    # Illuminant correction is for colour evidence only. Geometry and
    # shading measure the original scene luminance, without chromatic gains.
    grey, grey_sm, gx, gy, grad_mag = smoothed_grey_grad(img, support_r)
    #: [Commit B/F3] Hessians: differentiate the RAW (pre-mask)
    #: gradients of grey_sm FIRST, then invalidate on the ERODED
    #: luminance-valid mask -- differentiating the already-masked
    #: gx/gy manufactured fake curvature along every mask border.
    _valid_lum_h = (grey > V2_SHADOW_MIN) & (grey <= 1.0)
    from scipy.ndimage import binary_erosion as _berode_h
    _valid_h_er = (_berode_h(_valid_lum_h, iterations=1, border_value=1)
                   if _valid_lum_h.size else _valid_lum_h)
    _gy_raw_h, _gx_raw_h = np.gradient(grey_sm)
    gxx_map = np.where(_valid_h_er, np.gradient(_gx_raw_h, axis=1), 0.0)
    gyy_map = np.where(_valid_h_er, np.gradient(_gy_raw_h, axis=0), 0.0)
    gxy_map = np.where(_valid_h_er,
                       0.5 * (np.gradient(_gx_raw_h, axis=0)
                              + np.gradient(_gy_raw_h, axis=1)), 0.0)
    #: [v2.1] coarse low-frequency colour pass (sigma = support_r / 2) for
    #: stable L* identity / contrast and coarse chroma (fast gaussian_filter).
    from scipy.ndimage import gaussian_filter as _gfilter
    if surface_lum_only:
        #: [Build F3 / #1] PURE log-difference (see `surface_activity_map`):
        #: `grey_sm` is log-luminance (<= ~0), so the old Weber division by
        #: max(grey_bg, 0.05-floor) was ~1/0.05 = 20x almost everywhere.
        act_map = surface_activity_map(grey_sm, support_r, gaussian=_gfilter, valid=_valid_lum_h)
    coarse_sigma = max(1.0, 0.5 * float(support_r))
    #: [Remediation R3/F20] coarse fields are masked-normalized-conv
    #: smoothed over valid_col (shadow/clip pixels cannot bleed into
    #: coarse L*/chroma identities); validity computed here (moved
    #: up from below -- same definitions as _view_precompute).
    _vc_raw_c, _lin_c = _snr_valid_mask(grey, img)
    valid_col_c = (_vc_raw_c & (grey > V2_SHADOW_MIN)
                   & (grey < V2_CLIP_MAX))
    _coarse_den = _gfilter(valid_col_c.astype(np.float64),
                           sigma=coarse_sigma)

    def _masked_coarse(_vals):
        _num = _gfilter(np.where(valid_col_c, _vals, 0.0),
                        sigma=coarse_sigma)
        return np.where(_coarse_den > 1e-8,
                        _num / np.maximum(_coarse_den, 1e-8), _vals)

    coarse_L = _masked_coarse(np.asarray(L_map, dtype=np.float64))
    coarse_chroma = _masked_coarse(
        np.hypot(np.asarray(A_map, dtype=np.float64),
                 np.asarray(B_map, dtype=np.float64)))
    #: [Build F] smooth-shading gradient is ALWAYS raw luminance.
    #: [Commit B/F20] normalized-convolution smoothing over the
    #: luminance-valid mask (shadow/clip pixels cannot bleed into
    #: the shading gradient of valid neighbours).
    _sh_den = _gfilter(_valid_lum_h.astype(np.float64), sigma=coarse_sigma)
    _sh_num = _gfilter(np.where(_valid_lum_h, raw_L, 0.0), sigma=coarse_sigma)
    shade_L = np.where(_sh_den > 1e-8,
                       _sh_num / np.maximum(_sh_den, 1e-8), raw_L)
    _shade_gy, _shade_gx = np.gradient(shade_L)
    #: [Remediation R3/F20] shade gradients gated on the ERODED
    #: luminance-valid mask (same treatment as the Hessians above):
    #: differentiating across the valid/invalid boundary otherwise
    #: manufactures shading direction along every mask border.
    _shade_gx = np.where(_valid_h_er, _shade_gx, 0.0)
    _shade_gy = np.where(_valid_h_er, _shade_gy, 0.0)
    #: [D3c] frame measured shade floor over the POOLED gradient
    #: field (hypot of the signed-mean pooled components -- the
    #: same signed-mean statistic a place's q is drawn from; a
    #: pixel-magnitude floor at k=3 sits above every pooled q on
    #: textured frames and would zero real object shading too).
    #: Studio-backdrop shading sits at this level and was amplified
    #: by _pm_scale into slot-30 claims on every background place;
    #: _readouts_for gates q against it BEFORE amplification.
    #: [H6] pooled with a support-radius DISK (the place-q
    #: footprint), not the former support-side square box -- see
    #: _shade_floor_disk.  k and the med+k*MAD form unchanged.
    _shade_floor, _ = _shade_floor_disk(_shade_gx, _shade_gy, support_r)
    #: [E2 re-check] floor-sweep verdict (mult x {0.5,0.75,1,1.5} on
    #: the frame floor + F9_SHADE_Q_MIN, t=15): cats 14-18% of places
    #: sit in the [0.75,1.0]x floor band vs 11-20% above it, and 0%
    #: of cat3 places exceed 1.5x floor -- the floor DOES slice the
    #: cat place-q distribution, because it is calibrated on
    #: per-pixel pooled magnitudes while place q is |signed mean|
    #: over the disk (|mean| <= mean|.|, strict exactly where fur
    #: texture cancels).  White t15 is cleanly separated (69% above
    #: 1.5x, 4% in-band).  NO k change: k=1.25 was already swept in
    #: D3c (lower admits backdrop claims), and band directions are
    #: partial-cancellation residuals -- unreliable by construction.
    #: The structural remedy (floor aware of the place-q statistic)
    #: was deferred (F4 record) and LANDED in H6 as disk pooling
    #: (_shade_floor_disk): measured floor x1.18 white / x0.89 cat1,
    #: frac(q>floor) white-build 0.75->0.68, cat1 0.21->0.27;
    #: place-population floor agrees with disk floor to ~2-4%.
    #: READOUT_SCALES["SURFACE"][30] (fit32 SD under the box floor)
    #: is NOT refit here -- no fit protocol/dataset in tree; the
    #: ~10-15% scale drift is recorded as carryover in DELTA H6.
    #: F9_SHADE_Q_MIN (2e-3) never binds on
    #: real frames (measured floors 0.50-1.34); it guards only the
    #: blank-frame med=mad=0 case.
    #: [Part 4 extended + 1D.1] Lab opponent gradient fields
    #: (o1 = A, o2 = B) for the chromatic BOUNDARY/STRUCTURE contour
    #: modules: RAW (never constancy-corrected -- illuminant
    #: correction is colour evidence only; BOUNDARY/STRUCTURE stay
    #: bit-identical under colour_constancy, pinned by
    #: test_m70_frontend_isolation) but SMOOTHED + valid_col-masked
    #: (normalized convolution at sigma = support_r/8, mirroring the
    #: luminance path in _view_precompute): the old raw 1-px
    #: gradients amplified chroma noise and bled clipped/shadow
    #: pixels into every disk.  ``valid``/``valid_col`` follow the
    #: _view_precompute definitions exactly (lum validity waives
    #: the upper clip; valid_col stays strict [S2.2-6]).
    #: [Remediation R3] reuse the identical validity call made
    #: above for the coarse fields (same grey/img inputs).
    _vc_raw, _lin = _vc_raw_c, _lin_c
    valid = (grey > V2_SHADOW_MIN) & (grey <= 1.0)
    #: [S2.2-6] valid_col strictly intersects the luminance range
    #: unconditionally -- identical definition to _view_precompute
    #: (the former uniform-border waiver was a no-op: grey <=
    #: max channel, so _vc_raw already implies grey < V2_CLIP_MAX).
    valid_col = valid_col_c  #: identical expression, computed above
    _sig_c = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
    _den_c = _gfilter(valid_col.astype(np.float64), sigma=_sig_c)

    def _msmooth_c(_vals):
        _num = _gfilter(np.where(valid_col, _vals, 0.0), sigma=_sig_c)
        return np.where(_den_c > 1e-8,
                        _num / np.maximum(_den_c, 1e-8), _vals)

    _gy_a_map, _gx_a_map = np.gradient(
        _msmooth_c(np.asarray(raw_A, dtype=np.float64)))
    _gy_b_map, _gx_b_map = np.gradient(
        _msmooth_c(np.asarray(raw_B, dtype=np.float64)))
    #: [S2.2-6] log-opponent gradient fields for the BOUNDARY
    #: log-ratio's matched dimensionless units, mirroring
    #: _view_precompute exactly: o1 = log(R/G), o2 = log((R+G)/2/B)
    #: over linear RGB, masked-smoothed over valid_col (fallback
    #: 0.0), gradients zeroed outside eroded valid_col.
    from scipy.ndimage import binary_erosion as _erode_c
    _vc_grad_c = (_erode_c(valid_col, iterations=1, border_value=1)
                  if valid_col.size else valid_col)
    _eps_o = V2_LOG_EPS
    _o1p = (np.log(np.maximum(_lin[..., 0], 0.0) + _eps_o)
            - np.log(np.maximum(_lin[..., 1], 0.0) + _eps_o))
    _o2p = (np.log(np.maximum(0.5 * (_lin[..., 0] + _lin[..., 1]), 0.0)
                   + _eps_o)
            - np.log(np.maximum(_lin[..., 2], 0.0) + _eps_o))

    def _msmooth_o(_vals):
        _num = _gfilter(np.where(valid_col, _vals, 0.0), sigma=_sig_c)
        return np.where(_den_c > 1e-8,
                        _num / np.maximum(_den_c, 1e-8), 0.0)

    _gy_o1, _gx_o1 = np.gradient(_msmooth_o(_o1p))
    _gy_o2, _gx_o2 = np.gradient(_msmooth_o(_o2p))
    _gx_o1 = np.where(_vc_grad_c, _gx_o1, 0.0)
    _gy_o1 = np.where(_vc_grad_c, _gy_o1, 0.0)
    _gx_o2 = np.where(_vc_grad_c, _gx_o2, 0.0)
    _gy_o2 = np.where(_vc_grad_c, _gy_o2, 0.0)
    if not surface_lum_only:
        act_key = "activity_2" if "activity_2" in maps else next(
            (k for k in sorted(maps) if k.startswith("activity_")), None)
        act_map = np.asarray(maps[act_key], dtype=np.float64) if act_key else None
    #: [Build F2] brightness-only local activity for Place ranking, in
    #: log-luminance so 0.7x dimming/exposure is a constant offset and the
    #: ranking is invariant (never chromatic dense activity).
    _lg_rank = np.log(np.maximum(grey, 0.0) + V2_LOG_EPS)
    #: [Commit B/F20] masked (normalized-convolution) background;
    #: activity is 0 outside the luminance-valid mask.
    _sig_rank = max(1.0, float(support_r))
    _rank_den = _gfilter(valid.astype(np.float64), sigma=_sig_rank)
    _rank_num = _gfilter(np.where(valid, _lg_rank, 0.0), sigma=_sig_rank)
    _lum_bg = np.where(_rank_den > 1e-8,
                       _rank_num / np.maximum(_rank_den, 1e-8), _lg_rank)
    lum_act_map = np.where(valid, np.abs(_lg_rank - _lum_bg), 0.0)
    # --- candidates ---------------------------------------------------------
    if len(dense_pts) and len(dense_pts) == len(nodes):
        _dix = np.clip(np.rint(dense_pts[:, 0]).astype(int), 0,
                       lum_act_map.shape[1] - 1)
        _diy = np.clip(np.rint(dense_pts[:, 1]).astype(int), 0,
                       lum_act_map.shape[0] - 1)
        dense_acts = np.asarray(lum_act_map[_diy, _dix], dtype=np.float64)
    else:
        dense_acts = np.zeros(len(nodes), dtype=np.float64)
    act_scale = float(dense_acts.max()) if len(dense_acts) and dense_acts.max() > 0 else 1.0
    cands: List[Tuple[float, float, float, str, str]] = []   # x, y, salience, family, src
    cand_node: List[int] = []                # dense node list index or -1
    gids_set = set(gids)
    for u in sorted(anchors_u):
        a = anchors_u[u]
        x, y = float(a[0]), float(a[1])
        if u not in gids_set:
            continue
        if math.hypot(x - centroid[0], y - centroid[1]) > core_r:
            continue
        s = g.sigs.get(u)
        fam = _sig_family(s)
        cands.append((x, y, _FAMILY_PRIORITY[fam], fam, "graph"))
        cand_node.append(-1)
    p90_act = (float(np.percentile(dense_acts[dense_core_mask], 90))
               if len(dense_acts) and dense_core_mask.any() else None)
    for k, n in enumerate(nodes):
        if len(dense_core_mask) and not dense_core_mask[k]:
            continue
        act = float(dense_acts[k])
        fam = "peak" if (p90_act is not None and act >= p90_act) else "sample"
        sal = _FAMILY_PRIORITY[fam] - 3.0 + 1.0 + act / act_scale   # dense vs graph
        cands.append((float(n.x), float(n.y), sal, fam, "dense"))
        cand_node.append(k)
    #: [v2.2] higher-tier side-car detections become candidates too (where
    #: appropriate: only inside the active object core).
    for u, (sx, sy) in zip(side_ids, side_pts):
        if math.hypot(float(sx) - centroid[0], float(sy) - centroid[1]) > core_r:
            continue
        s = g.sigs.get(int(u))
        if s is None:
            continue
        fam = _sig_family(s)
        cands.append((float(sx), float(sy), _FAMILY_PRIORITY[fam], fam,
                      "sidecar"))
        cand_node.append(-1)
    if len(cands) < PLACE_MIN:
        raise ValueError("view %r has only %d in-core candidates (< %d)"
                         % (view_id, len(cands), PLACE_MIN))

    #: [Commit D/F17] tracked-lane temporal frame prior: (xy (N,2),
    #: phi (N,)) of the PREVIOUS map's places.  Malformed -> ignored.
    _prior_xy = _prior_phi = None
    if frame_prior is not None:
        try:
            _pxy = np.asarray(frame_prior[0], dtype=np.float64).reshape(-1, 2)
            _pph = np.asarray(frame_prior[1], dtype=np.float64).reshape(-1)
            if len(_pxy) and len(_pxy) == len(_pph) and np.isfinite(_pxy).all() \
                    and np.isfinite(_pph).all():
                _prior_xy, _prior_phi = _pxy, _pph
        except Exception:
            _prior_xy = _prior_phi = None

    # --- non-redundant salience selection ----------------------------------
    #: [Build A2] rotation-covariant deterministic tie-break: identical
    #: salience is ordered by object-centered radius, then angle relative to
    #: the moment principal axis (invariant under a 90 deg turn), never by
    #: raster y/x order which changed the selected subset under rotation.
    def _seed_key(c: Tuple[float, float, float, str, str]):
        dx, dy = c[0] - float(centroid[0]), c[1] - float(centroid[1])
        rr = math.hypot(dx, dy)
        ra = (math.atan2(dy, dx) - seed_orientation) % TWO_PI
        return (-round(c[2], 9), round(rr, 6), round(ra, 6),
                c[3], c[4])

    order_c = sorted(range(len(cands)),
                     key=lambda j: _seed_key(cands[j]))
    cands = [cands[j] for j in order_c]
    cand_node = [cand_node[j] for j in order_c]
    xs = np.asarray([c[0] for c in cands])
    ys = np.asarray([c[1] for c in cands])
    n = len(cands)
    accepted: List[int] = []
    acc_xy: List[Tuple[float, float]] = []

    def _far_enough(i: int, sep: float) -> bool:
        if not acc_xy:
            return True
        d = np.hypot(np.asarray([a[0] for a in acc_xy]) - xs[i],
                     np.asarray([a[1] for a in acc_xy]) - ys[i])
        return bool(d.min() >= sep)

    want = int(min(max(target, PLACE_MIN), PLACE_MAX))

    # Use the same rotation-aligned site selection regardless of whether the
    # border classifier supplied a pixel frame. Sites select measured
    # candidates only; the anchor frame is used when the border abstains.
    #: [Commit B/F1] per-site search within ~1 lattice spacing, ranked
    #: by (family priority, activity, distance): landmarks win over a
    #: nearby sample instead of the blind nearest-to-site pass seating
    #: whatever happened to be closest.  Minimum separation is enforced
    #: against already-accepted places; empty sites are SKIPPED so the
    #: MIN_SEP ladder below fills them.  (The previous ranking block --
    #: dense_ids/grid_key/selective-clip blend -- was dead: computed
    #: every build, consulted by nothing.)
    def _cand_activity(i):
        k = cand_node[i]
        return float(dense_acts[k] / act_scale) if k >= 0 else 1.0

    pool = np.arange(n, dtype=np.int64)
    spacing = math.sqrt(math.pi / (want * GRID_SITE_FACTOR)) * core_r
    if spacing > 1e-6:
        ca, sa = math.cos(seed_orientation), math.sin(seed_orientation)
        limit = int(math.ceil(core_r / spacing))
        sites = sorted((i*i + j*j, i, j)
                       for i in range(-limit, limit + 1)
                       for j in range(-limit, limit + 1)
                       if (i*i + j*j) * spacing**2 <= core_r**2 + 1e-9)
        available = np.ones(len(pool), dtype=bool)
        _site_sep = MIN_SEP_LADDER[0] * support_r
        for _, i, j in sites:
            if len(accepted) >= want or not available.any():
                break
            sx = centroid[0] + spacing * (i * ca - j * sa)
            sy = centroid[1] + spacing * (i * sa + j * ca)
            dist = np.where(available, np.hypot(xs[pool] - sx, ys[pool] - sy), np.inf)
            _idxs = np.flatnonzero(dist <= spacing)
            if not len(_idxs):
                continue  # empty site: the ladder below fills it
            _ranked = sorted(
                _idxs,
                key=lambda kk: (-_FAMILY_PRIORITY[cands[int(pool[kk])][3]],
                                -_cand_activity(int(pool[kk])),
                                float(dist[kk]), int(pool[kk])))
            _picked = None
            for _kk in _ranked:
                _ci = int(pool[int(_kk)])
                if _far_enough(_ci, _site_sep):
                    _picked = (_kk, _ci)
                    break
            if _picked is None:
                continue
            _k, ci = _picked
            available[int(_k)] = False
            accepted.append(ci)
            acc_xy.append((xs[ci], ys[ci]))
    taken = set(accepted)
    for step in MIN_SEP_LADDER:
        for i in range(n):
            if len(accepted) >= want:
                break
            if i not in taken and _far_enough(i, step * support_r):
                taken.add(i)
                accepted.append(i)
                acc_xy.append((xs[i], ys[i]))
    #: coverage repair: greedily add the candidate covering the most still-
    #: uncovered active anchors until COVERAGE_GATE or no progress (relaxed
    #: separation).  Distances are precomputed once -- active x candidates.
    if len(active):
        D = np.hypot(active[:, None, 0] - xs[None, :],
                     active[:, None, 1] - ys[None, :])       # (A, N)
        near_act = D <= support_r                            # bool (A, N)
        covered = (near_act[:, np.asarray(accepted, dtype=np.int64)].any(axis=1)
                   if accepted else np.zeros(len(active), dtype=bool))
        repair_sep = MIN_SEP_RELAXED_FRAC * support_r
        taken = set(accepted)
        while covered.mean() < COVERAGE_GATE and len(accepted) < PLACE_MAX:
            gains = (near_act & (~covered)[:, None]).sum(axis=0).astype(np.float64)
            ok = np.ones(n, dtype=bool)
            if taken:
                ok[list(taken)] = False
                ax = np.asarray([a[0] for a in acc_xy])
                ay = np.asarray([a[1] for a in acc_xy])
                sep_ok = np.min(np.hypot(xs[None, :] - ax[:, None],
                                         ys[None, :] - ay[:, None]), axis=0) >= repair_sep
                ok &= sep_ok
            gains[~ok] = -1.0
            best = int(np.argmax(gains))
            if gains[best] <= 0.0:
                break
            accepted.append(best)
            acc_xy.append((xs[best], ys[best]))
            taken.add(best)
            covered = covered | near_act[:, best]

    #: [Commit B/F8] re-check PLACE_MIN against ACCEPTED places (the
    #: raw-candidate check above cannot see a degenerate core /
    #: separation collapse that accepts almost nothing).
    if len(accepted) < PLACE_MIN:
        raise ValueError("view %r selection accepted only %d places (< %d)"
                         % (view_id, len(accepted), PLACE_MIN))

    # --- contracts ----------------------------------------------------------
    places: List[Place] = []
    reads: List[PlaceReadouts] = []
    gh, gw = grey.shape
    for idx, i in enumerate(accepted):
        x, y = xs[i], ys[i]
        fam = cands[i][3]
        r_norm = float(math.hypot(x - centroid[0], y - centroid[1]) / extent)
        #: [AUDIT 3 / v2 frame_mode] radial (default) or polarity-gated at
        #: every radius (opt-in ablation; polarity is noisy on smooth patches)
        polarity, coherence = _polarity_and_coherence(gx, gy, x, y, support_r)
        if frame_mode == "polarity_gated":
            phi = (float(polarity) % TWO_PI if
                   (polarity is not None
                    and coherence >= POLARITY_COHERENCE_MIN)
                   else _directed_frame(x, y, float(centroid[0]),
                                        float(centroid[1]), r_norm=r_norm,
                                        polarity=polarity,
                                        coherence=coherence))
        else:
            phi = _directed_frame(x, y, float(centroid[0]),
                                  float(centroid[1]), r_norm=r_norm,
                                  polarity=polarity, coherence=coherence)
        #: [Commit D/F17] temporal frame prior (tracked lane): blend the
        #: measured frame with the previous map's frame at the nearest
        #: prior anchor (within half a support).  Prior weight grows as
        #: measured coherence falls (0.5*(1-coh)): confident local
        #: structure wins, weak structure inherits last frame's axis
        #: instead of jittering.  Antipodal cancellation keeps measured.
        if _prior_xy is not None:
            _pd = np.hypot(_prior_xy[:, 0] - x, _prior_xy[:, 1] - y)
            _pk = int(np.argmin(_pd))
            if float(_pd[_pk]) <= 0.5 * float(support_r):
                _coh_c = min(max(float(coherence or 0.0), 0.0), 1.0) \
                    if coherence is not None else 0.0
                _w_pr = 0.5 * (1.0 - _coh_c)
                _vx = (1.0 - _w_pr) * math.cos(phi) + _w_pr * math.cos(float(_prior_phi[_pk]))
                _vy = (1.0 - _w_pr) * math.sin(phi) + _w_pr * math.sin(float(_prior_phi[_pk]))
                if math.hypot(_vx, _vy) > 0.05:
                    phi = math.atan2(_vy, _vx) % TWO_PI
        #: scale-normalized curvature of the supporting structure at the anchor
        #: (mean Hessian principal response x extent; dimensionless, bounded).
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        #: [v2.1] REAL signed isophote curvature (replaces the Laplacian
        #: trace, which mixed edge contrast/width with curvature):
        #:   kappa = -(gy^2*gxx - 2*gx*gy*gxy + gx^2*gyy) / |grad|^3
        #: gated to 0.0 where gradient magnitude or local coherence is below
        #: the floor, scaled by support_r [Commit B/F14: was the view
        #: extent], soft-saturated instead of hard-clipped [F16].
        #: Distinguishes convex/concave contour bends; same sign on a
        #: C-curve, opposite sign on an S-curve.
        #: [Commit B/F16] noise-calibrated gradient floor: the flat
        #: constant 0.5/255 sits below smoothed-gradient noise at
        #: support 8 (p95 ~0.010-0.025) and mildly above it at support
        #: 32 (p95 ~0.0007-0.002); scale as (32/support_r)^2 from the
        #: support-32 anchor, capped at 0.02.
        _grad_min_cal = min(0.02, CURVATURE_GRAD_MIN
                            * max(1.0, (32.0 / max(float(support_r),
                                                   1e-6)) ** 2))
        curv_norm = isophote_curvature(
            float(gx[iy, ix]), float(gy[iy, ix]),
            float(gxx_map[iy, ix]), float(gxy_map[iy, ix]),
            float(gyy_map[iy, ix]), float(coherence), float(support_r),
            grad_min=_grad_min_cal)
        pid = "%s:p%03d" % (view_id, idx)
        near_ids = [gids[k] for k in np.flatnonzero(
            _near_mask(graph_pts, x, y, support_r))]
        if side_pts is not None and len(side_pts) and side_ids:
            near_ids.extend(u for u, k in zip(side_ids,
                                             _near_mask(side_pts, x, y,
                                                        support_r)) if k)
        _flags = _graph_flags(g, near_ids, flag_mode=boundary_flag_mode,
                              place_xy=(float(x), float(y)),
                              support_r=support_r)
        fw = _place_figure_weight(fig_map, uniform_border, x, y,
                                   support_r, _flags["border_own"],
                                   interior_map=interior_map,
                                   border_own_vec=_flags.get(
                                       "border_own_vec", (0.0, 0.0)),
                                   centroid=(float(centroid[0]),
                                             float(centroid[1])))
        #: [audit 1B] theta is the OBJECT-CENTERED angle everywhere; only
        #: frame_angle may fall back to gradient polarity near the centroid.
        #: Overwriting theta with phi there corrupted STRUCTURE's
        #: (cos theta, sin theta) plus radial_layout/bilateral_symmetry.
        dx_c, dy_c = x - float(centroid[0]), y - float(centroid[1])
        if dx_c == 0.0 and dy_c == 0.0:
            theta = phi                        #: exact-centre degenerate
        else:
            theta = math.atan2(dy_c, dx_c) % TWO_PI
        #: [Part 3] edge_flags were populated only on the deleted v2
        #: path; v1 places carry none (continuity derives its typed
        #: flags from landmark families instead).
        edge_flags = tuple()
        place = Place(place_id=pid, view_id=view_id, object_id=object_id,
                      landmark=fam, anchor=(x, y),
                      centroid=(float(centroid[0]), float(centroid[1])),
                      extent=extent, frame_angle=phi, r_norm=r_norm,
                      theta=theta, curvature_norm=curv_norm,
                      n_rings=N_RINGS, n_sectors=N_SECTORS,
                      figure_weight=fw, edge_flags=edge_flags,
                      border_own_vec=tuple(_flags.get(
                          "border_own_vec", (0.0, 0.0))))
        reads.append(_readouts_for(
            place=place, grey=grey, grad_mag=grad_mag,
            L=L_map, A=A_map, B=B_map, act_map=act_map,
            g=g, gids=gids, nodes=nodes, graph_pts=graph_pts,
            dense_pts=dense_pts, support_r=support_r, pool_mode=pool_mode,
            coarse_L=coarse_L, coarse_chroma=coarse_chroma,
            side_ids=side_ids, side_pts=side_pts,
            gx=gx, gy=gy,
            shade_grad=(_shade_gx, _shade_gy), shade_floor=_shade_floor,
            #: [Part 4 extended] Lab-opponent gradients (o1=A, o2=B)
            #: + smoothed-grey Hessian fields for the BOUNDARY/
            #: STRUCTURE modules (computed once per view).
            chroma_grad=(_gx_a_map, _gy_a_map, _gx_b_map, _gy_b_map),
            #: [S2.2-6] matched-units log-opponent gradients for
            #: the BOUNDARY[47] log-ratio (v3 vec[17] formulation).
            logopp_grad=(_gx_o1, _gy_o1, _gx_o2, _gy_o2),
            hess=(gxx_map, gxy_map, gyy_map),
            raw_lab=(raw_L, raw_A, raw_B),
            valid=valid, valid_col=valid_col,
            boundary_orient_mode=boundary_orient_mode,
            boundary_flag_mode=boundary_flag_mode,
            surface_lum_only=surface_lum_only,
            structure_mode=structure_mode,
            canonical_orientation=canonical_orientation,
            precomputed_flags=_flags))
        places.append(place)
    return PlaceMap(view_id=view_id, object_id=object_id,
                    centroid=(float(centroid[0]), float(centroid[1])),
                    extent=extent, support_radius=support_r,
                    places=tuple(places), readouts=tuple(reads),
                    colour_constancy=effective_constancy,
                    frame_origin=_frame_origin,
                    frame_anisotropy=float(_frame_aniso),
                    border_uniform=bool(uniform_border))


def build_foveated_place_map(path: str, *, view_id: str, object_id: str,
                             region: Sequence[float],
                             target: int = PLACE_TARGET,
                             pool_mode: str = "area",
                             frame_mode: str = "radial",
                             **kwargs: Any) -> PlaceMap:
    """[M70 Pack 1] True WHERE-FIRST foveation (opt-in; default path off).

    Builds the query Place map INSIDE the salience circle by passing
    ``region=(cx, cy, extent)`` down to :func:`build_place_map`, so graph
    anchors, dense-field nodes, side-car detections AND ``object_frame``
    are restricted at BUILD time.  This is strictly stronger than filtering
    an already-built full-frame PlaceMap afterwards (``circle_geometry``),
    which can only drop Places -- it cannot un-spend the full-frame build,
    and its frame statistics were already computed over the whole object.

    ``region`` follows the fovea contract: disk of radius ``extent / 2``
    around ``(cx, cy)``; validated fail-closed here so a malformed circle
    never reaches the builder.
    """
    if region is None:
        raise ValueError(
            "build_foveated_place_map requires region=(cx, cy, extent); "
            "omit this helper (use build_place_map) for the full frame")
    reg = tuple(float(v) for v in region)
    if len(reg) != 3:
        raise ValueError("region must be (cx, cy, extent), got %r" % (region,))
    cx, cy, ext = reg
    if not (math.isfinite(cx) and math.isfinite(cy)
            and math.isfinite(ext) and ext > 0.0):
        raise ValueError("region must be finite with extent > 0, got %r"
                         % (region,))
    return build_place_map(path, view_id=view_id, object_id=object_id,
                           target=target, region=reg,
                           pool_mode=pool_mode, frame_mode=frame_mode,
                           **kwargs)
