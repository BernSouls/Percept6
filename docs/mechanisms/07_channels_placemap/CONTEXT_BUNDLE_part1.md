# CONTEXT BUNDLE — 07_channels_placemap

HEAD: 8136918f62745da7a17e2be1d1d41af8fc34cb67  (commit date 2027-01-02)

## Owned files (primary ownership)

- `channels_placemap/__init__.py` (0 lines)
- `channels_placemap/continuity.py` (2240 lines)
- `channels_placemap/geometry.py` (103 lines)
- `channels_placemap/placemap.py` (902 lines)
- `channels_placemap/placemap_frame.py` (422 lines)
- `channels_placemap/placemap_readouts.py` (1713 lines)
- `channels_placemap/placemap_v2_precompute.py` (593 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:channels_placemap/__init__.py`
- block 3: `owned:channels_placemap/continuity.py`
- block 4: `owned:channels_placemap/geometry.py`
- block 5: `owned:channels_placemap/placemap.py`
- block 6: `owned:channels_placemap/placemap_frame.py`
- block 7: `owned:channels_placemap/placemap_readouts.py`
- block 8: `owned:channels_placemap/placemap_v2_precompute.py`
- block 9: `ext:contracts/contracts.py:CHANNELS`
- block 10: `ext:contracts/contracts.py:COLOUR_CONSTANCY_MODES`
- block 11: `ext:contracts/contracts.py:ChannelGeometry`
- block 12: `ext:contracts/contracts.py:GeometryEdge`
- block 13: `ext:contracts/contracts.py:KERNEL_MODE`
- block 14: `ext:contracts/contracts.py:KERNEL_MODES`
- block 15: `ext:contracts/contracts.py:Place`
- block 16: `ext:contracts/contracts.py:PlaceMap`
- block 17: `ext:contracts/contracts.py:PlaceReadouts`
- block 18: `ext:contracts/contracts.py:READOUT_DIMS`
- block 19: `ext:contracts/contracts.py:READOUT_SCALES`
- block 20: `ext:contracts/contracts.py:READOUT_TEMPERATURE`
- block 21: `ext:contracts/contracts.py:STRUCTURE_SYM_SLOTS`
- block 22: `ext:contracts/registries.py:ABSENT`
- block 23: `ext:fixed_features/filters.py:BT709_Y`
- block 24: `ext:fixed_features/filters.py:M_srgb_to_xyz`
- block 25: `ext:fixed_features/filters.py:compute_opponent_retinex`
- block 26: `ext:fixed_features/filters.py:linear_grey`
- block 27: `ext:fixed_features/filters.py:srgb_to_linear`
- block 28: `ext:fixed_features/frontend.py:load_view`
- block 29: `ext:fixed_features/noise_floor.py:measured_floor`
- block 30: `caller:orchestrator/runner.py:12`
- block 31: `caller:orchestrator/runner.py:174`
- block 32: `caller:orchestrator/runner.py:211`
- block 33: `caller:scripts/inspect_channels.py:1`
- block 34: `caller:scripts/inspect_channels.py:33`
- block 35: `caller:scripts/inspect_channels.py:100`
- block 36: `caller:scripts/bench_atoms_latency.py:28`
- block 37: `caller:scripts/bench_atoms_latency.py:85`
- block 38: `caller:scripts/build_atoms_fit.py:46`
- block 39: `caller:scripts/build_atoms_fit.py:173`
- block 40: `caller:scripts/eval_figure_iou.py:54`
- block 41: `caller:scripts/eval_figure_iou.py:128`
- block 42: `caller:scripts/eval_figure_iou.py:281`
- block 43: `caller:scripts/make_xray_z8b.py:21`
- block 44: `caller:scripts/make_xray_z8b.py:403`
- block 45: `caller:scripts/pc_eval_build_f.py:46`
- block 46: `caller:scripts/pc_eval_build_f.py:201`
- block 47: `caller:scripts/pc_eval_build_f.py:240`
- block 48: `caller:scripts/pc_eval_build_h.py:43`
- block 49: `caller:scripts/pc_eval_build_h.py:231`
- block 50: `caller:scripts/pc_eval_build_h.py:275`
- block 51: `caller:scripts/pc_eval_build_i.py:45`
- block 52: `caller:scripts/pc_eval_build_i.py:558`
- block 53: `caller:scripts/pc_eval_video.py:41`
- block 54: `caller:scripts/pc_eval_video.py:382`
- block 55: `caller:scripts/pc_eval_video.py:532`
- block 56: `caller:consensus/consensus.py:9`
- block 57: `caller:consensus/consensus.py:68`
- block 58: `caller:consensus/consensus.py:741`
- block 59: `caller:diagnostics_eval/evaluation.py:22`
- block 60: `caller:diagnostics_eval/evaluation.py:425`
- block 61: `caller:docs/tensor_frame_eval_harness.py:1`
- block 62: `caller:figure/figure.py:93`
- block 63: `caller:figure/figure.py:1042`
- block 64: `caller:figure/figure.py:1115`
- block 65: `caller:learned_atoms/v3_basis.py:1`
- block 66: `caller:learned_atoms/v3_basis.py:387`
- block 67: `caller:learned_atoms/v3_basis.py:417`
- block 68: `caller:motion_ego_rigidity/tracking_view.py:100`
- block 69: `caller:motion_ego_rigidity/tracking_view.py:293`
- block 70: `caller:similarity_scoring/correspondence.py:15`
- block 71: `caller:similarity_scoring/correspondence.py:737`
- block 72: `caller:similarity_scoring/correspondence_assign.py:7`
- block 73: `caller:similarity_scoring/correspondence_proposals.py:7`
- block 74: `caller:similarity_scoring/correspondence_proposals.py:211`
- block 75: `caller:similarity_scoring/correspondence_refine.py:6`
- block 76: `caller:similarity_scoring/correspondence_score.py:6`
- block 77: `caller:similarity_scoring/correspondence_score.py:132`
- block 78: `caller:similarity_scoring/correspondence_score.py:241`
- block 79: `caller:similarity_scoring/recognition.py:1`
- block 80: `caller:similarity_scoring/recognition.py:41`
- block 81: `caller:similarity_scoring/retrieval.py:347`
- block 82: `__PINS__`

### `channels_placemap/__init__.py:1-0`

```python

```

### `channels_placemap/continuity.py:1-2240`

```python
"""[M70 / Item 3] Four channel continuity graphs over identical Place IDs.

Replaces placement_join's uniform 12-NN channel graphs (and their mod-pi /
floor(distance) frame bugs) with four TYPED, channel-specific continuity
geometries built over one view's shared Place map:

  BOUNDARY  contour_collinear / contour_cocircular / corner_turn /
            junction_link / parallel_edge -- weights decay continuously
            with gap length and implied turning angle.
  COLOUR    colour_smooth / colour_continues (which opponent chromaticity
            continues along the chord) / contrast_step (signed a*, b* jump).
  SURFACE   texture_consistent / shading_continuity (axial normal agreement)
            / fold_step / texture_boundary (graded roughness/activity steps).
  STRUCTURE part_offset (long-range normalized offsets) / radial_layout /
            bilateral_symmetry.

Every edge obeys the Directed Frame Rule: ``bearing`` is the signed mod-2pi
bearing of b measured in a's directed frame; ``distance`` is the continuous
normalized gap |pb-pa|/extent (never floored).  [M3] the ``scale_ratio``
field was REMOVED: within one map every Place shares the support, so the
"cross-map" formula could only ever emit a dead 0.0 -- a real cross-map
scale term belongs to a future cross-map matcher, not here.  The four kind
vocabularies are pairwise disjoint (the distinct-typed-edges gate), and every
graph carries exactly the map's Place IDs (``contracts.assert_shared_place_ids``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
from contracts.contracts import CHANNELS, KERNEL_MODE, KERNEL_MODES, READOUT_TEMPERATURE, STRUCTURE_SYM_SLOTS, ChannelGeometry, GeometryEdge, PlaceMap, PlaceReadouts
#: [Commit G2/F31] shared public geometry helpers (bodies live in
#: channels_placemap/geometry.py; private aliases kept for callers/tests)
from channels_placemap.geometry import normed_readouts as _normed
from channels_placemap.geometry import structure_tensor_stats
from channels_placemap.geometry import wrap_angle as _wrap
from channels_placemap.geometry import wrap_signed_pi as _wrap_signed_pi

#: [Commit F/F9] joint-valid agreement coverage floor: a pair whose
#: jointly-valid feature dims fall below BOTH the absolute count
#: and the fraction abstains (agreement 0.0) instead of averaging a
#: handful of possibly coincidental dims into a confident score.
JOINT_VALID_MIN_FRAC = 0.25
JOINT_VALID_MIN_DIMS = 3

TWO_PI = 2.0 * math.pi

#: [v2.1] absolute physical minimums for step decisions (Lab units and
#: activity/roughness units).  The view-internal 75th percentile is kept
#: only as an adaptive upper part; these floors stop a uniform object from
#: turning sensor noise into a full-strength step kind.
COLOUR_STEP_MIN_LAB: float = 8.0
SURFACE_ROUGH_STEP_MIN: float = 0.10
SURFACE_ACT_STEP_MIN: float = 0.05
#: [Build O audit] v2 step floors are the PURE absolute thresholds (no
#: p75 replacement -- see the v2 branch below), so they must sit inside
#: the measured v2 log-DoG difference distribution.  Measured on cached
#: ETH-80 v2 maps: |dRough| med 0.052 / p75 0.099 (the shared 0.10 sits
#: at p75 -- kept), but |dAct| med 0.175 / p75 0.34, so the shared 0.05
#: floor fired on 82% of pairs at saturated strength (1-exp(-d/thr)~1),
#: debasing the activity-step signal.  Act gets a v2-specific floor in
#: the measured bulk; v1 constants and the v1 adaptive branch unchanged.
#: [v2.1] curvature magnitude below which a bend sign is not asserted.
_COLOUR_ANCHOR: slice = slice(51, 54)
CURV_MIN: float = 0.05
#: [v2.1] minimum gradient coherence for contour / parallel / cocircular
#: edges (flat patches with gx = gy = 0 never collide at tang = pi/2).
TANGENT_COH_MIN: float = 0.05
#: [Commit F25] noise-calibrated ABSOLUTE energy floors for the pooled
#: Di Zenzo tangent/coherence claims (were 1e-12 on raw sums, which any
#: noise passes).  Calibrated 2026-12-31 on flat gray+-1/+-3 noise vs
#: chart/cat1 places: pooled mean summed energy (tr/npix) flat p99
#: <= 2.9e-6 vs chart p1 7.5e-5 / cat1 p1 6.6e-4 -- the 1e-5 floor sits
#: in the >25x gap (~2e-3 RMS per gradient pair, mirroring
#: F9_LUM_MEAN_MAG_MIN).  The anchor-pixel gate likewise.
#: TANGENT_COH_MIN=0.05 is KEPT: with the energy floors flat places
#: claim no coherence at all, while chart pooled coh p5=0.19 and
#: cat1 p1=0.31 show raising it would only cost real recall.
F25_TENSOR_E_MIN: float = 1e-5
F25_ANCHOR_MAG2_MIN: float = 4e-6
#: [Commit F25] per-view low-quartile MAD noise floor: sigma_e is the
#: mean summed pixel energy over the frame's lowest-energy quartile;
#: a place is FLAT when its pooled mean energy is at/below
#: max(F25_TENSOR_E_MIN, F25_MAD_MULT * sigma_e).  Flat places claim
#: no tangent coherence and both-flat pairs emit no edges.  The
#: conditional clause fired: after F9 + the absolute floors above,
#: flat gray+-3 still emitted ~1190 edges/channel (absence-agreement
#: agr ~0.89 + flag cues on noise); on views whose sensor noise
#: exceeds the absolute floor the MAD term is what silences them.
#: The MAD term is CEILINGED at F25_MAD_E_CEIL: energetic uniform
#: texture (E ~ 1e-3+) is signal by energy level and must never be
#: silenced by a relative floor -- only noise-level places qualify.
F25_MAD_MULT: float = 4.0
F25_MAD_E_CEIL: float = 3e-4
#: [v2.2] mutual tangent alignment: a V-shape (e.g. +-30 deg about the
#: chord) passes per-endpoint chord alignment but fails mutual alignment.
COLLINEAR_TURN_MAX: float = math.radians(35.0)
#: [Build A3] bounded flag trigger for the graded-presence encoding.
#: Lowered from 0.30 to 0.20 so a single soft detection (1 - exp(-0.25) =
#: 0.221) is never silently dropped while still rejecting zero.
#: [Commit E/F21] chord-geometry border-ownership test (see
#: _emit_boundary).  Measured on synthetic border geometry (crossing
#: pairs pass, along-border pairs reject; tests/test_commitE_*):
#: ENABLED with per-pair scalar fallback for vector-less places.
#: Set False to restore the legacy scalar-sign test everywhere.
BORDER_OWN_CHORD_TEST: bool = True

FLAG_PRESENT_MIN: float = 0.20
#: [Build A3] hybrid edge graph: dense local spatial neighbours plus sparse
#: typed long-range links to feature-similar Places (not O(n^2) all-pairs).
LOCAL_K: int = 12
LONG_RANGE_K: int = 8
#: [v2.2] STRUCTURE distance bands (gap / extent) so long-range part_offset
#: edges (>= 0.5 extent) survive TOP_K by reserving slots per band.
STRUCTURE_BANDS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.25), (0.25, 0.50), (0.50, float("inf")))
STRUCTURE_BAND_MIN: int = 2

KINDS_BY_CHANNEL: Dict[str, Tuple[str, ...]] = {
    "BOUNDARY": ("contour_collinear", "contour_cocircular", "corner_turn",
                 "junction_link", "parallel_edge", "termination",
                 "amodal_link", "border_ownership"),
    "COLOUR": ("colour_smooth", "colour_continues", "contrast_step"),
    "SURFACE": ("texture_consistent", "shading_continuity", "fold_step",
                "texture_boundary", "surface_fold"),
    "STRUCTURE": ("part_offset", "radial_layout", "bilateral_symmetry",
                  "adjacency", "containment"),
}
#: [AUDIT 4] kind -> compatibility family: two typed edges correspond when
#: their kinds are equal OR sit in the same family (contour edges may pair
#: with parallel/cocircular continuations; a step never pairs with a smooth).
#: [v2.1] weak duplicate ``symmetry_axis`` removed from BOUNDARY so the one
#: bilateral symmetry cue lives ONLY in STRUCTURE (never double-counted).
KIND_FAMILY: Dict[str, str] = {
    "contour_collinear": "contour", "contour_cocircular": "contour",
    "parallel_edge": "contour", "termination": "contour",
    "amodal_link": "occlusion", "border_ownership": "ownership",
    "corner_turn": "vertex", "junction_link": "vertex",
    "colour_smooth": "uniform", "colour_continues": "uniform",
    "contrast_step": "step",
    "texture_consistent": "planar", "shading_continuity": "planar",
    "fold_step": "discontinuity", "texture_boundary": "discontinuity",
    "surface_fold": "discontinuity",
    "radial_layout": "layout", "part_offset": "layout",
    "adjacency": "layout", "containment": "layout",
    "bilateral_symmetry": "mirror",
}
#: [v2 / section 4.4] SOFT typed edge-kind compatibility in [0, 1].
#: Same kind = 1.0; same family = 0.8 (two ways of expressing one physical
#: relation); cross-family affinities are fixed PHYSICAL-GEOMETRY grades
#: (never a learned classifier): contour<->vertex 0.4,
#: uniform<->step 0.1, planar<->discontinuity 0.15, layout<->mirror 0.6,
#: and 0.0 for the remaining physically unrelated pairs.
KIND_SOFT_SAME_FAMILY: float = 0.8
_FAMILY_AFFINITY: Dict[Tuple[str, str], float] = {
    ("contour", "vertex"): 0.4,
    ("contour", "occlusion"): 0.6, ("contour", "ownership"): 0.5,
    ("occlusion", "vertex"): 0.5, ("occlusion", "ownership"): 0.6,
    ("uniform", "step"): 0.1, ("planar", "discontinuity"): 0.15,
    ("layout", "mirror"): 0.6,
}


def kind_affinity(kind_a: str, kind_b: str) -> float:
    """Graded physical compatibility of two typed edge kinds, [0, 1]."""
    if kind_a == kind_b:
        return 1.0
    fa, fb = KIND_FAMILY.get(kind_a), KIND_FAMILY.get(kind_b)
    if fa is None or fb is None:
        return 0.0
    if fa == fb:
        return KIND_SOFT_SAME_FAMILY
    return float(_FAMILY_AFFINITY.get((fa, fb),
                                      _FAMILY_AFFINITY.get((fb, fa), 0.0)))


#: per-place outgoing cap (channel-scored -- NOT a uniform k-NN).
TOP_K: int = 8
W_MIN: float = 0.05
#: designation + sampling for the cross-view discrimination gate.
DISC_SAMPLES: int = 40
DISC_RANDOMS: int = 10
#: [AUDIT 5] STRUCTURE (r_norm, theta) is EXCLUDED from the discrimination
#: verdict: the positives are designated by exactly those object-centered
#: coordinates, so scoring with STRUCTURE would be circular.  The other three
#: separable channels carry the test.
EVAL_CHANNELS: Tuple[str, ...] = ("BOUNDARY", "COLOUR", "SURFACE")
#: step-branch thresholds are the pairwise 75th percentile of the view
#: (deterministic, view-internal -- not a tuned constant).
STEP_PERCENTILE: float = 75.0


def _axial_diff(a: float, b: float) -> float:
    """Axial (mod pi) distance between two orientations, in [0, pi/2]."""
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _pooled_tensor_coherence(gx_l, gy_l, gx_o1, gy_o1, gx_o2, gy_o2,
                             x, y, support_r):
    """[Part 2C-GEO] pooled support-disk Di Zenzo orientation/coherence
    at (x, y): the structure tensor is formed from the OUTER PRODUCT
    sums over the anchor's support disk (all four channels), never
    from a single pixel.  A single-pixel tensor is rank-1 (coherence
    identically 1) and its tangent follows whichever channel's
    gradient happens to dominate at that pixel; pooling makes the
    estimate a property of the neighborhood.

    Returns (tangent_ax, coherence, mean_energy): tangent is the
    dominant gradient direction + pi/2 (mod pi); coherence is the
    pooled (lam_max - lam_min) / (lam_max + lam_min); mean_energy is
    the summed tensor trace per disk pixel (always reported).
    [Commit F25] below F25_TENSOR_E_MIN the tensor abstains
    ((0.0, 0.0, mean_energy)) -- the former 1e-12 raw-sum floor let
    pure noise claim a random tangent with random coherence.

    [1A.2 restore] deleted by 4455453 with the v2 descriptor (the
    pooled computation had been gated inside ``descriptor_version
    == "v2"``); restored verbatim on the sole v1 path."""
    h, w = gx_l.shape
    ix = int(round(float(x)))
    iy = int(round(float(y)))
    r = max(1.0, float(support_r))
    x0, x1 = max(0, int(ix - r)), min(w, int(ix + r) + 1)
    y0, y1 = max(0, int(iy - r)), min(h, int(iy + r) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0, 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (xx - float(x)) ** 2 + (yy - float(y)) ** 2 <= r * r
    if not m.any():
        return 0.0, 0.0, 0.0
    jxx = jyy = jxy = 0.0
    for _gx, _gy in ((gx_l, gy_l), (gx_o1, gy_o1), (gx_o2, gy_o2)):
        vx = np.asarray(_gx[y0:y1, x0:x1], dtype=np.float64)[m]
        vy = np.asarray(_gy[y0:y1, x0:x1], dtype=np.float64)[m]
        jxx += float((vx * vx).sum()); jyy += float((vy * vy).sum())
        jxy += float((vx * vy).sum())
    tr = jxx + jyy
    mean_e = tr / max(int(m.sum()), 1)
    if mean_e < F25_TENSOR_E_MIN:
        return 0.0, 0.0, float(mean_e)
    #: [Commit G2/F33] shared Di Zenzo tail (identical expressions)
    _tr2, _disc, coh, ang = structure_tensor_stats(jxx, jyy, jxy)
    return float((ang + math.pi / 2.0) % math.pi), coh, float(mean_e)


def _agr(z: np.ndarray, i: int, j: int, temp: float = 1.0,
         kernel_mode: str = KERNEL_MODE,
         abstain: Optional[np.ndarray] = None,
         valid_rows: Optional[np.ndarray] = None) -> float:
    """Readout agreement in (0, 1].

    ``kernel_mode`` (default ``per_dim``): ``mean_d exp(-dz_d^2 / T)`` --
    one outlier dimension can no longer collapse the whole channel to 0
    (identical to variable_similarity's fixed kernel).  ``legacy``:
    ``exp(-mean_d dz_d^2 / T)``, kept for ablation / old-number comparison.

    [Build F3 / #2] ``abstain`` (v2 COLOUR rows with ``colour[7] > 0.5``):
    an abstained endpoint carries NO colour measurement -- agreement is
    neutral 0.0 (never a fabricated 1.0 "match" of two zero rows), and
    the caller (edge weight) collapses to zero weight.  The mean is over
    non-abstained rows only in any caller-side aggregation.

    [Commit F/F9] ``valid_rows`` ([n x full-width] bool, aligned
    with ``z`` BEFORE feature slicing) restricts the kernel mean to
    JOINTLY VALID feature dims (see dim_agreement); below the
    coverage floor the pair abstains (0.0) -- two all-invalid
    places never score as a perfect match on their shared sentinel
    zeros (Test Gap #2).  ``valid_rows=None`` keeps the legacy
    all-dims behaviour bit-identical.
    """
    if abstain is not None and len(abstain) > max(i, j) and (
            bool(abstain[i]) or bool(abstain[j])):
        return 0.0
    #: [Part 2C-IND] feature-dim slicing at the agreement source
    #: (covers every _agr caller: photo_c, _emit_* agreements).
    #: The column width identifies the channel/version; rows already
    #: at feature width (or synthetic/test rows of any other width)
    #: pass through untouched.
    # [Speedup Step 3] slice ROWS i/j only (was: whole-matrix slice
    # per pair, 136k calls).  Validity rows take the SAME feature
    #: slicing as z (full-width masks in, feature-width masks out);
    # the legacy float64 round-trip before `> 0` is value-identical
    # for bool/float masks, so rows slice directly.
    _zi = _slice_feature_row(z, i)
    _zj = _slice_feature_row(z, j)
    if valid_rows is None:
        return dim_agreement(_zi, _zj, temp, kernel_mode)
    _vr = np.asarray(valid_rows)
    if _vr.ndim != 2:
        _vi, _vj = _vr[int(i)], _vr[int(j)]
    else:
        _idx = _feature_idx_for_width(int(_vr.shape[1]))
        _vi = _vr[int(i)] if _idx is None else _vr[int(i)][_idx]
        _vj = _vr[int(j)] if _idx is None else _vr[int(j)][_idx]
    return dim_agreement(_zi, _zj, temp, kernel_mode,
                         valid_a=_vi > 0, valid_b=_vj > 0)


_FEAT_IDX_CACHE: Dict[int, Optional[np.ndarray]] = {}


def _feature_idx_for_width(_w: int):
    """[Speedup Step 3] cached feature-column index for a readout
    width (None = pass through unchanged).  _slice_feature_rows
    used to re-scan READOUT_DIMS_V1 + re-import contracts on every
    call -- 136k calls / 10 frames measured, almost all from _agr
    re-slicing the whole matrix per pair.  Same first-match-wins
    width identification, computed once per width."""
    if _w in _FEAT_IDX_CACHE:
        return _FEAT_IDX_CACHE[_w]
    import contracts.contracts as CT
    _idx = None
    for _ch, _d in CT.READOUT_DIMS_V1.items():
        if int(_d) == _w:
            _fd = CT.feature_dims(_ch)
            if len(_fd) != _w:
                _idx = np.asarray(list(_fd), dtype=np.int64)
            break
    _FEAT_IDX_CACHE[_w] = _idx
    return _idx


def _slice_feature_rows(z):
    """[Part 2C-IND] rows of a full-schema normalized matrix sliced
    to contracts.feature_dims for its (channel, version) -- the
    version is identified by matching the width against both schema
    tables; ambiguous/unknown widths pass through unchanged."""
    a = np.asarray(z, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0:
        return a
    _idx = _feature_idx_for_width(int(a.shape[1]))
    if _idx is None:
        return a
    return a[:, _idx]


def _slice_feature_row(z, i):
    """Row i of _slice_feature_rows(z), computed without slicing
    (and copying) the whole matrix -- [Speedup Step 3]."""
    _a = np.asarray(z, dtype=np.float64)
    if _a.ndim != 2:
        return _a[int(i)]
    _idx = _feature_idx_for_width(int(_a.shape[1]))
    _row = _a[int(i)]
    return _row if _idx is None else _row[_idx]


def dim_agreement(a, b, temp: float = 1.0,
                  kernel_mode: str = KERNEL_MODE,
                  valid_a=None, valid_b=None) -> float:
    """[v2.1] ONE agreement kernel for vectors ``a``, ``b`` (already
    scale-normalized).  ``per_dim``: bounded mean of per-dimension
    Gaussians ``mean_d exp(-dz_d^2 / T)``.  ``legacy``: the old
    ``exp(-mean_d dz_d^2 / T)``.

    [Commit F/F9] ``valid_a``/``valid_b`` (bool per-dim masks aligned
    with ``a``/``b``) restrict the mean to JOINTLY VALID dims and
    abstain (0.0) below the coverage floor (JOINT_VALID_MIN_DIMS
    absolute AND JOINT_VALID_MIN_FRAC of the compared dims).
    Mismatched-length masks are ignored (defensive legacy path);
    both None keeps the pre-F9 value bit-identical."""
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    # [Speedup Step 3] pure-Python fast path for the overwhelmingly
    # common no-mask 1-D case (68k calls / 10 frames at ~30us of
    # numpy overhead each).  Same kernel, same mean; summation-order
    # differences vs numpy pairwise mean are ~1e-15 on [0,1] values
    # (budget 1e-5).  Masked / non-1D / empty / zero-temp inputs
    # keep the exact numpy path below.
    if valid_a is None and valid_b is None and aa.ndim == 1 \
            and bb.ndim == 1 and aa.shape == bb.shape and aa.size \
            and float(temp) != 0.0:
        _t = float(temp)
        if kernel_mode == "legacy":
            _s = 0.0
            for _x, _y in zip(aa.tolist(), bb.tolist()):
                _d = _x - _y
                _s += _d * _d
            return float(math.exp(-(_s / aa.size) / _t))
        _s = 0.0
        for _x, _y in zip(aa.tolist(), bb.tolist()):
            _d = _x - _y
            _s += math.exp(-(_d * _d) / _t)
        return float(_s / aa.size)
    d2 = (aa - bb) ** 2
    if valid_a is not None or valid_b is not None:
        _va = (np.asarray(valid_a, dtype=bool) if valid_a is not None
               else np.ones(d2.shape, dtype=bool))
        _vb = (np.asarray(valid_b, dtype=bool) if valid_b is not None
               else np.ones(d2.shape, dtype=bool))
        if _va.shape == d2.shape and _vb.shape == d2.shape:
            _joint = _va & _vb
            _need = max(JOINT_VALID_MIN_DIMS,
                        int(math.ceil(JOINT_VALID_MIN_FRAC * d2.size)))
            if int(_joint.sum()) < _need:
                return 0.0
            d2 = d2[_joint]
    t = float(temp)
    if kernel_mode == "legacy":
        return float(math.exp(-float(np.mean(d2)) / t))
    return float(np.mean(np.exp(-d2 / t)))


def build_channel_geometries(pm: PlaceMap, path: str, *,
                             top_k: int = TOP_K,
                             kernel_mode: str = KERNEL_MODE,
                             edge_graph_mode: str = "hybrid",
                             view_fields: Optional[frontend.ViewFields] = None
                             ) -> Dict[str, ChannelGeometry]:
    """The four typed continuity graphs for one view.

    [Part 4] ``emit_mode="top2"`` DELETED: each source Place keeps its
    ``top_k`` strongest edges (``"hard"`` sole path; the top-2-per-kind
    variant was never passed by the runner and only densified graphs).
    ``kernel_mode`` (default ``per_dim``) selects the agreement kernel.
    ``edge_graph_mode`` (default ``"hybrid"``): dense local spatial
    neighbours (LOCAL_K) plus sparse typed long-range links to feature-similar
    Places (LONG_RANGE_K); ``"all_pairs"`` scans every pair O(n^2) and
    ``"knn"`` restricts candidates to k=8 nearest spatial neighbors.
    [Part 4] STRUCTURE typing, additive-first BOUNDARY cue order and
    the local colour-step threshold are the SOLE path (the opt-in
    params and legacy fallbacks were deleted): typed STRUCTURE
    candidate enumeration + per-kind reserves, border_ownership /
    amodal_link evaluated before the collinear/parallel/cocircular
    early returns, contrast_step threshold capped at
    ``max(5.0, 3 * local-neighbour median dE)``.
    """
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
        raise ValueError("unknown edge_graph_mode %r" % (edge_graph_mode,))
    from channels_placemap.placemap_readouts import _polarity_and_coherence, smoothed_grey_grad
    from channels_placemap.placemap_v2_precompute import _view_precompute, colour_fields

    fields = frontend.load_fields(path) if view_fields is None else view_fields
    img, field = fields.image, fields.dense
    #: [1A.2] DenseNode positions/theta no longer feed near_th/near_coh
    #: (chromatic-contaminated); the log-lum pair below replaces them.

    #: [AUDIT 3] tangents read the SAME scale-proportional smoothed grey the
    #: map builder's gradients/Hessians use (no 1-px noise).
    grey, _sm, gx, gy, _mag = smoothed_grey_grad(img, pm.support_radius)
    #: [Commit B/F6] trust the build-time stored verdict: a stored
    #: 'border_illuminant' means the view gate passed at build time.
    L_map, A_map, B_map = colour_fields(
        img, pm.colour_constancy,
        uniform_gate=(True if pm.colour_constancy == "border_illuminant"
                      else None))

    n = len(pm.places)
    ids = pm.place_ids
    anchors = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
    extents = pm.extent
    supports = pm.support_radius
    frames = np.asarray([p.frame_angle for p in pm.places])
    rs = np.asarray([p.r_norm for p in pm.places])
    thetas = np.asarray([p.theta for p in pm.places])
    fams = [p.landmark for p in pm.places]

    #: per-place axial TANGENT: the image gradient at the anchor is the edge
    #: normal; its perpendicular is the tangent (axial [0, pi)).
    tang = np.zeros(n)
    gh, gw = grey.shape
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        normal_ax = math.atan2(float(gy[iy, ix]), float(gx[iy, ix])) % math.pi
        tang[i] = (normal_ax + math.pi / 2.0) % math.pi

    #: [v2.1] per-Place gradient coherence + signed isophote curvature
    #: (from the Place contract) gate flat-patch tangents and tell a
    #: C-curve (same curvature sign) from an S-curve (opposite sign).
    coh_place = np.zeros(n)
    for i, (x, y) in enumerate(anchors):
        _pol, _coh = _polarity_and_coherence(gx, gy, float(x), float(y),
                                             supports)
        coh_place[i] = float(_coh)
    curv = np.asarray([float(p.curvature_norm) for p in pm.places],
                      dtype=np.float64)

    #: [1A.2 restore of 3290bcd's Part 2C-GEO] orientation sources are
    #: the per-view precompute fields: BOUNDARY tangents/coherence
    #: derive from the pooled support-disk Di Zenzo tensor over the
    #: log-luminance + log-opponent gradients (multi-channel
    #: outer-product sums), and near_th/near_coh are a matched
    #: LUMINANCE pair (direction from the log-lum gradient at the
    #: anchor, coherence windowed over the Place support).
    #: DenseNode theta/coh are NOT used: node theta still carries the
    #: chromatic bank contribution and is not luminance shading
    #: evidence (the old chromatic fallback is deleted).  The
    #: single-pixel grey values above remain only as the zero-signal
    #: fallback when the pooled gate finds no energy.
    near_th = np.zeros(n)
    near_coh = np.zeros(n)
    place_E = np.zeros(n)
    _pc = _view_precompute(grey, img, supports)
    _gx_lg, _gy_lg = _pc["gx_lg"], _pc["gy_lg"]
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        gxv, gyv = float(_gx_lg[iy, ix]), float(_gy_lg[iy, ix])
        mag2_lum = gxv * gxv + gyv * gyv
        #: [Part 2C-GEO] pooled support-disk Di Zenzo tensor --
        #: replaces the single-pixel rank-1 tensor whose
        #: coherence was identically ~1 and whose tangent
        #: followed whichever channel dominated the anchor
        #: pixel.
        #: [S2.2-9] pooling is UNCONDITIONAL: the former
        #: single-pixel any-channel energy gate skipped pooling
        #: whenever the anchor pixel alone was flat, discarding
        #: valid disk structure (an edge beside the anchor).  The
        #: helper's own pooled-energy floor abstains instead.
        _pt, _pc_oh, _pe = _pooled_tensor_coherence(
            _gx_lg, _gy_lg, _pc["gx_o1"], _pc["gy_o1"],
            _pc["gx_o2"], _pc["gy_o2"], float(x), float(y),
            supports)
        place_E[i] = _pe
        if _pe >= F25_TENSOR_E_MIN:
            tang[i] = _pt
            coh_place[i] = _pc_oh
        else:
            #: [Commit F25] pooled tensor abstains below the absolute
            #: energy floor: zero the polarity-fallback coherence too
            #: (no coherence claim from noise energy; the single-pixel
            #: tangent fallback remains for flag-cue turns only).
            coh_place[i] = 0.0
        #: [Build O] near_th/near_coh are a matched LUMINANCE pair:
        #: direction from the log-lum gradient, coherence windowed
        #: over the Place support.  The single-pixel Di Zenzo
        #: coherence is rank-1-degenerate for one gradient (== 1
        #: identically) and must not feed near_coh; the
        #: multi-channel coherence stays in coh_place (BOUNDARY).
        #: [S2.2-9] on a flat anchor pixel the direction falls back
        #: to the pooled window polarity (axial) instead of the
        #: fabricated 0.0 default, so a coherent window beside a
        #: flat anchor still carries its true normal.
        _pol_i, _coh_i = _polarity_and_coherence(
            _gx_lg, _gy_lg, float(x), float(y), supports)
        #: [Commit F25] absolute anchor-energy floor (was 1e-12 on
        #: mag^2: flat-noise anchors passed with random directions);
        #: below it the window-polarity fallback (S2.2-9) applies.
        if mag2_lum > F25_ANCHOR_MAG2_MIN:
            near_th[i] = math.atan2(gyv, gxv) % math.pi
        elif _pol_i is not None:
            near_th[i] = float(_pol_i) % math.pi
        near_coh[i] = float(_coh_i)

    #: [Commit F25] per-view low-quartile MAD noise floor: sigma_e is
    #: the mean summed pixel energy over the frame's lowest-energy
    #: quartile (the quietest pixels carry the sensor-noise estimate;
    #: textured views keep sigma_e ~ 0 because their quiet quartile is
    #: genuinely flat, so only the absolute floor binds there).
    _epix = (_pc["gx_lg"] ** 2 + _pc["gy_lg"] ** 2
             + _pc["gx_o1"] ** 2 + _pc["gy_o1"] ** 2
             + _pc["gx_o2"] ** 2 + _pc["gy_o2"] ** 2)
    if _epix.size:
        _q25 = float(np.percentile(_epix, 25.0))
        _sigma_e = float(_epix[_epix <= _q25].mean())
    else:                                                  # pragma: no cover
        _sigma_e = 0.0
    _flat_e_max = max(F25_TENSOR_E_MIN,
                      min(F25_MAD_MULT * _sigma_e, F25_MAD_E_CEIL))
    flat_places = place_E <= _flat_e_max
    #: [Post-H fixup] view-level flat fraction: when (nearly) every
    #: place is flat the view is degenerate noise and the F25 gates
    #: stay absolute; on a mixed view (a real object with flat
    #: interiors) the STRUCTURE geometry kinds must still emit for
    #: flat-region pairs -- their weights derive from anchor geometry
    #: (r, theta, gap), not from Lab/texture MAD noise, and gating
    #: them wiped adjacency/radial_layout on the cat videos.
    _flat_frac = float(flat_places.mean()) if n else 0.0
    #: [Post-H fixup] scale-relative adjacency threshold.  The legacy
    #: absolute gate gap_n <= 0.35 assumed anchor spacing well under
    #: half a support radius; with the current min-separation ladder
    #: the nearest-neighbour floor sits at ~0.40 gap_n on the cat
    #: videos, so adjacency could never emit (0 rows on cat5/white).
    #: "Adjacent" means immediate spatial neighbours: 1.5x the
    #: view's median nearest-neighbour gap (floored at the legacy
    #: 0.35, capped at one support radius).
    _adj_gap_max = 0.35
    if n > 1:
        _dnn = np.hypot(anchors[:, None, 0] - anchors[None, :, 0],
                        anchors[:, None, 1] - anchors[None, :, 1])
        np.fill_diagonal(_dnn, np.inf)
        _nn_med = float(np.median(_dnn.min(axis=1))) / float(supports)
        _adj_gap_max = min(1.0, max(0.35, 1.5 * _nn_med))
    if flat_places.any():
        coh_place[flat_places] = 0.0

    import contracts.contracts as CT
    descriptor_version = CT.descriptor_version_of_readouts(pm.readouts)
    #: [Part 3] v1-only: descriptor_version is validated by
    #: descriptor_version_of_readouts (v2 readouts now raise there).
    z_bnd = _normed(pm.readouts, "BOUNDARY", descriptor_version)
    z_col = _normed(pm.readouts, "COLOUR", descriptor_version)
    z_srf = _normed(pm.readouts, "SURFACE", descriptor_version)
    z_str = _normed(pm.readouts, "STRUCTURE", descriptor_version)
    #: [Commit B/F4] REAL colour abstention (was an all-False stub):
    #: a Place whose support disk is < 50% colour-valid (clipped /
    #: shadow / beyond the illuminant gate) carries no trustworthy
    #: colour measurement, so _emit_colour/_agr abstain on pairs
    #: touching it instead of comparing fabricated Lab values.
    #: valid_col is the same strict mask the map builder used.
    abst = np.zeros(n, dtype=bool)
    _vc_abst = _pc.get("valid_col") if isinstance(_pc, dict) else None
    if _vc_abst is not None:
        _vc_abst = np.asarray(_vc_abst, dtype=bool)
        _r_abst = max(1, int(round(float(supports))))
        for _ai, (_ax, _ay) in enumerate(anchors):
            _ix = int(round(np.clip(_ax, 0, gw - 1)))
            _iy = int(round(np.clip(_ay, 0, gh - 1)))
            _box = _vc_abst[max(0, _iy - _r_abst):_iy + _r_abst + 1,
                            max(0, _ix - _r_abst):_ix + _r_abst + 1]
            if _box.size == 0 or float(_box.mean()) < 0.5:
                abst[_ai] = True
    #: anchor Lab is [n48+3 : n48+6] = [51:54]; see _COLOUR_ANCHOR.
    labs = np.asarray([r.colour[_COLOUR_ANCHOR] for r in pm.readouts],
                      dtype=np.float64)
    #: [Part 2C-SRF] v1 SURFACE layout (contracts): 24 sector
    #: cells, then 24=roughness, 25=isotropy, 26=mean activity.
    rough = np.asarray([r.surface[24] for r in pm.readouts])
    act = np.asarray([r.surface[26] for r in pm.readouts])
    corner = np.asarray([r.boundary[24] for r in pm.readouts])
    junc = np.asarray([r.boundary[25] for r in pm.readouts])
    border_own = np.asarray([r.boundary[26] for r in pm.readouts],
                            dtype=np.float64)
    #: [Commit E/F21] per-place owner-direction vectors (Place field;
    #: (0,0) absent sentinel on legacy maps).
    own_vec = np.asarray([getattr(p, "border_own_vec", (0.0, 0.0))
                          for p in pm.places], dtype=np.float64)
    if own_vec.ndim != 2 or own_vec.shape[1] < 2:
        own_vec = np.zeros((n, 2), dtype=np.float64)
    t_junc = np.asarray([r.boundary[28] if len(r.boundary) > 28 else 0.0
                         for r in pm.readouts], dtype=np.float64)
    vertex_junc = np.asarray([r.boundary[29] if len(r.boundary) > 29 else 0.0
                              for r in pm.readouts], dtype=np.float64)
    term = np.asarray([r.boundary[30] if len(r.boundary) > 30 else 0.0
                       for r in pm.readouts], dtype=np.float64)
    z_by_ch = {"BOUNDARY": z_bnd, "COLOUR": z_col,
                "SURFACE": z_srf, "STRUCTURE": z_str}
    #: [Commit F/F9] per-channel validity matrices ([n x full-width]
    #: bool, aligned with z_by_ch BEFORE feature slicing) from the
    #: emitted per-slot masks; a channel is None when NO readout
    #: carries masks (legacy maps keep the row-abstain path only).
    #: Missing/short masks count as all-valid rows (legacy
    #: synthetic/sidecar readouts).
    def _valid_matrix(_ch):
        _rows = [getattr(_r, _ch.lower() + "_valid", None)
                 for _r in pm.readouts]
        if all(_v is None for _v in _rows):
            return None
        _w = int(z_by_ch[_ch].shape[1])
        _m = np.ones((n, _w), dtype=bool)
        for _i, _v in enumerate(_rows):
            if _v is not None and len(_v) == _w:
                _m[_i] = np.asarray(_v, dtype=bool)
        return _m

    valid_by_ch = {ch: _valid_matrix(ch) for ch in CHANNELS}
    #: [v2.2] true bilateral mirror axis of the view (principal axis of the
    #: object-centered Place cloud); used by STRUCTURE bilateral_symmetry.
    mirror_alpha = _estimate_mirror_axis(anchors, pm.centroid)

    #: [v2.1] step-branch thresholds: ABSOLUTE physical/noise-floor minimums
    #: (the view-internal 75th percentile is only an adaptive upper part).
    #: A uniform image therefore emits ZERO contrast_step / texture_boundary
    #: / fold_step edges instead of turning noise into ~25% of all pairs.
    pair_i, pair_j = np.triu_indices(n, k=1)
    if len(pair_i):
        #: [Part 3] v1 has no COLOUR abstention: every pair enters the
        #: percentile denominator (the v2 NaN-lab exclusion died with v2).
        dE = np.linalg.norm(labs[pair_i] - labs[pair_j], axis=1)
        med_dE = max(COLOUR_STEP_MIN_LAB,
                     float(np.percentile(dE, STEP_PERCENTILE))
                     if dE.size else COLOUR_STEP_MIN_LAB)
        rgh = np.abs(rough[pair_i] - rough[pair_j])
        acd = np.abs(act[pair_i] - act[pair_j])
        med_rgh = max(SURFACE_ROUGH_STEP_MIN,
                      float(np.percentile(rgh, STEP_PERCENTILE)))
        med_acd = max(SURFACE_ACT_STEP_MIN,
                      float(np.percentile(acd, STEP_PERCENTILE)))
    else:                                                     # pragma: no cover
        med_dE, med_rgh, med_acd = (COLOUR_STEP_MIN_LAB,
                                    SURFACE_ROUGH_STEP_MIN,
                                    SURFACE_ACT_STEP_MIN)
    if n > 1 and len(labs) == n:  # [Part 4] local threshold sole path
        #: [Build Z5] the legacy threshold is the view-global p75 of ALL
        #: pairwise chroma distances, but candidate pairs are local /
        #: feature-similar by construction, so genuine material steps
        #: sit far below the global p75.  Cap the threshold at a LOCAL
        #: scale: 3x the median dE of spatial-neighbour pairs.
        #: [Commit F26] the cap floor is COLOUR_STEP_MIN_LAB (8.0, the
        #: documented absolute minimum above), reconciling the former
        #: hardcoded 5.0 which let the local path undercut the floor
        #: the global path enforces; sub-8 dE "steps" remain
        #: sub-threshold by design (uniform views still emit zero).
        #: [Commit F26] SURFACE caps mirror the COLOUR rule exactly
        #: (was global-p75 only): same LOCAL_K neighbour samples,
        #: 3x local median, floored at the channel's documented
        #: absolute minimum; SURFACE has no abstain mask [Build O],
        #: so its local samples are unfiltered.
        _loc_d = []
        _loc_r = []
        _loc_a = []
        for _i in range(n):
            _d = np.hypot(anchors[:, 0] - anchors[_i, 0],
                          anchors[:, 1] - anchors[_i, 1])
            _nbrs = [int(_j) for _j in
                     np.argsort(_d, kind="stable")[1:1 + LOCAL_K]]
            _i_abst = len(abst) == n and bool(abst[_i])
            for _j in _nbrs:
                _loc_r.append(abs(float(rough[_i] - rough[_j])))
                _loc_a.append(abs(float(act[_i] - act[_j])))
                if _i_abst or (len(abst) == n and bool(abst[_j])):
                    continue
                _loc_d.append(float(np.linalg.norm(labs[_i] - labs[_j])))
        if _loc_d:
            med_dE = float(min(med_dE, max(COLOUR_STEP_MIN_LAB,
                                           3.0 * float(np.median(_loc_d)))))
        if _loc_r:
            med_rgh = float(min(med_rgh, max(SURFACE_ROUGH_STEP_MIN,
                                             3.0 * float(np.median(_loc_r)))))
        if _loc_a:
            med_acd = float(min(med_acd, max(SURFACE_ACT_STEP_MIN,
                                             3.0 * float(np.median(_loc_a)))))

    #: [Build A3 / Build F] sparse long-range feature-similar neighbours,
    #: computed INDEPENDENTLY PER CHANNEL from only that channel's normalized
    #: readouts (plus the shared spatial distance).  Concatenating all four
    #: channels here made shuffling COLOUR change STRUCTURE/SURFACE/BOUNDARY
    #: edges.  Each channel now has its own neighbour lists and its own
    #: long_range markers.
    feat_long: Dict[str, List[List[int]]] = {
        ch: [[] for _ in range(n)] for ch in CHANNELS}
    long_pairs_by_ch: Dict[str, set] = {ch: set() for ch in CHANNELS}
    if edge_graph_mode == "hybrid" and n > 1:
        d_xy = np.hypot(anchors[:, None, 0] - anchors[None, :, 0],
                        anchors[:, None, 1] - anchors[None, :, 1])
        for ch in CHANNELS:
            #: [1B.1] feature-dim slicing: metadata slots (BOUNDARY
            #: strength gate, COLOUR anchor/coarse) never enter the
            #: long-range feature distances.
            fv = _slice_feature_rows(
                np.asarray(z_by_ch[ch], dtype=np.float64))
            d_feat = np.sqrt(np.maximum(
                ((fv[:, None, :] - fv[None, :, :]) ** 2).sum(axis=2), 0.0))
            #: [Part 2C-IND] abstained COLOUR rows carry NO colour
            #: measurement: they must not enter the COLOUR long-range
            #: pool at all (neither as sources nor as neighbours --
            #: their zero rows would look like the perfect match).
            _ch_abst = abst if ch == "COLOUR" else None
            for ii in range(n):
                if _ch_abst is not None and len(_ch_abst) > ii \
                        and bool(_ch_abst[ii]):
                    feat_long[ch][ii] = []
                    continue
                order = np.argsort(d_feat[ii], kind="stable")
                picked: List[int] = []
                def _ok(j):
                    return _ch_abst is None or len(_ch_abst) <= j \
                        or not bool(_ch_abst[j])
                for jj in order:
                    j = int(jj)
                    if j == ii or not _ok(j):
                        continue
                    if d_xy[ii, j] >= supports:
                        picked.append(j)
                        if len(picked) >= LONG_RANGE_K:
                            break
                if len(picked) < LONG_RANGE_K:
                    for jj in order:
                        j = int(jj)
                        if j != ii and j not in picked and _ok(j):
                            picked.append(j)
                            if len(picked) >= LONG_RANGE_K:
                                break
                feat_long[ch][ii] = picked
                #: [Commit F27] the fallback fill above may pick NEARBY
                #: places (distance gate dropped to fill the quota);
                #: only genuinely far picks earn the long_range tag --
                #: a nearby pair labelled long_range corrupted the
                #: per-source long-link reserve downstream.
                for j in picked:
                    if d_xy[ii, j] >= supports:
                        long_pairs_by_ch[ch].add((ii, j))

    #: [Build Z5] typed STRUCTURE candidates (opt-in): containment pairs
    #: (centre place -> same-ray outer place) and bilateral mirror
    #: partners are far apart and feature-DISSIMILAR, so neither the
    #: local-KNN nor the feature-similar long-range lists ever contain
    #: them (measured 0/144 and 0/76 qualifying directed pairs in
    #: hybrid candidates).  Add bounded same-ray outward + mirror
    #: candidates per source for the STRUCTURE channel only.
    ray_cands: Optional[List[List[int]]] = None
    mirror_cands: Optional[List[List[int]]] = None
    if edge_graph_mode == "hybrid" and n > 1:  # [Part 4] typed sole path
        ray_cands = [[] for _ in range(n)]
        mirror_cands = [[] for _ in range(n)]
        for _i in range(n):
            _ray_far = []
            _ray_near = []
            _mir = []
            for _j in range(n):
                if _j == _i:
                    continue
                _dth = abs(_wrap_signed_pi(float(thetas[_i]),
                                           float(thetas[_j])))
                if _dth <= math.pi / 3.0 \
                        and float(rs[_j]) >= float(rs[_i]) + 0.25:
                    _ray_near.append((float(rs[_j]) - float(rs[_i]), _j))
                    #: [Post-H fixup] the former rs[_j] >= 0.45 gate on
                    #: _ray_far was the pre-F28 absolute-band proxy in
                    #: candidate generation: it dropped genuinely
                    #: enclosed pairs with r_hi < 0.45 (r_lo + rho <=
                    #: r_hi satisfiable) before _emit_structure's real
                    #: enclosure test could judge them.  Candidates now
                    #: flow through; F28 decides.
                    _ray_far.append((_dth, float(rs[_j]) - float(rs[_i]),
                                     _j))
                _me = abs((float(thetas[_i]) + float(thetas[_j])
                           - 2.0 * float(mirror_alpha) + math.pi)
                          % TWO_PI - math.pi)
                #: [Commit B/F5] a bilateral partner sits at (nearly)
                #: the SAME radius from the centroid: filter
                #: |r_j - r_i| <= 0.05 BEFORE the [:3] truncation below
                #: so angularly-close but radially-wrong candidates
                #: cannot consume all three mirror slots.
                if (_me <= math.pi / 6.0
                        and abs(float(rs[_j]) - float(rs[_i])) <= 0.05):
                    _mir.append((_me, _j))
            _ray_far.sort()
            _ray_near.sort()
            _mir.sort()
            _picks = [j for _t, _d, j in _ray_far[:3]]
            for _d, j in _ray_near[:1]:
                if j not in _picks:
                    _picks.append(j)
            ray_cands[_i] = _picks
            mirror_cands[_i] = [j for _d, j in _mir[:3]]

    #: raw directed tuples per channel: (w, i, j, kind, bearing, dist, extra)
    out: Dict[str, List[Tuple[float, int, int, str, float, float,
                              Tuple[Tuple[str, float], ...]]]] = {
        ch: [] for ch in CHANNELS}
    for i in range(n):
        xi, yi = anchors[i]
        if edge_graph_mode == "knn":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            base_cands = [int(j) for j in np.argsort(dists_i, kind="stable")
                          if int(j) != i][:8]
            hybrid_local = None
        elif edge_graph_mode == "hybrid":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            hybrid_local = [int(j) for j in np.argsort(dists_i, kind="stable")
                            if int(j) != i][:LOCAL_K]
            base_cands = None
        else:
            base_cands = [j for j in range(n) if i != j]
            hybrid_local = None
        for ch in CHANNELS:
            if hybrid_local is not None:
                cands_j = sorted(set(hybrid_local) | set(feat_long[ch][i]))
                if ch == "STRUCTURE" and ray_cands is not None:
                    cands_j = sorted(set(cands_j) | set(ray_cands[i])
                                     | set(mirror_cands[i]))
            else:
                cands_j = base_cands
            for j in cands_j:
                xj, yj = anchors[j]
                dx, dy = xj - xi, yj - yi
                gap_px = math.hypot(dx, dy)
                if gap_px <= 0.0:                           # pragma: no cover
                    continue
                bearing = _wrap(math.atan2(dy, dx) - frames[i])
                #: [Remediation R2/F14] TWO normalisations, by design
                #: (pinned in test_remediationR2): `dist` (stored on
                #: GeometryEdge.distance) is the Directed-Frame-Rule
                #: layout distance -- extent-normalised, the scale
                #: STRUCTURE_BANDS and downstream layout consumers
                #: are defined in.  `gap_n` is the SUPPORT-normalised
                #: decay scale every emitter's exp(-gap_n) weights
                #: use.  They answer different questions (where in
                #: the object vs how many supports apart); unifying
                #: them would silently re-band STRUCTURE selection.
                dist = gap_px / extents
                gap_n = gap_px / supports
                chord = math.atan2(dy, dx)
                if ch == "BOUNDARY":
                    _emit_boundary(out[ch], i, j, gap_n, bearing, dist,
                                   chord, tang, coh_place, corner, junc, curv,
                                   z_bnd, kernel_mode, term=term, t_junc=t_junc,
                                   vertex_junc=vertex_junc,
                                   border_own=border_own,
                                   border_vec=own_vec,
                                   valid_rows=valid_by_ch["BOUNDARY"],
                                   flat=flat_places)
                elif ch == "COLOUR":
                    _emit_colour(out[ch], i, j, gap_n, bearing, dist, anchors,
                                 labs, L_map, A_map, B_map, z_col, med_dE,
                                 kernel_mode, abstain=abst,
                                 valid_col=_pc.get("valid_col")
                                 if isinstance(_pc, dict) else None,
                                 valid_rows=valid_by_ch["COLOUR"],
                                 flat=flat_places)
                elif ch == "SURFACE":
                    #: [Build O] NO abstain= here: `abst` is COLOUR's
                    #: mask (COLOUR slot 7) and must never suppress
                    #: SURFACE edges when RGB clips.  SURFACE abstains
                    #: only on its own non-finite readout data (_agr).
                    _emit_surface(out[ch], i, j, gap_n, bearing, dist, z_srf,
                                  rough, act, near_th, near_coh, med_rgh,
                                  med_acd, kernel_mode,
                                  valid_rows=valid_by_ch["SURFACE"],
                                  flat=flat_places)
                else:
                    _emit_structure(out[ch], i, j, gap_n, bearing, dist, rs,
                                    thetas, z_str, kernel_mode,
                                    mirror_alpha=mirror_alpha,
                                    typed=True,
                                    valid_rows=valid_by_ch["STRUCTURE"],
                                    #: [Post-H fixup] flat gate only on
                                    #: degenerate all-flat views (F25 pin);
                                    #: mixed views emit geometry kinds for
                                    #: flat-region pairs (see _flat_frac).
                                    flat=(flat_places if _flat_frac >= 0.95
                                          else None),
                                    adj_gap_max=_adj_gap_max)

    #: [Build A3] store geometric continuity and photometric continuity
    #: SEPARATELY on every edge (extra fields), never only as one coupled
    #: weight.  The legacy ``weight`` remains for backward compatibility.
    for ch in CHANNELS:
        rows2 = []
        for w, i, j, kind, bearing, dist, extra in out[ch]:
            tmp_edge = GeometryEdge(a=ids[i], b=ids[j], kind=kind, weight=w,
                                    bearing=bearing, distance=dist, extra=extra)
            geom_c = geometry_only_weight(tmp_edge)
            photo_c = _agr(z_by_ch[ch], i, j,
                           READOUT_TEMPERATURE[ch], kernel_mode,
                           abstain=abst if ch == "COLOUR" else None,
                           valid_rows=valid_by_ch.get(ch))
            ex = tuple((k, v) for k, v in extra
                       if k not in ("geom_continuity", "photo_continuity",
                                    "long_range", "figure_weight"))
            #: [Build A3-patch] soft figure weight is stored separately as
            #: edge metadata.  [Build F] It NEVER overwrites the raw
            #: structural/geometric edge weight: colour-derived figure
            #: weighting is applied explicitly only by the pooling/scoring
            #: stages that opt in.
            fw_i = float(getattr(pm.places[i], "figure_weight", 1.0))
            fw_j = float(getattr(pm.places[j], "figure_weight", 1.0))
            fw_pair = min(max(fw_i, 0.0), max(fw_j, 0.0))
            ex = ex + (("figure_weight", fw_pair),)
            if (i, j) in long_pairs_by_ch[ch]:
                ex = ex + (("long_range", 1.0),)
            #: [Part 3] the v2-only BOUNDARY flag side-car extras died
            #: with the v2 descriptor (v1 flags live in the readouts).
            rows2.append((float(w), i, j, kind, bearing, dist,
                          ex + (("geom_continuity", float(geom_c)),
                                ("photo_continuity", float(photo_c)))))
        out[ch] = rows2

    geoms: Dict[str, ChannelGeometry] = {}
    for ch in CHANNELS:
        by_src: Dict[int, List[Tuple[float, int, int, str, float, float,
                                     Tuple[Tuple[str, float], ...]]]] = {}
        for row in out[ch]:
            if row[0] >= W_MIN:
                by_src.setdefault(row[1], []).append(row)
        kept: List[GeometryEdge] = []
        for a in sorted(by_src):
            #: [v2.2] channel-distinct neighbour priority: BOUNDARY prefers
            #: low-turn contour chains, COLOUR low-dE region links plus strong
            #: steps, SURFACE normal-consistent shading plus texture steps.
            rows = sorted(by_src[a],
                          key=lambda t: (-_row_priority(ch, t), -t[0],
                                         t[2], t[3]))
            if ch == "BOUNDARY":
                #: [Build A3] termination is a node property first: at most
                #: one termination edge per source, never a 45-78% swamp.
                term_seen = 0
                filtered = []
                for t in rows:
                    if t[3] == "termination":
                        if term_seen >= 1:
                            continue
                        term_seen += 1
                    filtered.append(t)
                rows = filtered
            cap = max(int(top_k), 1)
            #: [Build A3] reserve at most ONE sparse typed long-range link
            #: per source so feature-similar distant Places are not starved
            #: by dense local adjacency rows.
            long_rows = [r for r in rows
                         if dict(r[6]).get("long_range", 0.0) > 0.5]
            if long_rows:
                first_long = long_rows[0]
                rest = [r for r in rows if r is not first_long]
                if ch == "STRUCTURE":
                    rows = [first_long] + _select_structure_rows(
                        rest, cap - 1, typed=True,
                        used_nbrs=frozenset((first_long[2],)))
                else:
                    #: [Commit F27] unique-neighbour fill (was a plain
                    #: rows[:cap-1] slice: duplicate kinds for one pair
                    #: ate the budget).
                    rows = _select_unique_rows(
                        rows, cap,
                        reserve_kinds=_SELECT_RESERVE_KINDS.get(ch, ()),
                        first_long=first_long,
                        reserve_cap=_SELECT_RESERVE_CAP.get(ch))
            elif ch == "STRUCTURE":
                rows = _select_structure_rows(rows, cap,
                                              typed=True)
            else:
                rows = _select_unique_rows(
                    rows, cap,
                    reserve_kinds=_SELECT_RESERVE_KINDS.get(ch, ()),
                    reserve_cap=_SELECT_RESERVE_CAP.get(ch))
            for w, ia, ib, kind, bearing, dist, extra in rows:
                kept.append(GeometryEdge(
                    a=ids[ia], b=ids[ib], kind=kind, weight=w, bearing=bearing,
                    distance=dist, extra=extra))
        if ch == "BOUNDARY" and kept:
            #: global cap: termination <= 15% of BOUNDARY edges (min 1).
            term_edges = [e for e in kept if e.kind == "termination"]
            max_term = max(1, int(0.15 * len(kept)))
            if len(term_edges) > max_term:
                term_edges.sort(key=lambda e: (-e.weight, e.a, e.b))
                drop = {id(e) for e in term_edges[max_term:]}
                kept = [e for e in kept if id(e) not in drop]
        kept.sort(key=lambda e: (e.a, e.b, e.kind))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(kept))
    #: [v2.1] edge reciprocity flag: extra["reciprocal"] = 1.0 when the
    #: reverse edge b -> a (SAME channel and SAME kind) also survives, else
    #: 0.0.  Edges stay directed (frame-relative bearings); correspondence
    #: gets a clean reciprocity cue from the stored extra.
    for ch in CHANNELS:
        g = geoms[ch]
        present = {(e.b, e.a, e.kind) for e in g.edges}
        new_edges = []
        for e in g.edges:
            if any(k == "reciprocal" for k, _v in e.extra):
                new_edges.append(e)
                continue
            recip = 1.0 if (e.a, e.b, e.kind) in present else 0.0
            new_edges.append(GeometryEdge(
                a=e.a, b=e.b, kind=e.kind, weight=e.weight,
                bearing=e.bearing, distance=e.distance,
                extra=tuple(e.extra) + (("reciprocal", recip),)))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(new_edges))
    return geoms


# ------------------------------------------------------------------ emitters

def _row_priority(ch: str, row: Sequence[Any]) -> float:
    """[v2.2] Channel-specific neighbour selection priority (physical, fast).

    Keeps the edge weight as the base, with a small physical preference:
      * BOUNDARY: contour-aligned / low-turn / connected-chain neighbours;
      * COLOUR: low-dE continuous region links plus strong contrast steps;
      * SURFACE: smooth-shading / normal-consistent neighbours plus
        texture/fold steps;
      * STRUCTURE: weight only (distance bands select it).
    """
    w, _i, _j, kind, _bearing, _dist, extra = row
    ex = dict(extra)
    if ch == "BOUNDARY":
        if kind in ("contour_collinear", "contour_cocircular",
                    "parallel_edge"):
            turn = abs(float(ex.get("turn_rad", 0.0)))
            align = math.cos(min(turn, math.pi / 2.0)) ** 2
            return float(w) * (1.0 + 0.5 * align)
        if kind in ("border_ownership", "amodal_link") \
                and float(ex.get("additive_cue", 0.0)) > 0.5:
            #: [Build Z5] additive occlusion cues compete at full
            #: weight; legacy rows carry no marker (0.75 discount kept).
            return float(w)
        return float(w) * 0.75
    if ch == "COLOUR":
        if kind == "contrast_step":
            ss = min(max(float(ex.get("step_strength", 0.0)), 0.0), 1.0)
            return float(w) * (1.0 + 0.5 * ss)
        dE = abs(float(ex.get("delta_e", 0.0)))
        return float(w) * (1.0 + 0.5 * math.exp(
            -dE / max(COLOUR_STEP_MIN_LAB, 1e-9)))
    if ch == "SURFACE":
        if kind in ("texture_boundary", "fold_step"):
            ss = min(max(float(ex.get("step_strength", 0.0)), 0.0), 1.0)
            return float(w) * (1.0 + 0.3 * ss)
        na = min(max(float(ex.get("normal_agree", 0.0)), 0.0), 1.0)
        return float(w) * (0.7 + 0.5 * na)
    return float(w)


def _structure_band(dist: float) -> int:
    """[v2.2] STRUCTURE distance band index: near / mid / far (>= 0.5 extent)."""
    for k, (lo, hi) in enumerate(STRUCTURE_BANDS):
        if lo <= float(dist) < hi:
            return k
    return len(STRUCTURE_BANDS) - 1


#: [Commit F27] per-kind reserves for the unique-neighbour TOP_K
#: selection (non-STRUCTURE channels keep their typed/band reserves
#: inside _select_structure_rows): the single best row of each listed
#: kind is reserved before the priority fill, so corner/junction/step
#: cues are not crowded out by same-neighbour contour duplicates.
#: [Post-H fixup] BOUNDARY rebalanced after the H scoreboard showed
#: contour starvation (collinear 531->229, cocircular 78->1 on cat1
#: f15): termination is REMOVED from the reserves (Build A3 demotes
#: it; reserving it guaranteed one termination row per place --
#: 150/150 places -- eating a slot + neighbour everywhere for a cue
#: the global 15% cap already bounds), and the contour kinds are
#: reserved FIRST under a reserve cap so cue kinds cannot monopolise
#: the TOP_K budget either.  Order = reserve priority.
_SELECT_RESERVE_KINDS = {
    #: [Commit F27] border_ownership / amodal_link are additive-first
    #: cues [Z5]: reserve them too, or the priority fill lets boosted
    #: contour rows take their neighbours (measured: chart
    #: border_ownership 292 -> 172 under the unique-neighbour cap).
    "BOUNDARY": ("contour_collinear", "contour_collinear",
                 "contour_cocircular", "parallel_edge", "junction_link",
                 "corner_turn", "border_ownership", "amodal_link"),
    "COLOUR": ("contrast_step",),
    "SURFACE": ("texture_boundary", "fold_step", "surface_fold"),
}
#: [Post-H fixup] per-channel cap on reserve-phase takes (the fill
#: still uses the full TOP_K budget by priority afterwards).
_SELECT_RESERVE_CAP = {
    "BOUNDARY": 7,
}


def _select_unique_rows(rows: Sequence[Any], cap: int,
                        reserve_kinds: Sequence[str] = (),
                        first_long: Any = None,
                        reserve_cap: Optional[int] = None) -> List[Any]:
    """[Commit F27] TOP_K selection by UNIQUE neighbour with per-kind
    reserves.  Rows are priority-sorted on entry.  The reserved
    long-range row and the best row of each reserve kind are taken
    first; remaining slots fill by priority, but a neighbour already
    selected (under any kind) consumes no further slot -- multiple
    kinds for one pair must not eat the whole budget.
    [Post-H fixup] the reserve loop honours the same unique-neighbour
    rule (a reserve may NOT share a neighbour with first_long or an
    earlier reserve -- it scans on to the next row of its kind), and
    ``reserve_cap`` bounds how many slots the reserve phase may take
    so no kind family monopolises TOP_K."""
    chosen: List[Any] = []
    used_ids = set()
    used_nbrs = set()

    def _take(r):
        chosen.append(r)
        used_ids.add(id(r))
        used_nbrs.add(r[2])

    _res_cap = cap if reserve_cap is None else min(cap, int(reserve_cap))
    if first_long is not None and cap > 0:
        _take(first_long)
    for _kind in reserve_kinds:
        if len(chosen) >= _res_cap:
            break
        for r in rows:
            if r[3] == _kind and id(r) not in used_ids \
                    and r[2] not in used_nbrs:
                _take(r)
                break
    for r in rows:
        if len(chosen) >= cap:
            break
        if id(r) in used_ids or r[2] in used_nbrs:
            continue
        _take(r)
    return chosen


def _select_structure_rows(rows: Sequence[Any], top_k: int,
                           typed: bool = False,
                           used_nbrs=frozenset()) -> List[Any]:
    """[v2.2] Stratified STRUCTURE selection: reserve up to
    STRUCTURE_BAND_MIN rows per distance band (near / mid / far >= 0.5
    extent) BEFORE filling the remaining slots by weight, so long-range
    part_offset edges survive TOP_K = 8.  Rows are weight-sorted on entry.
    [Build Z5 typed] additionally reserve the single best containment
    and bilateral_symmetry row (when present) before the band reserves:
    their exp(-gap/2) / exp(-gap) decays otherwise always lose the
    far-band competition to part_offset rows for the same pairs.
    [Post-H fixup] adjacency and radial_layout join the typed reserves
    (H scoreboard: adjacency 1289->19, radial_layout 903->0 vs
    baseline -- unique-neighbour dedup let containment/part_offset
    rows consume their neighbours first, and part_offset's slower
    exp(-gap/4) decay outweighed their weights in every band).  The
    typed loop now also enforces unique-neighbour (it previously
    checked only row reuse, so a typed reserve could share a
    neighbour with the caller's long-range reserve).
    """
    if top_k <= 0 or not rows:
        return []
    reserve: List[Any] = []
    used = [False] * len(rows)
    #: [Commit F27] unique-neighbour budget: a neighbour already
    #: selected (reserve/band/fill, or the caller's long-range reserve
    #: passed via used_nbrs) consumes no further slot.
    _nbrs = set(used_nbrs)
    if typed:
        for _kind in ("containment", "bilateral_symmetry",
                      "adjacency", "adjacency",
                      "radial_layout", "radial_layout"):
            if len(reserve) >= top_k:
                break
            for _k, _row in enumerate(rows):
                if not used[_k] and _row[3] == _kind \
                        and _row[2] not in _nbrs:
                    reserve.append(_row)
                    used[_k] = True
                    _nbrs.add(_row[2])
                    break
    counts = [0] * len(STRUCTURE_BANDS)
    for b in range(len(STRUCTURE_BANDS)):
        if len(reserve) >= top_k:
            break
        for k, row in enumerate(rows):
            if used[k] or row[2] in _nbrs \
                    or _structure_band(float(row[5])) != b:
                continue
            reserve.append(row)
            used[k] = True
            _nbrs.add(row[2])
            counts[b] += 1
            if counts[b] >= STRUCTURE_BAND_MIN or len(reserve) >= top_k:
                break
    out = list(reserve)
    for k, row in enumerate(rows):
        if len(out) >= top_k:
            break
        if not used[k] and row[2] not in _nbrs:
            out.append(row)
            used[k] = True
            _nbrs.add(row[2])
    return out


def _push(out, w, i, j, kind, bearing, dist, *, extra=()) -> None:
    _w = float(w)
    if not math.isfinite(_w):
        #: [Commit B/F8] non-finite weights pass through as NaN (the
        #: top-k selection's `row[0] >= W_MIN` gate drops them);
        #: clamping inf -> 1.0 would fabricate a maximally-confident
        #: edge from a broken (NaN/inf) weight computation.
        _w = float("nan")
    else:
        _w = float(min(max(_w, 0.0), 1.0))
    out.append((_w, int(i), int(j), str(kind),
                float(bearing), float(dist),
                tuple((str(k), float(v)) for k, v in extra)))


def geometry_only_weight(edge: GeometryEdge) -> float:
    """[v2 Batch3 / v2.1] Edge weight from GEOMETRY ONLY (zero readout
    affinity).  Uses only GeometryEdge geometry/extra fields -- never
    ``edge.weight``.

    Kind-specific geometry (matches the emitter):
      * contour_collinear / contour_cocircular -> exp(-gap_n) * cos(turn)^2
      * corner_turn  -> exp(-gap_n) * (1 - 0.5 * min(turn, pi/2)/(pi/2))
                      (a 90-degree corner keeps weight ~0.5, never 0)
      * parallel_edge -> exp(-gap_n) * sin_chord^2  (sin_chord in extra)
      * junction_link -> exp(-gap_n) * 0.7
      * other kinds  -> exp(-gap_n) * normal_agree factor when present.
    Bounded in [0, 1].
    """
    extra = dict(edge.extra)
    gap = float(extra.get("gap_n", edge.distance))
    decay = math.exp(-max(gap, 0.0))
    kind = edge.kind
    out = 1.0
    if kind in ("contour_collinear", "contour_cocircular"):
        if "turn_rad" in extra:
            out *= max(0.0, math.cos(abs(float(extra["turn_rad"])))) ** 2
    elif kind == "corner_turn":
        turn = abs(float(extra.get("turn_rad", 0.0)))
        turn = min(turn, math.pi / 2.0)
        out *= 1.0 - 0.5 * turn / (math.pi / 2.0)
    elif kind == "parallel_edge":
        sc = min(1.0, max(0.0, float(extra.get("sin_chord", 1.0))))
        out *= sc * sc
    elif kind == "junction_link":
        out *= 0.7
    elif kind == "termination":
        out *= 0.7
    elif kind == "amodal_link":
        own = abs(float(extra.get("border_own_mean", 1.0)))
        out *= 0.6 + 0.4 * min(1.0, own)
    elif kind == "border_ownership":
        own = min(1.0, abs(float(extra.get("border_own_mean", 1.0))))
        out *= 0.6 + 0.4 * own
    elif kind in ("surface_fold", "texture_boundary", "fold_step"):
        ss = min(1.0, max(0.0, float(extra.get("step_strength", 1.0))))
        out *= 0.5 + 0.5 * ss
    elif "normal_agree" in extra:
        na = min(1.0, max(0.0, float(extra["normal_agree"])))
        out *= 0.5 + 0.5 * na
    return float(max(0.0, min(1.0, decay * out)))


def _emit_boundary(out, i, j, gap_n, bearing, dist, chord, tang, coh, corner,
                   junc, curv, z_bnd, kernel_mode: str = KERNEL_MODE,
                   term=None, t_junc=None, border_own=None, vertex_junc=None,
                   temp: Optional[float] = None, border_vec=None,
                   valid_rows=None, flat=None) -> None:
    """BOUNDARY typed edge (v2.1).

    Order: true pairwise continuity geometry FIRST (collinear / cocircular /
    parallel), then endpoint-only flags (corner_turn / junction_link).
    [Commit F27] the geometric branches no longer RETURN: corner /
    junction / termination cues evaluate on geometrically-classified
    pairs too (they were silently suppressed on exactly the contour
    pairs where a corner or junction also sits); the unique-neighbour
    TOP_K selection keeps the extra kinds inside the budget.
    Flat-patch tangents are gated by gradient coherence
    ``min(coh_i, coh_j)`` so gx = gy = 0 patches (which would all collide at
    tang = pi/2) never emit contour / parallel edges.  Collinear requires
    per-endpoint alignment: BOTH endpoints within ~60 degrees of the chord
    (Field-Hayes-Hess tolerance) AND cos^2 sum >= 1.2.  Cocircular is
    weighted by curvature-sign agreement (C-curve same sign, S-curve
    opposite sign) and stores bend_sign / curv_agree in extra.
    """
    #: [Commit F25] both-flat pairs emit nothing (per-view MAD noise
    #: floor): two noise-only places have no measurable geometry.
    if flat is not None and len(flat) > max(i, j) \
            and bool(flat[i]) and bool(flat[j]):
        return
    ta, tb = tang[i], tang[j]
    ca = math.cos(chord - ta) ** 2
    cb = math.cos(chord - tb) ** 2
    col = ca + cb                                                # 0..2
    mutual = math.cos(ta - tb) ** 2
    turn = _axial_diff(ta, tb)
    decay = math.exp(-gap_n)
    _t = READOUT_TEMPERATURE["BOUNDARY"] if temp is None else float(temp)
    agr_b = _agr(z_bnd, i, j, _t, kernel_mode, valid_rows=valid_rows)
    g_coh = min(float(coh[i]), float(coh[j]))

    def _additive_cues() -> None:
        #: [Build A3-patch] border ownership is an ADDITIONAL typed cue.
        #: It must never early-return and swallow amodal_link,
        #: corner_turn or junction_link on figure boundaries; every
        #: applicable cue fires.  [Build Z5 additive_first] the same
        #: applies vs the collinear/parallel/cocircular returns below:
        #: an amodal link IS an aligned continuation across an
        #: occluder, so legacy order swallowed it on exactly the pairs
        #: it describes (measured: 52% of conjunction-true directed
        #: pairs classified collinear/parallel/cocircular first).
        _mark = (("additive_cue", 1.0),)  # [Part 4] additive-first sole path
        if border_own is not None:
            bo_i, bo_j = float(border_own[i]), float(border_own[j])
            # [Audit] OPPOSITE signs: positive border_own = figure/
            # owner side (placemap _place_figure_weight), so an
            # ownership edge joins places on opposite sides of a
            # common border -- the convention the dorsal consumer
            # (bo_sign=+1: oa >= thresh, ob <= -thresh) already
            # assumes.  Same-sign emission here starved that
            # consumer of every edge it could fire on.
            #
            # [Commit E/F21] CHORD-GEOMETRY test (when both places
            # carry an owner-direction vector): the chord must cross
            # the border -- projections p1 = v_i.chord_hat (figure
            # side of j w.r.t. i's tangent line, sign-flipped) and
            # p2 = -v_j.chord_hat must DISAGREE about which endpoint
            # is on the figure side.  Along-border pairs (chord
            # parallel to the border, both projections ~0) reject --
            # the scalar test cannot distinguish them (its sign is
            # travel-relative).  Per-pair fallback to the scalar test
            # when either vector is absent/weak (|v| < 0.15).
            # [Remediation R2] SYMMETRIC form: the Commit-E
            # ((_p1 > 0.15) != (_p2 > 0.15)) false-fired on orthogonal
            # owner vectors ((1,0) vs (0,1): True != False).  A true
            # crossing needs STRONGLY OPPOSITE projections
            # (p1*p2 < 0 with both margins), i.e. the product form
            # p1*p2 < -(0.15**2) made margin-explicit.
            _bo_pass = False
            _own_mean_v = 0.5 * (abs(bo_i) + abs(bo_j))
            if BORDER_OWN_CHORD_TEST and border_vec is not None:
                _vi = np.asarray(border_vec[i], dtype=np.float64)
                _vj = np.asarray(border_vec[j], dtype=np.float64)
                _ni = float(np.hypot(_vi[0], _vi[1])) if _vi.size >= 2 else 0.0
                _nj = float(np.hypot(_vj[0], _vj[1])) if _vj.size >= 2 else 0.0
                if _ni >= 0.15 and _nj >= 0.15:
                    _chx, _chy = math.cos(chord), math.sin(chord)
                    _p1 = float(_vi[0] * _chx + _vi[1] * _chy)
                    _p2 = float(-(_vj[0] * _chx + _vj[1] * _chy))
                    _bo_pass = ((_p1 > 0.15 and _p2 < -0.15)
                                or (_p1 < -0.15 and _p2 > 0.15))
                    _own_mean_v = 0.5 * (_ni + _nj)
                else:
                    _bo_pass = (abs(bo_i) >= 0.15 and abs(bo_j) >= 0.15
                                and bo_i * bo_j < 0.0)
            else:
                _bo_pass = (abs(bo_i) >= 0.15 and abs(bo_j) >= 0.15
                            and bo_i * bo_j < 0.0)
            if _bo_pass and gap_n <= 2.0:
                own_mean = _own_mean_v
                _push(out, agr_b * decay * (0.5 + 0.5 * own_mean), i, j,
                      "border_ownership", bearing, dist,
                      extra=((("border_own_i", bo_i), ("border_own_j", bo_j),
                              ("border_own_mean", own_mean),
                              ("gap_n", gap_n)) + _mark))
        #: [Build A3] amodal link across an occluder: a T-junction
        #: endpoint with border ownership connects to the other
        #: contour continuation.
        if t_junc is not None:
            tj = max(float(t_junc[i]), float(t_junc[j]))
            bo_abs = 0.0
            if border_vec is not None:
                #: [Commit E/F21] vector magnitudes replace scalar abs
                _vi2 = np.asarray(border_vec[i], dtype=np.float64)
                _vj2 = np.asarray(border_vec[j], dtype=np.float64)
                if _vi2.size >= 2 and _vj2.size >= 2:
                    bo_abs = max(float(np.hypot(_vi2[0], _vi2[1])),
                                 float(np.hypot(_vj2[0], _vj2[1])))
            if bo_abs == 0.0 and border_own is not None:
                bo_abs = max(abs(float(border_own[i])),
                             abs(float(border_own[j])))
            #: [Commit B/F22] occluder-gap + BOTH-endpoint
            #: tangent-to-chord alignment are required BEFORE the
            #: T-junction flag (BOUNDARY slot 28) may revive an
            #: amodal link: min(ca, cb) >= 0.25 is the same
            #: Field-Hayes-Hess tolerance collinear uses.
            if (tj >= FLAG_PRESENT_MIN and bo_abs >= 0.05
                    and gap_n <= 2.5 and min(ca, cb) >= 0.25):
                _push(out, agr_b * decay * (0.5 + 0.5 * bo_abs)
                      * (0.5 + 0.5 * max(mutual, min(ca, cb))), i, j,
                      "amodal_link", bearing, dist,
                      extra=((("t_junction", tj),
                              ("border_own_mean", bo_abs),
                              ("gap_n", gap_n)) + _mark))

    _additive_cues()  # [Part 4] additive-first sole path
    if g_coh >= TANGENT_COH_MIN:
        #: [v2.2] Field-Hayes-Hess good continuation needs the TWO tangents
        #: to agree with each other (turn <= 35 deg), not only with the chord;
        #: V-shapes are rejected.  Weight carries cos(turn)^2 so it matches
        #: geometry_only_weight exactly.
        #: [Commit F27] collinear / parallel / cocircular keep their
        #: Build-A3 precedence (elif chain: a parallel pair is never
        #: also labelled cocircular), but NO branch returns any more:
        #: corner / junction / termination cues below now evaluate on
        #: geometrically-classified pairs too.
        if (min(ca, cb) >= 0.25 and col >= 1.2
                and turn <= COLLINEAR_TURN_MAX):
            _push(out, agr_b * decay * g_coh * mutual, i, j,
                  "contour_collinear", bearing, dist,
                  extra=(("turn_rad", turn), ("gap_n", gap_n)))
        else:
            #: [Build A3] PARALLEL BEFORE COCIRCULAR: two parallel lines whose
            #: tangents are ~perpendicular to the joining chord are parallel_edge,
            #: never mislabeled as a circle because noise curvature is nonzero.
            #: [Commit B/F7] BOTH endpoints must be ~perpendicular to the
            #: chord (was endpoint i only: a perpendicular tangent at i
            #: with anything at j still emitted parallel_edge).
            sin_chord = min(math.sin(chord - ta) ** 2,
                            math.sin(chord - tb) ** 2)
            if sin_chord >= 0.7 and mutual >= 0.4:
                _push(out, agr_b * decay * g_coh * sin_chord, i, j,
                      "parallel_edge", bearing, dist,
                      extra=(("sin_chord", sin_chord), ("gap_n", gap_n)))
            else:
                #: [Build A3] COCIRCULAR compares each tangent to the JOINING CHORD
                #: (not only to each other): an arc whose endpoint tangents are +-20
                #: deg about the chord emits contour_cocircular (mutual cos^2(40deg)
                #: is only 0.59 < the old 0.6 gate).
                #: [Commit B/F7] the CHORD condition is now required: mutual
                #: tangent agreement alone (mutual >= 0.6) no longer suffices
                #: -- two parallel tangents anywhere in the frame satisfied
                #: it regardless of the joining chord's geometry.
                chord_aligned = (min(ca, cb) >= 0.70 and col >= 1.40
                                 and turn <= math.radians(70.0))
                #: [Post-H fixup] mutual path restored (dropped in the
                #: F7 rewrite): an arc whose endpoints' tangents agree
                #: with each other (mutual >= 0.6, turn <= ~39 deg) but
                #: whose chord cuts the corner (col < 1.40) is exactly
                #: the cocircular case.  The F7 concern (parallel
                #: tangents anywhere in the frame) is excluded three
                #: ways: the chord guard min(ca, cb) >= 0.25 (the
                #: collinear FHH tolerance); the straddle test -- an
                #: arc's endpoint tangents fall on OPPOSITE sides of
                #: the chord (or one lies on it); or, for same-side
                #: offsets, independent curvature corroboration
                #: (both places bend the SAME way above CURV_MIN --
                #: F7's rejected parallel-tangent case carries no
                #: curvature evidence and stays rejected).
                #: signed axial offsets from the chord (period pi,
                #: in [-pi/2, pi/2]); _axial_diff itself is unsigned.
                _da = ((float(ta) - float(chord) + math.pi / 2.0)
                       % math.pi) - math.pi / 2.0
                _db = ((float(tb) - float(chord) + math.pi / 2.0)
                       % math.pi) - math.pi / 2.0
                _straddle = (_da == 0.0 or _db == 0.0 or _da * _db < 0.0)
                _ki0, _kj0 = float(curv[i]), float(curv[j])
                _curv_bend = (abs(_ki0) >= CURV_MIN
                              and abs(_kj0) >= CURV_MIN and _ki0 * _kj0 > 0.0)
                mutual_arc = (mutual >= 0.6 and min(ca, cb) >= 0.25
                              and turn <= math.radians(70.0)
                              and (_straddle or _curv_bend))
                if chord_aligned or mutual_arc:
                    ki, kj = _ki0, _kj0
                    #: [Part 3] the v2 border-own curvature gate is deleted
                    #: with the v2 descriptor (v1 curvature is ungated, as
                    #: historically).
                    if abs(ki) >= CURV_MIN and abs(kj) >= CURV_MIN:
                        curv_agree = 1.0 if ki * kj > 0.0 else 0.0
                        bend_sign = 1.0 if ki * kj > 0.0 else -1.0
                    else:
                        curv_agree = 0.5
                        bend_sign = 0.0
                    _push(out, agr_b * decay * g_coh * max(mutual, min(ca, cb))
                          * (0.5 + 0.5 * curv_agree), i, j, "contour_cocircular",
                          bearing, dist,
                          extra=(("turn_rad", turn), ("gap_n", gap_n),
                                 ("chord_align", min(ca, cb)),
                                 ("curv_agree", curv_agree),
                                 ("bend_sign", bend_sign)))
    if corner[i] >= FLAG_PRESENT_MIN or corner[j] >= FLAG_PRESENT_MIN:
        _push(out, agr_b * decay * (1.0 - 0.5 * turn / (math.pi / 2)), i, j,
              "corner_turn", bearing, dist,
              extra=(("turn_rad", turn), ("gap_n", gap_n)))
    vj = 0.0
    if vertex_junc is not None:
        vj = max(float(vertex_junc[i]), float(vertex_junc[j]))
    if (junc[i] >= FLAG_PRESENT_MIN or junc[j] >= FLAG_PRESENT_MIN
            or vj >= FLAG_PRESENT_MIN):
        _push(out, agr_b * decay, i, j, "junction_link", bearing, dist,
              extra=(("gap_n", gap_n), ("vertex_junction", vj)))
    #: [Build A3] termination is DEMOTED: checked only after geometric and
    #: vertex/occlusion cues, and capped per source/global in selection.
    if term is not None and (term[i] >= FLAG_PRESENT_MIN
                             or term[j] >= FLAG_PRESENT_MIN):
        _push(out, decay * 0.7, i, j, "termination", bearing, dist,
              extra=(("gap_n", gap_n),))


def _emit_colour(out, i, j, gap_n, bearing, dist, anchors, labs, L_map, A_map,
                 B_map, z_col, thr_dE,
                 kernel_mode: str = KERNEL_MODE,
                 temp: Optional[float] = None,
                 abstain=None, valid_col=None, valid_rows=None,
                 flat=None) -> None:
    """Emit COLOUR continuity (v1 full-Lab dL/dAB split).

    [Part 3] the v2 chroma-only mode (``chroma_only=True``, [a*, b*]
    rows, no fabricated dL) was deleted with the v2 descriptor.
    ``abstain``/``valid_col`` remain as no-op-able guards (v1 passes
    all-False/None).
    """
    _t = READOUT_TEMPERATURE["COLOUR"] if temp is None else float(temp)
    if abstain is not None and len(abstain) > max(i, j) and (
            bool(abstain[i]) or bool(abstain[j])):
        return
    if not (np.all(np.isfinite(labs[i])) and np.all(np.isfinite(labs[j]))):
        return
    dL = abs(float(labs[j][0] - labs[i][0]))
    dAB = float(math.hypot(labs[j][1] - labs[i][1],
                           labs[j][2] - labs[i][2]))
    dE = float(np.linalg.norm(labs[i] - labs[j]))
    #: [Post-H fixup; Commit F25 refined] both-flat pairs emit nothing
    #: -- UNLESS the pair is a genuine colour step (dE at/above the
    #: absolute step floor): two solid flat regions (red vs blue)
    #: have noise-level gradient energy at their interiors, so the
    #: unrefined F25 gate silenced their contrast_step entirely.
    #: Flat noise stays silent because noise-level Lab differences
    #: sit below COLOUR_STEP_MIN_LAB (pinned both ways).
    if flat is not None and len(flat) > max(i, j) \
            and bool(flat[i]) and bool(flat[j]) \
            and dE < COLOUR_STEP_MIN_LAB:
        return
    agr = _agr(z_col, i, j, _t, kernel_mode, abstain=abstain,
               valid_rows=valid_rows)
    decay = math.exp(-gap_n)
    if dE > thr_dE:
        step = 1.0 - math.exp(-dE / thr_dE)
        #: chromatic share: a shadow edge is mostly dL (low chroma
        #: share), a material change is mostly dAB.
        chroma_share = dAB / (dL + dAB + 1e-9)
        step_w = step * (0.4 + 0.6 * chroma_share)
        ex_step = (("delta_e", dE),
                   ("d_l", dL),
                   ("chroma_only", 0.0),
                   ("d_chroma", dAB),
                   ("chroma_share", chroma_share),
                   ("step_strength", step),
                   ("d_opponent_a", labs[j][1] - labs[i][1]),
                   ("d_opponent_b", labs[j][2] - labs[i][2]),
                   ("gap_n", gap_n))
        _push(out, decay * step_w, i, j, "contrast_step",
              bearing, dist, extra=ex_step)
        return
    xi, yi = anchors[i]
    xj, yj = anchors[j]
    #: [Part 2C-IND] midpoint trace over the chord -- with a traced
    #: validity verdict: a sample whose 3x3 box has NO valid_col pixel
    #: is unmeasured (clipped/dark), not evidence of continuation; such
    #: samples are skipped, and if NONE survive the pair emits nothing
    #: (the chord is unobserved, like an abstained endpoint).
    _trace = []
    for _f in (0.25, 0.5, 0.75):
        _px, _py = xi + _f * (xj - xi), yi + _f * (yj - yi)
        if valid_col is not None:
            _v = _sample_lab(L_map, A_map, B_map, _px, _py,
                             valid_col=valid_col)
            _ix = int(round(np.clip(_px, 0, L_map.shape[1] - 1)))
            _iy = int(round(np.clip(_py, 0, L_map.shape[0] - 1)))
            _y0, _y1 = max(_iy - 1, 0), min(_iy + 2, L_map.shape[0])
            _x0, _x1 = max(_ix - 1, 0), min(_ix + 2, L_map.shape[1])
            if not np.asarray(valid_col)[_y0:_y1, _x0:_x1].any():
                continue
            _trace.append(_v)
        else:
            _trace.append(_sample_lab(L_map, A_map, B_map, _px, _py,
                                      valid_col=None))
    if not _trace:
        return
    mid_lab = np.mean(_trace, axis=0)
    d_mid_a = float(np.linalg.norm(mid_lab - labs[i]))
    d_mid_b = float(np.linalg.norm(mid_lab - labs[j]))
    if abs(d_mid_a - d_mid_b) > 0.5 * thr_dE:
        continue_dir = 1.0 if d_mid_a < d_mid_b else -1.0
        ex_c = (("continue_dir", continue_dir), ("delta_e", dE),
                ("gap_n", gap_n))
        _push(out, agr * decay, i, j, "colour_continues", bearing, dist,
              extra=ex_c)
        return
    ex_s = (("delta_e", dE), ("gap_n", gap_n))
    _push(out, agr * decay, i, j, "colour_smooth", bearing, dist,
          extra=ex_s)


def _sample_lab(L_map, A_map, B_map, x, y,
                valid_col=None) -> Tuple[float, float, float]:
    """[audit 1D] lightly smoothed (3x3 box) Lab read at (x, y) -- a single
    pixel made colour_continues/contrast_step hinge on sensor noise.
    [Finding L] returns a plain tuple: this runs O(n^2) times inside the
    edge builder, so per-call ``np.array`` allocations are avoided.

    [Build F3 / #7] ``valid_col`` (optional boolean mask of the same
    shape): when given, the 3x3 box mean is over VALID pixels only
    (dark/clipped samples are masked out instead of dragging the read
    toward black/white).  When no pixel in the box is valid, the centre
    pixel value is returned (the caller then sees a clipped read and
    the step logic treats it as before).
    """
    from channels_placemap.placemap_readouts import _box_mean
    h, w = L_map.shape[:2]
    ix = int(round(np.clip(float(x), 0.0, w - 1.0)))
    iy = int(round(np.clip(float(y), 0.0, h - 1.0)))
    if valid_col is None:
        return (_box_mean(L_map, ix, iy),
                _box_mean(A_map, ix, iy),
                _box_mean(B_map, ix, iy))
    y0, y1 = max(iy - 1, 0), min(iy + 2, h)
    x0, x1 = max(ix - 1, 0), min(ix + 2, w)
    m = np.asarray(valid_col)[y0:y1, x0:x1].astype(bool)
    if not m.any():
        return (float(L_map[iy, ix]), float(A_map[iy, ix]),
                float(B_map[iy, ix]))
    return (float(L_map[y0:y1, x0:x1][m].mean()),
            float(A_map[y0:y1, x0:x1][m].mean()),
            float(B_map[y0:y1, x0:x1][m].mean()))


def _emit_surface(out, i, j, gap_n, bearing, dist, z_srf, rough, act,
                  near_th, near_coh, thr_rgh, thr_acd,
                  kernel_mode: str = KERNEL_MODE,
                  temp: Optional[float] = None,
                  abstain=None, valid_rows=None, flat=None) -> None:
    #: [Commit F25] both-flat pairs emit nothing (MAD noise floor);
    #: a flat/textured step still fires (real region boundary).
    if flat is not None and len(flat) > max(i, j) \
            and bool(flat[i]) and bool(flat[j]):
        return
    _t = READOUT_TEMPERATURE["SURFACE"] if temp is None else float(temp)
    agr = _agr(z_srf, i, j, _t, kernel_mode, abstain=abstain,
               valid_rows=valid_rows)
    decay = math.exp(-gap_n)
    if abs(rough[i] - rough[j]) > thr_rgh:
        dr = abs(rough[i] - rough[j])
        strength = 1.0 - math.exp(-dr / thr_rgh)
        #: [v2.2] step strength x gap decay, same rule as COLOUR; no 1.5x.
        _push(out, decay * strength, i, j, "texture_boundary",
              bearing, dist,
              extra=(("step", dr), ("step_strength", strength),
                     ("gap_n", gap_n)))
        return
    #: near_th/near_coh are the matched luminance pair from
    #: build_channel_geometries (log-lum direction at the anchor +
    #: windowed coherence over the support) -- never DenseNode theta.
    #: On a chromatic-only edge both endpoints have ~zero log-lum
    #: magnitude and ~zero coherence, so fold/shading claims abstain
    #: through _near_ok / the local coherence weight below.
    agree = math.cos(near_th[i] - near_th[j]) ** 2     # axial alignment 0..1
    _near_ok = min(float(near_coh[i]), float(near_coh[j])) >= 0.1
    if abs(act[i] - act[j]) > thr_acd:
        da = abs(act[i] - act[j])
        strength = 1.0 - math.exp(-da / thr_acd)
        #: [Build A3] Gestalt surface_fold: activity step across a strong
        #: normal/orientation discontinuity (surface folded out of plane).
        #: [Part 2C-SRF] on the v1 chromatic-node path the disagreement
        #: is trusted ONLY when both endpoints are locally coherent;
        #: otherwise the step is a plain fold_step (no shading claim).
        kind = ("surface_fold" if (agree < 0.35 and _near_ok)
                else "fold_step")
        #: [Commit B/F13] normal_agree is attached ONLY when both
        #: endpoints are locally coherent: on a non-coherent
        #: fold_step near_th defaults (0.0 == 0.0) fabricate
        #: agree == 1.0 "perfect normal agreement" from no evidence.
        _ex_fold = [("step", da), ("step_strength", strength)]
        if _near_ok:
            _ex_fold.append(("normal_agree", agree))
        _ex_fold.append(("gap_n", gap_n))
        _push(out, decay * strength, i, j, kind, bearing,
              dist, extra=tuple(_ex_fold))
        return
    #: [S2.2-2] zero-coherence / chromatic-only endpoints carry no
    #: luminance-normal evidence (near_th == near_coh == 0 gives
    #: agree == cos(0)**2 == 1.0 by default): abstain here instead of
    #: emitting a confident shading_continuity edge.  The local
    #: coherence weight below only modulates coherent pairs.
    if not _near_ok:
        return
    #: [audit 1D + 1A.2 restore] weight shading_continuity /
    #: texture_consistent by the local orientation coherence of BOTH
    #: endpoints: flat isotropic regions (random normals) must not
    #: emit as many confident shading edges as genuinely structured
    #: ones.  near_th/near_coh are luminance-derived (log-lum
    #: direction + windowed coherence), so this IS shading evidence
    #: again -- the 4455453 blanket suppression (aimed at chromatic
    #: DenseNode directions) is removed.
    local = 0.5 + 0.5 * min(near_coh[i], near_coh[j])
    w = agr * decay * (0.5 + 0.5 * agree) * local
    kind = "shading_continuity" if agree >= 0.5 else "texture_consistent"
    _push(out, w, i, j, kind, bearing, dist,
          extra=(("normal_agree", agree), ("gap_n", gap_n)))


def _mirror_reflection_score(q: np.ndarray, alpha: float,
                             tol: float) -> float:
    """Mean centroid-relative reflection match of cloud ``q`` about axis
    ``alpha``: reflect every point across the line at ``alpha`` and measure
    the distance to its nearest original point, with a Gaussian tolerance."""
    if len(q) == 0:
        return 0.0
    ca, sa = math.cos(2.0 * float(alpha)), math.sin(2.0 * float(alpha))
    rx = ca * q[:, 0] + sa * q[:, 1]
    ry = sa * q[:, 0] - ca * q[:, 1]
    d2 = ((rx[:, None] - q[None, :, 0]) ** 2
          + (ry[:, None] - q[None, :, 1]) ** 2)
    dmin = np.sqrt(np.min(d2, axis=1))
    return float(np.mean(np.exp(-(dmin / max(float(tol), 1e-12)) ** 2)))


def _estimate_mirror_axis(anchors: np.ndarray, centroid: Sequence[float]) -> float:
    """[v2.2] Estimated object bilateral mirror axis alpha in [0, pi).

    Candidate axes are BOTH principal eigenvectors of the centroid-relative
    Place cloud.  The candidate with the highest centroid-relative
    mirror-reflection match score is selected.  This fixes the old single
    major-eigenvector rule: on a wide car the major axis is horizontal (which
    tests roof-vs-wheels reflection, not left-right symmetry).
    [Commit F28] on a near-circular cloud (anisotropy > 0.5) the
    estimator ABSTAINS (returns NaN): eigenvector directions are
    noise-dominated there, and the former vertical pi/2 candidate won
    the score argmax by chance -- a spurious vertical prior.  NaN
    makes every downstream theta-sum comparison False (no bilateral
    claim), which is the correct behaviour for an isotropic cloud.
    """
    pts = np.asarray(anchors, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return 0.0
    c = np.asarray([float(centroid[0]), float(centroid[1])],
                   dtype=np.float64)
    q = pts - c
    if float(np.sum(q * q)) <= 1e-12:
        return 0.0
    cov = np.cov(q.T)
    try:
        ev, evec = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:                         # pragma: no cover
        return 0.0
    order = np.argsort(ev)[::-1]
    cands: List[float] = []
    for idx in order[:2]:
        v = evec[:, int(idx)]
        if abs(float(v[0])) + abs(float(v[1])) > 1e-12:
            cands.append(float(math.atan2(float(v[1]),
                                          float(v[0])) % math.pi))
    ev_max = float(ev[order[0]])
    ev_min = float(ev[order[1]]) if len(order) > 1 else 0.0
    anisotropy = (ev_min / ev_max) if ev_max > 1e-12 else 1.0
    if anisotropy > 0.5:                                  # near-circular cloud
        return float("nan")  # [Commit F28] abstain: no axis claim
    uniq: List[float] = []
    for a in cands:
        if all(min(abs(a - b), math.pi - abs(a - b)) > 1e-6 for b in uniq):
            uniq.append(a)
    if not uniq:
        return 0.0
    rms = math.sqrt(float(np.mean(q[:, 0] ** 2 + q[:, 1] ** 2)))
    tol = 0.12 * rms + 1e-12
    best = uniq[0]
    best_score = -1.0
    for a in uniq:
        score = _mirror_reflection_score(q, a, tol)
        if score > best_score + 1e-12:
            best, best_score = a, score
    return float(best)


def _emit_structure(out, i, j, gap_n, bearing, dist, rs, thetas, z_str,
                    kernel_mode: str = KERNEL_MODE, *,
                    mirror_alpha: float = 0.0,
                    temp: Optional[float] = None,
                    typed: bool = False, valid_rows=None,
                    flat=None, adj_gap_max: float = 0.35) -> None:
    #: [Commit F25; Post-H fixup] both-flat pairs emit nothing (MAD
    #: noise floor) -- but the caller now passes ``flat`` only for
    #: degenerate all-flat views; on mixed views STRUCTURE geometry
    #: kinds (adjacency / radial_layout / containment / part_offset)
    #: emit for flat-region pairs, since their weights come from
    #: anchor geometry, not Lab/texture noise.  The F28 enclosure
    #: test and the NaN mirror-axis abstention below are unaffected.
    if flat is not None and len(flat) > max(i, j) \
            and bool(flat[i]) and bool(flat[j]):
        return
    _t = READOUT_TEMPERATURE["STRUCTURE"] if temp is None else float(temp)
    agr = _agr(z_str, i, j, _t, kernel_mode, valid_rows=valid_rows)
    decay = math.exp(-gap_n)
    d_r = float(rs[j] - rs[i])
    d_th = _wrap_signed_pi(thetas[i], thetas[j])
    #: [v2.1] bilateral symmetry compares REFLECTION-INVARIANT shape
    #: descriptors ONLY: (r_norm, local landmark density, elongation) = 0,3,4.
    #: [v2.2] REAL bilateral mirror symmetry about the estimated object axis
    #: alpha: theta_i + theta_j == 2*alpha (mod 2*pi), NOT the old 180-deg
    #: point-reflection check abs(d_th) == pi (which is a rotation).
    #: [Build F] reflection-invariant slots exist in v1 (0,3,4).  For v2
    #: the 24-dim canonical contour layout is already rotation-consistent;
    #: bilateral symmetry uses the full v2 vector as shape descriptor.
    #: [Part 4 extended] v1 STRUCTURE grew 7 -> 29 (append-only);
    #: the reflection-invariant subset (0, 3, 4) is unchanged -- the
    #: extended tangent/chroma histograms mirror-reverse under
    #: reflection rather than staying slotwise invariant, so they
    #: abstain from the symmetry gate (they still enter _agr).
    _sym_va = _sym_vb = None
    #: [Commit G2/F29] the width-7 legacy STRUCTURE layout is gone
    #: (contracts enforce 29); other widths keep the full-vector path.
    if z_str.shape[1] == 29:
        _sym_slots = list(STRUCTURE_SYM_SLOTS)
        a3 = z_str[i][_sym_slots]
        b3 = z_str[j][_sym_slots]
        if valid_rows is not None:
            #: [Remediation R4] the reflection-invariant slots must
            #: be JOINTLY VALID: a <3-landmark place abstains on
            #: elongation (slot 4), and identical sentinel zeros
            #: must not score sym=1.0 (bilateral gate) on it.
            _vr = np.asarray(valid_rows, dtype=bool)
            if _vr.ndim == 2 and _vr.shape[1] > 4:
                _sym_va = _vr[i][_sym_slots]
                _sym_vb = _vr[j][_sym_slots]
    else:
        a3, b3 = z_str[i], z_str[j]
    sym = dim_agreement(a3, b3, _t, kernel_mode,
                        valid_a=_sym_va, valid_b=_sym_vb)
    #: [Commit G2/F29] the width-24 v2 mirror-reverse shape gate was
    #: deleted: the v2 descriptor is gone and contracts enforce the
    #: 29-wide v1 STRUCTURE layout.
    mirror_err = abs((float(thetas[i]) + float(thetas[j])
                      - 2.0 * float(mirror_alpha) + math.pi) % TWO_PI - math.pi)
    #: [Build A3] rotation-invariant relative cues stored on every edge:
    #: relative angle, distance (radius) ratio, adjacency, containment.
    rel_angle = abs(d_th)
    r_lo, r_hi = sorted((float(rs[i]), float(rs[j])))
    distance_ratio = ((r_lo + 1e-6) / (r_hi + 1e-6))
    #: [Commit F28] ACTUAL enclosure (was the absolute-band proxy
    #: r_lo <= 0.15 and r_hi >= 0.45, which fired for ANY central +
    #: peripheral pair regardless of angular placement): the lo place
    #: is enclosed by the hi place when lo's support disk fits inside
    #: hi's radius (r_lo + rho <= r_hi with rho = supports/extents
    #: recovered as dist/gap_n) AND the pair is same-ray (anchor span
    #: |p_hi - p_lo| equals the radial span r_hi - r_lo within one
    #: support; p = r*(cos theta, sin theta) in extent-normalized
    #: object coords).
    _rho = (dist / gap_n) if gap_n > 1e-9 else 0.0
    _lo_i, _hi_i = (i, j) if float(rs[i]) <= float(rs[j]) else (j, i)
    _span = math.hypot(float(rs[_hi_i]) * math.cos(float(thetas[_hi_i]))
                       - float(rs[_lo_i]) * math.cos(float(thetas[_lo_i])),
                       float(rs[_hi_i]) * math.sin(float(thetas[_hi_i]))
                       - float(rs[_lo_i]) * math.sin(float(thetas[_lo_i])))
    containment = (1.0 if (gap_n <= 4.0 and r_lo + _rho <= r_hi
                           and _span <= (r_hi - r_lo) + _rho)
                   else 0.0)
    base_extra = (("d_r", d_r), ("d_theta", d_th),
                  ("relative_angle", rel_angle),
                  ("distance_ratio", distance_ratio),
                  ("adjacency", math.exp(-gap_n)),
                  ("containment", containment), ("gap_n", gap_n))
    #: [Build Z5 typed] bilateral_symmetry / containment are the SPECIFIC
    #: interpretations of this pair geometry; the generic part_offset
    #: fallback (always larger weight: exp(-gap/4) vs exp(-gap/2))
    #: must not also fire and out-rank them in selection.
    _specific = False
    if (abs(d_r) <= 0.05 and mirror_err <= math.pi / 6
            and sym >= 0.5):
        _push(out, sym * decay, i, j, "bilateral_symmetry", bearing, dist,
              extra=base_extra + (("mirror_err", mirror_err),))
        _specific = True
    if containment > 0.0 and rel_angle <= math.pi / 3:
        _push(out, (0.25 + 0.75 * agr) * math.exp(-gap_n / 2.0), i, j,
              "containment", bearing, dist, extra=base_extra)
        _specific = True
    #: [Post-H fixup] adjacency locality threshold is the caller's
    #: scale-relative _adj_gap_max (default legacy 0.35 for direct
    #: unit calls); part_offset is its exact complement in gap terms.
    if gap_n <= adj_gap_max and rel_angle <= math.pi / 3:
        _push(out, (0.25 + 0.75 * agr) * decay, i, j, "adjacency",
              bearing, dist, extra=base_extra)
    if abs(d_r) <= 0.06 and abs(d_th) <= math.pi / 4:
        _push(out, agr * decay, i, j, "radial_layout", bearing, dist,
              extra=base_extra)
    if (gap_n > adj_gap_max or rel_angle > math.pi / 3) \
            and not (typed and _specific):
        #: [Build A3] NO agr >= 0.5 gate: distinct object parts with low
        #: surface/colour agreement must still connect by geometry.  The
        #: 0.25 floor keeps the edge alive while readout agreement boosts it.
        w_part = (0.25 + 0.75 * agr) * math.exp(-gap_n / 4.0)
        _push(out, w_part, i, j, "part_offset", bearing, dist,
              extra=base_extra)


def edge_overlap_diagnostics(geoms: Dict[str, ChannelGeometry]
                             ) -> Dict[str, float]:
    """[v2.2] Pairwise undirected edge-set Jaccard overlap (diagnostic).

    Reports ``"<CH_A>|<CH_B>" -> Jaccard`` over undirected endpoint pairs
    (a real silhouette edge may legitimately co-locate across channels; this
    is a measurement, never a forced zero-overlap constraint).
    """
    sets = {ch: {frozenset((e.a, e.b)) for e in g.edges}
            for ch, g in geoms.items()}
    out: Dict[str, float] = {}
    names = sorted(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa, sb = sets[a], sets[b]
            union = sa | sb
            out["%s|%s" % (a, b)] = (float(len(sa & sb)) / len(union)
                                     if union else 0.0)
    return out


# ------------------------------------------------------- cross-view gate

def place_channel_scores(pm_a: PlaceMap, i: int, pm_b: PlaceMap, j: int,
                         kernel_mode: str = KERNEL_MODE,
                         normed_a: Optional[Dict[str, np.ndarray]] = None,
                         normed_b: Optional[Dict[str, np.ndarray]] = None
                         ) -> Dict[str, float]:
    """Per-channel standardized readout similarity for one cross-view pair.

    [Commit G2/F32] callers scoring many pairs (cross_view_discrimination)
    pass precomputed ``normed_a``/``normed_b`` matrices (one ``_normed``
    per (readouts, channel)) instead of re-dividing per pair; the values
    are identical either way (``_normed`` is a pure function).
    """
    # [Audit] CT was used below without any import in this function
    # (NameError on every call); mirror the local imports at _normed.
    import contracts.contracts as CT
    version = CT.descriptor_version_of_readouts(pm_a.readouts)
    if CT.descriptor_version_of_readouts(pm_b.readouts) != version:
        raise ValueError("descriptor version mismatch between views")
    temps = CT.readout_temperature_for(version)
    if normed_a is not None and normed_b is not None:
        za = {ch: normed_a[ch][i] for ch in CHANNELS}
        zb = {ch: normed_b[ch][j] for ch in CHANNELS}
    else:
        za = {ch: _normed(pm_a.readouts, ch, version)[i] for ch in CHANNELS}
        zb = {ch: _normed(pm_b.readouts, ch, version)[j] for ch in CHANNELS}
    out: Dict[str, float] = {}
    for ch in CHANNELS:
        #: [1B.1] feature-dim slicing (dim_agreement itself does not
        #: slice): metadata slots never enter this distance either.
        if za[ch].shape[0] == int(CT.READOUT_DIMS_V1[ch]):
            _fd = list(CT.feature_dims(ch))
            out[ch] = dim_agreement(za[ch][_fd], zb[ch][_fd], temps[ch],
                                    kernel_mode)
        else:
            out[ch] = dim_agreement(za[ch], zb[ch], temps[ch],
                                    kernel_mode)
    out["combined"] = float(np.mean([out[ch] for ch in CHANNELS]))
    return out


def cross_view_discrimination(pm_a: PlaceMap, pm_b: PlaceMap, *,
                              n_sample: int = DISC_SAMPLES,
                              n_random: int = DISC_RANDOMS,
                              seed: int = 0) -> Dict[str, Any]:
    """Same-object matching Places vs random mismatched Places.

    Positives are designated WITHOUT the similarity signal under test: each
    sampled Place's partner is the other-view Place with the closest
    scale-normalized object-centered layout (|dr| + angular distance, same
    landmark family preferred).  Because the designation uses (r_norm, theta),
    the VERDICT scores only :data:`EVAL_CHANNELS` (BOUNDARY/COLOUR/SURFACE)
    -- STRUCTURE's own inputs would be circular.  Random mismatches are seeded
    draws.  The object PASSES when its mean positive score exceeds its mean
    random score.
    """

    #: [Commit G2/F32] normalize once per (readouts, channel) for the
    #: whole sweep (was: per-pair re-division inside place_channel_scores;
    #: identical values -- _normed is pure).
    import contracts.contracts as _CT
    _ver = _CT.descriptor_version_of_readouts(pm_a.readouts)
    if _CT.descriptor_version_of_readouts(pm_b.readouts) != _ver:
        raise ValueError("descriptor version mismatch between views")
    _za_all = {ch: _normed(pm_a.readouts, ch, _ver) for ch in CHANNELS}
    _zb_all = {ch: _normed(pm_b.readouts, ch, _ver) for ch in CHANNELS}

    def _eval(i: int, j: int) -> float:
        s = place_channel_scores(pm_a, int(i), pm_b, j,
                                 normed_a=_za_all, normed_b=_zb_all)
        return float(np.mean([s[ch] for ch in EVAL_CHANNELS]))

    rng = np.random.default_rng(seed)
    n_a, n_b = len(pm_a.places), len(pm_b.places)
    k = min(int(n_sample), n_a)
    idx = rng.choice(n_a, size=k, replace=False)
    pos_scores: List[float] = []
    rnd_scores: List[float] = []
    for i in idx:
        pa = pm_a.places[int(i)]
        costs = []
        for pb in pm_b.places:
            dth = abs(_wrap_signed_pi(pa.theta, pb.theta)) / math.pi
            cost = abs(pb.r_norm - pa.r_norm) + 0.25 * dth
            if pb.landmark != pa.landmark:
                cost += 0.15
            costs.append(cost)
        j_star = int(np.argmin(costs))
        pos = _eval(int(i), j_star)
        picks = rng.choice(n_b, size=min(int(n_random), n_b), replace=False)
        rnd = float(np.mean([_eval(int(i), int(p)) for p in picks]))
        pos_scores.append(pos)
        rnd_scores.append(rnd)
    mean_pos = float(np.mean(pos_scores))
    mean_rnd = float(np.mean(rnd_scores))
    return {
        "object_a": pm_a.object_id, "object_b": pm_b.object_id,
        "n_sampled": int(k), "mean_positive": mean_pos,
        "mean_random": mean_rnd, "pass": bool(mean_pos > mean_rnd),
    }

# ---- Read-only, channel-segregated form cues ----
# [Build Z] appended from the cue-code draft.  Verified in-repo
# conventions: SURFACE bands are (0=finest high-freq residual,
# 1=mid band, 2=coarsest) per placemap surface_maps, so the
# texture-gradient convention (0, 2, tilt_axis) is the correct
# production choice -- but surface_convention still defaults to
# None (abstain) until a caller opts in.  surface[4:6] are stored
# ROTATED into the place's local frame by 2*frame_angle (placemap),
# so frame_angle is added back to recover the image-frame tilt.
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class FormCueSummary:
    """None means that quantity was not observable."""
    contour_coherence: Optional[float] = None
    vertex_junction_density: Optional[float] = None
    colour_valid_frac: Optional[float] = None
    colour_smooth_ratio: Optional[float] = None
    surface_fold_frac: Optional[float] = None
    n_texture_order_edges: int = 0
    bilateral_symmetry_frac: Optional[float] = None
    containment_frac: Optional[float] = None
    part_offset_frac: Optional[float] = None


def _form_channel(values, coverage, reason="no_geometry_edges"):
    ok = any(v is not None for v in values.values())
    return dict(values, observable=ok, confidence=float(coverage) if ok else 0.0,
                abstain_reason="ok" if ok else reason)


def _kind_frac(edges, *kinds):
    return sum(e.kind in kinds for e in edges) / len(edges) if edges else None


def extract_form_cues(pm, geoms, *, slant_min_coh=0.25, slant_min_ratio_diff=0.15,
                      surface_convention=None):
    """surface_convention = (fine_band_idx, coarse_band_idx, phi_is_tilt_axis).
    In-repo verified bands: fine=0, coarse=2 (placemap surface_maps)."""
    if not isinstance(geoms, dict):
        geoms = {g.channel: g for g in geoms}
    places = {p.place_id: p for p in pm.places}
    readouts = {r.place_id: r for r in pm.readouts}

    def edges_of(ch):
        g = geoms.get(ch)
        return [e for e in g.edges if e.a in places and e.b in places
                and e.kind in KINDS_BY_CHANNEL[ch]] if g else []

    def coverage(edges):
        return len({i for e in edges for i in (e.a, e.b)}) / max(len(places), 1)

    B, C, S, T = (edges_of(c) for c in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"))
    out = {}

    #: [Commit B/F10] vertex_junction density reads the READOUT slot
    #: (boundary[29] = n24+5 vertex_junction flag), NOT
    #: Place.edge_flags -- the map builder never populates edge_flags
    #: (empty tuple on every place), so the old source reported a
    #: fabricated 0.0 density on every view.  Unavailable sidecar
    #: (no/short readouts) -> None (abstain), never 0.0.
    #: [Commit B/F23] dedup by support-sized position cells: several
    #: places seated on ONE junction (dense candidates around a
    #: single vertex) count once, so the density measures distinct
    #: junctions rather than candidate clustering.
    if places and readouts:
        _vj_cells = set()
        _cell_r = max(float(getattr(pm, "support_radius", 1.0) or 1.0), 1.0)
        for _p in places.values():
            _r = readouts.get(_p.place_id)
            if (_r is not None and len(_r.boundary) > 29
                    and float(_r.boundary[29]) > 0.0):
                _vj_cells.add((int(round(float(_p.anchor[0]) / _cell_r)),
                               int(round(float(_p.anchor[1]) / _cell_r))))
        junctions = len(_vj_cells) / len(places)
    else:
        junctions = None
    out["BOUNDARY"] = _form_channel(
        dict(contour_coherence=_kind_frac(B, "contour_collinear", "contour_cocircular"),
             vertex_junction_density=junctions), coverage(B))

    #: [Commit B/F10] MEASURED colour-valid fraction: places whose
    #: COLOUR readout row exists and is fully finite (was a hardcoded
    #: 1.0 that claimed validity on every view, including degenerate
    #: ones).  None when there are no places/readouts to measure.
    valid = set(readouts)
    if places and readouts:
        _cfin = sum(1 for _pid, _r in readouts.items()
                    if _pid in places and len(_r.colour)
                    and bool(np.all(np.isfinite(np.asarray(_r.colour,
                                                            dtype=np.float64)))))
        _colour_valid_frac = _cfin / len(places)
    else:
        _colour_valid_frac = None
    CV = [e for e in C if e.a in valid and e.b in valid
          and e.kind in ("colour_smooth", "contrast_step")]
    out["COLOUR"] = _form_channel(
        dict(colour_valid_frac=_colour_valid_frac,
             colour_smooth_ratio=_kind_frac(CV, "colour_smooth")),
        coverage(CV))

    tex, reason = [], "ok"
    if surface_convention is None:
        reason = "surface_convention_unspecified"
    else:
        fine, coarse, tilt_axis = surface_convention
        blocked = {i for e in S if e.kind == "texture_boundary" for i in (e.a, e.b)}

        def stats(i):
            v = readouts[i].surface if i in readouts else ()
            #: [Part 3] v1-native port (was the v2 width-10 layout:
            #: band energies [0]/[2], tilt [4:6], coherence [6]).
            #: v1 SURFACE slots: [24] roughness = std/mean of sector
            #: activities, [27] coherence, [28:30] canonical tilt
            #: double-angle.  Fineness := 1/(1+roughness): fine
            #: texture pools to near-uniform sector activity at
            #: support scale (roughness -> 0, fineness -> 1); coarse
            #: blotchy texture concentrates in some sectors
            #: (roughness large, fineness -> 0).  The convention band
            #: indices (fine/coarse) are therefore vestigial on v1;
            #: tilt_axis still selects the axis convention.
            if len(v) != 33 or i in blocked or v[27] < slant_min_coh:
                return None
            c2, s2 = float(v[28]), float(v[29])
            if math.hypot(c2, s2) < 1e-6:
                return None
            fineness = 1.0 / (1.0 + max(float(v[24]), 0.0))
            # [Build Z fix] tilt double-angle stored rotated into the
            # place-local frame (placemap: by 2*frame_angle); add
            # frame_angle back for the image-frame tilt axis.
            phi = (0.5 * np.arctan2(s2, c2) + float(places[i].frame_angle)
                   + (0.0 if tilt_axis else np.pi / 2))
            return fineness, float(v[27]), np.array([np.cos(phi), np.sin(phi)])

        done = set()
        for e in S:
            key = frozenset((e.a, e.b))
            if e.kind not in ("texture_consistent", "shading_continuity") or key in done:
                continue
            done.add(key)
            a, b = stats(e.a), stats(e.b)
            if a is None or b is None or abs(a[2] @ b[2]) < np.cos(np.radians(30)):
                continue
            step = np.subtract(places[e.b].anchor, places[e.a].anchor)
            norm = np.linalg.norm(step)
            diff = a[0] - b[0]
            if (norm == 0 or abs(step @ a[2]) / norm < np.cos(np.radians(45))
                    or abs(diff) < slant_min_ratio_diff):
                continue
            near, far = (e.b, e.a) if diff > 0 else (e.a, e.b)     # finer texture is farther
            conf = min(a[1], b[1]) * min(1.0, abs(diff) / (2 * slant_min_ratio_diff))
            tex.append((near, far, float(conf), float(abs(diff))))
        if not tex:
            reason = "no_texture_gradient"
    out["SURFACE"] = _form_channel(
        dict(surface_fold_frac=_kind_frac(S, "surface_fold")), coverage(S))
    out["SURFACE"]["texture_order_reason"] = reason

    out["STRUCTURE"] = _form_channel(
        dict(bilateral_symmetry_frac=_kind_frac(T, "bilateral_symmetry"),
             containment_frac=_kind_frac(T, "containment"),
             part_offset_frac=_kind_frac(T, "part_offset")), coverage(T))

    fields = FormCueSummary.__dataclass_fields__
    flat = {k: v for d in out.values() for k, v in d.items() if k in fields}
    return out, FormCueSummary(**flat, n_texture_order_edges=len(tex)), tuple(tex)

```
