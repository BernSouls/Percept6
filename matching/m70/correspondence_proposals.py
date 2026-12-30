"""Proposal voting for the shared correspondence (extracted Step 4).

Verbatim move from matching/m70/correspondence.py: _warp utility,
pose-Hough vote helpers and the proposal matrix.  Hosts the module
constants block (lowest sibling; _EXTRA_DICT_CACHE lives here).
match_pair in the facade imports from here. Zero behaviour change."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)

TWO_PI = 2.0 * math.pi

#: pose-family voting.
ROT_BIN: float = TWO_PI / 24.0                 # 15 degrees
TRANS_BIN_FRAC: float = 0.5                    # of the map's support radius
#: [root-cause fix] more families evaluated + an always-included upright
#: seed so a split/low-vote rot=0 peak can never be dropped while a noise
#: cell (or an antipodal cell that concentrates on generic channels) wins
#: the raw Hough sum.
TOP_FAMILIES: int = 5
STRUCT_FLOOR: float = 0.5                      # _score pose-collapse penalty
#: [M70 Pack 1] ``_relational_term`` pooling modes.  ``REL_TRIM_FRAC`` is
#: the per-tail cut of the "trimmed" pool (10% each tail = 20% total, the
#: top of the 10-20% band that suppresses the O(m^2) outlier blow-up).
REL_POOLS: Tuple[str, ...] = ("mean", "trimmed", "median")
REL_TRIM_FRAC: float = 0.10
#: refinement.
GATE_FRAC: float = 1.5                         # x support radius (axis-scaled)
REFINE_ROUNDS: int = 2
TOPO_LAMBDA: float = 0.35                      # continuity weight in rescoring
#: [audit 1A] smooth missing-endpoint handling: a channel's effective
#: topology weight grows with its number of COMPARABLE typed edges
#: (edges whose target endpoint is matched), so a channel with no usable
#: edge evidence falls back to the node readout instead of being dragged
#: to zero by unmatched endpoints.
EDGE_SMOOTH: float = 10.0
COARSE_KEEP: int = 600
#: cross-family bridge proposals per place (sparse, but not landmark-locked).
BRIDGE_SAMPLE: int = 50
#: [AUDIT 4] typed-geometry comparison + coverage + refine costs.
BEARING_TOL: float = math.radians(25.0)        # [Part 2C-GEO] angular slack (Gaussian sigma): was pi/3 (60deg) -- an aligned bearing could still score ~1 and an off-by-45deg bearing ~0.57, far too weak to veto wrong assignments.  25deg keeps aligned bearings ~1 while 45deg off scores ~0.04.
RATIO_TOL: float = math.log(1.5)               # multiplicative ratio slack
FEAT_LAMBDA: float = 0.5                       # place-feature credit in refine
TOPO_COST_LAMBDA: float = 0.3                  # typed-topology credit in refine
#: [Build F3 / #6] ALLOWLIST for `_extra_agreement`: only typed,
#: comparable EDGE-STRUCTURE cues.  Derived/accidental extras are NEVER
#: compared: `figure_weight` (view-level weighting, not edge geometry),
#: `photo_continuity` / `geom_continuity` (already the compared signals
#: themselves -- comparing them again double-counts), `long_range`
#: (graph-construction provenance), and the zeroed v2 BOUNDARY flags
#: (`t_junction` / `vertex_junction` / `termination` / `border_own` when
#: both sides are 0 -- absence of a junction is not agreement evidence).
EXTRA_AGREEMENT_KEYS = frozenset({
    "turn_rad", "gap_n", "chord_align", "curv_agree", "bend_sign",
    "sin_chord", "delta_e", "d_l", "d_chroma", "chroma_share",
    "step_strength", "d_opponent_a", "d_opponent_b", "continue_dir",
    "chroma_only", "step", "normal_agree", "d_r", "d_theta",
    "relative_angle", "distance_ratio", "adjacency", "containment",
    "mirror_err", "reciprocal", "border_own_i", "border_own_j",
    "border_own_mean",
})
#: v2 BOUNDARY flag keys compared ONLY when at least one side is non-zero.
_EXTRA_FLAG_KEYS = frozenset({
    "t_junction", "vertex_junction", "termination", "border_own"})
#: edge-extra keys whose SIGN must agree between corresponding edges.
#: [v2 / section 4.6] affine refinement guards: an anisotropic pose may
#: shear/foreshorten, but not without bound.  cond(A) = smax / smin must stay
#: <= MAX_AFFINE_COND and the implied shear angle <= MAX_SHEAR_DEG; steps
#: outside are rejected like mirror/degenerate fits.
MAX_AFFINE_COND: float = 4.0
MAX_SHEAR_DEG: float = 60.0
#: Huber IRLS parameters (robust refinement downweights outlier pairs).
IRLS_ITERS: int = 3
IRLS_DELTA: float = 1.345
SIGNED_EDGE_KEYS = frozenset({"d_opponent_a", "d_opponent_b",
                              "continue_dir", "bend_sign",
                              #: [Audit] border-ownership sides are SIGNED
                              #: ownership (figure side = sign), emitted by
                              #: continuity as border_own_i/j; they previously
                              #: fell into the magnitude branch (tol 1.0).
                              "border_own_i", "border_own_j"})
#: exact-value cache for immutable GeometryEdge.extra tuples -> dict view.
_EXTRA_DICT_CACHE: Dict[Any, Dict[str, float]] = {}
#: edge-extra magnitude tolerances (units of each key).
EDGE_MAGNITUDE_TOLS: Dict[str, float] = {
    "turn_rad": math.pi / 4.0, "normal_agree": 0.25, "gap_n": 1.0,
    "delta_e": 30.0, "d_l": 30.0, "d_chroma": 30.0, "step": 1.0,
    "chroma_share": 0.5, "curv_agree": 1.0, "sin_chord": 1.0,
    "reciprocal": 1.0, "d_r": 0.10, "d_theta": math.pi / 4.0,
    "mirror_err": math.pi / 6.0,
}
#: [v2.1] d_opponent_a/b neutral deadband: a near-achromatic jump (|v| < 1.0
#: Lab unit or |w| < 1.0) scores 0.5 instead of flipping sign to a hard 0.0
#: that would destroy the whole edge product.
OPPONENT_DEADBAND: float = 1.0




def _warp(pts: np.ndarray, A: np.ndarray, t: np.ndarray,
          ca: np.ndarray) -> np.ndarray:
    """x_b ~= A (x_a - ca) + t   (A: 2x2 affine, ca: A's centroid)."""
    return (pts - ca) @ A.T + t


def _geometric_mean(values) -> float:
    """Soft-min pooling with a 1e-6 floor (never log(0))."""
    vals = list(values)
    if not vals:
        return 0.0
    return float(math.exp(float(np.mean(
        [math.log(max(float(s), 1e-6)) for s in vals]))))


def _global_scale(pm_a: PlaceMap, pm_b: PlaceMap,
                  region_a: Optional[Sequence[float]] = None,
                  region_b: Optional[Sequence[float]] = None,
                  region: Optional[Sequence[float]] = None
                  ) -> Tuple[float, float]:
    """(sx, sy): robust bbox extent ratios of the two maps' Place anchors.

    Anisotropic on purpose -- vertical foreshortening (45-90 degree ETH-80
    views) shows up as sx != sy instead of failing a rigid scale test.
    ``region_a``/``region_b`` (fovea disks) restrict EACH side's anchors
    to its own ROI before the percentiles so out-of-region distractors
    cannot move the global scale [Build S: per-side regions -- map A's
    ROI must never scope map B].  Legacy ``region`` applies to both
    sides when a per-side region is not given.
    """
    if region_a is None:
        region_a = region
    if region_b is None:
        region_b = region

    def wh(pm: PlaceMap, reg: Optional[Sequence[float]]) -> Tuple[float, float]:
        xy = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
        if reg is not None:
            keep = _in_region(xy, reg)
            if keep.any():
                xy = xy[keep]
        lo = np.percentile(xy, 5, axis=0)
        hi = np.percentile(xy, 95, axis=0)
        d = np.maximum(hi - lo, 1.0)
        return float(d[0]), float(d[1])
    wa, ha = wh(pm_a, region_a)
    wb, hb = wh(pm_b, region_b)
    return max(wb / wa, 1e-3), max(hb / ha, 1e-3)


def _pose_bins_agree(a: Tuple[int, int, int], b: Tuple[int, int, int],
                     bin_tol: int = 1) -> bool:
    """[v2.3 Block F] pose-bin agreement within +-bin_tol bins on the
    circular rotation axis and both translation axes."""
    dra = abs(int(a[0]) - int(b[0])) % 24
    dr = min(dra, 24 - dra)
    return (dr <= int(bin_tol)
            and abs(int(a[1]) - int(b[1])) <= int(bin_tol)
            and abs(int(a[2]) - int(b[2])) <= int(bin_tol))


def _vote_conflict(channel_top: Dict[str, Optional[Tuple[int, int, int]]],
                   best_key: Optional[Tuple[int, int, int]],
                   bin_tol: int = 1) -> float:
    """[v2.3 Block F] Fraction of typed channels whose own top pose family
    disagrees with the fused winner beyond +-bin_tol (default +-1 bin).
    0.0 = full cross-channel agreement, 1.0 = every channel disagrees.

    [Build F3b] The denominator is the channels PRESENT in
    ``channel_top``: a channel the caller removed entirely (COLOUR with
    no valid -- non-abstained -- pairs, hence no vote) is excluded from
    the denominator rather than counted as a disagreeing channel.  A
    channel present with value ``None`` still counts as missing
    (differing), preserving the pre-F3b semantics for present channels.
    """
    present = [ch for ch in CHANNELS if ch in channel_top]
    tops = [channel_top[ch] for ch in present
            if channel_top[ch] is not None]
    if not tops or best_key is None:
        return 0.0
    missing = len(present) - len(tops)
    differ = sum(1 for k in tops
                 if not _pose_bins_agree(k, best_key, bin_tol)) + missing
    return float(differ) / float(len(present))


def _rot_scale(rot: float, sx: float, sy: float) -> np.ndarray:
    c, s = math.cos(rot), math.sin(rot)
    return np.array([[c * sx, -s * sy], [s * sx, c * sy]])


def _place_feature(i: int, j: int, za, zb,
                   kernel_mode: str = KERNEL_MODE) -> float:
    """[0, 1] temperature-scaled readout agreement between places i and j --
    the Place-feature term of the refinement cost (not bare proximity)."""
    try:
        version = CT.descriptor_version_for_dims(
            {ch: int(za[ch].shape[1]) for ch in CHANNELS})
        temps = CT.readout_temperature_for(version)
    except (ValueError, KeyError):
        temps = READOUT_TEMPERATURE
    #: [1B.1] feature-dim slicing: metadata slots never enter the
    #: refinement-cost distance (full-width rows sliced here;
    #: unknown widths pass through).
    _vals = []
    for ch in CHANNELS:
        _a = za[ch][int(i)]
        _b = zb[ch][int(j)]
        if _a.shape[0] == int(CT.READOUT_DIMS_V1[ch]):
            _fd = list(CT.feature_dims(ch))
            _a = _a[_fd]
            _b = _b[_fd]
        _vals.append(dim_agreement(_a, _b, temps[ch], kernel_mode))
    return float(np.mean(_vals))


def _proposal_matrix(channel_mats, comb_mat, proposal_pool):
    """Proposal-vote matrix; never mutates agreement matrices.

    [Build F] ``joint`` (legacy geometric mean) is opt-in only.  The default
    ``trimmed`` drops the single weakest channel per candidate pair, so one
    collapsed channel cannot poison proposals.  ``linear`` is the plain
    channel arithmetic mean.

    [Build F3b] NaN channel entries (abstained v2 COLOUR pairs, see
    :func:`_agreement_matrices`) are IGNORED per pair: ``linear`` averages
    the finite channels, ``trimmed`` drops the lowest FINITE channel and
    geometric-means the remaining finite ones, ``joint`` recomputes the
    masked geometric mean (only when NaNs are present; the finite path
    returns ``comb_mat`` itself, preserving the identity contract).  An
    abstained COLOUR cell therefore never votes as 0.0 or 1.0.  A pair
    with no finite channel at all scores 0.0.
    """
    arr = np.asarray(channel_mats, dtype=np.float64)
    finite = np.isfinite(arr)
    if proposal_pool == "joint":
        if finite.all():
            return comb_mat
        cnt = finite.sum(axis=0)
        logs = np.where(finite, np.log(np.maximum(arr, 1e-6)), 0.0)
        return np.where(cnt > 0,
                        np.exp(logs.sum(axis=0) / np.maximum(cnt, 1)), 0.0)
    if proposal_pool == "linear":
        cnt = finite.sum(axis=0)
        return np.where(cnt > 0,
                        np.where(finite, arr, 0.0).sum(axis=0)
                        / np.maximum(cnt, 1), 0.0)
    # Drop the single lowest FINITE agreement independently for each
    # candidate pair; NaNs sort last (+inf) and are never included.
    sorted_vals = np.sort(np.where(finite, arr, np.inf), axis=0)
    rest = sorted_vals[1:]                      # lowest finite dropped
    rest_finite = np.isfinite(rest)
    cnt = rest_finite.sum(axis=0)
    logs = np.where(rest_finite, np.log(np.maximum(rest, 1e-6)), 0.0)
    return np.where(cnt > 0,
                    np.exp(logs.sum(axis=0) / np.maximum(cnt, 1)), 0.0)


