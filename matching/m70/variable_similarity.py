"""[M70 v2 / Requirements 5 & 6] Per-feature variable similarity.

Replaces the single fixed READOUT_SCALES / READOUT_TEMPERATURE pair and the
four crude raw-mean channel weights with a transparent, bounded, pure-NumPy
model:

* per-readout-dimension WEIGHT (non-negative, bounded) and TOLERANCE
  (positive, bounded) for all four channels (BOUNDARY 39, COLOUR 57,
  SURFACE 33, STRUCTURE 5; 134 total) and for the edge-geometry terms
  (``bearing``, ``distance_ratio``, ``co_present_frac``, ``extra``);
* regularized, dispersion-aware fitting (smoothed Cohen's d, shrunk toward
  uniform when support is low) -- fit ONLY on fit32 labelled pairs, with an
  object-level LOO-21 helper;
* zero-signal neutrality: too few objects, no same pairs, or no cross pairs
  returns the exact UNIFORM model;
* an explicit opt-in GLOBAL-STRUCTURE MODULATION whose scale is strictly
  bounded to ``[min_scale, max_scale]`` (default mode ``fixed`` leaves
  similarities untouched);
* reliability-aware, outlier-resistant channel fusion derived from fit32
  calibration statistics (never a hardcoded channel exemption).

This module is pure math + data: no images, no ETH-80 reads, no learning of
edge-kind classifiers, no per-view centering.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import CHANNELS
from matching.m70 import contracts as CT
from matching.m70.contracts import READOUT_DIMS, READOUT_TEMPERATURE

#: [Build F2] Fitted vsim profiles are versioned: a profile fitted on v1
#: dims must never silently read v2 indices (and vice versa).
#: [Build J / L1] validation is descriptor-version-aware: dims must match
#: the model's declared version EXACTLY (v1 58/60/33/29, v2 17/8/10/24);
#: a vector from the other version, or any bad length, raises ValueError.
def _check_dims(channel: str, length: int, version: str) -> None:
    dims = CT.readout_dims_for(version)          # raises on unknown version
    if length == dims[channel]:
        return
    #: [1B.1] a feature-sliced vector (contracts.feature_dims) is
    #: also a valid input: metadata dims are excluded before the
    #: distance, never leaked into it.
    if version == "v1" and length == len(CT.feature_dims(channel)):
        return
    _other = "v2" if version == "v1" else "v1"
    if length == CT.readout_dims_for(_other)[channel]:
        raise ValueError(
            "vsim %s has descriptor %s dims (%d) but this profile is %s: "
            "refit a %s profile instead of reading across versions"
            % (channel, _other, length, version, _other))
    raise ValueError("vsim %s length mismatch: got %d, expected %s %d"
                     % (channel, length, version, dims[channel]))


def _check_v1_dims(channel: str, length: int) -> None:
    _check_dims(channel, length, "v1")

__all__ = [
    "EDGE_TERMS", "FEATURE_LAYOUT", "VariableSimilarity", "default_params",
    "fit_variable_similarity", "fit_loo_variable_similarity",
    "channel_similarity", "similarity_from_mse", "edge_similarity",
    "modulation_scale",
    "modulate_similarity", "reliability_from_auc", "robust_fuse_channels",
    "fit_edge_kind_parameters", "fit_m70_similarity", "active_params",
    "EDGE_KINDS", "VSIM_MODES", "ACTIVE_VSIM_MODE", "VALID",
]

#: Edge-geometry terms with learned weight + tolerance.
EDGE_TERMS: Tuple[str, ...] = ("bearing", "distance_ratio", "co_present_frac",
                               "extra")
#: Canonical typed edge kinds from all four channel graphs.  A fitted model
#: may carry per-kind weights/tolerances; unknown kinds remain neutral 1.0.
EDGE_KINDS: Tuple[str, ...] = (
    "contour_collinear", "contour_cocircular", "parallel_edge",
    "corner_turn", "junction_link", "termination", "amodal_link",
    "border_ownership", "surface_fold", "adjacency", "containment",
    "part_offset", "bilateral_symmetry", "colour_smooth",
    "texture_consistent", "radial_layout",
)
#: Flat feature layout: stable names per dimension across all channels.
FEATURE_LAYOUT: Tuple[str, ...] = tuple(
    "%s:%d" % (ch, k) for ch in CHANNELS for k in range(READOUT_DIMS[ch])
)


def feature_layout_for(version: str = "v1") -> Tuple[str, ...]:
    """Flat per-dimension layout for one descriptor version [Build J/L1]."""
    dims = CT.readout_dims_for(version)
    return tuple("%s:%d" % (ch, k) for ch in CHANNELS
                 for k in range(dims[ch]))

#: Selectable similarity modes.  ``fixed`` is the shipped uniform/default
#: model; ``learned_static`` uses fitted weights/tolerances; ``structure_modulated``
#: multiplies by a bounded global-structure confidence scale.
VSIM_MODES: Tuple[str, ...] = ("fixed", "learned_static", "structure_modulated")
#: Active M70 path when a fitted profile is supplied: tolerance modulation
#: uses the independent geometry-only structural confidence.
ACTIVE_VSIM_MODE = "structure_modulated"
#: Support pseudo-count for smooth shrinkage of modulation toward scale 1.0.
MOD_SUPPORT_K: float = 8.0

#: Bounds that keep every learned quantity finite and interpretable.
WEIGHT_MIN = 0.0
WEIGHT_MAX = 4.0
TOL_MIN = 0.25
TOL_MAX = 4.0
CHANNEL_WEIGHT_MIN = 0.0
CHANNEL_WEIGHT_MAX = 4.0
#: Additive pseudo-count shrinkage of Cohen's d toward 0 (uniform prior).
SHRINK: float = 8.0
MIN_SUPPORT: int = 8
#: Bounded global-structure modulation window.
MOD_MIN_SCALE = 0.75
MOD_MAX_SCALE = 1.25


@dataclass(frozen=True)
class VariableSimilarity:
    """Bounded per-feature weights/tolerances + fusion + modulation knobs."""
    weights: Dict[str, Tuple[float, ...]]
    tolerances: Dict[str, Tuple[float, ...]]
    edge_weights: Tuple[float, ...]
    edge_tolerances: Tuple[float, ...]
    channel_weights: Dict[str, float]
    mode: str = "fixed"
    structure_gain: float = 0.0
    min_scale: float = MOD_MIN_SCALE
    max_scale: float = MOD_MAX_SCALE
    edge_kind_weights: Dict[str, float] = field(default_factory=dict)
    edge_kind_tolerances: Dict[str, float] = field(default_factory=dict)
    modulation_support_k: float = MOD_SUPPORT_K
    #: [Build J / L1] descriptor version this profile was fitted for.
    #: Default "v1" keeps every pre-J profile bit-identical.
    descriptor_version: str = "v1"

    def __post_init__(self) -> None:
        if self.mode not in VSIM_MODES:
            raise ValueError("vsim mode %r not in %r" % (self.mode, VSIM_MODES))
        object.__setattr__(self, "descriptor_version",
                           str(self.descriptor_version))
        CT.readout_dims_for(self.descriptor_version)   # fail loud if unknown
        for ch in CHANNELS:
            w = tuple(float(x) for x in self.weights[ch])
            t = tuple(float(x) for x in self.tolerances[ch])
            _check_dims(ch, len(w), self.descriptor_version)
            _check_dims(ch, len(t), self.descriptor_version)
            if any((not math.isfinite(x)) or x < WEIGHT_MIN or x > WEIGHT_MAX
                   for x in w) or any(
                       (not math.isfinite(x)) or x < TOL_MIN or x > TOL_MAX
                       for x in t):
                raise ValueError("vsim %s weights/tolerances out of bounds" % ch)
            object.__setattr__(self, "weights",
                               {**self.weights, ch: w})
            object.__setattr__(self, "tolerances",
                               {**self.tolerances, ch: t})
        ew = tuple(float(x) for x in self.edge_weights)
        et = tuple(float(x) for x in self.edge_tolerances)
        if len(ew) != len(EDGE_TERMS) or len(et) != len(EDGE_TERMS):
            raise ValueError("vsim edge vectors need %d terms"
                             % len(EDGE_TERMS))
        if any((not math.isfinite(x)) or x < WEIGHT_MIN or x > WEIGHT_MAX
               for x in ew) or any(
                   (not math.isfinite(x)) or x < TOL_MIN or x > TOL_MAX
                   for x in et):
            raise ValueError("vsim edge weights/tolerances out of bounds")
        object.__setattr__(self, "edge_weights", ew)
        object.__setattr__(self, "edge_tolerances", et)
        for ch in CHANNELS:
            v = float(self.channel_weights.get(ch, 1.0))
            if not math.isfinite(v) or not (
                    CHANNEL_WEIGHT_MIN <= v <= CHANNEL_WEIGHT_MAX):
                raise ValueError("vsim channel weight %s out of bounds" % ch)
        if not (0.0 < self.min_scale <= 1.0 <= self.max_scale):
            raise ValueError("vsim modulation bounds must bracket 1.0")
        ew_k = {str(k): float(v) for k, v in self.edge_kind_weights.items()}
        et_k = {str(k): float(v) for k, v in self.edge_kind_tolerances.items()}
        for name, table, lo, hi in (
                ("edge kind weight", ew_k, WEIGHT_MIN, WEIGHT_MAX),
                ("edge kind tolerance", et_k, TOL_MIN, TOL_MAX)):
            for k, v in table.items():
                if not k or (not math.isfinite(v)) or v < lo or v > hi:
                    raise ValueError("vsim %s %s out of bounds" % (name, k))
        if not math.isfinite(float(self.modulation_support_k)) or self.modulation_support_k < 0.0:
            raise ValueError("vsim modulation_support_k must be finite >= 0")
        object.__setattr__(self, "edge_kind_weights", ew_k)
        object.__setattr__(self, "edge_kind_tolerances", et_k)
        object.__setattr__(self, "modulation_support_k", float(self.modulation_support_k))

    def as_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "weights": {ch: list(self.weights[ch]) for ch in CHANNELS},
            "tolerances": {ch: list(self.tolerances[ch]) for ch in CHANNELS},
            "edge_weights": list(self.edge_weights),
            "edge_tolerances": list(self.edge_tolerances),
            "channel_weights": {ch: float(self.channel_weights[ch])
                                for ch in CHANNELS},
            "structure_gain": float(self.structure_gain),
            "min_scale": float(self.min_scale),
            "max_scale": float(self.max_scale),
            "edge_kind_weights": {str(k): float(v)
                                  for k, v in self.edge_kind_weights.items()},
            "edge_kind_tolerances": {str(k): float(v)
                                     for k, v in self.edge_kind_tolerances.items()},
            "modulation_support_k": float(self.modulation_support_k),
            "descriptor_version": str(self.descriptor_version),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "VariableSimilarity":
        return cls(
            weights={ch: tuple(float(x) for x in d["weights"][ch])
                     for ch in CHANNELS},           # type: ignore[index]
            tolerances={ch: tuple(float(x) for x in d["tolerances"][ch])
                        for ch in CHANNELS},        # type: ignore[index]
            edge_weights=tuple(float(x) for x in d["edge_weights"]),  # type: ignore[arg-type]
            edge_tolerances=tuple(float(x) for x in d["edge_tolerances"]),  # type: ignore[arg-type]
            channel_weights={ch: float(d["channel_weights"][ch])  # type: ignore[index]
                             for ch in CHANNELS},
            mode=str(d.get("mode", "fixed")),
            structure_gain=float(d.get("structure_gain", 0.0)),
            min_scale=float(d.get("min_scale", MOD_MIN_SCALE)),
            max_scale=float(d.get("max_scale", MOD_MAX_SCALE)),
            edge_kind_weights={str(k): float(v)
                               for k, v in dict(d.get("edge_kind_weights", {})).items()},
            edge_kind_tolerances={str(k): float(v)
                                  for k, v in dict(d.get("edge_kind_tolerances", {})).items()},
            modulation_support_k=float(d.get("modulation_support_k", MOD_SUPPORT_K)),
            descriptor_version=str(d.get("descriptor_version", "v1")),
        )


def default_params(descriptor_version: str = "v1") -> VariableSimilarity:
    """The uniform, neutral baseline (every weight 1, tolerance 1).

    [Build J / L1] version-parameterised (v1 dims since [Part 3];
    the v2 dims died with the v2 descriptor)."""
    dims = CT.readout_dims_for(descriptor_version)
    return VariableSimilarity(
        weights={ch: (1.0,) * dims[ch] for ch in CHANNELS},
        tolerances={ch: (1.0,) * dims[ch] for ch in CHANNELS},
        edge_weights=(1.0,) * len(EDGE_TERMS),
        edge_tolerances=(1.0,) * len(EDGE_TERMS),
        channel_weights={ch: 1.0 for ch in CHANNELS},
        descriptor_version=str(descriptor_version),
    )


def validity_mask(*, same: int, cross: int, n_objects: int,
                  min_support: int = MIN_SUPPORT) -> bool:
    """Zero-signal contract: both classes present + enough distinct objects."""
    return same > 0 and cross > 0 and n_objects >= int(min_support)


def _fit_block(x: np.ndarray, labels: np.ndarray, shrink: float,
               *, higher_is_more_similar: bool = True,
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothed Cohen's d per column -> bounded weights & tolerances.

    SIGN CONTRACT (asserted): the default input must be HIGHER-IS-MORE-
    SIMILAR (readout values / similarity scores).  A distance matrix such as
    ``feature_mse`` (LOWER same-pair value is more similar) MUST be passed
    with ``higher_is_more_similar=False``; otherwise informative distance
    columns would get low weights (silently inverted).  This is enforced
    explicitly, never guessed from values.

    d_j = (mean_same - mean_cross) / (pooled_std + eps), then shrunk by
    n_total / (n_total + shrink) so low-support columns stay near uniform.
    Weight = clip(1 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX) (zero when a feature
    separates the WRONG way); tolerance = clip(1 / (1 + max(d,0)), TOL_MIN,
    TOL_MAX): more discriminative features become less tolerant, never sharp
    beyond TOL_MIN.  Weights are normalised to mean 1 (uniform when all 0).
    """
    if not isinstance(higher_is_more_similar, bool):
        raise TypeError("higher_is_more_similar must be an explicit bool")
    s = x[labels]
    c = x[~labels]
    ms = s.mean(axis=0)
    mc = c.mean(axis=0)
    vs = s.var(axis=0)
    vc = c.var(axis=0)
    pooled = np.sqrt(0.5 * (vs + vc)) + 1e-6
    #: same pairs must score HIGHER on a similarity feature; for a distance
    #: matrix the sign is reversed explicitly by the caller.
    d = ((ms - mc) if higher_is_more_similar else (mc - ms)) / pooled
    n_tot = float(len(labels))
    d_shrunk = d * (n_tot / (n_tot + float(shrink)))
    w = np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX)
    tot = float(w.sum())
    if tot <= 1e-12:
        w = np.ones_like(w)
    else:
        #: [v2 fix] renormalize AFTER clipping, then rescale downward if the
        #: normalized vector exceeds WEIGHT_MAX -- relative weights survive
        #: and every entry stays inside [WEIGHT_MIN, WEIGHT_MAX].
        w = w * (w.size / tot)
        hi = float(w.max())
        if hi > WEIGHT_MAX:
            w = w * (WEIGHT_MAX / hi)
        w = np.clip(w, WEIGHT_MIN, WEIGHT_MAX)
    tol = np.clip(1.0 / (1.0 + np.maximum(d_shrunk, 0.0)),
                  TOL_MIN, TOL_MAX)
    return w, tol


def _infer_version_from_width(width: int,
                              descriptor_version: Optional[str]) -> str:
    """[Build J / L1] resolve the descriptor version for a feature matrix.

    Explicit version wins (and is validated against the width); otherwise
    the width must match exactly one version's total dim (v1: 134,
    v2: 59) -- ambiguous/bad widths raise ValueError, never guessed."""
    totals = {v: sum(CT.readout_dims_for(v).values())
              for v in CT.DESCRIPTOR_VERSIONS}
    if descriptor_version is not None:
        v = str(descriptor_version)
        if v not in totals:
            raise ValueError("unknown descriptor_version %r" % (v,))
        if int(width) != totals[v]:
            raise ValueError(
                "feature_matrix width %d != %s total %d"
                % (int(width), v, totals[v]))
        return v
    hits = [v for v, tot in totals.items() if int(width) == tot]
    if len(hits) != 1:
        raise ValueError(
            "feature_matrix width %d matches no descriptor version %r; "
            "pass descriptor_version explicitly" % (int(width), totals))
    return hits[0]


def fit_variable_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
        mode: str = "learned_static",
        channel_weights: Mapping[str, float] | None = None,
        structure_gain: float = 0.0,
        higher_is_more_similar: bool = True,
        descriptor_version: Optional[str] = None,
) -> VariableSimilarity:
    """Fit bounded per-feature weights/tolerances on labelled pairs.

    ``feature_matrix`` is (n_pairs, len(feature_layout_for(version))) and
    must follow the HIGHER-IS-MORE-SIMILAR sign contract; for a distance
    matrix like ``feature_mse`` pass ``higher_is_more_similar=False``
    explicitly.  Zero-signal / low-support input returns the exact
    default model FOR THAT VERSION.

    [Build J / L1] v1 input (136) fits by width inference or explicit
    ``descriptor_version="v1"`` ([Part 3]: the v2 width-59 path was
    deleted with v2).  The fit uses smoothed Cohen's d shrunk toward
    uniform.
    Callers fitting on FIT must supply same-instance positives and
    same-category-different-object (+ cross-category) negatives.
    """
    X = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float64))
    y = np.asarray(labels, dtype=bool)
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("feature_matrix shape %r incompatible with %d labels"
                         % (X.shape, y.size))
    version = _infer_version_from_width(int(X.shape[1]), descriptor_version)
    dims = CT.readout_dims_for(version)
    if y.size == 0 or not np.isfinite(X).all():
        return default_params(version)
    n_obj = len(set(objects))
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=n_obj, min_support=min_support):
        return default_params(version)
    weights: Dict[str, Tuple[float, ...]] = {}
    tol: Dict[str, Tuple[float, ...]] = {}
    off = 0
    for ch in CHANNELS:
        dim = dims[ch]
        w, t = _fit_block(X[:, off:off + dim], y, shrink,
                          higher_is_more_similar=higher_is_more_similar)
        #: [Part 3] the v2 COLOUR [6, 7] metadata zeroing died with
        #: the v2 descriptor (v1 fits all dims; profiles validate the
        #: version fail-closed, so no v2 profile can exist).
        weights[ch] = tuple(float(v) for v in w)
        tol[ch] = tuple(float(v) for v in t)
        off += dim
    if channel_weights is None:
        chw = {ch: 1.0 for ch in CHANNELS}
    else:
        chw = {ch: float(channel_weights.get(ch, 1.0)) for ch in CHANNELS}
    gain = float(np.clip(structure_gain, 0.0, 0.5))
    return VariableSimilarity(
        weights=weights, tolerances=tol,
        edge_weights=(1.0,) * len(EDGE_TERMS),
        edge_tolerances=(1.0,) * len(EDGE_TERMS),
        channel_weights=chw, mode=mode, structure_gain=gain,
        descriptor_version=version)


def fit_edge_parameters(
        edge_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Fit bounded edge-term weights & tolerances from per-pair edge terms.

    ``edge_matrix`` is ``(n_pairs, len(CHANNELS), len(EDGE_TERMS))`` with
    each term a similarity in [0, 1] (a 2-D ``(n_pairs, len(EDGE_TERMS))``
    input is accepted as one pooled channel).  Same rule as the node fitter:
    smoothed Cohen's d shrunk by ``n/(n+shrink)``, bounded weights/tolerances,
    and the EXACT uniform ``(1.0, ...)`` when there are no positives, no
    negatives, or fewer than ``min_support`` distinct objects.

    Missing-edge handling (explicit): a pair-channel row with
    ``co_present_frac == 0`` has no evaluated A-edge (the geometric terms are
    placeholder zeros).  Geometric terms (``bearing``, ``distance_ratio``,
    ``extra``) are therefore fitted ONLY on rows with ``co_present_frac > 0``
    so absent edges never bias them.  ``co_present_frac`` itself is fitted on
    ALL rows because 0 is its real missing-edge value.  A term with no
    usable same/cross observations gets d = 0 (uniform 1.0).
    """
    E = np.asarray(edge_matrix, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    T = len(EDGE_TERMS)
    if E.ndim == 2:
        E = E[:, None, :]
    if E.ndim != 3 or E.shape[2] != T or E.shape[0] != y.size:
        raise ValueError("edge_matrix shape %r incompatible with %d labels "
                         "/ %d edge terms" % (E.shape, y.size, T))
    ones = (1.0,) * T
    if y.size == 0 or not np.isfinite(E).all():
        return ones, ones
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=len(set(objects)), min_support=min_support):
        return ones, ones
    E = np.clip(E, 0.0, 1.0)
    d = np.zeros(T, dtype=np.float64)
    for t, name in enumerate(EDGE_TERMS):
        vals = E[:, :, t]
        if name == "co_present_frac":
            mask = np.ones_like(vals, dtype=bool)
        else:
            mask = E[:, :, EDGE_TERMS.index("co_present_frac")] > 0.0
        #: need at least one same and one cross observation for this term
        ms_mask = mask & y[:, None]
        mc_mask = mask & (~y)[:, None]
        if not ms_mask.any() or not mc_mask.any():
            d[t] = 0.0
            continue
        s = vals[ms_mask]
        c = vals[mc_mask]
        pooled = math.sqrt(0.5 * (float(s.var()) + float(c.var()))) + 1e-6
        d[t] = (float(s.mean()) - float(c.mean())) / pooled
    n_obs = max(float(E.shape[0] * E.shape[1]), 1.0)
    d_shrunk = d * (n_obs / (n_obs + float(shrink)))
    w = np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX)
    tot = float(w.sum())
    if tot <= 1e-12:
        w = np.ones(T, dtype=np.float64)
    else:
        w = w * (T / tot)
        hi = float(w.max())
        if hi > WEIGHT_MAX:
            w = w * (WEIGHT_MAX / hi)
        w = np.clip(w, WEIGHT_MIN, WEIGHT_MAX)
    tol = np.clip(1.0 / (1.0 + np.maximum(d_shrunk, 0.0)),
                  TOL_MIN, TOL_MAX)
    return (tuple(float(v) for v in w),
            tuple(float(v) for v in tol))


def fit_edge_kind_parameters(
        kind_matrix: np.ndarray,
        kinds: Sequence[str],
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Fit bounded per-edge-kind weight and tolerance from fit-split pairs.

    ``kind_matrix`` is ``(n_pairs, len(kinds))`` with each column a
    same-is-higher similarity in [0, 1] (e.g. per-pair compatibility of a
    typed edge kind).  Missing/constant columns get neutral weight 1.0 and
    tolerance 1.0.  Zero-signal or low-support input returns all ones.
    """
    K = tuple(str(k) for k in kinds)
    if not K or len(set(K)) != len(K):
        raise ValueError("kinds must be non-empty and unique")
    A = np.asarray(kind_matrix, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    if A.ndim != 2 or A.shape[1] != len(K) or A.shape[0] != y.size:
        raise ValueError("kind_matrix shape %r incompatible with %d kinds / %d labels"
                         % (A.shape, len(K), y.size))
    neutral_w = {k: 1.0 for k in K}
    neutral_t = {k: 1.0 for k in K}
    if y.size == 0 or not np.isfinite(A).all():
        return neutral_w, neutral_t
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=len(set(objects)), min_support=min_support):
        return neutral_w, neutral_t
    A = np.clip(A, 0.0, 1.0)
    n_tot = float(len(y))
    sh = n_tot / (n_tot + float(shrink))
    weights: Dict[str, float] = {}
    tol: Dict[str, float] = {}
    for j, name in enumerate(K):
        col = A[:, j]
        s, c = col[y], col[~y]
        if s.size == 0 or c.size == 0:
            weights[name], tol[name] = 1.0, 1.0
            continue
        pooled = math.sqrt(0.5 * (float(s.var()) + float(c.var()))) + 1e-6
        d = (float(s.mean()) - float(c.mean())) / pooled
        d_shrunk = d * sh
        weights[name] = float(np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX))
        tol[name] = float(np.clip(1.0 / (1.0 + max(d_shrunk, 0.0)),
                                  TOL_MIN, TOL_MAX))
    return weights, tol


def fit_m70_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        edge_matrix: Optional[np.ndarray] = None,
        edge_kind_matrix: Optional[np.ndarray] = None,
        edge_kinds: Optional[Sequence[str]] = None,
        channel_weights: Optional[Mapping[str, float]] = None,
        structure_gain: float = 0.25,
        mode: str = ACTIVE_VSIM_MODE,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
        higher_is_more_similar: bool = True,
        descriptor_version: Optional[str] = None,
) -> VariableSimilarity:
    """The active fitted M70 profile: node + edge + edge-kind parameters.

    Fits on the fit split only (caller supplies fit-split pairs).  The
    returned profile defaults to ``structure_modulated`` so a fitted model
    can be passed directly to ``match_pair(..., vsim=profile)``.  Object
    splitting and the untouched confirm split are the caller's contract; no
    object ids are accepted from or leaked to candidates here.
    [Build J / L1] ``descriptor_version`` forwards to the node fitter
    (default: inferred from the matrix width, v1 or v2).
    """
    base = fit_variable_similarity(
        feature_matrix, labels, objects, shrink=shrink,
        min_support=min_support, mode=mode,
        channel_weights=channel_weights, structure_gain=structure_gain,
        higher_is_more_similar=higher_is_more_similar,
        descriptor_version=descriptor_version)
    ew, et = base.edge_weights, base.edge_tolerances
    if edge_matrix is not None:
        ew, et = fit_edge_parameters(edge_matrix, labels, objects,
                                     shrink=shrink, min_support=min_support)
    kw, kt = {}, {}
    if edge_kind_matrix is not None:
        if edge_kinds is None:
            K = EDGE_KINDS
        else:
            K = tuple(str(k) for k in edge_kinds)
        kw, kt = fit_edge_kind_parameters(edge_kind_matrix, K, labels, objects,
                                          shrink=shrink, min_support=min_support)
    return VariableSimilarity(
        weights=base.weights, tolerances=base.tolerances,
        edge_weights=ew, edge_tolerances=et,
        channel_weights=base.channel_weights, mode=mode,
        structure_gain=base.structure_gain, min_scale=base.min_scale,
        max_scale=base.max_scale, edge_kind_weights=kw,
        edge_kind_tolerances=kt, modulation_support_k=base.modulation_support_k,
        descriptor_version=base.descriptor_version)


def active_params(descriptor_version: str = "v1") -> VariableSimilarity:
    """Neutral but ACTIVE M70 path (structure_modulated, bounded gain).

    ``default_params()`` stays ``fixed`` for old callers; this helper lets a
    new M70 caller opt into the active tolerance-modulation path before a
    fitted profile is available (gain 0.25 with uniform tolerances).
    [Build J / L1] version-parameterised (v1 since [Part 3]).
    """
    p = default_params(descriptor_version)
    return VariableSimilarity(
        weights=p.weights, tolerances=p.tolerances,
        edge_weights=p.edge_weights, edge_tolerances=p.edge_tolerances,
        channel_weights=p.channel_weights, mode=ACTIVE_VSIM_MODE,
        structure_gain=0.25, min_scale=MOD_MIN_SCALE, max_scale=MOD_MAX_SCALE,
        descriptor_version=p.descriptor_version)


def fit_loo_variable_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects_a: Sequence[str],
        objects_b: Sequence[str],
        held_out: str,
        **kwargs: object,
) -> VariableSimilarity:
    """Object-level LOO: refit with every pair touching ``held_out`` removed."""
    keep = [i for i, (a, b) in enumerate(zip(objects_a, objects_b))
            if held_out not in (a, b)]
    X = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float64))[keep]
    y = [labels[i] for i in keep]
    objs = [objects_a[i] for i in keep] + [objects_b[i] for i in keep]
    return fit_variable_similarity(X, y, objs, **kwargs)  # type: ignore[arg-type]


def _dim_scale(params: VariableSimilarity, channel: str,
               confidence: Optional[float] = None,
               support: Optional[float] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
    """(weights, effective tolerances) for one feature-group channel.

    Effective scale per dim = READOUT_TEMPERATURE[ch] * tol**2, so the
    uniform/default model (w=1, tol=1) reproduces the shipped fixed kernel
    exp(-mean(mse) / T_ch) EXACTLY.  In ``structure_modulated`` mode an
    optional independent confidence multiplies the TOLERANCE by the bounded
    modulation scale (inside [min_scale, max_scale]) for the whole feature
    group; ``support`` shrinks that change smoothly toward 1.0 when low.
    Similarity is never multiplied directly, so high matches are never
    clipped to 1.0.
    """
    w = np.asarray(params.weights[channel], dtype=np.float64)
    t = np.asarray(params.tolerances[channel], dtype=np.float64)
    if confidence is not None and params.mode == "structure_modulated":
        s = modulation_scale(confidence, params, support=support)
        #: B1 contract: high structural agreement returns s > 1 and NARROWS
        #: (sharpens) tolerance by dividing; low agreement returns s < 1 and
        #: WIDENS tolerance.  Neutral s == 1 leaves tolerances unchanged.
        t = np.clip(t / max(s, 1e-6), TOL_MIN, TOL_MAX)
    return w, t


def _eval_mse(mse: np.ndarray, params: VariableSimilarity, channel: str,
              confidence: Optional[float] = None,
              support: Optional[float] = None) -> float:
    """Weighted mean of exp(-mse_d / (T_ch * t_eff_d^2)) in [0, 1].

    [Build J / L1] the temperature is the PROFILE's descriptor version
    (``readout_temperature_for`` returns the v1 dict itself for v1
    profiles, so the v1 kernel stays bit-identical).

    [Part 3] the v2 COLOUR [6, 7] metadata mask died with the v2
    descriptor (no v2 profile can be constructed any more).

    [1B.1] FEATURE_META_DIMS slicing at the VS choke point: a
    full-width mse (and full-width stored weights/tolerances) is
    restricted to contracts.feature_dims(channel) HERE, so metadata
    slots can never enter any VS distance (correspondence vnode /
    structure-modulated means, motifs, the fitter objective) and
    FEATURE_META_DIMS_V1 ablation is honoured by construction."""
    w, t = _dim_scale(params, channel, confidence, support=support)
    _full = int(CT.READOUT_DIMS_V1[channel])
    _fd = CT.feature_dims(channel)
    if len(_fd) != _full:
        if mse.shape[0] == _full:
            mse = mse[list(_fd)]
        if w.shape[0] == _full:
            w = w[list(_fd)]
            t = t[list(_fd)]
    scale = float(CT.readout_temperature_for(
        params.descriptor_version)[channel]) * (t ** 2)
    sub = np.exp(-np.maximum(mse, 0.0) / scale)
    tot = float(w.sum())
    if tot <= 1e-12:
        return float(np.mean(sub))
    return float(np.clip(np.dot(w, sub) / tot, 0.0, 1.0))


def channel_similarity(x_a: Sequence[float], x_b: Sequence[float],
                       params: VariableSimilarity, channel: str,
                       confidence: Optional[float] = None,
                       support: Optional[float] = None) -> float:
    """Weighted, tolerance-scaled readout agreement in [0, 1].

    Per dimension: exp(-(x_a - x_b)^2 / (T_ch * tol_eff^2)), weighted mean
    by bounded non-negative per-dim weights (uniform mean when all 0).
    With default params this equals the fixed temperature kernel.  All dims
    in one channel are one feature group and share the same modulation
    tolerance; ``support`` shrinks modulation toward neutral 1.0.
    """
    a = np.asarray(x_a, dtype=np.float64)
    b = np.asarray(x_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("vsim %s vector shape mismatch" % channel)
    _check_dims(channel, int(a.shape[0]), params.descriptor_version)
    return _eval_mse((a - b) ** 2, params, channel, confidence,
                     support=support)


def similarity_from_mse(mse: Sequence[float], params: VariableSimilarity,
                        channel: str,
                        confidence: Optional[float] = None,
                        support: Optional[float] = None) -> float:
    """Same kernel applied to a per-dimension mean squared difference
    vector (the fitter's ``feature_mse``).  Shared by the fitter and any
    evaluation so both use ONE formula and ONE temperature convention."""
    m = np.asarray(mse, dtype=np.float64)
    _check_dims(channel, int(m.shape[0]), params.descriptor_version)
    return _eval_mse(m, params, channel, confidence, support=support)


def edge_similarity(terms: Mapping[str, float],
                    params: VariableSimilarity,
                    *, kind: Optional[str] = None) -> float:
    """Weighted agreement of the edge-geometry terms (ONE dict input).

    Each term is a normalized similarity in [0, 1] supplied by the caller:
    ``bearing`` (wrapped angular agreement), ``distance_ratio`` (ratio
    agreement), ``co_present_frac`` (explicit missing-edge relation signal)
    and ``extra`` (extra-structure agreement).  Tolerance is applied as a
    sharpening exponent: sim ** (1 / tolerance), clipped to [0, 1].  When
    ``kind`` is supplied and the profile has fitted kind parameters, the
    kind tolerance sharpens and its bounded weight multiplies confidence.
    """
    vals: list[float] = []
    wts: list[float] = []
    for k, name in enumerate(EDGE_TERMS):
        if name not in terms:
            continue
        s = min(1.0, max(0.0, float(terms[name])))
        t = float(params.edge_tolerances[k])
        vals.append(s ** (1.0 / max(t, 1e-6)))
        wts.append(float(params.edge_weights[k]))
    if not vals:
        return 0.0
    tot = float(sum(wts))
    base = (float(np.mean(vals)) if tot <= 1e-12
            else float(sum(w * v for w, v in zip(wts, vals)) / tot))
    if kind is not None and kind in params.edge_kind_tolerances:
        kt = max(float(params.edge_kind_tolerances[kind]), 1e-6)
        kw = max(0.0, float(params.edge_kind_weights.get(kind, 1.0)))
        base = (max(0.0, min(1.0, base)) ** (1.0 / kt)) * kw
    return float(np.clip(base, 0.0, 1.0))


def modulation_scale(confidence: float, params: VariableSimilarity,
                     *, support: Optional[float] = None) -> float:
    """Bounded global-structure tightening factor, always inside [min, max].

    confidence in [0, 1] (e.g. independent geometry-only structural
    agreement).  Values > 1 mean higher agreement and tighten (narrow)
    tolerance; values < 1 mean lower agreement and widen tolerance.  With
    gain 0, or mode != structure_modulated, it is exactly 1.0.  When
    ``support`` is given, the departure from 1.0 shrinks smoothly by
    support/(support+k) so under-supported feature groups stay near neutral
    1.0.
    """
    if params.mode != "structure_modulated" or params.structure_gain <= 0.0:
        return 1.0
    c = float(confidence)
    if not math.isfinite(c):
        raise ValueError("confidence must be finite")
    c = float(np.clip(c, 0.0, 1.0))
    #: sign is intentional: keep 2*c - 1 (do NOT flip it)
    raw = 1.0 + float(params.structure_gain) * (2.0 * c - 1.0)
    raw = float(np.clip(raw, params.min_scale, params.max_scale))
    if support is not None:
        sup = float(support)
        if not math.isfinite(sup) or sup < 0.0:
            raise ValueError("support must be finite and >= 0")
        k = float(params.modulation_support_k)
        w_sup = 1.0 if k <= 1e-12 else sup / (sup + k)
        raw = 1.0 + (raw - 1.0) * w_sup
    return float(np.clip(raw, params.min_scale, params.max_scale))


def modulate_similarity(similarity: float, confidence: float,
                        params: VariableSimilarity) -> float:
    """Legacy helper: scale a similarity by the bounded modulation scale.

    Kept for bound tests only.  ``correspondence._score`` does NOT use it:
    structure modulation now widens/narrows the TOLERANCE (see
    ``channel_similarity(..., confidence=...)``), so high similarities are
    never clipped at 1.0 and raw node scores stay untouched for LLR.
    """
    s = float(np.clip(similarity, 0.0, 1.0))
    return float(np.clip(s * modulation_scale(confidence, params), 0.0, 1.0))


def reliability_from_auc(loo_aucs: Mapping[str, float], *,
                         floor: float = 0.05) -> Dict[str, float]:
    """Fit32-derived channel reliabilities from LOO AUCs (bounded).

    reliability_ch = clip(2 * (auc_ch - 0.5), floor, 1.0), normalised to
    mean 1.  A channel at chance (AUC 0.5) gets the floor, not a veto; a
    strongly calibrated channel gets more say.  Pure function of measured
    fit32 statistics -- no hardcoded channel exemption.
    """
    missing = set(CHANNELS) - set(loo_aucs)
    if missing:
        raise ValueError("missing AUC channels: %s" % sorted(missing))
    r = {}
    for ch in CHANNELS:
        a = float(loo_aucs[ch])
        if not math.isfinite(a):
            raise ValueError("AUC for %s must be finite" % ch)
        r[ch] = max(floor, min(1.0, 2.0 * (a - 0.5)))
    mean = sum(r.values()) / max(len(r), 1)
    if mean <= 1e-12:
        return {ch: 1.0 for ch in CHANNELS}
    return {ch: float(min(CHANNEL_WEIGHT_MAX, max(CHANNEL_WEIGHT_MIN,
                                                   r[ch] / mean)))
            for ch in CHANNELS}


def robust_fuse_channels(scores: Mapping[str, float],
                         reliabilities: Mapping[str, float],
                         *, c: float = 2.0,
                         channel_fuse_mode: str = "linear") -> float:
    """Reliability-weighted fusion of channel scores.

    [Build F] Default is ``"linear"``: the plain reliability-weighted
    arithmetic mean.  The old default ``"tukey"`` silently discarded a single
    dissenting channel (e.g. [.70,.20,.71,.69] -> ~.698 instead of .575),
    which is channel contamination of the fused evidence.  ``"tukey"`` stays
    only as an explicit opt-in ablation; it is no longer used by default.
    """
    if channel_fuse_mode not in ("tukey", "linear"):
        raise ValueError("unknown channel_fuse_mode %r" % (channel_fuse_mode,))
    channels = tuple(ch for ch in CHANNELS if ch in scores)
    if not channels:
        raise ValueError("at least one channel score is required")
    vals = np.asarray([float(scores[ch]) for ch in channels], dtype=np.float64)
    rel = np.asarray([max(0.0, float(reliabilities.get(ch, 1.0)))
                      for ch in channels], dtype=np.float64)
    if float(rel.sum()) <= 1e-12:
        rel = np.ones_like(rel)
    if channel_fuse_mode == "linear":
        return float(np.clip(np.dot(rel, vals) / float(rel.sum()), 0.0, 1.0))
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad
    if scale <= 1e-9:
        w = rel
    else:
        u = (vals - med) / (float(c) * scale)
        tukey = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        w = rel * tukey
        if float(w.sum()) <= 1e-12:          # every channel far out: no trim
            w = rel
    return float(np.clip(np.dot(w, vals) / float(w.sum()), 0.0, 1.0))


VALID = validity_mask
