"""Percept6 Learned Atoms - FIT artifacts + raw-distance calibration
(Part 2.5a, spec v11.0).

Frozen on the FIT split ONLY (see ``tracks.assign_splits`` /
``assert_split_hygiene``; instance_group isolation is a split-level
property enforced fail-closed before any fitting):

* ``global_mean`` / ``global_spread`` (g_j) per v3 form - per-dim
  location/scale over FIT blocks (valid dims only; spread floored
  relative to |mean| so a constant FIT dim cannot explode dz).
  Global weights are FIXED at 1.0 (no learned per-dim weights in
  2.5a).
* ``READOUT_TEMPERATURE_V3`` (T_c) per form - label-free, fitted by
  bisection on FIT cross-pairs so the mean random-pair agreement
  ``exp(-d_raw / T_c)`` equals e^-1 (the v2 convention).
* ``min_dims_c`` per form (``v3_basis.MIN_DIMS``, frozen).
* ``L_c^raw`` per form - LLR curves over the calibration similarity
  ``sim_cal = 1 / (1 + exp(clip(d_raw / T_c, -60, 60)))`` fitted with
  ``matching.m70.calibration.fit_evidence`` (chance frozen at 0.0).
  A curve ABSTAINS (None) below ``MIN_PAIRS_PER_CURVE`` valid
  positive or negative FIT pairs.

Raw distance (per form): bounded per-dim kernel
``d_raw = mean_{j in V} (1 - exp(-dz_j^2 / T_dim,c))`` with
``V = mask(a) & mask(b)`` and ``dz_j = (a_j - b_j) / g_j``; ``None``
(abstain) when ``|V| < min_dims_c``.  [2.5a audit] the unbounded
mean-dz^2 let one corrupted dim (shadow crossing a ring) sink a
true pair; the bounded kernel (v2's proven per-dim combination)
caps per-dim damage at 1 and closed half the SURFACE dev gap.
``T_dim,c`` is FIT-only label-free (mean FIT-negative kernel
agreement = e^-1, v2 convention).  The invariance similarity is
``sim_inv = exp(-d_raw / T_c)`` (NOT the sigmoid - the sigmoid is
only the calibration input).  Zero masks: any ``*mask*`` keyword to
a public entry point raises (fail-closed).  OpenCV-free.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import learned_atoms.v3_basis as V3
from similarity_scoring.calibration import LLRCurve, fit_evidence

FORMS: Tuple[str, ...] = ("BOUNDARY-full", "BOUNDARY-collapsed",
                          "COLOUR", "SURFACE", "LAYOUT-pol", "LAYOUT-ax")
FORM_CHANNEL: Dict[str, str] = {
    "BOUNDARY-full": "BOUNDARY", "BOUNDARY-collapsed": "BOUNDARY",
    "COLOUR": "COLOUR", "SURFACE": "SURFACE",
    "LAYOUT-pol": "LAYOUT", "LAYOUT-ax": "LAYOUT",
}
#: channel -> candidate forms (two-sided selection picks one)
CHANNEL_FORMS: Dict[str, Tuple[str, ...]] = {
    "BOUNDARY": V3.BOUNDARY_FORMS, "COLOUR": ("COLOUR",),
    "SURFACE": ("SURFACE",), "LAYOUT": V3.LAYOUT_FORMS,
}
RELATION_RAW = "raw"
#: [Part 3] blended-curve relations (vocabulary-mixture distances;
#: separate coarse-only / fine curves, never mixed with L_c^raw).
RELATION_BLEND_COARSE = "blend-coarse"
RELATION_BLEND_FINE = "blend-fine"
BLEND_MODES = ("coarse_only", "fine")
MIN_PAIRS_PER_CURVE = 200

#: [2.5b] diagnostic reporting floor: per-form RAW (pre-curve)
#: TPR@1%FPR must reach this on BOTH held-out splits (dev + test)
#: for a GO verdict in the --full report.  Reporting only -- no
#: production gate consumes it; 0.50 = at least half the positives
#: recovered at a 1% false-positive budget.
REPORT_FLOOR_TPR = 0.50
#: per-dim spread floor: max(std, SPREAD_FLOOR_REL * (1 + |mean|))
SPREAD_FLOOR_REL = 1e-3
SCHEMA = "atoms-fit-v4"  # [1D.5] FORM_DIMS changed (BASIS v6: SURFACE 12, LAYOUT-pol 35, LAYOUT-ax 18, BOUNDARY-full 18, COLOUR 8)


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


# --------------------------------------------------------------- globals
def compute_globals(blocks_by_form: Mapping[str, Iterable[V3.V3Block]],
                    **kw) -> Tuple[Dict[str, Tuple[float, ...]],
                                   Dict[str, Tuple[float, ...]]]:
    """Per-form (global_mean, global_spread) over FIT blocks.

    Only dims valid on a block contribute.  A dim never valid in FIT
    gets mean 0.0 / spread 1.0 (it can only enter a distance if a
    later patch marks it valid on both sides - documented fallback).
    Spread uses ddof=1 and the relative floor above."""
    _reject_mask_kwargs(kw)
    means: Dict[str, Tuple[float, ...]] = {}
    spreads: Dict[str, Tuple[float, ...]] = {}
    for form in FORMS:
        dim = V3.FORM_DIMS[form]
        cols: List[List[float]] = [[] for _ in range(dim)]
        for blk in blocks_by_form.get(form, ()):
            if not blk.valid:
                continue  # [Audit B1] invalid blocks never enter FIT stats
            if (form == "COLOUR"
                    and blk.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
                # [Part 2A3] achromatic blocks (vec ~ 0) would shrink
                # the COLOUR spread toward the shadow-noise floor;
                # they abstain pair-wise anyway, so exclude them
                # from FIT globals entirely.
                continue
            if len(blk.vec) != dim:
                raise ValueError("block for %s has len %d != %d"
                                 % (form, len(blk.vec), dim))
            for j, ok in enumerate(blk.valid_mask):
                if ok:
                    cols[j].append(float(blk.vec[j]))
        mu = np.zeros(dim)
        sd = np.ones(dim)
        for j, vals in enumerate(cols):
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            mu[j] = float(arr.mean())
            s = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            sd[j] = max(s, SPREAD_FLOOR_REL * (1.0 + abs(mu[j])), 1e-12)
        means[form] = tuple(float(v) for v in mu)
        spreads[form] = tuple(float(v) for v in sd)
    return means, spreads


# -------------------------------------------------------------- distance
def dz2_vector(a: V3.V3Block, b: V3.V3Block,
               spread: Sequence[float], min_dims: int,
               **kw) -> Optional[np.ndarray]:
    """Per-dim squared z-distances over V = mask(a) & mask(b), or
    None (abstain) when |V| < min_dims.  ``spread`` is the form's FIT
    global_spread (g_j); global_mean cancels in the difference."""
    _reject_mask_kwargs(kw)
    # [Audit B1] an invalid block (flat BOUNDARY, low-contrast LAYOUT,
    # SNR-abstained COLOUR) carries no measurement, whatever its mask
    # bits say — never scored.
    if not (a.valid and b.valid):
        return None
    # [Audit C5] pair-level achromatic abstention: both sides below
    # the chroma floor carry no COLOUR identity signal (their
    # distance is ~0 to EVERY achromatic patch).  One achromatic
    # side vs a chromatic side is a valid mismatch measurement.
    if (a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
            and b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
        return None
    if len(a.vec) != len(b.vec) or len(a.vec) != len(spread):
        raise ValueError("vec/spread length mismatch: %d / %d / %d"
                         % (len(a.vec), len(b.vec), len(spread)))
    va = np.asarray(a.vec, dtype=np.float64)
    vb = np.asarray(b.vec, dtype=np.float64)
    g = np.asarray(spread, dtype=np.float64)
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))
            and np.all(np.isfinite(g)) and np.all(g > 0.0)):
        raise ValueError("non-finite vec/spread or non-positive spread")
    both = np.array([x and y for x, y in zip(a.valid_mask, b.valid_mask)])
    if int(both.sum()) < int(min_dims):
        return None
    dz = (va - vb) / g
    return dz[both] ** 2


def kernel_distance(dz2: Sequence[float], kernel_temp: float) -> float:
    """Bounded per-dim kernel distance mean_j (1 - exp(-dz2_j / T_dim))
    in [0, 1): 0 = identical, ->1 when every dim disagrees."""
    t = float(kernel_temp)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("kernel_temp must be finite > 0, got %r" % (t,))
    arr = np.asarray(dz2, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("empty dz2 vector")
    return float(np.mean(1.0 - np.exp(-arr / t)))


def raw_distance(a: V3.V3Block, b: V3.V3Block,
                 spread: Sequence[float], min_dims: int,
                 kernel_temp: float = 1.0, **kw) -> Optional[float]:
    """Bounded kernel d_raw over V = mask(a) & mask(b), or None
    (abstain) when |V| < min_dims."""
    _reject_mask_kwargs(kw)
    dz2 = dz2_vector(a, b, spread, min_dims)
    if dz2 is None:
        return None
    return kernel_distance(dz2, kernel_temp)


def fit_kernel_temperature(neg_dz2: Iterable[Sequence[float]], **kw) -> float:
    """Label-free T_dim,c: bisection so the mean FIT-negative kernel
    agreement mean_j exp(-dz2_j / T) equals e^-1 (v2 convention).
    Degenerate inputs (no rows, or all dz2 == 0) return 1.0."""
    _reject_mask_kwargs(kw)
    rows = [np.asarray(r, dtype=np.float64) for r in neg_dz2
            if r is not None and len(r) > 0]
    if not rows:
        return 1.0
    mx = max(float(r.max()) for r in rows)
    if not (math.isfinite(mx) and mx > 0.0):
        return 1.0
    # [Audit C6] unreachable-target guard: the agreement floor as
    # T->0 is the share of zero DIMENSIONS (empty histogram bins
    # produce those without whole rows being zero); if that share
    # exceeds the e^-1 target the bisection collapses T -> 1e-12.
    if float(np.mean([np.mean(r == 0.0) for r in rows])) \
            > math.exp(-1.0):
        return float(min(float(r[r > 0.0].min()) for r in rows
                         if np.any(r > 0.0)))
    target = math.exp(-1.0)
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        m = float(np.mean([np.mean(np.exp(-r / mid)) for r in rows]))
        if m > target:
            hi = mid
        else:
            lo = mid
    return float(math.sqrt(lo * hi))


def sim_cal(d_raw: float, temperature: float) -> float:
    """Calibration similarity: 1 / (1 + exp(clip(d/T, -60, 60)))."""
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    z = float(np.clip(float(d_raw) / t, -60.0, 60.0))
    return 1.0 / (1.0 + math.exp(z))


def sim_inv(d_raw: float, temperature: float) -> float:
    """Invariance similarity exp(-d/T) (NOT the sigmoid)."""
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    return float(math.exp(-max(0.0, float(d_raw)) / t))


def select_form(channel: str, forms_a: Mapping[str, V3.V3Block],
                forms_b: Mapping[str, V3.V3Block]) -> str:
    """Two-sided form selection for a channel (spec rules)."""
    if channel == "BOUNDARY":
        return V3.select_boundary_form(forms_a["BOUNDARY-full"],
                                       forms_b["BOUNDARY-full"])
    if channel == "LAYOUT":
        return V3.select_layout_form(forms_a["LAYOUT-pol"],
                                     forms_b["LAYOUT-pol"])
    if channel in CHANNEL_FORMS:
        return channel
    raise ValueError("unknown channel %r" % (channel,))


# ------------------------------------------------------------ temperature
def fit_temperature(d_neg: Sequence[float], **kw) -> float:
    """Label-free T_c: bisection so mean exp(-d/T) over FIT random
    cross-pairs equals e^-1 (v2 convention).  Degenerate inputs
    (no finite d, or all d == 0) return 1.0 (documented)."""
    _reject_mask_kwargs(kw)
    ds = np.asarray([float(d) for d in d_neg
                     if d is not None and math.isfinite(float(d))],
                    dtype=np.float64)
    if ds.size == 0 or float(ds.max()) <= 0.0:
        return 1.0
    if float(ds.min()) < 0.0:
        raise ValueError("negative d_raw in temperature fit")
    # [Audit] if more than e^-1 of distances are exactly 0 the target
    # mean exp(-d/T) = e^-1 is unreachable (limit as T->0 is P(d=0))
    # and bisection would silently collapse T toward 1e-12.  Fall
    # back to the smallest positive distance scale (documented).
    if float(np.mean(ds == 0.0)) > math.exp(-1.0):
        return float(ds[ds > 0.0].min())
    target = math.exp(-1.0)
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if float(np.mean(np.exp(-ds / mid))) > target:
            hi = mid
        else:
            lo = mid
    return float(math.sqrt(lo * hi))


# ----------------------------------------------------------------- curves
def fit_form_curve(form: str, d_pos: Sequence[Optional[float]],
                   objs_pos: Sequence[Tuple[str, str]],
                   d_neg: Sequence[Optional[float]],
                   objs_neg: Sequence[Tuple[str, str]],
                   temperature: float, **kw) -> Optional[LLRCurve]:
    """Fit L_c^raw for one form, or None (abstain) when either class
    has < MIN_PAIRS_PER_CURVE valid (finite, non-abstained) pairs or
    the calibrator returns the neutral zero-signal curve."""
    _reject_mask_kwargs(kw)
    if form not in FORMS:
        raise ValueError("unknown form %r" % (form,))
    # [Audit] zip would silently truncate mismatched lists — fail loud.
    if len(d_pos) != len(objs_pos) or len(d_neg) != len(objs_neg):
        raise ValueError(
            "distances/objs length mismatch for %s: pos %d/%d neg %d/%d"
            % (form, len(d_pos), len(objs_pos), len(d_neg), len(objs_neg)))
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    vp, op = [], []
    for d, (oa, ob) in zip(d_pos, objs_pos):
        if d is not None and math.isfinite(float(d)):
            vp.append(sim_cal(float(d), t))
            op.append((oa, ob))
    vn, on = [], []
    for d, (oa, ob) in zip(d_neg, objs_neg):
        if d is not None and math.isfinite(float(d)):
            vn.append(sim_cal(float(d), t))
            on.append((oa, ob))
    if len(vp) < MIN_PAIRS_PER_CURVE or len(vn) < MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence(vp + vn, [True] * len(vp) + [False] * len(vn),
                         [o for o, _ in op + on], [o for _, o in op + on],
                         form, RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None  # neutral zero-signal curve -> abstain
    return curve


def fit_blend_form_curve(form: str, d_pos: Sequence[Optional[float]],
                         objs_pos: Sequence[Tuple[str, str]],
                         d_neg: Sequence[Optional[float]],
                         objs_neg: Sequence[Tuple[str, str]],
                         temperature: float, mode: str, **kw
                         ) -> Optional[LLRCurve]:
    """Fit one ``L_c^blend`` curve (coarse-only or fine mode), or
    None (abstain).

    Counts NON-None finite distances per class against
    ``MIN_PAIRS_PER_CURVE`` (200 pos + 200 neg); below the floor -
    or on a neutral zero-signal calibrator output - the curve is
    None and callers abstain.  A blended LLR is NEVER filled with
    0.0 for a missing curve (that fabrication path exists only in
    the legacy raw ``score2`` fallback, pinned by Part 2.5a tests).
    """
    _reject_mask_kwargs(kw)
    if form not in FORMS:
        raise ValueError("unknown form %r" % (form,))
    if mode not in BLEND_MODES:
        raise ValueError("unknown blend mode %r" % (mode,))
    if len(d_pos) != len(objs_pos) or len(d_neg) != len(objs_neg):
        raise ValueError(
            "distances/objs length mismatch for %s: pos %d/%d neg %d/%d"
            % (form, len(d_pos), len(objs_pos), len(d_neg), len(objs_neg)))
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    vp, op = [], []
    for d, (oa, ob) in zip(d_pos, objs_pos):
        if d is not None and math.isfinite(float(d)):
            vp.append(sim_cal(float(d), t))
            op.append((oa, ob))
    vn, on = [], []
    for d, (oa, ob) in zip(d_neg, objs_neg):
        if d is not None and math.isfinite(float(d)):
            vn.append(sim_cal(float(d), t))
            on.append((oa, ob))
    if len(vp) < MIN_PAIRS_PER_CURVE or len(vn) < MIN_PAIRS_PER_CURVE:
        return None
    relation = RELATION_BLEND_COARSE if mode == "coarse_only" \
        else RELATION_BLEND_FINE
    curve = fit_evidence(vp + vn, [True] * len(vp) + [False] * len(vn),
                         [o for o, _ in op + on], [o for _, o in op + on],
                         form, relation)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None  # neutral zero-signal curve -> abstain, never 0.0
    return curve


def tpr_at_fpr(pos_scores: Sequence[float], neg_scores: Sequence[float],
               fpr: float = 0.01,
               pos_tie: Optional[Sequence[float]] = None,
               neg_tie: Optional[Sequence[float]] = None) -> float:
    """TPR at the largest threshold whose FP count is <= fpr * n_neg
    (exact FP budget; constant scores honestly yield 0).

    [1C.1 tie-breaking] calibrated scores saturate in the curve's
    flat top/bottom regions (every sim beyond the last knot midpoint
    maps to the same LLR), so top-bin ties made post-curve TPR
    collapse to 0.000 even when the raw ranking was perfect.
    ``pos_tie``/``neg_tie`` (normalized raw distance ``-d / T_c``,
    higher = closer) break score ties lexicographically: thresholds
    are (score, tie) pairs, exact FP budget on the pair order.
    Without ties the legacy score-only behaviour is unchanged."""
    # [Audit] non-finite scores are a caller bug (abstentions must be
    # excluded by the CALLER and reported as coverage, consistently
    # across arms) — fail loud instead of silently changing denominators.
    pos = np.asarray([float(s) for s in pos_scores], dtype=np.float64)
    neg = np.asarray([float(s) for s in neg_scores], dtype=np.float64)
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(neg))):
        raise ValueError("non-finite scores in tpr_at_fpr")
    if (pos_tie is None) != (neg_tie is None):
        raise ValueError("pos_tie and neg_tie must be given together")
    if pos_tie is not None:
        pt = np.asarray([float(s) for s in pos_tie], dtype=np.float64)
        nt = np.asarray([float(s) for s in neg_tie], dtype=np.float64)
        if pt.shape != pos.shape or nt.shape != neg.shape:
            raise ValueError("tie arrays must match score shapes")
        if not (np.all(np.isfinite(pt)) and np.all(np.isfinite(nt))):
            raise ValueError("non-finite ties in tpr_at_fpr")
        if pos.size == 0 or neg.size == 0:
            return 0.0
        max_fp = int(float(fpr) * neg.size)
        pos_sorted = np.sort(pos)
        neg_sorted = np.sort(neg)
        best = 0.0
        for s in np.unique(pos)[::-1]:
            gt_fp = neg.size - int(np.searchsorted(
                neg_sorted, s, side="right"))
            gt_tp = pos.size - int(np.searchsorted(
                pos_sorted, s, side="right"))
            eq_nt = np.sort(nt[neg == s])
            eq_pt = np.sort(pt[pos == s])
            #: [S2.2-10] sorted tie arrays + searchsorted replace
            #: the per-threshold np.sum scans (quadratic in tie-
            #: group size under heavy ties).  Counts are exact:
            #: #{x >= t} == size - searchsorted(x_sorted, t, 'left').
            for t in np.unique(eq_pt)[::-1]:
                fp = gt_fp + int(eq_nt.size - np.searchsorted(
                    eq_nt, t, side="left"))
                if fp <= max_fp:
                    tp = (gt_tp + int(eq_pt.size - np.searchsorted(
                        eq_pt, t, side="left"))) / pos.size
                    best = max(best, tp)
        return float(best)
    if pos.size == 0 or neg.size == 0:
        return 0.0
    max_fp = int(float(fpr) * neg.size)
    neg_sorted = np.sort(neg)
    best = 0.0
    for s in np.unique(pos):
        fp = int(neg.size - np.searchsorted(neg_sorted, s, side="left"))
        if fp <= max_fp:
            tp = float(np.mean(pos >= s))
            best = max(best, tp)
    return float(best)


# --------------------------------------------------------------- artifact
@dataclass(frozen=True)
class AtomsFit:
    """Frozen FIT artifacts for raw-mode (2.5a) v3 scoring."""
    basis_version: str
    mode: str
    global_mean: Dict[str, Tuple[float, ...]]
    global_spread: Dict[str, Tuple[float, ...]]
    temperature_v3: Dict[str, float]
    kernel_temperature: Dict[str, float]
    min_dims: Dict[str, int]
    curves_raw: Dict[str, Optional[LLRCurve]]
    counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    split_map: Dict[str, str] = field(default_factory=dict)
    #: [Part 3] cross-fitted blended curves per mode (None per form
    #: until a --full FIT supplies >= MIN_PAIRS_PER_CURVE non-None
    #: OOF pairs per class; missing blend curves ALWAYS abstain in
    #: metric.py - never the raw 0.0 fallback).
    curves_blend_coarse: Dict[str, Optional[LLRCurve]] = \
        field(default_factory=dict)
    curves_blend_fine: Dict[str, Optional[LLRCurve]] = \
        field(default_factory=dict)
    #: [Part 3] serialized deployable HierarchicalVocab (vocab.py
    #: ``to_dict``) refit on full labelled FIT; None in raw-only
    #: mode.  Stored as a plain dict so this module stays
    #: import-cycle-free (vocab.py imports fit_artifacts).
    vocab: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        if self.basis_version != V3.BASIS_VERSION:
            raise ValueError("basis_version %r != %r"
                             % (self.basis_version, V3.BASIS_VERSION))
        for form in FORMS:
            for name, table in (("global_mean", self.global_mean),
                                ("global_spread", self.global_spread)):
                vals = table.get(form)
                if vals is None or len(vals) != V3.FORM_DIMS[form]:
                    raise ValueError("%s[%s] must have %d dims"
                                     % (name, form, V3.FORM_DIMS[form]))
                if not all(math.isfinite(float(v)) for v in vals):
                    raise ValueError("%s[%s] non-finite" % (name, form))
            if any(float(v) <= 0.0 for v in self.global_spread[form]):
                raise ValueError("global_spread[%s] must be > 0" % form)
            t = self.temperature_v3.get(form)
            if t is None or not (math.isfinite(float(t)) and float(t) > 0.0):
                raise ValueError("temperature_v3[%s] must be finite > 0"
                                 % form)
            kt = self.kernel_temperature.get(form)
            if kt is None or not (math.isfinite(float(kt))
                                  and float(kt) > 0.0):
                raise ValueError("kernel_temperature[%s] must be > 0"
                                 % form)
            md = self.min_dims.get(form)
            if md is None or not (1 <= int(md) <= V3.FORM_DIMS[form]):
                raise ValueError("min_dims[%s] out of range" % form)
            c = self.curves_raw.get(form)
            if c is not None and c.chance != 0.0:
                raise ValueError("curves_raw[%s] chance must be 0.0" % form)
        #: [Part 3] normalise blend-curve tables (missing -> None
        #: per form) and validate chance + vocab basis.
        for _name in ("curves_blend_coarse", "curves_blend_fine"):
            _tab = dict(getattr(self, _name) or {})
            for form in FORMS:
                _c = _tab.get(form)
                if _c is not None and _c.chance != 0.0:
                    raise ValueError("%s[%s] chance must be 0.0"
                                     % (_name, form))
                _tab[form] = _c
            object.__setattr__(self, _name, _tab)
        if self.vocab is not None:
            _vb = self.vocab.get("basis_version")
            if _vb is not None and str(_vb) != self.basis_version:
                raise ValueError(
                    "vocab basis_version %r != fit %r (hard reject)"
                    % (_vb, self.basis_version))

    # -- scoring ------------------------------------------------------
    def form_distance(self, channel: str,
                      forms_a: Mapping[str, V3.V3Block],
                      forms_b: Mapping[str, V3.V3Block], **kw
                      ) -> Tuple[str, Optional[float]]:
        """(selected form, d_raw or None-abstain) for a channel pair."""
        _reject_mask_kwargs(kw)
        form = select_form(channel, forms_a, forms_b)
        d = raw_distance(forms_a[form], forms_b[form],
                         self.global_spread[form], self.min_dims[form],
                         self.kernel_temperature[form])
        return form, d

    def similarity_inv(self, channel: str,
                       forms_a: Mapping[str, V3.V3Block],
                       forms_b: Mapping[str, V3.V3Block], **kw
                       ) -> Optional[float]:
        _form, d = self.form_distance(channel, forms_a, forms_b, **kw)
        if d is None:
            return None
        return sim_inv(d, self.temperature_v3[_form])

    def score2(self, channel: str, forms_a: Mapping[str, V3.V3Block],
               forms_b: Mapping[str, V3.V3Block], **kw
               ) -> Optional[Tuple[float, float]]:
        """(calibrated LLR, raw tie-break) for a channel pair.

        [1C.1] the raw term ``-d / T_form`` (higher = closer) breaks
        calibrated top-bin ties in ranking metrics (``tpr_at_fpr``)
        exactly, with no epsilon distortion of the LLR.  Sparse
        FALLBACK forms with no fitted curve (BOUNDARY-collapsed /
        LAYOUT-ax under MIN_PAIRS_PER_CURVE) return the neutral
        zero-signal LLR 0.0 -- a valid score, not an abstention --
        so they keep coverage; only a distance abstention (d None)
        returns None."""
        _reject_mask_kwargs(kw)
        form, d = self.form_distance(channel, forms_a, forms_b)
        if d is None:
            return None
        t = float(self.temperature_v3[form])
        raw = -float(d) / t
        curve = self.curves_raw.get(form)
        if curve is None:
            return (0.0, raw)
        return (float(curve.score(sim_cal(d, t))), raw)

    def score(self, channel: str, forms_a: Mapping[str, V3.V3Block],
              forms_b: Mapping[str, V3.V3Block], **kw) -> Optional[float]:
        """Calibrated LLR via L_c^raw; None only when the selected
        form's distance abstains (un-curved forms fall back to the
        neutral 0.0 -- see score2)."""
        r = self.score2(channel, forms_a, forms_b, **kw)
        return None if r is None else r[0]

    # -- serialization --------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "basis_version": self.basis_version,
            "mode": self.mode,
            "global_weights_fixed": 1.0,
            "global_mean": {f: [float(v) for v in self.global_mean[f]]
                            for f in FORMS},
            "global_spread": {f: [float(v) for v in self.global_spread[f]]
                              for f in FORMS},
            "temperature_v3": {f: float(self.temperature_v3[f])
                               for f in FORMS},
            "kernel_temperature": {f: float(self.kernel_temperature[f])
                                   for f in FORMS},
            "min_dims": {f: int(self.min_dims[f]) for f in FORMS},
            "curves_raw": {f: (self.curves_raw[f].as_dict()
                               if self.curves_raw.get(f) is not None
                               else None) for f in FORMS},
            "counts": {f: dict(self.counts.get(f, {})) for f in FORMS},
            "split_map": dict(self.split_map),
            "curves_blend_coarse": {
                f: (self.curves_blend_coarse[f].as_dict()
                    if self.curves_blend_coarse.get(f) is not None
                    else None) for f in FORMS},
            "curves_blend_fine": {
                f: (self.curves_blend_fine[f].as_dict()
                    if self.curves_blend_fine.get(f) is not None
                    else None) for f in FORMS},
            "vocab": (dict(self.vocab) if self.vocab is not None
                      else None),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AtomsFit":
        # [Audit C4] old artifacts must fail loud, never silently
        # score with wrong-meaning features (kernel_temperature
        # previously defaulted to 1.0 on pre-kernel JSONs).
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown atoms-fit schema %r (expected %r); "
                             "refit required" % (data.get("schema"), SCHEMA))
        _kt = data.get("kernel_temperature")
        if not isinstance(_kt, dict) or any(f not in _kt for f in FORMS):
            raise ValueError("atoms-fit artifact missing "
                             "kernel_temperature for some forms; "
                             "refit required")
        curves: Dict[str, Optional[LLRCurve]] = {}
        for f in FORMS:
            cd = (data.get("curves_raw") or {}).get(f)  # type: ignore[attr-defined]
            curves[f] = LLRCurve.from_dict(cd) if cd else None  # type: ignore[arg-type]

        def _blend(key: str) -> Dict[str, Optional[LLRCurve]]:
            out: Dict[str, Optional[LLRCurve]] = {}
            for f in FORMS:
                cd2 = (data.get(key) or {}).get(f)  # type: ignore[attr-defined]
                out[f] = LLRCurve.from_dict(cd2) if cd2 else None  # type: ignore[arg-type]
            return out

        return cls(
            basis_version=str(data["basis_version"]),
            mode=str(data["mode"]),
            global_mean={f: tuple(float(v) for v in
                                  data["global_mean"][f])  # type: ignore[index]
                         for f in FORMS},
            global_spread={f: tuple(float(v) for v in
                                    data["global_spread"][f])  # type: ignore[index]
                           for f in FORMS},
            temperature_v3={f: float(data["temperature_v3"][f])  # type: ignore[index]
                            for f in FORMS},
            kernel_temperature={f: float(_kt[f]) for f in FORMS},
            min_dims={f: int(data["min_dims"][f])  # type: ignore[index]
                      for f in FORMS},
            curves_raw=curves,
            counts={f: {k: int(v) for k, v in
                        (data.get("counts") or {}).get(f, {}).items()}  # type: ignore[attr-defined]
                    for f in FORMS},
            split_map={k: str(v) for k, v in
                       (data.get("split_map") or {}).items()},  # type: ignore[attr-defined]
            curves_blend_coarse=_blend("curves_blend_coarse"),
            curves_blend_fine=_blend("curves_blend_fine"),
            vocab=(dict(data["vocab"])  # type: ignore[arg-type]
                   if data.get("vocab") is not None else None),
        )

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1,
                                         sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "AtomsFit":
        return cls.from_dict(json.loads(Path(path).read_text()))
