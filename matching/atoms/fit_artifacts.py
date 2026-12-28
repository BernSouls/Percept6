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

Raw distance (per form): ``d_raw = mean_{j in V} dz_j^2`` with
``V = mask(a) & mask(b)`` and ``dz_j = (a_j - b_j) / g_j``; ``None``
(abstain) when ``|V| < min_dims_c``.  The invariance similarity is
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

from matching.atoms import v3_basis as V3
from matching.m70.calibration import LLRCurve, fit_evidence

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
MIN_PAIRS_PER_CURVE = 200
#: per-dim spread floor: max(std, SPREAD_FLOOR_REL * (1 + |mean|))
SPREAD_FLOOR_REL = 1e-3
SCHEMA = "atoms-fit-v1"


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
def raw_distance(a: V3.V3Block, b: V3.V3Block,
                 spread: Sequence[float], min_dims: int,
                 **kw) -> Optional[float]:
    """Mean squared z-distance over V = mask(a) & mask(b), or None
    (abstain) when |V| < min_dims.  ``spread`` is the form's FIT
    global_spread (g_j); global_mean cancels in the difference."""
    _reject_mask_kwargs(kw)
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
    n = int(both.sum())
    if n < int(min_dims):
        return None
    dz = (va - vb) / g
    return float(np.mean(dz[both] ** 2))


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


def tpr_at_fpr(pos_scores: Sequence[float], neg_scores: Sequence[float],
               fpr: float = 0.01) -> float:
    """TPR at the largest threshold whose FP count is <= fpr * n_neg
    (exact FP budget; constant scores honestly yield 0)."""
    pos = np.asarray([float(s) for s in pos_scores
                      if math.isfinite(float(s))], dtype=np.float64)
    neg = np.asarray([float(s) for s in neg_scores
                      if math.isfinite(float(s))], dtype=np.float64)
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
    min_dims: Dict[str, int]
    curves_raw: Dict[str, Optional[LLRCurve]]
    counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    split_map: Dict[str, str] = field(default_factory=dict)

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
            md = self.min_dims.get(form)
            if md is None or not (1 <= int(md) <= V3.FORM_DIMS[form]):
                raise ValueError("min_dims[%s] out of range" % form)
            c = self.curves_raw.get(form)
            if c is not None and c.chance != 0.0:
                raise ValueError("curves_raw[%s] chance must be 0.0" % form)

    # -- scoring ------------------------------------------------------
    def form_distance(self, channel: str,
                      forms_a: Mapping[str, V3.V3Block],
                      forms_b: Mapping[str, V3.V3Block], **kw
                      ) -> Tuple[str, Optional[float]]:
        """(selected form, d_raw or None-abstain) for a channel pair."""
        _reject_mask_kwargs(kw)
        form = select_form(channel, forms_a, forms_b)
        d = raw_distance(forms_a[form], forms_b[form],
                         self.global_spread[form], self.min_dims[form])
        return form, d

    def similarity_inv(self, channel: str,
                       forms_a: Mapping[str, V3.V3Block],
                       forms_b: Mapping[str, V3.V3Block], **kw
                       ) -> Optional[float]:
        _form, d = self.form_distance(channel, forms_a, forms_b, **kw)
        if d is None:
            return None
        return sim_inv(d, self.temperature_v3[_form])

    def score(self, channel: str, forms_a: Mapping[str, V3.V3Block],
              forms_b: Mapping[str, V3.V3Block], **kw) -> Optional[float]:
        """Calibrated LLR via L_c^raw; None when the selected form
        abstains (no curve fitted, or distance abstains)."""
        _reject_mask_kwargs(kw)
        form, d = self.form_distance(channel, forms_a, forms_b)
        curve = self.curves_raw.get(form)
        if d is None or curve is None:
            return None
        return float(curve.score(sim_cal(d, self.temperature_v3[form])))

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
            "min_dims": {f: int(self.min_dims[f]) for f in FORMS},
            "curves_raw": {f: (self.curves_raw[f].as_dict()
                               if self.curves_raw.get(f) is not None
                               else None) for f in FORMS},
            "counts": {f: dict(self.counts.get(f, {})) for f in FORMS},
            "split_map": dict(self.split_map),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AtomsFit":
        if data.get("schema") not in (None, SCHEMA):
            raise ValueError("unknown atoms-fit schema %r"
                             % (data.get("schema"),))
        curves: Dict[str, Optional[LLRCurve]] = {}
        for f in FORMS:
            cd = (data.get("curves_raw") or {}).get(f)  # type: ignore[attr-defined]
            curves[f] = LLRCurve.from_dict(cd) if cd else None  # type: ignore[arg-type]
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
            min_dims={f: int(data["min_dims"][f])  # type: ignore[index]
                      for f in FORMS},
            curves_raw=curves,
            counts={f: {k: int(v) for k, v in
                        (data.get("counts") or {}).get(f, {}).items()}  # type: ignore[attr-defined]
                    for f in FORMS},
            split_map={k: str(v) for k, v in
                       (data.get("split_map") or {}).items()},  # type: ignore[attr-defined]
        )

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1,
                                         sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "AtomsFit":
        return cls.from_dict(json.loads(Path(path).read_text()))
