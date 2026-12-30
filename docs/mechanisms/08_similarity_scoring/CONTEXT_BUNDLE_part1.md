# CONTEXT BUNDLE — 08_similarity_scoring

HEAD: 0da90bde12b79d5f23a761b65650628fc5431a15  (commit date 2026-12-30)

## Owned files (primary ownership)

- `matching/m70/bounded_knobs.py` (180 lines)
- `matching/m70/calibration.py` (695 lines)
- `matching/m70/correspondence.py` (3149 lines)
- `matching/m70/motifs.py` (356 lines)
- `matching/m70/pipeline.py` (574 lines)
- `matching/m70/query_weighting.py` (707 lines)
- `matching/m70/recognition.py` (83 lines)
- `matching/m70/retrieval.py` (465 lines)
- `matching/m70/salience.py` (293 lines)
- `matching/m70/variable_similarity.py` (855 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:matching/m70/bounded_knobs.py`
- block 3: `owned:matching/m70/calibration.py`
- block 4: `owned:matching/m70/correspondence.py`
- block 5: `owned:matching/m70/motifs.py`
- block 6: `owned:matching/m70/pipeline.py`
- block 7: `owned:matching/m70/query_weighting.py`
- block 8: `owned:matching/m70/recognition.py`
- block 9: `owned:matching/m70/retrieval.py`
- block 10: `owned:matching/m70/salience.py`
- block 11: `owned:matching/m70/variable_similarity.py`
- block 12: `ext:matching/m70/__init__.py:CHANNELS`
- block 13: `ext:matching/m70/continuity.py:KIND_FAMILY`
- block 14: `ext:matching/m70/continuity.py:W_MIN`
- block 15: `ext:matching/m70/continuity.py:_normed`
- block 16: `ext:matching/m70/continuity.py:_wrap`
- block 17: `ext:matching/m70/continuity.py:_wrap_signed_pi`
- block 18: `ext:matching/m70/continuity.py:build_channel_geometries`
- block 19: `ext:matching/m70/continuity.py:dim_agreement`
- block 20: `ext:matching/m70/continuity.py:geometry_only_weight`
- block 21: `ext:matching/m70/continuity.py:kind_affinity`
- block 22: `ext:matching/m70/contracts.py:COLOUR_CONSTANCY_MODES`
- block 23: `ext:matching/m70/contracts.py:ChannelGeometry`
- block 24: `ext:matching/m70/contracts.py:GeometryEdge`
- block 25: `ext:matching/m70/contracts.py:KERNEL_MODE`
- block 26: `ext:matching/m70/contracts.py:KERNEL_MODES`
- block 27: `ext:matching/m70/contracts.py:PlaceMap`
- block 28: `ext:matching/m70/contracts.py:READOUT_DIMS`
- block 29: `ext:matching/m70/contracts.py:READOUT_SCALES`
- block 30: `ext:matching/m70/contracts.py:READOUT_TEMPERATURE`
- block 31: `ext:matching/m70/contracts.py:SharedAlignment`
- block 32: `ext:matching/m70/placemap.py:_in_region`
- block 33: `ext:matching/m70/placemap.py:build_place_map`
- block 34: `caller:p6ext/runner.py:14`
- block 35: `caller:p6ext/runner.py:110`
- block 36: `caller:p6ext/runner.py:545`
- block 37: `caller:scripts/build_atoms_fit.py:43`
- block 38: `caller:scripts/build_atoms_fit.py:480`
- block 39: `caller:scripts/build_atoms_fit.py:551`
- block 40: `caller:scripts/co3d_eval_adapter.py:49`
- block 41: `caller:scripts/diag_atoms_curves.py:6`
- block 42: `caller:scripts/diag_atoms_curves.py:65`
- block 43: `caller:scripts/pc_eval_build_f.py:45`
- block 44: `caller:scripts/pc_eval_build_f.py:213`
- block 45: `caller:scripts/pc_eval_build_f.py:242`
- block 46: `caller:scripts/pc_eval_build_g.py:51`
- block 47: `caller:scripts/pc_eval_build_g.py:239`
- block 48: `caller:scripts/pc_eval_build_g.py:268`
- block 49: `caller:scripts/pc_eval_build_h.py:42`
- block 50: `caller:scripts/pc_eval_build_h.py:244`
- block 51: `caller:scripts/pc_eval_build_h.py:277`
- block 52: `caller:scripts/pc_eval_build_i.py:11`
- block 53: `caller:scripts/pc_eval_build_i.py:44`
- block 54: `caller:scripts/pc_eval_build_i.py:650`
- block 55: `caller:scripts/pc_eval_build_j.py:54`
- block 56: `caller:scripts/pc_eval_build_j.py:490`
- block 57: `caller:scripts/pc_eval_build_j.py:569`
- block 58: `caller:scripts/pc_eval_build_k.py:52`
- block 59: `caller:scripts/pc_eval_build_k.py:302`
- block 60: `caller:scripts/pc_eval_build_k.py:785`
- block 61: `caller:scripts/pc_eval_build_l.py:55`
- block 62: `caller:scripts/pc_eval_build_m.py:47`
- block 63: `caller:scripts/pc_eval_video.py:42`
- block 64: `caller:scripts/pc_eval_video.py:247`
- block 65: `caller:scripts/pc_eval_video.py:388`
- block 66: `caller:scripts/pc_eval_w_trackA_bonn.py:18`
- block 67: `caller:scripts/pc_eval_w_trackA_bonn.py:423`
- block 68: `caller:scripts/pc_eval_w_trackB_animals.py:14`
- block 69: `caller:scripts/pc_eval_w_trackB_animals.py:98`
- block 70: `caller:scripts/ruler_rigorous.py:7`
- block 71: `caller:scripts/ruler_rigorous.py:135`
- block 72: `caller:scripts/runner_only.py:2`
- block 73: `caller:scripts/runner_only.py:109`
- block 74: `caller:scripts/trackb_check.py:9`
- block 75: `caller:scripts/trackb_check.py:40`
- block 76: `caller:scripts/trackb_unmasked.py:9`
- block 77: `caller:scripts/trackb_unmasked.py:40`
- block 78: `caller:matching/atoms/fit_artifacts.py:5`
- block 79: `caller:matching/atoms/fit_artifacts.py:58`
- block 80: `caller:matching/atoms/fit_artifacts.py:273`
- block 81: `caller:matching/m70/diagnostics.py:1`
- block 82: `caller:matching/m70/diagnostics.py:44`
- block 83: `caller:matching/m70/dorsal.py:1323`
- block 84: `caller:matching/m70/dorsal.py:1368`
- block 85: `caller:matching/m70/evaluation.py:420`
- block 86: `__PINS__`

### `matching/m70/bounded_knobs.py:1-180`

```python
"""A5: return a single multiplier for the caller's base channel tolerance.
Do not stack this step with another structure_modulated adjustment.
"""
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Mapping

try:
    from matching.m70.contracts import CHANNELS
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.contracts'):
        raise
    CHANNELS = ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')


@dataclass(frozen=True)
class SecondaryEvidence:
    """Provenance carrier for a pre-modulation secondary cue score."""
    channel: str
    score: float
    modulated: bool = False

    def __post_init__(self):
        if self.channel not in CHANNELS:
            raise ValueError('invalid secondary channel')
        if not isinstance(self.modulated, bool):
            raise ValueError('modulated must be bool')
        object.__setattr__(self, 'score', float(self.score))


@dataclass(frozen=True)
class KnobDecision:
    scale: float
    accepted: bool
    reason: str
    log: Mapping


def decide_knob(confidence, *, modulated_channel, secondary_cue_channel=None,
                secondary_cue_score=None, secondary_threshold, gain=None,
                params=None, tau_min=None, tau_max=None, failure_mode='reset',
                already_modulated=False, failure_scale=None, max_gain=1.0,
                require_unmodulated=True, pin_id=None, place_id=None,
                query_id=None):
    """Supply gain or a VariableSimilarity-like object with structure_gain.

    The caller must supply a pre-modulation secondary score in [0, 1].
    Pass ``already_modulated=True`` when the caller already applied
    ``structure_modulated`` / ``modulation_scale``: the step then refuses
    with reason ``already_structure_modulated`` (scale 1.0), preventing
    silent double stacking.  Reset is neutral.
    """
    if (gain is None) == (params is None):
        raise ValueError('provide gain or params')
    gain = float(params.structure_gain if params is not None else gain)
    if tau_min is None:
        tau_min = float(getattr(params, 'min_scale', .8)) if params is not None else .8
    if tau_max is None:
        tau_max = float(getattr(params, 'max_scale', 1.25)) if params is not None else 1.25
    if failure_scale is None:
        failure_scale = tau_min
    failure_scale = float(failure_scale)
    max_gain = float(max_gain)
    if not (.75 <= tau_min <= 1 <= tau_max <= 1.25 and isfinite(gain)
            and 0 <= gain <= max_gain and isfinite(max_gain) and max_gain >= 0
            and tau_min <= failure_scale <= 1.0 and isfinite(failure_scale)
            and isfinite(secondary_threshold) and 0.0 <= secondary_threshold <= 1.0
            and failure_mode in ('reset', 'tighten') and modulated_channel in CHANNELS
            and isinstance(already_modulated, bool)
            and isinstance(require_unmodulated, bool)):
        raise ValueError('invalid knob configuration')
    evidence = secondary_cue_score if isinstance(secondary_cue_score, SecondaryEvidence) else None
    if evidence is not None:
        raw_score = evidence.score
        cue_channel = evidence.channel
        if secondary_cue_channel is not None and secondary_cue_channel != cue_channel:
            raw_score = None
            cue_channel = secondary_cue_channel
            mismatch = True
        else:
            mismatch = False
    else:
        raw_score = secondary_cue_score
        cue_channel = secondary_cue_channel
        mismatch = False
    valid = confidence is not None and isfinite(confidence)
    finite_confidence = valid and 0.0 <= float(confidence) <= 1.0
    c = float(confidence) if finite_confidence else None
    proposed = None if not finite_confidence else min(
        tau_max, max(tau_min, 1. + gain*(2. * c - 1.)))
    finite_cue = raw_score is not None and isfinite(raw_score)
    in_range = finite_cue and 0.0 <= float(raw_score) <= 1.0
    measured = in_range
    if not valid:
        reason = 'insufficient_confidence'
    elif not finite_confidence:
        reason = 'invalid_confidence'
    elif already_modulated:
        reason = 'already_structure_modulated'
    elif mismatch:
        reason = 'invalid_secondary_cue'
    elif evidence is not None and evidence.modulated:
        reason = 'modulated_secondary_cue'
    elif raw_score is None:
        reason = 'no_secondary_cue'
    elif require_unmodulated and evidence is None:
        reason = 'unverified_secondary_provenance'
    elif not in_range:
        reason = 'invalid_secondary_cue'
    elif cue_channel not in CHANNELS:
        reason = 'no_secondary_cue'
    elif cue_channel == modulated_channel or float(raw_score) < secondary_threshold:
        reason = 'secondary_cue_failed'
    else:
        reason = 'verified_bounded_step'
    accepted = reason == 'verified_bounded_step'
    scale = proposed if accepted else (
        failure_scale if failure_mode == 'tighten' and reason == 'secondary_cue_failed'
        else 1.)
    log = dict(modulated_channel=modulated_channel, secondary_cue_channel=cue_channel,
               confidence=float(confidence) if valid else None, clipped_confidence=c,
               secondary_cue_score=float(raw_score) if measured else None,
               secondary_threshold=secondary_threshold, gain=gain, tau_min=tau_min,
               tau_max=tau_max, failure_scale=failure_scale, max_gain=max_gain,
               proposed=proposed, failure_mode=failure_mode,
               already_modulated=already_modulated,
               require_unmodulated=require_unmodulated,
               pin_id=pin_id, place_id=place_id, query_id=query_id,
               scale=scale, accepted=accepted, reason=reason)
    return KnobDecision(scale, accepted, reason, MappingProxyType(log))


def decide_channel_scales(confidences, *, gain=None, params=None,
                          already_modulated=frozenset(),
                          secondary_threshold: float = 0.0):
    """[Build J / L4] Per-channel bounded knob scales (all 4 channels).

    Generalizes :func:`decide_knob` from the single modulated channel
    (pipeline:79-103 pattern) to every channel: each channel's scale is
    decided from its own confidence, verified against the strongest
    OTHER channel's confidence as secondary cue (deterministic
    tie-break by CHANNELS order).  Channels listed in
    ``already_modulated`` are refused with scale 1.0
    (``already_structure_modulated``) -- the anti-stacking guard now
    applies per channel.  Exactly one of ``gain``/``params`` (enforced
    by decide_knob).  Returns {channel: KnobDecision} for CHANNELS.
    """
    if (gain is None) == (params is None):
        raise ValueError('provide gain or params')
    #: [Build L / #18] non-finite confidences are treated as MISSING
    #: before the secondary-cue max() — a NaN key would otherwise win
    #: or poison the comparison unpredictably.
    conf = {}
    for ch in CHANNELS:
        _v = confidences.get(ch)
        try:
            _f = float(_v) if _v is not None else None
        except (TypeError, ValueError):
            _f = None
        conf[ch] = _f if (_f is not None and isfinite(_f)) else None
    already = frozenset(str(c) for c in already_modulated)
    out = {}
    for ch in CHANNELS:
        others = [c for c in CHANNELS if c != ch]
        sec = max(others, key=lambda c: (
            -1.0 if conf.get(c) is None else float(conf[c]),))
        # max() picks first on ties -> deterministic CHANNELS order
        sec_val = conf.get(sec)
        evidence = (SecondaryEvidence(sec, float(sec_val),
                                      modulated=(sec in already))
                    if sec_val is not None else None)
        out[ch] = decide_knob(
            conf.get(ch), modulated_channel=ch,
            secondary_cue_channel=sec, secondary_cue_score=evidence,
            secondary_threshold=float(secondary_threshold),
            gain=gain, params=params,
            already_modulated=(ch in already),
            require_unmodulated=False)
    return out

```

### `matching/m70/calibration.py:1-695`

```python
"""[M70 Item 6] fit32 LLR calibration: PAVA-monotone curves, chance == 0.0.

Phase B audit fixes (revised after the floor bug was found):
* P0-1 support (CURVE-LEVEL zero-signal guard): a fit with no positive
  pairs, no negative pairs, or fewer than ``MIN_SUPPORT`` distinct
  objects overall returns the exact neutral curve (chance 0.0, llr all
  0.0).  Inside a populated curve NO bin is discarded and ``score()``
  never hard-zeros: pure-tail bins keep their Jeffreys-smoothed log-odds
  (a hard per-bin floor wiped 54% of knots, made score() non-monotone,
  and collapsed LOO -- that bug is why the guard lives at curve level).
  ``support`` (min per-class distinct objects) and ``n_same``/``n_cross``
  are still recorded per bin for audit transparency only.
* P0-2 calibrator: QUANTILE bins + smoothed bin log-odds for EVERY bin
  (including pure tails), shrinkage ``llr * n_tot_objs / (n_tot_objs +
  SHRINK)`` by the bin's TOTAL distinct objects (never min(same, cross),
  which specifically zeroed the most discriminative pure-tail bins),
  weighted PAVA (isotonic, non-decreasing; weight = n_same + n_cross so
  sparse knots cannot distort well-supported ones), then CONTINUOUS
  midpoint interpolation at score time -- no step spikes.  ``chance``
  stays the frozen literal 0.0.
* M15: serialized edges are rounded to 10 dp and llr knots to 6 dp so
  stored profiles never carry float-noise like 0.30000000000000004.

Honesty notes recorded in the profile by ``m70_llr_fit`` (see its
``extra``): M10 -- fit32 view overlap (READOUT_SCALES/READOUT_TEMPERATURE
and the LLR curves are all fitted on the same fit32 objects/views);
M11 -- READOUT_SCALES used the first [:100] salience-ranked Places per
view while runtime matching uses up to 200 Places.

RAW SCORES STAY SEPARATE: ``Evidence.score`` takes a raw agreement in
[0, 1] (from ``_score``/``view_evidence``).  Divisive-normalised
rankings are NEVER Evidence input -- they are not calibrated statistics.
Item 5/6 separation stands: ``match_pair`` raw scores feed ranking;
divisive normalisation is a ranking transform only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import CHANNELS
from matching.m70 import digests as MG

#: Legacy uniform edges -- kept for direct curve construction (tests) and
#: the neutral curve.  Fitted curves use QUANTILE edges (P0-2) of the
#: pooled fit32 agreement values; their bin count may be < NBINS.
EDGES: Tuple[float, ...] = tuple(float(x) for x in np.linspace(0.0, 1.0, 11))
NBINS: int = len(EDGES) - 1

#: [Part 2A1] FITTED curves use finer quantile resolution than the
#: legacy 10-bin neutral curve: 32 quantile bins with levels warped
#: toward 1 (``1-(1-u)^1.5``) so the TOP tail - where the 1% FPR
#: operating point lives - is resolved at ~0.1-0.3% of FIT pairs per
#: bin instead of a single flat top-decile ceiling knot that ties
#: >1% of DEV negatives at max score.
FIT_NBINS: int = 32

#: [P0-1, curve-level] a fit needs >= 8 distinct objects overall (and at
#: least one pair of each class) or it returns the exact neutral curve.
#: Per-bin ``support`` is audit-only; score() does NOT floor bins.
MIN_SUPPORT: int = 8

#: Additive (Jeffreys) smoothing for the class-conditional densities.
ALPHA: float = 0.5

#: [P0-2] shrinkage of knots toward 0.0: llr * n_tot / (n_tot + SHRINK)
#: with n_tot = the bin's TOTAL distinct objects (both classes).  Using
#: min(same, cross) here zeroed every pure-tail bin -- never again.
SHRINK: float = 8.0

#: The 21 fit32 objects shared with the DEV/CONFIRM impostor pools:
#: the 16-object overlap (manifest ``loo_required_for``) plus the five
#: CONFIRM-shared objects apple/4, apple/9, cow/8, pear/9, tomato/8.
LOO_OBJECTS: Tuple[str, ...] = (
    "apple/7", "car/3", "car/4", "car/8", "car/9", "cow/3", "cow/4",
    "cow/9", "cup/4", "cup/7", "dog/4", "dog/7", "horse/4", "horse/9",
    "pear/3", "pear/8",
    "apple/4", "apple/9", "cow/8", "pear/9", "tomato/8",
)

#: Curve keys: (channel, relation).  GEOM carries the aspect-ratio
#: mismatch curve (relation ``"geom"``); the four real channels carry
#: node + edge relations from the shared correspondence.
GEOM_CHANNEL = "GEOM"
#: [v2.3 Block E] coarse-gate chamfer agreement as an extra calibrated channel;
#: GEOM (aspect ratio) is dropped from calibration and kept diagnostic only.
BAG_CHANNEL = "BAG"


def _pava_non_decreasing(y: Sequence[float],
                         w: Sequence[float]) -> List[float]:
    """Weighted pool-adjacent-violators isotonic regression (non-decreasing).

    Zero-weight knots merge into neighbours without moving the weighted
    mean; blocks expand back to the original length.
    """
    blocks: List[List[float]] = []            # [value, weight, size]
    for yi, wi in zip(y, w):
        blocks.append([float(yi), float(wi), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a, b = blocks[-2], blocks[-1]
            tw = a[1] + b[1]
            a[0] = ((a[0] * a[1] + b[0] * b[1]) / tw if tw > 0.0
                    else 0.5 * (a[0] + b[0]))
            a[1] = tw
            a[2] += b[2]
            blocks.pop()
    out: List[float] = []
    for val, _wt, size in blocks:
        out.extend([val] * int(size))
    return out


@dataclass(frozen=True)
class LLRCurve:
    """A calibrated LLR curve for one (channel, relation)
    (exported as ``Evidence`` for backward compatibility -- distinct from
    contracts.Evidence, the per-pair record).

    ``llr[i]`` is the PAVA-monotone, shrinkage-attenuated log p(stat in
    quantile bin i | same) / p(stat in bin i | cross) computed for EVERY
    bin (pure tails included); ``support[i]`` = min(distinct same-label,
    distinct cross-label objects) behind bin i and ``n_same``/``n_cross``
    the pair counts -- AUDIT ONLY, score() never floors on them.
    ``chance`` is frozen at 0.0 (zero-signal contract).
    """
    channel: str
    relation: str
    edges: Tuple[float, ...]
    llr: Tuple[float, ...]
    support: Tuple[int, ...]
    chance: float
    n_same: Tuple[int, ...] = ()
    n_cross: Tuple[int, ...] = ()
    provenance: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chance != 0.0:
            raise ValueError(
                "LLRCurve.chance must be frozen at exactly 0.0 "
                "(zero-signal contract), got %r" % (self.chance,))
        k = len(self.edges) - 1
        if k < 1 or len(self.edges) < 2:
            raise ValueError("LLRCurve needs >= 2 edges, got %r"
                             % (self.edges,))
        if len(self.llr) != k or len(self.support) != k:
            raise ValueError(
                "LLRCurve llr/support must have len(edges)-1 = %d bins" % k)
        if any(s < 0 for s in self.support):
            raise ValueError("support must be non-negative")
        if not all(math.isfinite(float(x)) for x in self.llr):
            raise ValueError("llr must be finite")
        #: [P0-2] the calibrator output is non-decreasing (isotonic)
        for a, b in zip(self.llr, self.llr[1:]):
            if b < a - 1e-9:
                raise ValueError(
                    "LLRCurve llr must be non-decreasing (PAVA), "
                    "got %r then %r" % (a, b))
        ns = tuple(int(x) for x in self.n_same) or (0,) * k
        nc = tuple(int(x) for x in self.n_cross) or (0,) * k
        if len(ns) != k or len(nc) != k:
            raise ValueError("n_same/n_cross must have %d bins" % k)
        object.__setattr__(self, "n_same", ns)
        object.__setattr__(self, "n_cross", nc)
        #: knot midpoints for continuous interpolation at score time
        mids = tuple(0.5 * (a + b)
                     for a, b in zip(self.edges, self.edges[1:]))
        object.__setattr__(self, "_mids", mids)

    def score(self, value: float) -> float:
        """Calibrated LLR for a raw agreement in [0, 1].

        Continuous midpoint interpolation of the knots -- NO per-bin floor
        (a hard ``support < MIN_SUPPORT -> 0`` check zeroed 54% of knots,
        broke monotonicity at score time, and wiped the discriminative
        pure tails; the zero-signal guarantee is the CURVE-LEVEL guard in
        ``fit_evidence`` instead).  Non-decreasing because the knots are.
        """
        v = float(value)
        if not math.isfinite(v):
            return 0.0
        v = min(1.0, max(0.0, v))
        k = len(self.llr)
        mids = self._mids                                  # type: ignore[attr-defined]
        if k == 1 or v <= mids[0]:
            return float(self.llr[0])
        if v >= mids[-1]:
            return float(self.llr[-1])
        j = int(np.searchsorted(mids, v, side="right")) - 1
        j = min(k - 2, max(0, j))
        lo, hi = mids[j], mids[j + 1]
        t = (v - lo) / (hi - lo) if hi > lo else 0.0
        return float(self.llr[j] + t * (self.llr[j + 1] - self.llr[j]))

    def score2(self, value: float) -> Tuple[float, float]:
        """(llr, clamped raw value) for tie-break-aware ranking.

        [1C.1] ``score`` flat-clamps beyond the end knots, so every
        raw value in the top region ties at the same LLR.  Ranking
        consumers (``fit_artifacts.tpr_at_fpr``) break those ties
        lexicographically on the returned raw value -- exact, with
        no epsilon perturbation of the calibrated LLR itself (the
        zero-signal ``channel_llr == 0.0`` contract is preserved)."""
        v = float(value)
        cv = min(1.0, max(0.0, v)) if math.isfinite(v) else 0.0
        return self.score(value), cv

    @property
    def max_abs(self) -> float:
        return float(np.max(np.abs(self.llr))) if self.llr else 0.0

    @classmethod
    def neutral(cls, channel: str, relation: str,
                provenance: Optional[Mapping[str, str]] = None) -> "LLRCurve":
        """The zero-signal curve: exact zeros everywhere, chance 0.0."""
        return cls(channel=channel, relation=relation, edges=EDGES,
                   llr=(0.0,) * NBINS, support=(0,) * NBINS, chance=0.0,
                   provenance=dict(provenance or {}))

    def as_dict(self) -> Dict[str, object]:
        #: [M15] round float-noise out of the serialized knots/edges
        return {"channel": self.channel, "relation": self.relation,
                "edges": [round(float(x), 10) for x in self.edges],
                "llr": [round(float(x), 6) for x in self.llr],
                "support": [int(x) for x in self.support],
                "n_same": [int(x) for x in self.n_same],
                "n_cross": [int(x) for x in self.n_cross],
                "chance": float(self.chance),
                "provenance": dict(self.provenance)}

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "LLRCurve":
        return cls(channel=str(d["channel"]), relation=str(d["relation"]),
                   edges=tuple(float(x) for x in d["edges"]),  # type: ignore
                   llr=tuple(float(x) for x in d["llr"]),      # type: ignore
                   support=tuple(int(x) for x in d["support"]),  # type: ignore
                   n_same=tuple(int(x) for x in d.get("n_same") or ()),
                   n_cross=tuple(int(x) for x in d.get("n_cross") or ()),
                   chance=float(d["chance"]),                  # type: ignore
                   provenance=dict(d.get("provenance") or {}))  # type: ignore


#: Backward-compatible alias (contracts.Evidence is a different record).
Evidence = LLRCurve


def fit_evidence(values: Sequence[float], labels: Sequence[bool],
                 objs_a: Sequence[str], objs_b: Sequence[str],
                 channel: str, relation: str, *,
                 alpha: Optional[float] = None,
                 shrink: Optional[float] = None,
                 max_abs_llr: Optional[float] = None,
                 root: Optional[Path] = None) -> LLRCurve:
    """Fit one monotone LLR curve on fit32 values (P0-1 + P0-2).

    CURVE-LEVEL zero-signal guard: no positive pairs, no negative pairs,
    or < MIN_SUPPORT distinct objects overall -> exact neutral curve.
    Otherwise quantile bins; EVERY bin (including pure tails) gets a
    Jeffreys-smoothed log-odds; knots shrink by the bin's total distinct
    objects and PAVA is weighted by pair counts (n_same + n_cross).
    ``support`` = min(per-class distinct objects), audit-only.

    [Build K / L2-fix; Part 4] smoothing is the SOLE path: ``alpha``
    pseudo-count replacing ALPHA, ``shrink`` replacing SHRINK,
    ``max_abs_llr`` hard bound on |LLR| (applied after PAVA; clipping
    preserves monotonicity), and one monotone-preserving 3-tap
    ([0.25, 0.5, 0.25]) smoothing pass over the PAVA knots so a
    pure-tail jump ramps over neighbouring bins instead of stepping
    at a single knot.  (The ``smooth_knots`` opt-in is deleted.)
    """
    vals = np.asarray(values, dtype=np.float64)
    labs = np.asarray(labels, dtype=bool)
    #: [Audit] drop non-finite evidence rows (aligned across vals /
    #: labs / objs_a / objs_b) BEFORE the empty/single-class guard and
    #: the length assert, so a NaN/inf pair can neither poison the
    #: quantile bins nor masquerade as a class by itself.
    _keep = np.isfinite(vals)
    if not _keep.all():
        vals = vals[_keep]
        labs = labs[_keep]
        objs_a = [o for o, _k in zip(objs_a, _keep) if _k]
        objs_b = [o for o, _k in zip(objs_b, _keep) if _k]
    if vals.size == 0 or not np.any(labs) or not np.any(~labs):
        return LLRCurve.neutral(channel, relation)
    assert len(objs_a) == len(objs_b) == vals.size
    #: [P0-1 curve-level] too few distinct objects overall -> no evidence
    if len(set(objs_a) | set(objs_b)) < MIN_SUPPORT:
        return LLRCurve.neutral(channel, relation)

    #: quantile edges on the pooled fit values (deduped, rounded -- M15);
    #: [Part 2A1] FIT_NBINS levels warped toward 1 for tail resolution
    _u = np.linspace(0.0, 1.0, FIT_NBINS + 1)
    _levels = 1.0 - (1.0 - _u) ** 1.5
    q = np.quantile(vals, _levels)
    edges = np.unique(np.round(q, 10))
    if edges.size < 3:
        return LLRCurve.neutral(channel, relation)
    k = edges.size - 1

    n_same = np.zeros(k, dtype=np.int64)
    n_cross = np.zeros(k, dtype=np.int64)
    sup = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    for b in range(k):
        lo, hi = float(edges[b]), float(edges[b + 1])
        #: outer bins are open-ended so M15's edge rounding can never drop
        #: the min/max value out of every bin (counts must sum to n)
        if k == 1:
            mask = np.ones(vals.size, dtype=bool)
        elif b == 0:
            mask = vals < hi
        elif b == k - 1:
            mask = vals >= lo
        else:
            mask = (vals >= lo) & (vals < hi)
        s_idx = np.flatnonzero(mask & labs)
        c_idx = np.flatnonzero(mask & ~labs)
        n_same[b] = s_idx.size
        n_cross[b] = c_idx.size
        #: [P0-1 audit] distinct objects per class (both endpoints count)
        s_objs = {objs_a[i] for i in s_idx} | {objs_b[i] for i in s_idx}
        c_objs = {objs_a[i] for i in c_idx} | {objs_b[i] for i in c_idx}
        sup[b] = min(len(s_objs), len(c_objs))
        #: [P0-2] TOTAL distinct objects in the bin -- the shrink weight
        tot[b] = len(s_objs | c_objs)

    a_s = ALPHA if alpha is None else float(alpha)
    s_k = SHRINK if shrink is None else float(shrink)
    if not (math.isfinite(a_s) and a_s > 0.0):
        raise ValueError("alpha must be finite > 0, got %r" % (alpha,))
    if not (math.isfinite(s_k) and s_k >= 0.0):
        raise ValueError("shrink must be finite >= 0, got %r" % (shrink,))
    cap = None
    if max_abs_llr is not None:
        cap = float(max_abs_llr)
        if not (math.isfinite(cap) and cap >= 0.0):
            raise ValueError("max_abs_llr must be finite >= 0, got %r"
                             % (max_abs_llr,))
    n_s = int(n_same.sum())
    n_c = int(n_cross.sum())
    raw = np.zeros(k, dtype=np.float64)
    w = np.zeros(k, dtype=np.float64)
    for b in range(k):
        #: [bugfix] Jeffreys-smoothed log-odds for EVERY bin, pure tails
        #: included (the old `continue` wiped exactly the most
        #: discriminative bins and their evidence)
        raw[b] = (math.log((n_same[b] + a_s) / (n_s + a_s * k))
                  - math.log((n_cross[b] + a_s) / (n_c + a_s * k)))
        #: PAVA weight = pair counts: empty/sparse knots never distort
        #: well-supported neighbours
        w[b] = float(n_same[b] + n_cross[b])
    #: [P0-2] shrink by TOTAL bin distinct objects BEFORE the isotonic fit
    #: (so PAVA's output stays non-decreasing; min(same,cross) here would
    #: zero every pure-tail bin -- the Phase-B floor bug)
    shrunk = [raw[b] * (tot[b] / (tot[b] + s_k)) for b in range(k)]
    llr_list = _pava_non_decreasing(shrunk, w)
    if len(llr_list) >= 3:  # [Part 4] knot smoothing sole path
        #: [Build K] 3-tap smoothing of a non-decreasing sequence stays
        #: non-decreasing (each output difference is a non-negative
        #: combination of input differences) while spreading a tail
        #: jump over the neighbouring knots.
        sm = list(llr_list)
        sm[0] = 0.75 * llr_list[0] + 0.25 * llr_list[1]
        sm[-1] = 0.25 * llr_list[-2] + 0.75 * llr_list[-1]
        for i in range(1, len(llr_list) - 1):
            sm[i] = (0.25 * llr_list[i - 1] + 0.5 * llr_list[i]
                     + 0.25 * llr_list[i + 1])
        llr_list = sm
    if cap is not None:
        llr_list = [min(cap, max(-cap, float(x))) for x in llr_list]
    llr = tuple(float(x) for x in llr_list)
    return LLRCurve(channel=channel, relation=relation,
                    edges=tuple(float(x) for x in edges),
                    llr=llr,
                    support=tuple(int(x) for x in sup),
                    n_same=tuple(int(x) for x in n_same),
                    n_cross=tuple(int(x) for x in n_cross),
                    chance=0.0)


def fit_loo_evidence(values: Sequence[float], labels: Sequence[bool],
                     objs_a: Sequence[str], objs_b: Sequence[str],
                     channel: str, relation: str, held_out: str, *,
                     root: Optional[Path] = None) -> LLRCurve:
    """LOO: fit on fit32 pairs EXCLUDING every pair touching ``held_out``."""
    keep = [i for i, (a, b) in enumerate(zip(objs_a, objs_b))
            if held_out not in (a, b)]
    return fit_evidence([values[i] for i in keep],
                        [labels[i] for i in keep],
                        [objs_a[i] for i in keep],
                        [objs_b[i] for i in keep],
                        channel, relation, root=root)


def curve_key(channel: str, relation: str) -> str:
    return "%s:%s" % (channel, relation)


SCHEMA = "m70-llr-profile-v2"


def save_profile(path: Path, curves: Mapping[str, LLRCurve], *,
                 root: Optional[Path] = None,
                 extra: Optional[Mapping[str, object]] = None) -> None:
    """Atomic save stamped with kind='code' provenance (P0-9: ``root`` is
    the package root; the frontend closure hashes the real repo root)."""
    payload = {"schema": SCHEMA,
               "chance": 0.0,
               "curves": {k: c.as_dict() for k, c in curves.items()},
               "provenance": dict(MG.provenance(root, kind="code"))}
    payload.update(extra or {})
    import json
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    os.replace(tmp, path)


def load_profile(path: Path, root: Optional[Path] = None
                 ) -> Tuple[Dict[str, LLRCurve], Dict[str, object]]:
    """Verified load: schema + digests checked, stale refused (fail loud)."""
    import json
    data = json.loads(path.read_text())
    if data.get("schema") != SCHEMA:
        raise ValueError("unexpected M70 profile schema %r"
                         % (data.get("schema"),))
    MG.verify(data.get("provenance") or {}, root, kind="code")
    curves = {k: LLRCurve.from_dict(v)
              for k, v in (data.get("curves") or {}).items()}
    known = {"schema", "chance", "curves", "provenance"}
    extra = {k: v for k, v in data.items() if k not in known}
    if data.get("chance") != 0.0:
        raise ValueError("profile chance must be 0.0, got %r"
                         % (data.get("chance"),))
    return curves, extra


#: [Build F2] Weighted-PAVA hooks for coverage and dustbin assignment cost.
COVERAGE_CHANNEL = "COVERAGE"
COVERAGE_RELATION = "score"
DUSTBIN_CHANNEL = "DUSTBIN"
DUSTBIN_RELATION = "quality"
#: [Build J / L2] per-channel agreement curves (one per real channel).
CHANNEL_RELATION = "agreement"
#: Combo weights are bounded multipliers on channel LLRs (never a veto).
COMBO_WEIGHT_MAX: float = 4.0


def fit_coverage_llr(values: Sequence[float], labels: Sequence[bool],
                     objs_a: Sequence[str], objs_b: Sequence[str], *,
                     root: Optional[Path] = None) -> LLRCurve:
    """Fit PAVA coverage -> LLR from same/cross FIT pairs."""
    return fit_evidence(values, labels, objs_a, objs_b,
                        COVERAGE_CHANNEL, COVERAGE_RELATION, root=root)


def fit_dustbin_llr(values: Sequence[float], labels: Sequence[bool],
                    objs_a: Sequence[str], objs_b: Sequence[str], *,
                    root: Optional[Path] = None) -> LLRCurve:
    """Fit PAVA pair-quality -> dustbin LLR from same/cross FIT pairs."""
    return fit_evidence(values, labels, objs_a, objs_b,
                        DUSTBIN_CHANNEL, DUSTBIN_RELATION, root=root)


#: [Build K / L2-fix; Part 4 sole path] stronger shrinkage used by
#: the smoothed channel fit (SHRINK=8 remains the fit_evidence default).
SMOOTH_SHRINK: float = 24.0


def _smooth_defaults(labels: Sequence[bool], pseudo_count, shrink_k,
                     max_abs_llr):
    """FIT-support-derived smoothing defaults (never tuned downstream).

    pseudo-count ``alpha = max(1, 0.25*sqrt(min(n_same, n_cross)))`` and
    bound ``|LLR| <= log1p(min(n_same, n_cross)/alpha)`` grow with the
    FIT support actually behind the curve, so a sparse tail cannot
    produce an arbitrarily large logit.
    """
    labs = [bool(x) for x in labels]
    n_s = int(sum(labs))
    n_c = int(len(labs) - n_s)
    n_min = float(min(n_s, n_c))
    if pseudo_count is None:
        pseudo_count = max(1.0, 0.25 * math.sqrt(n_min)) if n_min > 0 else 1.0
    if shrink_k is None:
        shrink_k = SMOOTH_SHRINK
    if max_abs_llr is None:
        max_abs_llr = (math.log1p(n_min / float(pseudo_count))
                       if n_min > 0 else 0.0)
    return float(pseudo_count), float(shrink_k), float(max_abs_llr)


def fit_channel_llr(values: Sequence[float], labels: Sequence[bool],
                    objs_a: Sequence[str], objs_b: Sequence[str],
                    channel: str, *,
                    pseudo_count: Optional[float] = None,
                    shrink_k: Optional[float] = None,
                    max_abs_llr: Optional[float] = None,
                    root: Optional[Path] = None) -> LLRCurve:
    """[Build J / L2] Fit one channel's PAVA agreement -> LLR curve.

    ``values`` are the channel's raw agreement in [0, 1] per FIT pair;
    labels are same-instance (True) vs different-object (False) --
    callers MUST include same-category different-object hard negatives.
    A dead channel (no separable signal, or curve-level zero-signal
    guard) returns the exact neutral curve: LLR == 0.0 everywhere.

    [Build K / L2-fix; Part 4] the smoothed fit is the SOLE path:
    stronger pseudo-count shrinkage, stronger knot shrinkage, 3-tap
    knot smoothing and a FIT-support-derived ``|LLR|`` bound -- see
    :func:`_smooth_defaults`.  Explicit ``pseudo_count``/``shrink_k``/
    ``max_abs_llr`` override the support-derived defaults.  (The
    legacy unsmoothed Build-J curve and the ``smooth`` opt-in are
    deleted.)
    """
    if channel not in CHANNELS:
        raise ValueError("unknown channel %r" % (channel,))
    pc, sk, cap = _smooth_defaults(labels, pseudo_count, shrink_k,
                                   max_abs_llr)
    return fit_evidence(values, labels, objs_a, objs_b,
                        channel, CHANNEL_RELATION,
                        alpha=pc, shrink=sk, max_abs_llr=cap,
                        root=root)


def fit_channel_llrs(channel_values: Mapping[str, Sequence[float]],
                     labels: Sequence[bool],
                     objs_a: Sequence[str], objs_b: Sequence[str], *,
                     root: Optional[Path] = None
                     ) -> Dict[str, LLRCurve]:
    """[Build J / L2; Part 4] Fit all four per-channel LLR curves on
    FIT pairs (smoothed sole path, see :func:`fit_channel_llr`)."""
    return {ch: fit_channel_llr(channel_values[ch], labels, objs_a, objs_b,
                                ch, root=root)
            for ch in CHANNELS}


def fit_combo_weights(llr_matrix: Sequence[Sequence[float]],
                      labels: Sequence[bool], *,
                      channels: Sequence[str] = CHANNELS,
                      ridge: float = 1.0, shrink_k: float = 8.0,
                      max_iter: int = 100) -> Dict[str, float]:
    """[Build J / L2] Non-negative combo weights for channel LLRs.

    Ridge-regularized logistic regression ([Build L] bounded L-BFGS-B
    on the summed NLL, intercept unpenalized) of same-instance on the
    per-channel LLRs, fitted on
    FIT pairs only; weights are clipped to [0, COMBO_WEIGHT_MAX] and
    shrunk toward their own mean (uniform) by ``s = shrink_k /
    (min(n_same, n_cross) + shrink_k)`` so low-support fits stay near
    equal weighting.  The ridge is what stops two correlated channels
    (e.g. BOUNDARY/SURFACE, corr ~0.7 on same-category lookalikes)
    from double-counting: the penalty prefers splitting one unit of
    evidence across duplicates over stacking two units.  Zero-signal
    input (single class, empty, or all-nonpositive fit) returns the
    uniform model {ch: 1.0}.
    """
    chs = tuple(str(c) for c in channels)
    uniform = {ch: 1.0 for ch in chs}
    X = np.atleast_2d(np.asarray(llr_matrix, dtype=np.float64))
    y = np.asarray(labels, dtype=bool)
    if y.size == 0 or X.ndim != 2 or X.shape[0] != y.size \
            or X.shape[1] != len(chs) or not np.isfinite(X).all():
        raise ValueError("llr_matrix shape %r incompatible with %d labels / "
                         "%d channels" % (X.shape, y.size, len(chs)))
    n_same = int(y.sum())
    n_cross = int((~y).sum())
    if n_same == 0 or n_cross == 0:
        return dict(uniform)
    k = len(chs)
    Xa = np.hstack([X, np.ones((X.shape[0], 1))])
    yf = y.astype(np.float64)
    #: [Build L / #4] bounded L-BFGS-B on the SUMMED (not mean) NLL +
    #: ridge — the same gradient scaling the undamped Newton loop had
    #: (Xa.T @ (p - y) + ridge*beta), but with box bounds [0, MAX] on
    #: the channel weights enforced DURING the fit instead of a
    #: post-fit np.clip that inflated post-clip logits.  The intercept
    #: stays free.  ``max_iter`` caps the L-BFGS-B iterations.
    from scipy.optimize import minimize

    def _nll(beta):
        z = Xa @ beta
        return float(np.sum(np.logaddexp(0.0, z) - yf * z)
                     + 0.5 * float(ridge) * np.sum(beta[:k] ** 2))

    def _grad(beta):
        z = Xa @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        g = Xa.T @ (p - yf)
        g[:k] += float(ridge) * beta[:k]
        return g

    res = minimize(_nll, np.zeros(k + 1, dtype=np.float64), jac=_grad,
                   method="L-BFGS-B",
                   bounds=[(0.0, COMBO_WEIGHT_MAX)] * k + [(None, None)],
                   options={"ftol": 1e-12, "gtol": 1e-10,
                            "maxiter": int(max_iter)})
    beta = np.asarray(res.x, dtype=np.float64)
    w = np.clip(beta[:k], 0.0, COMBO_WEIGHT_MAX)
    if float(w.max()) <= 0.0:
        return dict(uniform)
    n_eff = float(min(n_same, n_cross))
    s = float(shrink_k) / (n_eff + float(shrink_k))
    w = (1.0 - s) * w + s * float(w.mean())
    w = np.clip(w, 0.0, COMBO_WEIGHT_MAX)
    return {ch: float(w[i]) for i, ch in enumerate(chs)}


@dataclass(frozen=True)
class CalibratedLLRProfile:
    """[Build F2] Two calibrated curves applied additively in log domain.

    With a profile supplied, coverage enters as ``logit(base) + LLR(cov)``
    (no multiplicative veto / hard floor) and the assignment dustbin uses
    ``-LLR(pair_quality)`` against ``c_out = 0`` when requested.

    [Build J / L2] optional per-channel agreement LLR curves + combo
    weights for the unified fusion path.  Both default to empty (legacy
    F2 behaviour, byte-identical dicts); a dead channel's curve is the
    exact neutral curve, so its LLR contributes 0.
    """
    coverage: LLRCurve
    dustbin: LLRCurve
    channels: Mapping[str, LLRCurve] = field(default_factory=dict)
    combo_weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        chs: Dict[str, LLRCurve] = {}
        for k, v in dict(self.channels or {}).items():
            if str(k) not in CHANNELS:
                raise ValueError("unknown channel curve %r" % (k,))
            if isinstance(v, Mapping):
                v = LLRCurve.from_dict(v)
            if not isinstance(v, LLRCurve):
                raise ValueError("channel curve %r is not an LLRCurve"
                                 % (k,))
            chs[str(k)] = v
        cw: Dict[str, float] = {}
        for k, v in dict(self.combo_weights or {}).items():
            if str(k) not in CHANNELS:
                raise ValueError("unknown combo-weight channel %r" % (k,))
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0 or fv > COMBO_WEIGHT_MAX:
                raise ValueError("combo weight %s=%r out of bounds"
                                 % (k, fv))
            cw[str(k)] = fv
        object.__setattr__(self, "channels", chs)
        object.__setattr__(self, "combo_weights", cw)

    def channel_llr(self, channel: str, value: float) -> float:
        """Calibrated LLR of one channel agreement (0.0 without a curve)."""
        curve = self.channels.get(channel)
        return float(curve.score(value)) if curve is not None else 0.0

    def channel_llr2(self, channel: str, value: float) -> Tuple[float, float]:
        """(llr, clamped raw agreement) -- see LLRCurve.score2 [1C.1]."""
        curve = self.channels.get(channel)
        if curve is None:
            v = float(value)
            cv = min(1.0, max(0.0, v)) if math.isfinite(v) else 0.0
            return 0.0, cv
        return curve.score2(value)

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {"coverage": self.coverage.as_dict(),
                                  "dustbin": self.dustbin.as_dict()}
        if self.channels:
            out["channels"] = {ch: c.as_dict()
                               for ch, c in self.channels.items()}
        if self.combo_weights:
            out["combo_weights"] = {ch: float(w) for ch, w in
                                    self.combo_weights.items()}
        return out

    def as_dict(self) -> Dict[str, object]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "CalibratedLLRProfile":
        def curve(key: str, fallback_channel: str, fallback_relation: str):
            obj = d.get(key)
            if isinstance(obj, LLRCurve):
                return obj
            if isinstance(obj, Mapping):
                return LLRCurve.from_dict(obj)
            return LLRCurve.neutral(fallback_channel, fallback_relation)
        return cls(curve("coverage", COVERAGE_CHANNEL, COVERAGE_RELATION),
                   curve("dustbin", DUSTBIN_CHANNEL, DUSTBIN_RELATION),
                   channels=dict(d.get("channels") or {}),
                   combo_weights=dict(d.get("combo_weights") or {}))

```
