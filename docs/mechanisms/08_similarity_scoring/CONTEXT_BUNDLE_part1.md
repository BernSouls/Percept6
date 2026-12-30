# CONTEXT BUNDLE — 08_similarity_scoring

HEAD: d9e6cd51479a80d8e3ed15aebf1965c133cd6e6b  (commit date 2026-12-30)

## Owned files (primary ownership)

- `matching/m70/bounded_knobs.py` (180 lines)
- `matching/m70/calibration.py` (695 lines)
- `matching/m70/correspondence.py` (867 lines)
- `matching/m70/correspondence_assign.py` (88 lines)
- `matching/m70/correspondence_proposals.py` (276 lines)
- `matching/m70/correspondence_refine.py` (832 lines)
- `matching/m70/correspondence_score.py` (1233 lines)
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
- block 5: `owned:matching/m70/correspondence_assign.py`
- block 6: `owned:matching/m70/correspondence_proposals.py`
- block 7: `owned:matching/m70/correspondence_refine.py`
- block 8: `owned:matching/m70/correspondence_score.py`
- block 9: `owned:matching/m70/motifs.py`
- block 10: `owned:matching/m70/pipeline.py`
- block 11: `owned:matching/m70/query_weighting.py`
- block 12: `owned:matching/m70/recognition.py`
- block 13: `owned:matching/m70/retrieval.py`
- block 14: `owned:matching/m70/salience.py`
- block 15: `owned:matching/m70/variable_similarity.py`
- block 16: `ext:matching/m70/__init__.py:CHANNELS`
- block 17: `ext:matching/m70/continuity.py:KIND_FAMILY`
- block 18: `ext:matching/m70/continuity.py:W_MIN`
- block 19: `ext:matching/m70/continuity.py:_normed`
- block 20: `ext:matching/m70/continuity.py:_wrap`
- block 21: `ext:matching/m70/continuity.py:_wrap_signed_pi`
- block 22: `ext:matching/m70/continuity.py:build_channel_geometries`
- block 23: `ext:matching/m70/continuity.py:dim_agreement`
- block 24: `ext:matching/m70/continuity.py:geometry_only_weight`
- block 25: `ext:matching/m70/continuity.py:kind_affinity`
- block 26: `ext:matching/m70/contracts.py:COLOUR_CONSTANCY_MODES`
- block 27: `ext:matching/m70/contracts.py:ChannelGeometry`
- block 28: `ext:matching/m70/contracts.py:GeometryEdge`
- block 29: `ext:matching/m70/contracts.py:KERNEL_MODE`
- block 30: `ext:matching/m70/contracts.py:KERNEL_MODES`
- block 31: `ext:matching/m70/contracts.py:PlaceMap`
- block 32: `ext:matching/m70/contracts.py:READOUT_DIMS`
- block 33: `ext:matching/m70/contracts.py:READOUT_SCALES`
- block 34: `ext:matching/m70/contracts.py:READOUT_TEMPERATURE`
- block 35: `ext:matching/m70/contracts.py:SharedAlignment`
- block 36: `ext:matching/m70/placemap.py:build_place_map`
- block 37: `caller:p6ext/runner.py:14`
- block 38: `caller:p6ext/runner.py:117`
- block 39: `caller:p6ext/runner.py:417`
- block 40: `caller:scripts/build_atoms_fit.py:43`
- block 41: `caller:scripts/build_atoms_fit.py:480`
- block 42: `caller:scripts/build_atoms_fit.py:551`
- block 43: `caller:scripts/co3d_eval_adapter.py:49`
- block 44: `caller:scripts/diag_atoms_curves.py:6`
- block 45: `caller:scripts/diag_atoms_curves.py:65`
- block 46: `caller:scripts/pc_eval_build_f.py:45`
- block 47: `caller:scripts/pc_eval_build_f.py:213`
- block 48: `caller:scripts/pc_eval_build_f.py:242`
- block 49: `caller:scripts/pc_eval_build_g.py:51`
- block 50: `caller:scripts/pc_eval_build_g.py:239`
- block 51: `caller:scripts/pc_eval_build_g.py:268`
- block 52: `caller:scripts/pc_eval_build_h.py:42`
- block 53: `caller:scripts/pc_eval_build_h.py:244`
- block 54: `caller:scripts/pc_eval_build_h.py:277`
- block 55: `caller:scripts/pc_eval_build_i.py:11`
- block 56: `caller:scripts/pc_eval_build_i.py:44`
- block 57: `caller:scripts/pc_eval_build_i.py:650`
- block 58: `caller:scripts/pc_eval_build_j.py:54`
- block 59: `caller:scripts/pc_eval_build_j.py:490`
- block 60: `caller:scripts/pc_eval_build_j.py:569`
- block 61: `caller:scripts/pc_eval_build_k.py:52`
- block 62: `caller:scripts/pc_eval_build_k.py:302`
- block 63: `caller:scripts/pc_eval_build_k.py:785`
- block 64: `caller:scripts/pc_eval_build_l.py:55`
- block 65: `caller:scripts/pc_eval_build_m.py:47`
- block 66: `caller:scripts/pc_eval_video.py:42`
- block 67: `caller:scripts/pc_eval_video.py:247`
- block 68: `caller:scripts/pc_eval_video.py:388`
- block 69: `caller:scripts/pc_eval_w_trackA_bonn.py:18`
- block 70: `caller:scripts/pc_eval_w_trackA_bonn.py:423`
- block 71: `caller:scripts/pc_eval_w_trackB_animals.py:14`
- block 72: `caller:scripts/pc_eval_w_trackB_animals.py:98`
- block 73: `caller:scripts/ruler_rigorous.py:7`
- block 74: `caller:scripts/ruler_rigorous.py:135`
- block 75: `caller:scripts/runner_only.py:2`
- block 76: `caller:scripts/runner_only.py:109`
- block 77: `caller:scripts/trackb_check.py:9`
- block 78: `caller:scripts/trackb_check.py:40`
- block 79: `caller:scripts/trackb_unmasked.py:9`
- block 80: `caller:scripts/trackb_unmasked.py:40`
- block 81: `caller:matching/atoms/fit_artifacts.py:5`
- block 82: `caller:matching/atoms/fit_artifacts.py:58`
- block 83: `caller:matching/atoms/fit_artifacts.py:273`
- block 84: `caller:matching/m70/diagnostics.py:1`
- block 85: `caller:matching/m70/diagnostics.py:44`
- block 86: `caller:matching/m70/dorsal.py:1323`
- block 87: `caller:matching/m70/dorsal.py:1368`
- block 88: `caller:matching/m70/evaluation.py:420`
- block 89: `__PINS__`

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

### `matching/m70/correspondence.py:1-867`

```python
"""[M70 / Item 4] ONE shared Place A -> Place B correspondence for a view pair.

Sparse proposals vote pose families; the top families are refined into a
single shared alignment scored by combined separable Place similarity PLUS the
four typed continuity geometries; every channel is then scored at THAT SAME
shared pair set -- binding comes free, with no CrossChannelBridge and no
per-channel re-alignment.

Pose tolerance (the ETH-80 45-90 degree rule): the warp is a 6-parameter
affine (rotation + ANISOTROPIC x/y scale + bounded shear/translation), so
out-of-plane views compress one axis without being rejected by a rigid-2D
model.  ``SharedAlignment`` stores the decomposed rotation, sx/sy, translation
and a tilt estimate ``arccos(min/max scale)`` in degrees.
"""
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

# --- Stage 2 Step 4: pass decomposition behind this facade. ---
# proposals/assign/score/refine live in correspondence_*.py;
# match_pair + NoCorrespondence stay here.  All pipeline names
# re-exported so `matching.m70.correspondence.<name>` is stable.
from .correspondence_proposals import (TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND)
from .correspondence_proposals import (
    _warp, _geometric_mean, _global_scale,
    _pose_bins_agree, _vote_conflict, _rot_scale,
    _place_feature, _proposal_matrix,
)
from .correspondence_assign import (
    _decompose, _pose_ratio, _typed_indexes,
    _typed_target_indexes,
)
from .correspondence_score import (
    _kinds_compatible, _bearing_agreement, _ratio_agreement,
    _extra_agreement, _edge_affinity, _edge_agreement,
    _edge_parts, _relational_term, _unified_channel_sum,
    _geometry_only_conf, _alignment_reliability, _score,
)
from .correspondence_refine import (
    _aniso_params, _aniso_d_tilde, _aligned_kp_meta,
    _affine_within_bounds, _robust_affine, _agreement_matrices,
    _feature_matrix, _pair_topology, _refine,
)


class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""


def _resolve_llr_profile(profile):
    """[Build F2] Accept CalibratedLLRProfile / dict / curve pair."""
    if profile is None:
        return None, None
    if isinstance(profile, CAL.CalibratedLLRProfile):
        return profile.coverage, profile.dustbin
    if isinstance(profile, Mapping):
        cov = profile.get("coverage", profile.get("coverage_llr"))
        dust = profile.get("dustbin", profile.get("dustbin_llr"))
    else:
        cov = getattr(profile, "coverage", None)
        dust = getattr(profile, "dustbin", None)
    def _coerce(obj, ch, rel):
        if obj is None:
            return None
        if isinstance(obj, CAL.LLRCurve):
            return obj
        if isinstance(obj, Mapping):
            return CAL.LLRCurve.from_dict(obj)
        if hasattr(obj, "score"):
            return obj
        raise ValueError("invalid LLR profile curve for %s" % ch)
    return (_coerce(cov, CAL.COVERAGE_CHANNEL, CAL.COVERAGE_RELATION),
            _coerce(dust, CAL.DUSTBIN_CHANNEL, CAL.DUSTBIN_RELATION))


def match_pair(pm_a: PlaceMap, pm_b: PlaceMap, *,
               geoms_a: Optional[Dict[str, ChannelGeometry]] = None,
               geoms_b: Optional[Dict[str, ChannelGeometry]] = None,
               selection: str = "blended",
               coverage_mode: str = "multiply",
               vote_mode: str = "per_channel",
               edge_weight_mode: str = "coupled",
               refine_mode: str = "robust",
               kind_mode: str = "strict",
               assign_mode: str = "hungarian",
               c_out: Optional[float] = 0.5,
               llr_profile=None,
               vsim: Optional[VS.VariableSimilarity] = None,
               vsim_mode: Optional[str] = None,
               diagnostics: bool = False,
               region: Optional[Sequence[float]] = None,
               region_a: Optional[Sequence[float]] = None,
               region_b: Optional[Sequence[float]] = None,
               kernel_mode: str = KERNEL_MODE,
               temperature_override: Optional[Dict[str, float]] = None,
               sharpening: float = 1.0,
               gate_frac: Optional[float] = None,
               use_struct_floor: bool = False,
               rel_pool: str = "mean",
               rel_use_warp: bool = True,
               rel_max_pairs: Optional[int] = None,
               count_missing_edges: bool = False,
               rel_holdout: bool = False,
               channel_fuse_mode: str = "linear",
               local_consistency: bool = True,
               repetition_weighting: bool = True,
               query_weighting: bool = False,
               query_self: Optional[QW.QuerySelfWeights] = None,
               motif_model: Optional[Any] = None,
               motif_weight: float = 0.25,
               motif_max_edges: int = 8,
               active_channels: Optional[Sequence[str]] = None,
               proposal_pool: str = "trimmed",
               orbit_views: Optional[Sequence[Any]] = None,
               pose_known_views: Optional[Sequence[Any]] = None,
               pose_band_width_extent_frac: float = 0.05,
               unified_fusion: bool = False,
               unified_coverage: bool = False,
               model_channel_weights=None,
               condition_confidence=None,
               coverage_llr_weight: float = 1.0,
               kp_meta_a=None
               ) -> Dict[str, Any]:
    """The one shared correspondence for (pm_a -> pm_b).

    [Build A3] default assignment is one-to-one Hungarian with dustbin
    ``c_out=0.5`` (abstains on occluded/infeasible Places).  ``selection":
    * ``selection="blended"`` -- non-negative cost = distance +
      FEAT_LAMBDA * (1 - readout feature) + topology mismatch; ``"geom_first"``
      -- geometry+typed edges decide the pair, readout is a tiny tie-break.
    ``active_channels`` limits score fusion AND proposal generation:
    pose-Hough votes and the refinement feature matrix are computed
    over the included channels only [1C.2]. Proper subsets disable
    cross-channel motif scoring.
    ``proposal_pool`` selects the proposal-vote matrix: ``"trimmed"``
    (build-F default; drops the single weakest channel per pair so one
    collapsed channel cannot veto proposals), ``"linear"`` (plain channel
    mean), or ``"joint"`` (legacy geometric mean, kept only for A/B).
    ``region=(cx, cy, extent)`` (fovea disk) restricts matching itself
    to in-region Places on both sides [Build O] (index masks into
    _refine; places/geoms are never sliced so ids stay aligned);
    ``region=None`` (default) keeps every Place a candidate.
    [Build P] ``region_a`` / ``region_b`` override the legacy
    both-sides ``region`` per side (a side's effective region is its
    ``region_*`` if given, else ``region``); pass ``region_a=region,
    region_b=None`` semantics via ``region=None, region_a=region``
    when the region lives in map A's frame only (pipeline).

    [Build H] ``pose_known_views=(view_a, view_b)`` (elev-azim specs) is an
    explicit ORACLE upper-bound diagnostic: candidate pairs are restricted
    upstream via ``bundle3d.filter_candidates`` (epipolar bands) before
    proposals/pose/assignment.  It is never part of the camera-free
    headline metric; invalid angles raise ``ValueError``.
    [Build M] each entry may instead be a ``camera_adapter.CameraPose``
    or raw 3x3 SO(3) matrix (arbitrary calibrated cameras, opaque
    string view IDs); the ``pairs ⊆ allowed`` hard gate is identical.

    [Build F] ``channel_fuse_mode="linear"`` and ``use_struct_floor=False"
    are the defaults: no Tukey outlier discard and no STRUCTURE hard veto.

    [P0-6] ablation knobs:
    * ``assign_mode`` may be set to ``"union_best"`` or ``"local"``.
    * ``coverage_mode="multiply"`` -- coverage multiplies every channel
      score (shipped).  ``"separate"`` -- coverage is reported only, never
      multiplied into the similarity.

    [M70 Pack 1] additive knobs (defaults preserve baseline):
    * ``use_struct_floor`` -- the STRUCT_FLOOR pose-collapse damp (default
      False; True opts back into the old hard veto ablation).
    * ``rel_pool`` -- pooling of ``_relational_term`` over pair-of-pairs:
      "mean" (shipped) | "trimmed" (10% each tail) | "median".
    * ``rel_use_warp`` -- True warps the A inter-place vector by the fitted
      rotation R (shipped); False compares in the identity frame.
    * ``rel_max_pairs`` -- None (shipped default) uses the FULL pair set;
      an int opts back into the explicit linspace cap.

    ``scores["conf"]`` is geometry-only **conditional on the correspondence
    selected by this match**: its metrics/weights do not use readout values,
    but changing readouts may change the selected pairs and hence the
    conditional statistic. It is not a marginal geometry-only re-match.
    """
    if selection not in ("blended", "geom_first"):
        raise ValueError("unknown selection %r" % (selection,))
    if coverage_mode not in ("multiply", "separate"):
        raise ValueError("unknown coverage_mode %r" % (coverage_mode,))
    if vote_mode not in ("joint", "per_channel"):
        raise ValueError("unknown vote_mode %r" % (vote_mode,))
    if edge_weight_mode not in ("coupled", "geometry_only"):
        raise ValueError("unknown edge_weight_mode %r" % (edge_weight_mode,))
    if refine_mode not in ("robust", "ls"):
        raise ValueError("unknown refine_mode %r" % (refine_mode,))
    if kind_mode not in ("strict", "soft"):
        raise ValueError("unknown kind_mode %r" % (kind_mode,))
    if assign_mode not in ("union_best", "local", "hungarian"):
        raise ValueError("unknown assign_mode %r" % (assign_mode,))
    #: [Build F2] calibrated PAVA hooks: a supplied dustbin LLR curve
    #: replaces the uncalibrated 0.5/0.25/0.25 cost against c_out=0.
    coverage_llr, dustbin_llr = _resolve_llr_profile(llr_profile)
    #: [Build J / L4] unified fusion consumes the profile's per-channel
    #: curves + combo weights; fail loud without them (no silent legacy
    #: fallback that would mask a misconfigured caller).
    _ch_curves, _combo_w = None, None
    if unified_fusion:
        _prof = llr_profile
        if isinstance(_prof, CAL.CalibratedLLRProfile):
            _ch_curves, _combo_w = _prof.channels, _prof.combo_weights
        elif isinstance(_prof, Mapping):
            _ch_curves = _prof.get("channels")
            _combo_w = _prof.get("combo_weights")
        elif _prof is not None:
            _ch_curves = getattr(_prof, "channels", None)
            _combo_w = getattr(_prof, "combo_weights", None)
        if not _ch_curves:
            raise ValueError(
                "unified_fusion requires an LLR profile with per-channel "
                "curves")
    if c_out is None:
        c_out = 0.5
    c_out = float(c_out)
    if not math.isfinite(c_out):
        raise ValueError("c_out must be finite")
    #: [Build F2] calibrated dustbin profile ALWAYS uses c_out = 0 (the
    #: LLR zero-crossing); a caller cannot silently keep the uncalibrated
    #: 0.5 threshold or another value.
    if dustbin_llr is not None:
        c_out = 0.0
    elif c_out <= 0.0:
        raise ValueError("c_out must be finite and > 0")
    if channel_fuse_mode not in ("tukey", "linear"):
        raise ValueError("unknown channel_fuse_mode %r" % (channel_fuse_mode,))
    if not (math.isfinite(float(coverage_llr_weight))
            and float(coverage_llr_weight) >= 0.0):
        raise ValueError("coverage_llr_weight must be finite and >= 0")
    if proposal_pool not in ("joint", "trimmed", "linear"):
        raise ValueError("unknown proposal_pool %r" % (proposal_pool,))
    # [Part 4] Build-G bounded local_warp DELETED (unused by the
    # runner; the legacy local_consistency residual field in _refine
    # -- sigma=2R, elementwise clip -- is the sole local warp).
    if orbit_views is not None and len(tuple(orbit_views)) != 2:
        raise ValueError("orbit_views must be a (view_a, view_b) pair")
    #: [Build H] pose-known candidate restriction (ORACLE diagnostic only,
    #: default OFF): known camera angles (elev-azim view specs) restrict
    #: the correspondence candidate set via bundle3d.filter_candidates
    #: BEFORE any proposal/pose step.  Invalid angles fail loudly here --
    #: an explicit opt-in must never silently degrade to unfiltered.
    _pose_known_diag: Optional[Dict[str, Any]] = None
    if pose_known_views is not None:
        _pk = tuple(pose_known_views)
        if len(_pk) != 2:
            raise ValueError("pose_known_views must be a (view_a, view_b) pair")
        _pw = float(pose_band_width_extent_frac)
        if not (math.isfinite(_pw) and _pw >= 0.0):
            raise ValueError("pose_band_width_extent_frac must be finite >= 0")
        from matching.m70 import bundle3d as _B3D
        #: [Build M] validate via the resolver: elev-azim tags take the
        #: verbatim legacy path; CameraPose / raw SO(3) matrices are
        #: accepted directly (opaque IDs only via CameraPose).
        _B3D._resolve_camera(_pk[0]); _B3D._resolve_camera(_pk[1])
    #: [Build B1] vsim=None stays backward-compatible (fixed kernel); a
    #: supplied fitted profile uses its own active mode unless the caller
    #: explicitly overrides vsim_mode.
    if vsim_mode is None:
        vsim_mode = vsim.mode if vsim is not None else "fixed"
    if vsim_mode not in VS.VSIM_MODES:
        raise ValueError("unknown vsim_mode %r" % (vsim_mode,))
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if not (math.isfinite(float(sharpening)) and float(sharpening) > 0.0):
        raise ValueError("sharpening must be finite and > 0")
    if gate_frac is not None and not (math.isfinite(float(gate_frac))
                                      and float(gate_frac) > 0.0):
        raise ValueError("gate_frac must be finite and > 0")
    if rel_pool not in REL_POOLS:
        raise ValueError("unknown rel_pool %r" % (rel_pool,))
    if rel_max_pairs is not None and int(rel_max_pairs) < 2:
        raise ValueError("rel_max_pairs must be >= 2 or None, got %r"
                         % (rel_max_pairs,))
    if temperature_override is not None:
        bad = [ch for ch, t in temperature_override.items()
               if ch not in CHANNELS or not (math.isfinite(float(t)) and float(t) > 0.0)]
        if bad:
            raise ValueError("invalid temperature override: %r" % (bad,))
    descriptor_version = CT.descriptor_version_of_readouts(pm_a.readouts)
    if CT.descriptor_version_of_readouts(pm_b.readouts) != descriptor_version:
        raise ValueError("descriptor version mismatch between views")
    version_temps = CT.readout_temperature_for(descriptor_version)
    temps = {ch: float((temperature_override or {}).get(
        ch, version_temps[ch])) for ch in CHANNELS}
    t0 = time.perf_counter()
    za = {ch: _normed(pm_a.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    zb = {ch: _normed(pm_b.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    #: [Build O] `region` (fovea disk) restricts MATCHING to in-region
    #: places on both sides via index masks threaded into _refine
    #: (pm places/geoms are never sliced, so place_ids and geoms keys
    #: stay aligned with the full anchor arrays).  It previously only
    #: moved _global_scale's percentiles.
    #: [Build P] per-side region resolution (see docstring).
    _reg_a = region_a if region_a is not None else region
    _reg_b = region_b if region_b is not None else region
    keep_a = _in_region(pa_xy, _reg_a) if _reg_a is not None else None
    keep_b = _in_region(pb_xy, _reg_b) if _reg_b is not None else None
    #: [Build O, clarified Build P] degenerate-region fallback: a
    #: side keeping fewer than 4 places cannot determine any
    #: correspondence family (4 is the codebase's pose/
    #: correspondence floor), so that side is non-restrictive
    #: instead of collapsing matching to NoCorrespondence.  Still
    #: triggers on the B3 fixture (2/6 kept: its 32x32 salience
    #: image is scale-mismatched to the synthetic placemap); after
    #: Build P's per-side scoping it no longer triggers on the
    #: wiring-smoke fixture (candidate side unrestricted).
    if keep_a is not None and int(keep_a.sum()) < 4:
        keep_a = np.ones(len(pa_xy), dtype=bool)
    if keep_b is not None and int(keep_b.sum()) < 4:
        keep_b = np.ones(len(pb_xy), dtype=bool)
    ca = (np.median(pa_xy[keep_a], axis=0) if (keep_a is not None
          and keep_a.any()) else np.median(pa_xy, axis=0))
    cb = (np.median(pb_xy[keep_b], axis=0) if (keep_b is not None
          and keep_b.any()) else np.median(pb_xy, axis=0))
    rs_a = np.asarray([p.r_norm for p in pm_a.places])
    rs_b = np.asarray([p.r_norm for p in pm_b.places])
    fam_a = [p.landmark for p in pm_a.places]
    fam_b = [p.landmark for p in pm_b.places]
    n_a, n_b = len(pm_a.places), len(pm_b.places)
    sx, sy = _global_scale(pm_a, pm_b, region_a=_reg_a, region_b=_reg_b)
    if vsim is not None and vsim_mode != "fixed" and vsim.mode != vsim_mode:
        #: [P0 fix] the EXPLICIT vsim_mode wins over the mode stored in the
        #: profile.  Without this, a learned_static profile passed with
        #: vsim_mode="structure_modulated" left params.mode="learned_static",
        #: so _dim_scale / modulation_scale silently returned 1.0 while
        #: scores reported modulated=True (silent no-op).
        from dataclasses import replace as _dc_replace
        vsim = _dc_replace(vsim, mode=vsim_mode)
    #: [Build O] the vsim=None default takes the INPUTS' descriptor
    #: version -- v1-dim params on v2 readouts silently mis-scored.
    P0 = VS.default_params(descriptor_version) \
        if vsim_mode == "fixed" else (
            vsim if vsim is not None
            else VS.default_params(descriptor_version))
    #: [Build B2] within-view repetition weights (fit-free, query/own view
    #: only), optional query-only weights, and optional fitted motif model.
    rep_a = (QW.repetition_weights_by_channel(pm_a)
             if repetition_weighting else None)
    rep_b = (QW.repetition_weights_by_channel(pm_b)
             if repetition_weighting else None)
    qw_self = (query_self if query_self is not None else
               QW.query_self_weights(pm_a, geoms_a)) if (query_weighting or query_self is not None) else None
    query_motifs, cand_motifs = (), ()
    # [1C.2] This is a scoring ablation: score fusion AND proposal
    # generation (pose-Hough votes + refinement feature matrix) are
    # restricted to `included`; the shared correspondence machinery
    # (families, refinement, assignment) is reused, not duplicated.
    included = tuple(CHANNELS if active_channels is None else active_channels)
    if not included or len(set(included)) != len(included) or set(included) - set(CHANNELS):
        raise ValueError("active_channels must be a nonempty subset of CHANNELS")
    if set(included) != set(CHANNELS):
        motif_model = None
    if motif_model is not None and geoms_a is not None and geoms_b is not None:
        from matching.m70 import motifs as MOT
        query_motifs = MOT.extract_motifs(pm_a, geoms_a,
                                          max_edges_per_center=motif_max_edges)
        cand_motifs = MOT.extract_motifs(pm_b, geoms_b,
                                         max_edges_per_center=motif_max_edges)

    # --- combined separable similarity (cached pairwise) --------------------
    def comb(i: int, j: int) -> float:
        """GEOMETRIC mean of temperature-scaled channel agreements.

        [root-cause fix] The arithmetic mean let three saturated generic
        channels (BOUNDARY/COLOUR on smooth green objects) drown a STRUCTURE
        collapse, flattening the proposal weights so the pose Hough had no
        signal and a noise/antipodal cell won.  exp(-mean_c(d_c / T_c))
        penalises any-channel disagreement, restoring true-pair dominance in
        the vote.

        [M13] WHY GEOMETRIC HERE BUT ARITHMETIC ELSEWHERE -- the means are
        not mixed casually, they serve different roles:
        * ``comb`` weights a PROPOSAL in a Hough vote: one collapsed
          channel must veto the cell, i.e. a soft-min (geometric mean of
          exp(-d) == exp(-mean d)); averaging would let three saturated
          channels outvote the collapse (the root-cause fix above).
        * ``_score``'s node blend and ``by_channel`` REPORT a match
          quality: channels are complementary evidence there, so the
          unbiased arithmetic mean of per-channel agreements is the
          honest average (coverage/typed terms then modulate it).
        * ``view_evidence`` averages per-channel CALIBRATED LLRs: under the
          working independence approximation, mean of log-likelihood
          ratios == sum/k, i.e. arithmetic in log space is the product of
          likelihood ratios with a k-scaled exponent -- the standard,
          transparent pooling of evidence.
        * ``_place_feature`` averages per-dim z-differences: a plain
          feature mean, no probabilistic claim.
        No other averaging rule is introduced anywhere in Phase A."""
        return float(prop_mat[int(i), int(j)])

    #: [v2.3 Block D / v2.3.1] full vectorized A x B channel-agreement
    #: matrices, feature matrix and proposal-vote matrix, computed once per
    #: pair and shared by every pose-family assignment refinement.
    #: [Part 3] v2 COLOUR abstention masks deleted with v2: v1 has no
    #: abstention flag, so _agreement_matrices always sees None
    #: (all-False semantics) for the only remaining descriptor version.
    col_abst_a = col_abst_b = None
    _allowed = None  #: [Build I] hard gate handed to _refine (pose-known)
    channel_mats, feat_mat, comb_mat = _agreement_matrices(
        za, zb, kernel_mode, temperatures=temps,
        col_abst_a=col_abst_a, col_abst_b=col_abst_b)
    if pose_known_views is not None:
        #: [Build H] restrict candidates UPSTREAM: every agreement matrix
        #: (per-channel, combined, feature) is zeroed outside the epipolar
        #: bands, so proposals, Hough votes, pose fits and assignment costs
        #: all see only pose-feasible pairs.  NaN abstention semantics
        #: INSIDE the bands are preserved (np.where keeps them).
        _allowed_map = _B3D.filter_candidates(
            pm_a, pm_b, _pk[0], _pk[1],
            width_extent_frac=_pw) if _pw > 0 else _B3D.filter_candidates(
            pm_a, pm_b, _pk[0], _pk[1])
        _idx_b = {p.place_id: j for j, p in enumerate(pm_b.places)}
        _allowed = np.zeros((len(pm_a.places), len(pm_b.places)), dtype=bool)
        for _i, _p in enumerate(pm_a.places):
            for _qid in _allowed_map.get(_p.place_id, ()):
                _j = _idx_b.get(_qid)
                if _j is not None:
                    _allowed[_i, _j] = True
        channel_mats = np.where(_allowed[None, :, :], channel_mats, 0.0)
        comb_mat = np.where(_allowed, comb_mat, 0.0)
        #: [Build I] NaN (not 0.0) outside the bands: _refine treats only
        #: non-finite feat as abstention; a finite 0.0 scored
        #: pair_q = 0.5*(1-dj) and could beat the dustbin (Step 0 leak).
        feat_mat = np.where(_allowed, feat_mat, np.nan)
        _n_tot = int(_allowed.size)
        _n_all = int(_allowed.sum())
        #: [Build M] JSON-safe view labels: opaque view_id strings for
        #: CameraPose inputs (never a dataclass repr), str() for tags.
        _pose_known_diag = dict(
            view_a=_B3D._view_label(_pk[0]), view_b=_B3D._view_label(_pk[1]),
            width_extent_frac=float(_pw),
            n_allowed_pairs=_n_all, n_total_pairs=_n_tot,
            allowed_frac=(float(_n_all / _n_tot) if _n_tot else 0.0),
            mean_candidates_per_query=(
                float(_n_all / len(pm_a.places)) if len(pm_a.places) else 0.0))
    if set(included) != set(CHANNELS):
        #: [1C.2 ablation honesty] a strict ``active_channels`` subset
        #: gates PROPOSAL generation too, not only final score fusion:
        #: inactive channels may not vote in the pose Hough
        #: (prop_mat) nor steer refinement through the feature matrix
        #: (feat_mat).  The full-channel default path below is
        #: untouched (bit-identical).
        _idx = [CHANNELS.index(c) for c in included]
        _sub = channel_mats[_idx]
        _fin = np.isfinite(_sub)
        _cnt = _fin.sum(axis=0)
        _sub_comb = np.where(
            _cnt > 0,
            np.exp(np.where(_fin, np.log(np.maximum(_sub, 1e-6)), 0.0
                            ).sum(axis=0) / np.maximum(_cnt, 1)),
            0.0)
        if _allowed is not None:
            _sub_comb = np.where(_allowed, _sub_comb, 0.0)
        if len(_idx) == 1:
            #: "trimmed" would drop the only channel and zero every
            #: proposal; a single included channel votes as itself.
            prop_mat = np.where(_fin[0], _sub[0], 0.0)
        else:
            prop_mat = _proposal_matrix(_sub, _sub_comb, proposal_pool)
        _sub_feat = np.where(
            _cnt > 0,
            np.where(_fin, _sub, 0.0).sum(axis=0) / np.maximum(_cnt, 1),
            0.0)
        #: preserve NaN abstention semantics of the original feat_mat
        #: (pose-band exterior stays NaN, never a finite 0.0 that
        #: could beat the dustbin inside _refine).
        feat_mat = np.where(np.isfinite(feat_mat), _sub_feat, feat_mat)
    else:
        prop_mat = _proposal_matrix(channel_mats, comb_mat, proposal_pool)

    # --- sparse proposals ---------------------------------------------------
    fam_b_idx: Dict[str, List[int]] = {}
    for j, f in enumerate(fam_b):
        fam_b_idx.setdefault(f, []).append(j)

    def _stratified(ids: List[int], k: int) -> List[int]:
        """[root-cause fix] round-robin over a 4x4 grid of B's anchor bbox --
        the old `[:BRIDGE_SAMPLE]` took the first k in salience order, which
        clustered in one map region and starved proposals elsewhere."""
        if len(ids) <= k:
            return list(ids)
        xy = pb_xy[np.asarray(ids, dtype=int)]
        lo = pb_xy.min(axis=0)
        span = np.maximum(pb_xy.max(axis=0) - lo, 1e-6)
        g = np.clip(((xy - lo) / span * 4.0).astype(int), 0, 3)
        buckets: Dict[Tuple[int, int], List[int]] = {}
        for slot, j in enumerate(ids):
            buckets.setdefault((int(g[slot, 0]), int(g[slot, 1])),
                               []).append(int(j))
        out: List[int] = []
        while len(out) < k:
            grew = False
            for key in sorted(buckets):
                if buckets[key]:
                    out.append(buckets[key].pop(0))
                    grew = True
                    if len(out) >= k:
                        break
            if not grew:
                break
        return out

    #: [Build L / audit #17-note] "sample" bridges only TOP-UP small
    #: families: when a family already has >= BRIDGE_SAMPLE (=50)
    #: candidates the bridge sample is skipped for that row — bridges
    #: exist to give sparse families cross-family proposals, not to
    #: dilute well-populated ones.  (Verified: this guard is the
    #: existing `len(cands) < BRIDGE_SAMPLE` condition; unchanged.)
    bridges = _stratified(fam_b_idx.get("sample", []), BRIDGE_SAMPLE)
    prop: List[Tuple[float, int, int]] = []        # coarse, i, j
    for i in range(n_a):
        cands = list(fam_b_idx.get(fam_a[i], ()))
        if len(cands) < BRIDGE_SAMPLE:
            cands = cands + [j for j in bridges if j not in set(cands)]
        for j in cands:
            dr = abs(float(rs_a[i] - rs_b[j]))
            fam_bonus = 1.0 if fam_a[i] == fam_b[j] else 0.7
            coarse = fam_bonus * math.exp(-(dr / 0.25) ** 2) * comb(i, j)
            prop.append((coarse, i, j))
    prop.sort(key=lambda t: (-t[0], t[1], t[2]))
    #: [v2.3 Block F] keep the FULL proposal list for the per-channel vote
    #: diagnostic; the joint Hough vote still uses only the top COARSE_KEEP.
    all_prop = list(prop)
    prop = prop[:COARSE_KEEP]
    if not prop:                                                     # pragma: no cover
        raise NoCorrespondence("no proposals for %r -> %r" % (pm_a.view_id, pm_b.view_id))

    # --- vote pose families (rotation x translation, global aniso scale) ----
    #: [Audit] translation votes live in MAP-B coordinates (tx, ty are
    #: differences of B-frame positions), so the bin width uses map B's
    #: support radius (falling back to A's only when B's is degenerate),
    #: not A's -- with very different map scales the old A-scale bin
    #: smeared/shrank the B-frame translation vote.
    sr_b = (pm_b.support_radius if float(pm_b.support_radius) > 0.0
            else pm_a.support_radius)
    bin_t = max(TRANS_BIN_FRAC * sr_b, 1e-6)
    #: [root-cause fix] vote rotation from ANGLE-SIDE positions warped by the
    #: same model the affine uses (A_mat = R @ diag(sx, sy)): the old frame-
    #: angle difference th_b - th_a ignored the anisotropic scale, so true
    #: upright pairs spread across quadrants and smeared the 0-degree Hough
    #: peak below the noise floor.  Near-centroid levers (unstable angles)
    #: are skipped, mirroring the placemap r_norm guard.
    #: [Build A3] the old code overwrote the median ``cb`` with a mean at
    #: line ~348, mixing a median ca with a mean cb.  Use the median centre
    #: consistently for pose voting and the upright seed (robust to
    #: occluded/outlier Places); ``cb`` is never overwritten.
    va_s = (pa_xy - ca) * np.array([sx, sy])       # A offsets -> B aspect
    vb_o = pb_xy - cb
    ang_a = np.arctan2(va_s[:, 1], va_s[:, 0])
    ang_b = np.arctan2(vb_o[:, 1], vb_o[:, 0])
    #: [Audit] levers gate B-frame offsets by B's scale (vb_o), A-frame
    #: offsets by A's scale (va_s): a single A-scale lever wrongly
    #: rejected near-centroid B partners on a much larger B map.
    lever_min_a = 0.15 * pm_a.support_radius
    lever_min_b = 0.15 * sr_b
    #: [v2 / section 4.2] JOINT vote (shipped) or PER-CHANNEL vote:
    #: each typed channel casts its own Hough votes over its own readout
    #: agreement, and the per-channel vote maps both seed candidate pose
    #: families AND measure cross-channel vote agreement/conflict.  Every
    #: surviving family is still refined into ONE SharedAlignment.
    def _cell_of(i: int, j: int) -> Optional[Tuple[int, int, int]]:
        if (float(np.hypot(va_s[i, 0], va_s[i, 1])) < lever_min_a
                or float(np.hypot(vb_o[j, 0], vb_o[j, 1])) < lever_min_b):
            return None
        rot = _wrap(float(ang_b[j] - ang_a[i]))
        r_bin = int(rot / ROT_BIN) % 24
        A0 = _rot_scale(float(rot), sx, sy)
        pred = _warp(pa_xy[i:i + 1], A0, np.zeros(2), ca)[0]
        tx, ty = pb_xy[j] - pred
        tb = (int(math.floor(tx / bin_t)), int(math.floor(ty / bin_t)))
        return (r_bin, tb[0], tb[1])

    cells: Dict[Tuple[int, int, int], float] = {}
    cells_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    cells_all_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    for coarse, i, j in prop:
        key = _cell_of(i, j)
        if key is None:
            continue
        cells[key] = cells.get(key, 0.0) + coarse
        if vote_mode == "per_channel":
            #: [v2 fix] INDEPENDENT channel votes: weight by this channel's
            #: own fam/dr/agreement term ONLY -- never by the joint all-channel
            #: ``coarse``/``comb``, which pre-suppressed a channel that
            #: disagreed with the others before voting.
            base = ((1.0 if fam_a[i] == fam_b[j] else 0.7)
                    * math.exp(-(abs(float(rs_a[i] - rs_b[j])) / 0.25) ** 2))
            for ci, ch in enumerate(CHANNELS):
                ch_comb = float(channel_mats[ci, i, j])
                if not math.isfinite(ch_comb):
                    #: [Build F3b] abstained COLOUR pair: no COLOUR vote
                    continue
                cells_ch[ch][key] = (cells_ch[ch].get(key, 0.0)
                                     + base * ch_comb)
    if vote_mode == "per_channel":
        #: [v2.3 Block F] per-channel vote DIAGNOSTIC sees ALL proposals, not
        #: just the joint-filtered top COARSE_KEEP.
        for coarse, i, j in all_prop:
            key = _cell_of(i, j)
            if key is None:
                continue
            base = ((1.0 if fam_a[i] == fam_b[j] else 0.7)
                    * math.exp(-(abs(float(rs_a[i] - rs_b[j])) / 0.25) ** 2))
            for ci, ch in enumerate(CHANNELS):
                ch_comb = float(channel_mats[ci, i, j])
                if not math.isfinite(ch_comb):
                    #: [Build F3b] abstained COLOUR pair: no COLOUR vote
                    continue
                cells_all_ch[ch][key] = (cells_all_ch[ch].get(key, 0.0)
                                         + base * ch_comb)
    top_cells = sorted(cells.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_FAMILIES]
    #: [root-cause fix] ALWAYS evaluate an upright (rot ~ 0) hypothesis
    #: centred on the two centroids, so a split/low-vote 0-degree peak is
    #: never dropped in favour of an antipodal or noise cell.
    seed_key = (0, int(math.floor(cb[0] / bin_t)),
                int(math.floor(cb[1] / bin_t)))
    cand_cells = list(top_cells)
    if seed_key not in [key for key, _v in cand_cells]:
        cand_cells.append((seed_key, cells.get(seed_key, 0.0)))
    channel_top: Dict[str, Optional[Tuple[int, int, int]]] = {}
    if vote_mode == "per_channel":
        seen_keys = {k for k, _v in cand_cells}
        for ch in CHANNELS:
            ranked = sorted(cells_ch[ch].items(),
                            key=lambda kv: (-kv[1], kv[0]))[:2]
            #: diagnostic top comes from ALL proposals; family seeding still
            #: uses the joint-filtered cells_ch for backward behavior.
            ranked_all = sorted(cells_all_ch[ch].items(),
                                key=lambda kv: (-kv[1], kv[0]))
            channel_top[ch] = ranked_all[0][0] if ranked_all else None
            for key, val in ranked:
                if key not in seen_keys:
                    cand_cells.append((key, float(cells.get(key, val))))
                    seen_keys.add(key)

    #: [Part 3] the v2 all-abstained-COLOUR vote removal died with
    #: v2 (v1 COLOUR always votes).
    idx_a = _typed_indexes(geoms_a)
    idx_b = _typed_indexes(geoms_b)
    target_b = _typed_target_indexes(geoms_b)
    edge_cache: Dict[Any, float] = {}
    best: Dict[str, Any] = None
    families: List[Dict[str, Any]] = []
    best_key = None
    best_diag: Dict[str, float] = {}
    for (r_bin, bx, by), votes in cand_cells:
        rot = (r_bin + 0.5) * ROT_BIN
        A = _rot_scale(rot, sx, sy)
        t0v = np.array([(bx + 0.5) * bin_t, (by + 0.5) * bin_t])
        fam_diag: Dict[str, float] = {}
        pairs, A, t = _refine(pm_a, pm_b, A, t0v, ca, pb_xy,
                              geoms_a=geoms_a, geoms_b=geoms_b,
                              selection=selection, refine_mode=refine_mode,
                              kind_mode=kind_mode, kernel_mode=kernel_mode,
                              assign_mode=assign_mode, c_out=c_out,
                              dustbin_llr=dustbin_llr,
                              feature_mat=feat_mat,
                              allowed=_allowed,
                              keep_a=keep_a, keep_b=keep_b,
                              local_consistency=local_consistency,
                              idx_a=idx_a, idx_b=idx_b, target_b=target_b,
                              edge_cache=edge_cache, gate_frac=gate_frac,
                              diag_out=fam_diag,
                              kp_meta_a=kp_meta_a)
        if len(pairs) < 3:                                          # pragma: no cover
            families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                             "n": len(pairs), "combined": 0.0})
            continue
        if float(np.linalg.det(A)) <= 0.0:
            families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                             "n": len(pairs), "combined": 0.0})
            continue                        #: [audit 1C] mirror flip
        _pa = pa_xy[np.asarray([p[0] for p in pairs], dtype=int)]
        _pb = pb_xy[np.asarray([p[1] for p in pairs], dtype=int)]
        _res = np.linalg.norm(_warp(_pa, A, t, ca) - _pb, axis=1)
        _med_res = float(np.median(_res)) if len(_res) else float("inf")
        fam_r_geom = float(np.exp(-_med_res / max(float(pm_a.support_radius), 1e-9)))
        #: [Build D3] score motifs AFTER pairs form and require matched
        #: motif centers to agree with the shared correspondence.
        if motif_model is not None and query_motifs and cand_motifs:
            fam_pair_map = {pm_a.place_ids[i]: pm_b.place_ids[j]
                            for i, j in pairs}
            fam_motif_score = float(motif_model.match_score(
                query_motifs, cand_motifs, vsim=P0, pair_map=fam_pair_map))
        else:
            fam_motif_score = 0.0
        score = _score(pairs, za, zb, pm_a, pm_b, geoms_a, geoms_b, A,
                       coverage_mode=coverage_mode, r_geom=fam_r_geom,
                       edge_weight_mode=edge_weight_mode, kind_mode=kind_mode,
                       vsim=P0, vsim_mode=vsim_mode, diagnostics=diagnostics,
                       kernel_mode=kernel_mode, temperatures=temps,
                       sharpening=float(sharpening),
                       use_struct_floor=bool(use_struct_floor),
                       rel_pool=rel_pool,
                       rel_use_warp=bool(rel_use_warp),
                       rel_max_pairs=rel_max_pairs,
                       count_missing_edges=count_missing_edges,
                       rel_holdout=rel_holdout,
                       channel_fuse_mode=channel_fuse_mode,
                       idx_a=idx_a, idx_b=idx_b, target_b=target_b,
                       repetition_a=rep_a, repetition_b=rep_b,
                       repetition_weighting=bool(repetition_weighting),
                       query_self=qw_self, motif_score=fam_motif_score,
                       motif_weight=float(motif_weight), active_channels=included,
                       coverage_llr=coverage_llr,
                       unified_fusion=bool(unified_fusion),
                       unified_coverage=bool(unified_coverage),
                       channel_curves=_ch_curves, combo_weights=_combo_w,
                       model_prior=model_channel_weights,
                       condition_confidence=condition_confidence,
                       coverage_llr_weight=float(coverage_llr_weight))
        families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                         "n": len(pairs),
                         "combined": float(score["combined"])})
        if best is None or score["combined"] > best["score"]:
            best = {"pairs": pairs, "A": A, "t": t, "score": score["combined"],
                    "scores": score, "votes": float(votes), "rot": rot,
                    #: [Audit] report the r_geom _score ACTUALLY used for
                    #: topology modulation (the independent geometry-only
                    #: reliability when that pass ran; fam_r_geom only as
                    #: the no-geometry fallback it was passed in as), so
                    #: the exposed value is not a second, readout-coupled
                    #: number under the same name.  Pinned behaviour
                    #: (test_build_b1) is on _score's own r_geom.
                    "r_geom": float(score.get("r_geom", fam_r_geom)),
                    "family_key": (r_bin, bx, by)}
            best_key = (r_bin, bx, by)
            best_diag = dict(fam_diag)
    if best is None:                                                # pragma: no cover
        raise NoCorrespondence("no correspondence family survived for %r -> %r"
                         % (pm_a.view_id, pm_b.view_id))

    pairs = tuple(sorted((pm_a.place_ids[i], pm_b.place_ids[j])
                         for i, j in best["pairs"]))
    rot_final, sx_f, sy_f = _decompose(best["A"])
    tilt = math.degrees(math.acos(min(max(min(sx_f, sy_f) / max(sx_f, sy_f),
                                          0.0), 1.0)))
    if sy_f < sx_f:
        tilt = -tilt
    ts = best["t"]
    alignment = SharedAlignment(
        query_view=pm_a.view_id, stored_view=pm_b.view_id, pairs=pairs,
        rotation=rot_final % TWO_PI, scale_x=max(sx_f, 1e-3),
        scale_y=max(sy_f, 1e-3), translation=(float(ts[0]), float(ts[1])),
        tilt_deg=float(tilt), combined_score=float(best["score"]),
        channel_scores=tuple((ch, float(best["scores"]["by_channel"][ch]))
                             for ch in CHANNELS))
    #: [Build G] bounded-warp diagnostics + optional orbit depth.  Both
    #: are opt-in: legacy calls (no flags) see neither key.
    _extra_result: Dict[str, Any] = {}
    if _pose_known_diag is not None:
        #: [Build H] oracle-diagnostic provenance (pose-known arm only).
        _extra_result["pose_known"] = dict(_pose_known_diag)
    if orbit_views is not None:
        try:
            from matching.m70 import dorsal as _dorsal
            _lifted, _depths, _meta = _dorsal.orbit_depth(
                pm_a, pm_b, alignment, orbit_views[0], orbit_views[1])
            _obs = [bool(d.observable) for d in _depths]
            _extra_result["orbit_depth"] = {
                "observable_frac": (float(np.mean(_obs)) if _obs else 0.0),
                "n_observable": int(sum(_obs)),
                "n_places": int(len(_obs)),
                "depths": [d.to_dict() for d in _depths],
                "meta": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in _meta.items()},
            }
        except (ValueError, TypeError, KeyError, IndexError,
                AttributeError) as exc:  # graceful abstention, never fabricated z
            _extra_result["orbit_depth"] = {
                "observable_frac": 0.0, "n_observable": 0,
                "n_places": int(len(pm_a.places)),
                "depths": [], "reason": "abstain: %s" % (exc,),
            }
    return {
        **_extra_result,
        "alignment": alignment,
        "seconds": float(time.perf_counter() - t0),
        "n_matched": len(pairs),
        "assign_mode": assign_mode,
        "c_out": float(c_out),
        "local_consistency": bool(local_consistency),
        "assignment_efficiency": float(best_diag.get(
            "assignment_efficiency", 0.0)),
        "in_gate_frac": float(best_diag.get("in_gate_frac", 1.0)),
        #: [M70 Pack 1] raw affine exports of the winning family: the exact
        #: matrices ``_warp`` refined (``x_b = A (x_a - a_center) + t``),
        #: with ``a_center`` = median of map A's anchors -- no polar
        #: decomposition, so shear survives for post_affine_residual_report
        #: / ARAP decisions.  Additive: every pre-Pack-1 key is preserved.
        "a_matrix": np.asarray(best["A"], dtype=np.float64),
        "translation": (float(ts[0]), float(ts[1])),
        "a_center": (float(ca[0]), float(ca[1])),
        #: [M70 Pack 1] uniqueness margin of the winning assignment:
        #: per matched A place, best feature minus the second-best feature
        #: in the SAME A row (local vs union_best analysis).
        "uniqueness_margin_mean": float(best_diag.get(
            "uniqueness_margin_mean", 0.0)),
        "uniqueness_margin_min": float(best_diag.get(
            "uniqueness_margin_min", 0.0)),
        #: [Item 6] pre-warp global extent ratios: the aspect-mismatch
        #: feature for the GEOM LLR curve (sx != sy = foreshortening).
        "global_scale": (float(sx), float(sy)),
        #: [Build A3] explicit geometry reliability from alignment residual.
        "r_geom": float(best.get("r_geom", 0.0)),
        "family_votes": best["votes"],
        "topology": {ch: float(best["scores"]["topology"][ch])
                     for ch in CHANNELS},
        #: [audit 1A] node + typed summaries exposed for Item-6 LLR
        #: calibration (blend weights both; never max()).
        "scores": best["scores"],
        #: [Build B2] query-only weights and motif evidence (auditable).
        "query_weights": (qw_self.to_dict() if qw_self is not None else None),
        "repetition_weighting": bool(repetition_weighting),
        "motif_score": float(best["scores"].get("motif_score", 0.0)),
        "motif_weight": float(motif_weight),
        #: every evaluated pose family (diagnostics / Item-6 analysis).
        "families": families,
        #: [v2] selectable knobs reported for auditability
        "vote_mode": vote_mode, "proposal_pool": proposal_pool,
        "edge_weight_mode": edge_weight_mode,
        "refine_mode": refine_mode, "kind_mode": kind_mode,
        "vsim_mode": vsim_mode, "kernel_mode": kernel_mode,
        #: [v2 / section 4.2] per-channel voting verdict
        "channel_votes": {ch: (list(channel_top.get(ch))
                               if channel_top.get(ch) is not None else None)
                          for ch in CHANNELS} if vote_mode == "per_channel"
        else {},
        "vote_conflict": _vote_conflict(channel_top, best_key)
        if vote_mode == "per_channel" else None,
        "llr_profile": bool(llr_profile is not None),
        "coverage_llr": bool(coverage_llr is not None),
        "dustbin_llr": bool(dustbin_llr is not None),
        "pair_qualities": list(best_diag.get("pair_qualities", ())),
        "candidate_qualities": list(best_diag.get("candidate_qualities", ())),
    }



```

### `matching/m70/correspondence_assign.py:1-88`

```python
"""Assignment candidate indexing + pose decomposition (extracted Step 4).

Verbatim move: typed-edge index builders used to construct
assignment candidate structures, plus _decompose/_pose_ratio.
The Hungarian dustbin solve itself is the final stage inside
_refine (correspondence_refine.py). Zero behaviour change."""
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
from .correspondence_proposals import (TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND)
def _decompose(A: np.ndarray) -> Tuple[float, float, float]:
    """(rotation, sx, sy) from a 2x2 affine via the polar decomposition.

    [audit 1C] the axis scales come from ``sqrt(A^T A)`` (the symmetric
    polar factor), whose diagonal is the scale along A's OWN x/y axes --
    no SVD-descending-order swap and NO 90-degree rotation jump when the
    y-scale exceeds the x-scale (the old swap block misreported upright
    tall objects as ``rot = 90 degrees``).
    """
    U, S, Vt = np.linalg.svd(A)
    D = np.diag([1.0, 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0])
    R = U @ D @ Vt
    rot = math.atan2(R[1, 0], R[0, 0]) % TWO_PI
    P = Vt.T @ (S[:, None] * Vt)               # sqrt(A^T A), symmetric
    sx, sy = float(P[0, 0]), float(P[1, 1])
    if sx <= 0.0 or sy <= 0.0:                 # pragma: no cover
        sx, sy = max(sx, 1e-3), max(sy, 1e-3)
    return rot, max(sx, 1e-3), max(sy, 1e-3)


def _pose_ratio(a_matrix: np.ndarray, pm_a: PlaceMap,
                pm_b: PlaceMap) -> Tuple[float, float]:
    """(rot, ratio): global rotation + expected normalized distance ratio
    dist_b/dist_a under the anisotropic pose (g * extent_a / extent_b)."""
    rot = _decompose(a_matrix)[0]
    sv = np.linalg.svd(a_matrix, compute_uv=False)
    g = float(0.5 * (sv[0] + sv[1]))
    ratio = max(g * pm_a.extent, 1e-9) / max(pm_b.extent, 1e-9)
    return rot, ratio


def _typed_indexes(geoms: Optional[Dict[str, ChannelGeometry]]):
    """channel -> (source place-id -> out-edges); endpoints are the string
    place IDs the contract pins (None-safe)."""
    if geoms is None:
        return None
    out: Dict[str, Dict[str, List[GeometryEdge]]] = {}
    for ch in CHANNELS:
        m: Dict[str, List[GeometryEdge]] = defaultdict(list)
        for e in geoms[ch].edges:
            m[e.a].append(e)
        out[ch] = m
    return out


def _typed_target_indexes(geoms: Optional[Dict[str, ChannelGeometry]]):
    """channel -> ((source, target) -> ordered B edges), so matching a
    typed A edge never scans every B edge leaving the same source."""
    if geoms is None:
        return None
    out: Dict[str, Dict[Tuple[str, str], List[GeometryEdge]]] = {}
    for ch in CHANNELS:
        m: Dict[Tuple[str, str], List[GeometryEdge]] = defaultdict(list)
        for e in geoms[ch].edges:
            m[(e.a, e.b)].append(e)
        out[ch] = m
    return out



```

### `matching/m70/correspondence_proposals.py:1-276`

```python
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



```
