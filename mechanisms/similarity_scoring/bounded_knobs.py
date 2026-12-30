"""A5: return a single multiplier for the caller's base channel tolerance.
Do not stack this step with another structure_modulated adjustment.
"""
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Mapping

try:
    from mechanisms.contracts.contracts import CHANNELS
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
