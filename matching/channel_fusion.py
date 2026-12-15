"""Four-channel, null-corrected score fusion (Stage 3.5).

This module is intentionally independent of the graph builder. Callers provide
per-channel alignment scores, reserved-reference nulls, and channel reliability;
empty/abstained channels are omitted by reliability zero. The monolithic matcher
remains unchanged unless its opt-in switch is enabled by the caller.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Sequence

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
DEFAULT_BETA = 0.55
DEFAULT_LAMBDA = 0.60
DEFAULT_P = 3.0
DEFAULT_GAMMA = 0.0
DEFAULT_ETA_BIND = 0.0


def _unit(value: float, name: str) -> float:
    x = float(value)
    if not math.isfinite(x) or x < 0.0 or x > 1.0:
        raise ValueError("%s must be finite and in [0, 1], got %r" % (name, value))
    return x


def positive_evidence(score: float, null: float) -> float:
    """Null-corrected positive evidence, clipped to [0,1]."""
    s, mu = _unit(score, "score"), _unit(null, "null")
    return max(0.0, min(1.0, (s - mu) / max(1.0 - mu, 1e-12)))


def negative_evidence(preclip_score: float, raw_null: float) -> float:
    """Below-null tail magnitude from the *unclipped* chance-corrected score."""
    s = float(preclip_score)
    mu = _unit(raw_null, "raw_null")
    if not math.isfinite(s):
        raise ValueError("preclip_score must be finite")
    return max(0.0, min(1.0, (mu - s) / max(mu, 1e-12)))


def normalized_soft_or(values: Mapping[str, float], *, beta: float = DEFAULT_BETA,
                        active: Iterable[str] | None = None) -> float:
    """Normalized bounded soft-OR over active channel utilities."""
    b = _unit(beta, "beta")
    if b >= 1.0:
        raise ValueError("beta must be < 1")
    names = tuple(sorted(active if active is not None else values))
    if not names:
        return 0.0
    if b <= 0.0:
        return math.fsum(_unit(values.get(c, 0.0), c) for c in names) / len(names)
    log_survival = math.fsum(math.log1p(-b * _unit(values.get(c, 0.0), c))
                             for c in names)
    numerator = -math.expm1(log_survival)
    denominator = -math.expm1(len(names) * math.log1p(-b))
    return max(0.0, min(1.0, numerator / denominator))


def holder_p_mean(values: Mapping[str, float], weights: Mapping[str, float], *,
                  p: float = DEFAULT_P, active: Iterable[str] | None = None) -> float:
    """Weighted Hölder p-mean over the active channels."""
    power = float(p)
    if not math.isfinite(power) or power < 1.0:
        raise ValueError("p must be finite and >= 1")
    names = tuple(sorted(active if active is not None else values))
    if not names:
        return 0.0
    ww = {c: max(0.0, float(weights.get(c, 0.0))) for c in names}
    if any(not math.isfinite(v) for v in ww.values()):
        raise ValueError("weights must be finite and non-negative")
    denom = math.fsum(ww.values())
    if denom <= 0.0:
        ww = {c: 1.0 for c in names}
        denom = float(len(names))
    moment = math.fsum(ww[c] * _unit(values.get(c, 0.0), c) ** power for c in names) / denom
    return max(0.0, min(1.0, moment ** (1.0 / power)))


def fuse_utilities(values: Mapping[str, float], weights: Mapping[str, float], *,
                   beta: float = DEFAULT_BETA, lam: float = DEFAULT_LAMBDA,
                   p: float = DEFAULT_P, active: Iterable[str] | None = None) -> Dict[str, Any]:
    """Fuse utilities by normalized soft-OR and weighted Hölder mean."""
    mixing = _unit(lam, "lambda")
    names = tuple(sorted(active if active is not None else values))
    norm_or = normalized_soft_or(values, beta=beta, active=names)
    pmean = holder_p_mean(values, weights, p=p, active=names)
    score = (1.0 - mixing) * norm_or + mixing * pmean if names else 0.0
    return {"score": max(0.0, min(1.0, score)), "soft_or": norm_or,
            "holder_p": pmean, "active_channels": list(names)}


def pair_score(scores: Mapping[str, float], nulls: Mapping[str, float],
               reliabilities: Mapping[str, float], *,
               preclip_scores: Mapping[str, float] | None = None,
               raw_nulls: Mapping[str, float] | None = None,
               weights: Mapping[str, float] | None = None,
               beta: float = DEFAULT_BETA, lam: float = DEFAULT_LAMBDA,
               p: float = DEFAULT_P, gamma: float = DEFAULT_GAMMA,
               eta_bind: float = DEFAULT_ETA_BIND,
               kappa_bind: float | None = None) -> Dict[str, Any]:
    """Compute the intrinsic pair score and optional contradiction/binding factors."""
    if not math.isfinite(float(gamma)) or float(gamma) < 0.0:
        raise ValueError("gamma must be finite and non-negative")
    eta = _unit(eta_bind, "eta_bind")
    kappa = 1.0 if kappa_bind is None else _unit(kappa_bind, "kappa_bind")
    prior = weights or {c: 1.0 for c in CHANNELS}
    utilities: Dict[str, float] = {}
    active = []
    rels: Dict[str, float] = {}
    for c in CHANNELS:
        r = _unit(reliabilities.get(c, 0.0), "%s reliability" % c)
        rels[c] = r
        if r <= 0.0:
            continue
        active.append(c)
        utilities[c] = r * positive_evidence(scores.get(c, 0.0), nulls.get(c, 0.0))
    fused = fuse_utilities(utilities, prior, beta=beta, lam=lam, p=p, active=active)
    negatives: Dict[str, float] = {}
    if preclip_scores is not None and raw_nulls is not None:
        for c in active:
            negatives[c] = negative_evidence(preclip_scores.get(c, raw_nulls.get(c, 0.0)),
                                               raw_nulls.get(c, 0.0))
    contradiction_mass = math.fsum(rels[c] * max(0.0, float(prior.get(c, 0.0))) *
                                   negatives.get(c, 0.0) for c in active)
    contradiction_factor = math.exp(-float(gamma) * contradiction_mass)
    binding_factor = (1.0 - eta) + eta * kappa
    fused["score"] *= contradiction_factor * binding_factor
    fused.update({"utilities": utilities, "reliabilities": rels,
                  "negative_evidence": negatives,
                  "contradiction_mass": contradiction_mass,
                  "contradiction_factor": contradiction_factor,
                  "binding_factor": binding_factor,
                  "kappa_bind": kappa})
    return fused


def cohort_weights(gallery: Sequence[Mapping[str, Any]],
                   priors: Mapping[str, float], *,
                   signal_gate: float = 0.25,
                   shrink_floor: float = 0.20) -> Dict[str, Any]:
    """Signal-gated query-cohort channel weights for an explicitly separate tie-breaker.

    Each gallery entry has `utilities` and `reliabilities` maps as returned by
    :func:`pair_score`. An all-impostor cohort with every channel below the signal
    gate receives exactly the normalized priors, preventing noise-only reweighting.
    """
    gate = _unit(signal_gate, "signal_gate")
    floor = _unit(shrink_floor, "shrink_floor")
    active = [c for c in CHANNELS if any(
        _unit(g.get("reliabilities", {}).get(c, 0.0), c + " reliability") > 0.0
        for g in gallery)]
    spread: Dict[str, float] = {}
    raw: Dict[str, float] = {}
    for c in active:
        vals = [ _unit(g.get("utilities", {}).get(c, 0.0), c + " utility")
                 for g in gallery ]
        if vals and max(vals) >= gate:
            mean = math.fsum(vals) / len(vals)
            sigma = math.sqrt(math.fsum((x - mean) ** 2 for x in vals) / len(vals))
        else:
            sigma = 0.0
        spread[c] = sigma
        raw[c] = max(0.0, float(priors.get(c, 0.0))) * (floor + sigma)
    total = math.fsum(raw.values())
    if active and total <= 0.0:
        raw = {c: 1.0 for c in active}
        total = float(len(active))
    normalized = {c: raw[c] / total for c in active} if total > 0.0 else {}
    return {"weights": normalized, "spread": spread, "active_channels": active}
