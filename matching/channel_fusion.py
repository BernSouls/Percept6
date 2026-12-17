"""Four-channel, null-corrected score fusion (Stage 3.5).

This module is intentionally independent of the graph builder. Callers provide
per-channel alignment scores, reserved-reference nulls, and channel reliability;
empty/abstained channels are omitted by reliability zero. The monolithic matcher
remains unchanged unless its opt-in switch is enabled by the caller.

[M66 / STAGE 6] RAW-EVIDENCE COHORT.  With `raw_evidence=True` both the cohort
weight spread AND the re-fusion read the un-shrunk `positive_evidence` (`raw_utilities`);
`raw_utilities` is required on every entry (no silent fallback to `utilities`), and
entries with no measured channel are excluded from the spread.

RELIABILITY SEMANTICS (pinned here and in tests): `r_c = 0.0` means the channel is
TRULY ABSENT / UNMEASURED on that graph pair -- e.g. achromatic `COLOUR` where the
image carries no chroma, or an empty channel subgraph. A PRESENT channel that simply
failed to match (its score at or below the reserved-reference null, `s_c <= mu_0`)
MUST keep `r_c > 0`: it earns zero positive utility (`e_c^+ = 0`) but the channel was
measured, so it stays in the fused denominators and can carry negative evidence when
`gamma > 0`.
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
#: [M64 / STEP 0B] THE NEUTRAL DEADBAND ON NEGATIVE EVIDENCE.  A below-null raw
#: score within 8 % of the null is measurement noise, not contradiction: a foreshortened
#: view legitimately reads slightly below the unrelated-pair null.  `negative_evidence`
#: therefore applies `delta_c = 0.08` before scaling to [0, 1], so a truth pair that dips
#: a few percent under its null does not get charged as a contradiction.
DEFAULT_DELTA = 0.08


def _unit(value: float, name: str) -> float:
    x = float(value)
    if not math.isfinite(x) or x < 0.0 or x > 1.0:
        raise ValueError("%s must be finite and in [0, 1], got %r" % (name, value))
    return x


def positive_evidence(score: float, null: float) -> float:
    """Null-corrected positive evidence, clipped to [0,1].

    A score at or below the null earns exactly 0.0 -- it is a present-but-unmatched
    channel, NOT an abstention (see module docstring: its reliability stays > 0).
    """
    s, mu = _unit(score, "score"), _unit(null, "null")
    return max(0.0, min(1.0, (s - mu) / max(1.0 - mu, 1e-12)))


def negative_evidence(preclip_score: float, raw_null: float,
                      delta: float = DEFAULT_DELTA) -> float:
    """Below-null tail magnitude from the *unclipped* chance-corrected score.

    Applies the neutral deadband ``delta``: a raw score within ``delta`` of the
    null (relative) is measurement noise and reads exactly 0.0; beyond that the
    tail is rescaled to [0, 1] by ``((mu - s)/mu - delta) / (1 - delta)``.
    """
    s = float(preclip_score)
    mu = _unit(raw_null, "raw_null")
    d = _unit(delta, "delta")
    if not math.isfinite(s):
        raise ValueError("preclip_score must be finite")
    rel = (mu - s) / max(mu, 1e-12)
    if d >= 1.0:
        return 0.0 if rel <= d else 1.0
    return max(0.0, min(1.0, (rel - d) / (1.0 - d)))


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
               kappa_bind: float | None = None,
               delta: float = DEFAULT_DELTA) -> Dict[str, Any]:
    """Compute the intrinsic pair score and optional contradiction/binding factors.

    ``reliabilities[c]`` is 0.0 ONLY for a truly absent/unmeasured channel; a present
    channel whose score is at or below its null keeps ``r_c > 0`` with ``e_c^+ = 0``.
    """
    if not math.isfinite(float(gamma)) or float(gamma) < 0.0:
        raise ValueError("gamma must be finite and non-negative")
    eta = _unit(eta_bind, "eta_bind")
    kappa = 1.0 if kappa_bind is None else _unit(kappa_bind, "kappa_bind")
    prior = weights or {c: 1.0 for c in CHANNELS}
    utilities: Dict[str, float] = {}
    raw_utilities: Dict[str, float] = {}
    active = []
    rels: Dict[str, float] = {}
    for c in CHANNELS:
        r = _unit(reliabilities.get(c, 0.0), "%s reliability" % c)
        rels[c] = r
        if r <= 0.0:
            continue
        active.append(c)
        raw_utilities[c] = positive_evidence(scores.get(c, 0.0), nulls.get(c, 0.0))
        utilities[c] = r * raw_utilities[c]
    fused = fuse_utilities(utilities, prior, beta=beta, lam=lam, p=p, active=active)
    negatives: Dict[str, float] = {}
    if preclip_scores is not None and raw_nulls is not None:
        for c in active:
            negatives[c] = negative_evidence(preclip_scores.get(c, raw_nulls.get(c, 0.0)),
                                               raw_nulls.get(c, 0.0), delta=delta)
    contradiction_mass = math.fsum(rels[c] * max(0.0, float(prior.get(c, 0.0))) *
                                   negatives.get(c, 0.0) for c in active)
    contradiction_factor = math.exp(-float(gamma) * contradiction_mass)
    binding_factor = (1.0 - eta) + eta * kappa
    fused["score"] *= contradiction_factor * binding_factor
    fused.update({"utilities": utilities, "raw_utilities": raw_utilities,
                  "reliabilities": rels,
                  "negative_evidence": negatives,
                  "contradiction_mass": contradiction_mass,
                  "contradiction_factor": contradiction_factor,
                  "binding_factor": binding_factor,
                  "kappa_bind": kappa})
    return fused


def cohort_weights(gallery: Sequence[Mapping[str, Any]],
                   priors: Mapping[str, float], *,
                   signal_gate: float = 0.25,
                   shrink_floor: float = 0.20,
                   raw_evidence: bool = False) -> Dict[str, Any]:
    """Signal-gated query-cohort channel weights for an explicitly separate tie-breaker.

    Each gallery entry has `utilities` and `reliabilities` maps as returned by
    :func:`pair_score`. An all-impostor cohort with every channel below the signal
    gate receives exactly the normalized priors, preventing noise-only reweighting.
    """
    gate = _unit(signal_gate, "signal_gate")
    floor = _unit(shrink_floor, "shrink_floor")
    #: [M66 / A5 + B6] raw-evidence mode reads `raw_utilities` STRICTLY (no silent
    #: fallback to the reliability-shrunk `utilities` that cancelled the raw spread),
    #: and entries with NO measured channel at all (an object with no stored view)
    #: are excluded from the spread instead of injecting phantom zeros.
    if raw_evidence:
        missing = [i for i, g in enumerate(gallery) if "raw_utilities" not in g]
        if missing:
            raise ValueError(
                "raw_evidence cohort requires raw_utilities on every gallery entry "
                "(missing at %s); refusing the silent raw_utilities->utilities "
                "fallback" % missing)
    measured = gallery
    if raw_evidence:
        measured = [g for g in gallery if any(
            _unit(g.get("reliabilities", {}).get(c, 0.0), c + " reliability") > 0.0
            for c in CHANNELS)] or gallery
    active = [c for c in CHANNELS if any(
        _unit(g.get("reliabilities", {}).get(c, 0.0), c + " reliability") > 0.0
        for g in gallery)]
    spread: Dict[str, float] = {}
    raw: Dict[str, float] = {}
    for c in active:
        if raw_evidence:
            vals = [_unit(g["raw_utilities"].get(c, 0.0), c + " raw utility")
                    for g in measured]
        else:
            vals = [_unit(g.get("utilities", {}).get(c, 0.0), c + " utility")
                    for g in measured]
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


def cohort_score(gallery: Sequence[Mapping[str, Any]],
                 priors: Mapping[str, float], *,
                 beta: float = DEFAULT_BETA, lam: float = DEFAULT_LAMBDA,
                 p: float = DEFAULT_P,
                 signal_gate: float = 0.25, shrink_floor: float = 0.20,
                 raw_evidence: bool = False) -> Dict[str, Any]:
    """Query-cohort reweighted score ``S_cohort(Q, G_i)`` for each gallery entry.

    ``gallery`` carries, per candidate ``G_i``, the per-channel ``utilities`` and
    ``reliabilities`` maps returned by :func:`pair_score` for the SAME query ``Q``.
    The cohort weights ``w_tilde_c(Q)`` are computed once by :func:`cohort_weights`
    and then used as the weights of :func:`fuse_utilities` for EVERY gallery entry,
    so the comparison across the cohort is on one weight vector. Entries with all
    reliabilities zero score 0.0 (no active channels). An all-impostor cohort
    (every utility below the signal gate) reduces ``w_tilde`` to the normalized
    priors and the score falls back to the plain prior-weighted fusion.
    """
    cw = cohort_weights(gallery, priors, signal_gate=signal_gate,
                        shrink_floor=shrink_floor, raw_evidence=raw_evidence)
    w_tilde = cw["weights"]
    out: List[Dict[str, Any]] = []
    for g in gallery:
        rels = {c: _unit(g.get("reliabilities", {}).get(c, 0.0), c + " reliability")
                for c in CHANNELS}
        if raw_evidence:
            #: [M66 / A5] THE FIX: fuse the UN-CRUSHED raw utilities.  Re-fusing
            #: `utilities = r * e+` here (as the old code did) cancelled the raw spread
            #: the weights were computed from -- with p=3, (0.05*e+)^3 stayed
            #: negligible and no channel could ever move the final score.
            if "raw_utilities" not in g:
                raise ValueError("raw_evidence cohort requires raw_utilities on every "
                                 "gallery entry; refusing the silent fallback")
            utils = {c: _unit(g["raw_utilities"].get(c, 0.0), c + " raw utility")
                     for c in CHANNELS}
        else:
            utils = {c: _unit(g.get("utilities", {}).get(c, 0.0), c + " utility")
                     for c in CHANNELS}
        active = [c for c in CHANNELS if rels[c] > 0.0]
        fused = fuse_utilities(utils, w_tilde, beta=beta, lam=lam, p=p, active=active)
        #: [M64 / STAGE 4.1 fix 1.2] PRESERVE THE PAIR-LEVEL FACTORS.  The pair score is
        #: fuse_utilities(...) * contradiction_factor * binding_factor; the cohort
        #: re-fusion reuses the SAME utilities, so dropping the factors here would
        #: silently undo `MATCH_CHANNEL_BINDING` (eta_bind * kappa) and
        #: `MATCH_CHANNEL_GAMMA` (negative-evidence tail) whenever cohort contrast is on.
        #: Absent factors default to 1.0 so a caller that never set them is unchanged.
        cf = _unit(g.get("contradiction_factor", 1.0), "contradiction_factor")
        bf = _unit(g.get("binding_factor", 1.0), "binding_factor")
        out.append({"score": float(fused["score"]) * cf * bf,
                    "soft_or": float(fused["soft_or"]),
                    "holder_p": float(fused["holder_p"]),
                    "contradiction_factor": cf,
                    "binding_factor": bf,
                    "active_channels": list(fused["active_channels"])})
    return {"weights": w_tilde, "spread": cw["spread"],
            "active_channels": cw["active_channels"], "scores": out}


# --------------------------------------------------------------------------- multi-view
def multiview_best(view_results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """POST-FUSION multi-view aggregation: the OBJECT's score is the MAX over its stored views.

    Each entry of ``view_results`` is a per-view result from :func:`pair_score` (or any
    mapping with a ``score`` key).  The view is chosen by the FUSED score -- never by a
    per-channel max_v, which would fuse a different view in every channel -- and the chosen
    view's record is returned beside its index.  An empty list (an object with no stored
    view) is a wiring error, not a 0.0 score, and raises ``ValueError``.
    """
    if not view_results:
        raise ValueError("multiview_best needs at least one stored view")
    best_i = 0
    best_v = -float("inf")
    for i, rec in enumerate(view_results):
        v = _unit(float(rec.get("score", 0.0)), "view score")
        if v > best_v:
            best_v, best_i = v, i
    return {"score": float(best_v), "view_index": int(best_i),
            "n_views": len(view_results), "view": dict(view_results[best_i])}
